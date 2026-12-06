#!/usr/bin/env python3
"""Screen Qwen4 NVFP4 DFlash2 settings and validate a shortlist on one GPU."""

import argparse
from contextlib import contextmanager
import csv
from dataclasses import dataclass
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
from statistics import median
import subprocess
import sys
import tempfile
import time
from urllib.request import ProxyHandler, build_opener

from bench_qwen4_dflash2 import compare_tokens, validate_reference, valid_prompt
from compare_qwen4_runs import timing

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
SEED = 42
OUTPUT_LEN = 128
PREFILL = {"small": [32, 64, 128], "bounded": [32, 64, 128, 256]}
PROFILES = {"rtx5090": (4, 1792), "rtx-pro-6000": (8, 2048)}
COMMON_FIELDS = ("version", "min_free_slots_delay", "moe_runner_backend", "attention_backend",
                 "max_total_tokens", "mem_fraction_static")
LOOPBACK = build_opener(ProxyHandler({}))


@dataclass(frozen=True)
class Configuration:
    width: int
    prefill: str

    @property
    def name(self):
        return f"w{self.width}-{self.prefill}"


BASELINE = Configuration(4, "bounded")
GRID = {cfg.name: cfg for cfg in (Configuration(w, p) for w in (4, 8) for p in PREFILL)
        if cfg != BASELINE}


class TrialError(RuntimeError):
    """A serving launch or timed pass cannot be scored."""


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def load_prompts(path, context):
    prompts = json.loads(path.read_text())
    if not isinstance(prompts, list) or len(prompts) != 32 or any(
        not valid_prompt(p, token_ids=True) or len(p) + OUTPUT_LEN > context for p in prompts
    ):
        raise ValueError(f"{path}: expected 32 nonempty token-ID lists fitting context {context}")
    if len({tuple(p) for p in prompts}) != 32:
        raise ValueError(f"{path}: repeated input token sequence")
    return prompts


def prompt_hash(prompts):
    return hashlib.sha256(json.dumps(prompts).encode()).hexdigest()


def validate_workloads(screen, holdout):
    if {tuple(p) for p in screen} & {tuple(p) for p in holdout}:
        raise ValueError("screen and holdout prompts overlap")
    # A short-only suite cannot exercise the added 256-token bucket on its own.
    for name, prompts in (("screen", screen), ("holdout", holdout)):
        if not any(129 <= len(p) <= 256 for p in prompts[8:]):
            raise ValueError(f"include a measured 129–256-token input in the {name} workload")


def nvidia_smi(*args):
    return subprocess.check_output(["nvidia-smi", *args, "--format=csv,noheader,nounits"],
                                   text=True, timeout=10).strip()


def profile_matches_gpu(profile, name):
    if profile == "rtx5090":
        return "RTX 5090" in name
    return profile == "rtx-pro-6000" and "RTX PRO 6000" in name and "Blackwell" in name


def gpu_info(index, profile):
    fields = "uuid,name,driver_version,memory.total,power.limit"
    rows = list(csv.reader(io.StringIO(nvidia_smi(f"--id={index}", f"--query-gpu={fields}")),
                           skipinitialspace=True))
    if len(rows) != 1 or len(rows[0]) != 5 or not rows[0][0].startswith("GPU-"):
        raise ValueError("expected one GPU selected by --gpu-index")
    uuid, name, driver, memory, power_limit = rows[0]
    if not profile_matches_gpu(profile, name):
        raise ValueError(f"{profile} is not the selected GPU ({name})")
    return dict(uuid=uuid, name=name, driver=driver, memory_mib=int(memory), power_limit_w=power_limit)


@contextmanager
def gpu_lease(uuid):
    # Cooperative lock for other tuner instances. The process check also catches
    # workers that don't use the lock. Neither protects against unrelated future launches.
    lock = Path(tempfile.gettempdir()) / f"ax-qwen4-optuna-{uuid}.lock"
    with lock.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"another tuner owns {uuid}") from error
        yield


def require_idle(uuid, max_idle_mib):
    for _ in range(10):
        workers = nvidia_smi(f"--id={uuid}", "--query-compute-apps=pid")
        memory = int(nvidia_smi(f"--id={uuid}", "--query-gpu=memory.used"))
        # In a PID namespace, VRAM can be visible even if the owning PID is not.
        if not workers and memory <= max_idle_mib:
            return
        time.sleep(1)
    raise RuntimeError(f"{uuid} is not idle ({memory} MiB in use, limit {max_idle_mib} MiB)")


def owns_listener(pid, port, procfs=Path("/proc")):
    """Check that the launch process owns the loopback server socket on Linux."""
    local = f"0100007F:{port:04X}"
    sockets = set()
    for row in (procfs / "net/tcp").read_text().splitlines()[1:]:
        fields = row.split()
        if fields[1] == local and fields[3] == "0A":  # TCP_LISTEN
            sockets.add(f"socket:[{fields[9]}]")
    if len(sockets) != 1:
        return False
    for fd in (procfs / str(pid) / "fd").iterdir():
        try:
            if str(fd.readlink()) in sockets:
                return True
        except FileNotFoundError:
            pass  # Unrelated file descriptor closed during iteration.
    return False


def resolve_server(info, cfg, slots, context, target, draft):
    expected = {
        "model_path": str(target),
        "speculative_draft_model_path": str(draft),
        "speculative_algorithm": "DFLASH",
        "speculative_dflash_block_size": cfg.width,
        "speculative_num_draft_tokens": cfg.width,
        "speculative_draft_kv_cache_dtype": "bf16",
        "kv_cache_dtype": "bf16",
        "disable_radix_cache": True,
        "max_running_requests": slots,
        "context_length": context,
    }
    actual = {k: info.get(k) for k in expected}
    # Admission and MoE settings are kept as resolved by the same AX launcher.
    common = {k: info.get(k) for k in COMMON_FIELDS}
    mismatches = {k: (actual[k], v) for k, v in expected.items() if actual[k] != v}
    graph = info.get("cuda_graph_config") or {}
    for phase, backend, bs in (("prefill", "breakable", PREFILL[cfg.prefill]),
                               ("decode", "full", list(range(1, slots + 1)))):
        resolved = graph.get(phase, {})
        if (resolved.get("backend"), resolved.get("bs")) != (backend, bs):
            mismatches[phase] = (resolved, {"backend": backend, "bs": bs})
    if not common["version"] or mismatches:
        raise TrialError(f"unexpected /server_info configuration: {mismatches or 'missing version'}")
    return dict(actual, **common, cuda_graph_config=graph)


def validate_capture(log, cfg):
    matches = re.findall(r"Capture target prefill CUDA graph begin\. backend=breakable, num_tokens=(\[[^\n]*?\])",
                         log.read_text(errors="replace"))
    if not matches or any(json.loads(value) != PREFILL[cfg.prefill] for value in matches):
        raise TrialError("actual target prefill capture does not match configured buckets; see server.log")


def prefill_replays(log):
    """Observed batch aggregates, including the client's warmup requests."""
    groups = {k: {"graph": 0, "eager": 0} for k in ("1-128", "129-256", "257+")}
    pattern = re.compile(r"Prefill batch, .*?#new-token: (\d+), .*?cuda graph: (True|False)")
    for line in log.read_text(errors="replace").splitlines():
        match = pattern.search(line)
        if match:
            size = int(match[1])
            group = "1-128" if size <= 128 else "129-256" if size <= 256 else "257+"
            groups[group]["graph" if match[2] == "True" else "eager"] += 1
    return groups


def stop_server(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        pass
    # The HTTP parent can exit before its scheduler or detokenizer. Check the
    # process group even after a successful wait on the original child.
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait(timeout=5)


class Bench:
    profiles = PROFILES

    def __init__(self, args, gpu):
        self.args = args
        self.gpu = gpu
        self.slots, self.context = self.profiles[args.profile]
        self.url = f"http://127.0.0.1:{args.port}"
        self.common = None

    def launch_options(self, cfg, lane):
        return ("ax-defaults" if cfg == BASELINE else "ax-tune"), {}

    def private_server_env(self):
        """Server-only variables excluded from the stored launch receipt."""
        return {}

    def verify_resolved(self, resolved):
        pass

    def check_idle(self):
        require_idle(self.gpu["uuid"], self.args.max_idle_mib)

    def verify_launch(self, lane):
        pass

    def run(self, cfg, lane, prompts, concurrency):
        args = self.args
        self.check_idle()
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", args.port))
        lane.mkdir(parents=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("AX_", "FC1_", "SGLANG_"))}
        selected = dict(TARGET=str(args.target), DRAFT=str(args.draft), PORT=str(args.port),
                        PYTHON=sys.executable, QWEN4_BENCH_PROFILE=args.profile,
                        QWEN4_TUNE_WIDTH=str(cfg.width), QWEN4_TUNE_PREFILL=cfg.prefill,
                        CUDA_VISIBLE_DEVICES=self.gpu["uuid"], AX_QSA_SHORT_CONTEXT="0")
        route, overrides = self.launch_options(cfg, lane)
        selected.update(overrides)
        env.update(selected, PYTHONUNBUFFERED="1", NO_PROXY="127.0.0.1,localhost",
                   no_proxy="127.0.0.1,localhost")
        cmd = ["bash", str(HERE / "run_qwen4_5090.sh"), route]
        print(f"Launching {lane.parent.name}/{lane.name} ({cfg.name})", flush=True)
        write_json(lane / "launch.json", dict(argv=cmd, environment=selected, concurrency=concurrency))
        with (lane / "server.log").open("w") as log:
            proc = subprocess.Popen(cmd, env={**env, **self.private_server_env()}, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            try:
                started = time.monotonic()
                while time.monotonic() - started < args.startup_timeout:
                    if proc.poll() is not None:
                        raise TrialError(f"{cfg.name} exited at startup (status {proc.returncode})")
                    try:
                        with LOOPBACK.open(self.url + "/health", timeout=2):
                            break
                    except OSError:
                        time.sleep(2)
                else:
                    raise TrialError(f"{cfg.name} did not become ready")
                if not owns_listener(proc.pid, args.port):
                    raise RuntimeError("benchmark listener does not belong to this launch; aborting study")
                try:
                    with LOOPBACK.open(self.url + "/server_info", timeout=15) as response:
                        info = json.load(response)
                except (OSError, ValueError) as error:
                    raise TrialError("could not read resolved configuration") from error
                resolved = resolve_server(info, cfg, self.slots, self.context, args.target, args.draft)
                write_json(lane / "resolved.json", resolved)
                self.verify_resolved(resolved)
                validate_capture(lane / "server.log", cfg)
                self.verify_launch(lane)
                common = {k: resolved[k] for k in COMMON_FIELDS}
                if self.common is None:
                    self.common = common
                elif common != self.common:
                    raise TrialError(f"other serving settings changed: {common} vs {self.common}")
                self.measure(lane, prompts, concurrency, env)
                write_json(lane / "prefill-replays.json", prefill_replays(lane / "server.log"))
                try:
                    with LOOPBACK.open(self.url + "/server_info", timeout=15) as response:
                        states = json.load(response).get("internal_states", [])
                    accept = [state.get("avg_spec_accept_length") for state in states]
                except (OSError, ValueError):
                    accept = []
                write_json(lane / "accept-length.json", accept)
            except (ValueError, OSError, RuntimeError) as error:
                write_json(lane / "error.json", {"error": str(error)})
                raise
            finally:
                stop_server(proc)
                self.check_idle()
        try:
            passes = json.loads((lane / "passes.json").read_text())
            sha = prompt_hash(json.loads(prompts.read_text()))
            return quality_checked(passes, concurrency, sha)
        except (OSError, ValueError, KeyError) as error:
            raise TrialError(f"invalid measured receipt: {error}") from error

    def measure(self, lane, prompts, concurrency, env):
        cmd = [sys.executable, str(HERE / "bench_qwen4_dflash2.py"), str(prompts), str(lane / "passes.json"),
               "--url", self.url + "/v1/completions", "--model", "qwen", "--stream-token-ids",
               "--seed", str(SEED), "--max-tokens", str(OUTPUT_LEN), "--concurrency",
               *map(str, concurrency)]
        try:
            with (lane / "client.log").open("w") as log:
                subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                               check=True, timeout=self.args.client_timeout)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            raise TrialError("streaming client failed or timed out; see client.log") from error


def quality_checked(passes, concurrency, sha):
    validate_reference(passes, concurrency, sha, OUTPUT_LEN, SEED)
    for item in passes:
        timing(item)  # Check wall, request times and token counts independently of the client aggregate.
        if any("ttft_s" not in row for row in item["requests"]):
            raise ValueError("missing request TTFT")
    return passes


def by_clients(passes):
    counts = sorted({p["c"] for p in passes})
    return {c: [p for p in passes if p["c"] == c] for c in counts}


def launch_metrics(passes):
    ttft = sorted(row["ttft_s"] for p in passes for row in p["requests"])
    times = [timing(p) for p in passes]
    rates = [row["output_tok_s"] for row in times]
    repeat = compare_tokens(*passes)
    return dict(pass_rates=rates, output_tok_s=median(rates),
                p95_ttft_ms=1000 * ttft[math.ceil(0.95 * len(ttft)) - 1], requests=len(ttft),
                same_output=repeat["identical"], repeat_total=repeat["total"],
                first_chunk_token_counts=[row.get("first_chunk_token_counts") for row in times])


def compare_pair(reference, candidate, primary, p95_ratio, gain):
    ref, cand = by_clients(reference), by_clients(candidate)
    if ref.keys() != cand.keys() or primary not in ref:
        raise ValueError("pair has different client counts")
    results = {}
    for c in ref:
        a, b = launch_metrics(ref[c]), launch_metrics(cand[c])
        compared = [compare_tokens(x, y) for x, y in zip(ref[c], cand[c], strict=True)]
        prefixes = [d["output_position"] for p in compared for d in p["differences"]]
        prefixes += [OUTPUT_LEN] * sum(p["identical"] for p in compared)
        results[str(c)] = dict(
            reference=a, candidate=b,
            throughput_ratio=b["output_tok_s"] / a["output_tok_s"],
            ttft_ok=b["p95_ttft_ms"] <= a["p95_ttft_ms"] * p95_ratio,
            same_output=sum(p["identical"] for p in compared),
            compared=sum(p["total"] for p in compared),
            median_common_prefix_tokens=median(prefixes),
        )
    ratio = results[str(primary)]["throughput_ratio"]
    ttft_ok = all(row["ttft_ok"] for row in results.values())
    return dict(by_clients=results, ratio=ratio, ttft_ok=ttft_ok,
                qualified=ttft_ok and ratio >= 1 + gain,
                exact_observed=all(row["same_output"] == row["compared"] for row in results.values()))


def run_pair(run, cfg, path, prompts, seq, reverse, primary, args):
    outcomes = {}
    routes = ("candidate", "reference") if reverse else ("reference", "candidate")
    for route in routes:
        try:
            outcomes[route] = run(BASELINE if route == "reference" else cfg, path / route, prompts, seq)
        except TrialError as error:
            if route == "reference":
                raise RuntimeError(f"reference failed in {path}; aborting study") from error
            raise
    return compare_pair(outcomes["reference"], outcomes["candidate"], primary, args.p95_ratio, args.min_gain)


def study_run(optuna, args, run):
    primary = PROFILES[args.profile][0]
    storage = f"sqlite:///{args.out / 'study.sqlite3'}"
    study = optuna.create_study(study_name="qwen4-screen", storage=storage, direction="maximize",
                                sampler=optuna.samplers.GridSampler({"configuration": list(GRID)}, seed=args.seed),
                                pruner=optuna.pruners.NopPruner())
    summary = dict(profile=args.profile, primary_clients=primary, search_space=list(GRID), screened=[], holdout=[],
                   exact_output_parity_verified=False, production_default_changed=False,
                   production_recommendation=False)

    def objective(trial):
        name = trial.suggest_categorical("configuration", list(GRID))
        lane = args.out / f"screen-{trial.number:02d}-{name}"
        try:
            pair = run_pair(run, GRID[name], lane, args.out / "screen-prompts.json", [primary, primary],
                            bool(trial.number % 2), primary, args)
        except TrialError as error:
            trial.set_user_attr("reason", str(error))
            raise
        trial.set_user_attr("pair", pair)
        if not pair["ttft_ok"] or (args.require_exact_output and not pair["exact_observed"]):
            reason = "TTFT bound exceeded" if not pair["ttft_ok"] else "observed token-ID mismatch"
            trial.set_user_attr("reason", f"{reason} after two measured passes")
            raise optuna.TrialPruned()
        return pair["ratio"]

    try:
        study.optimize(objective, n_trials=args.trials, catch=(TrialError,))
        ranked = sorted((t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE),
                        key=lambda t: (-t.value, t.number))
        if args.screen_only:
            return summary
        for trial in ranked[:2]:
            name = trial.params["configuration"]
            base = args.out / f"holdout-{name}"
            item = dict(configuration=name, pairs=[], performance_qualified=False)
            summary["holdout"].append(item)
            try:
                for i, seq in enumerate(([1, primary, primary, 1], [primary, 1, 1, primary])):
                    item["pairs"].append(
                        run_pair(run, GRID[name], base / f"pair-{i + 1}", args.out / "holdout-prompts.json",
                                 seq, bool(i), primary, args))
            except TrialError as error:
                item["reason"] = str(error)
            item["performance_qualified"] = len(item["pairs"]) == 2 and all(
                p["qualified"] and (p["exact_observed"] or not args.require_exact_output) for p in item["pairs"]
            )
        return summary
    finally:
        summary["screened"] = [dict(number=t.number, configuration=t.params.get("configuration"),
                                    state=t.state.name, value=t.value, **t.user_attrs) for t in study.trials]
        write_json(args.out / "summary.json", summary)


def calibrate(args, run):
    """Measure two fresh default servers without ranking a candidate."""
    primary = PROFILES[args.profile][0]
    pair = run_pair(run, BASELINE, args.out / "calibration", args.out / "screen-prompts.json",
                    [1, primary, primary, 1], False, primary, args)
    pair.pop("qualified")
    write_json(args.out / "calibration.json", dict(profile=args.profile, primary_clients=primary,
                                                   purpose="reference_variation", pair=pair))
    return pair


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="rtx5090")
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True, help="32 token-ID lists for screening")
    parser.add_argument("--holdout", type=Path, help="32 disjoint token-ID lists for confirmation")
    parser.add_argument("--out", type=Path, required=True, help="new directory for this GPU study")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--screen-only", action="store_true", help="skip confirmation and report no qualified candidates")
    mode.add_argument("--calibrate", action="store_true", help="measure two fresh default servers with no candidate search")
    parser.add_argument("--trials", type=int, choices=range(1, len(GRID) + 1), default=len(GRID))
    parser.add_argument("--seed", type=int, default=42, help="Optuna grid order seed")
    parser.add_argument("--p95-ratio", type=float, default=1.10, help="largest candidate / reference p95 TTFT ratio")
    parser.add_argument("--min-gain", type=float, default=0.03, help="minimum relative throughput gain in each holdout pair")
    parser.add_argument("--require-exact-output", action="store_true",
                        help="also exclude pairs with any observed cross-route token-ID mismatch")
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--max-idle-mib", type=int, default=512, help="VRAM limit when no GPU workers are visible")
    parser.add_argument("--port", type=int, default=31889)
    parser.add_argument("--startup-timeout", type=int, default=1500)
    parser.add_argument("--client-timeout", type=int, default=600)
    args = parser.parse_args(argv)
    if (not 1 <= args.port <= 65535 or min(args.startup_timeout, args.client_timeout) <= 0
            or min(args.gpu_index, args.max_idle_mib) < 0
            or not 0 < args.p95_ratio < math.inf or not 0 < args.min_gain < math.inf):
        parser.error("expected valid port, nonnegative GPU index and positive finite thresholds/timeouts")
    if not (args.screen_only or args.calibrate) and args.holdout is None:
        parser.error("--holdout is required for a full screening and holdout study")
    optuna = None
    if not args.calibrate:
        try:
            import optuna
        except ModuleNotFoundError:
            parser.error("install benchmarks/sglang/requirements-optuna.txt in the server environment")
    try:
        args.out, args.target, args.draft = (p.resolve() for p in (args.out, args.target, args.draft))
        config_sha = {key: hashlib.sha256((path / "config.json").read_bytes()).hexdigest()
                      for key, path in (("target", args.target), ("draft", args.draft))}
        _, context = PROFILES[args.profile]
        train = load_prompts(args.prompts, context)
        hold = load_prompts(args.holdout, context) if args.holdout is not None else None
        if hold:
            validate_workloads(train, hold)
        gpu = gpu_info(args.gpu_index, args.profile)
        revision = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
        worktree = subprocess.check_output(["git", "-C", str(REPO), "status", "--porcelain"], text=True)
        with gpu_lease(gpu["uuid"]):
            require_idle(gpu["uuid"], args.max_idle_mib)
            args.out.mkdir(parents=True)
            write_json(args.out / "screen-prompts.json", train)
            if hold:
                write_json(args.out / "holdout-prompts.json", hold)
            write_json(args.out / "manifest.json", dict(
                arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                config_sha256=config_sha, repo_revision=revision, worktree_dirty=bool(worktree),
                python=sys.version, optuna=optuna.__version__ if optuna else None, gpu=gpu, sampling_seed=SEED,
                screen_measured_input_lengths=list(map(len, train[8:])),
                holdout_measured_input_lengths=list(map(len, hold[8:])) if hold else None,
                screen_prompt_sha256=prompt_hash(train), holdout_prompt_sha256=prompt_hash(hold) if hold else None,
            ))
            run = Bench(args, gpu).run
            if args.calibrate:
                pair = calibrate(args, run)
                print(f"Default-to-default primary throughput ratio: {pair['ratio']:.3f}")
                print(f"Receipts: {args.out}")
                return 0
            summary = study_run(optuna, args, run)
    except (OSError, ValueError, subprocess.SubprocessError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    qualified = [r["configuration"] for r in summary["holdout"] if r["performance_qualified"]]
    print(f"Performance-qualified holdout candidates: {', '.join(qualified) or 'none'}")
    print(f"Receipts: {args.out}")
    return 0


if __name__ == "__main__":
    def interrupted(_signal, _frame):
        raise KeyboardInterrupt

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupted)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
