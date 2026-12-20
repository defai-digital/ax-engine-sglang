"""Rerun the frozen Tendem and Qwen4 workloads with SGLang 1.0.0 on one Thor."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import socket
from statistics import median
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, build_opener, install_opener

from bench_qwen4_dflash2 import MEASURED, compare_tokens, stream_pass, valid_prompt
from bench_tendem import measure


VERSIONS = {"sglang": "1.0.0", "ax-engine-sglang": "1.0.0"}
LANES = ("stock-bf16", "stock-nvfp4", "ax-bf16", "ax-nvfp4",
         "qwen4-stock", "qwen4-native", "qwen4-nonatomic")
HOST = "127.0.0.1"
MODEL = "qwen"
SEED = 42
OUTPUT_TOKENS = 128
TENDEM_SEQUENCE = (1, 4, 4, 1)
QWEN4_SEQUENCE = (1, 2, 4, 4, 2, 1)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def installed_versions():
    versions = {}
    for distribution in (*VERSIONS, "torch", "flashinfer-python", "transformers"):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = None
    return versions


def launch_config(args, lane):
    qwen4 = lane.startswith("qwen4-")
    stock = lane.startswith("stock-") or lane == "qwen4-stock"
    target = args.qwen4_target if qwen4 else args.tendem_target
    draft = args.qwen4_draft if qwen4 else args.tendem_nv if lane.endswith("-nvfp4") else args.tendem_bf
    target, draft = str(target.resolve()), str(draft.resolve())
    algorithm = "DFLASH" if stock or qwen4 else "FC1_DFLASH_TREE"
    context, budget, block = (1792, 8192, 4) if qwen4 else (4096, 16384, 16)
    command = [sys.executable, "-m", "sglang.launch_server" if stock else "ax_engine_sglang.cli"]
    if not stock:
        command += ["serve"]
    command += [
        "--model-path", target, "--host", HOST, "--port", str(args.port),
        "--served-model-name", MODEL, "--tp-size", "1", "--trust-remote-code",
        "--skip-server-warmup", "--random-seed", str(SEED), "--disable-radix-cache",
        "--disable-flashinfer-autotune", "--max-running-requests", "4",
        "--cuda-graph-max-bs-decode", "4", "--context-length", str(context),
        "--max-total-tokens", str(budget), "--mem-fraction-static", "0.60" if qwen4 else "0.85",
        "--speculative-algorithm", algorithm, "--speculative-draft-model-path", draft,
    ]
    env = {"SGLANG_PLUGINS": "none" if stock else "ax-engine"}
    expected = {
        "version": VERSIONS["sglang"], "model_path": target, "speculative_draft_model_path": draft,
        "speculative_algorithm": algorithm, "speculative_num_draft_tokens": block,
        "disable_radix_cache": True, "max_running_requests": 4, "context_length": context,
    }
    if qwen4:
        command += [
            "--speculative-dflash-block-size", "4", "--speculative-use-block-verification",
            "--moe-runner-backend", "flashinfer_cutlass", "--kv-cache-dtype", "bf16",
            "--speculative-draft-kv-cache-dtype", "bf16", "--cuda-graph-backend-prefill", "breakable",
            "--cuda-graph-bs-prefill", "32", "64", "128", "256",
        ]
        expected.update(
            speculative_dflash_block_size=4, moe_runner_backend="flashinfer_cutlass",
            kv_cache_dtype="bf16", speculative_draft_kv_cache_dtype="bf16",
        )
        if not stock:
            env.update(AX_QSA_SHORT_CONTEXT="0", AX_QWEN4_STABLE_HC=str(int(lane == "qwen4-nonatomic")))
    else:
        # Keep the historical 16-position block, attention and GEMM backends matched.
        command += [
            "--speculative-num-draft-tokens", "16", "--attention-backend", "triton",
            "--linear-attn-verify-backend", "triton", "--fp4-gemm-backend", "flashinfer_cutlass",
            "--chunked-prefill-size", "512", "--mamba-ssm-dtype", "float32",
        ]
        expected.update(attention_backend="triton", fp4_gemm_runner_backend="flashinfer_cutlass")
        if not stock:
            # TreeSpec resolves the served verify shape to 32 without changing the 16-position draft block.
            # Preserve the refresh baseline. The four-slot Thor auto policy
            # can keep 32 nodes at B2–B4 instead of forcing 16 here.
            expected.update(speculative_num_draft_tokens=32)
            env.update(
                FC1_DRAFT_BLOCK="16", AX_CHAIN_WIDTH="8", AX_CHAIN_GRAPH_WIDTHS="8", AX_CHAIN_DRAFT_WIDTHS="8",
                AX_SSM_POSITIONS="8", AX_BTREE_NODES_BY_BATCH="2:16",
                AX_TREE="1", AX_LATTICE="1", AX_BTREE="4", AX_TREE_TEMP="1.55",
                AX_GDN_CHAIN_REPLAY="1",
                FC1_TREE_N="32", FC1_TREE64="1", FC1_BRANCH_PILOT="1", FC1_FUSED="1",
            )
    return command, env, expected


def ensure_free_port(port):
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((HOST, port))


def wait_for_server(process, port, timeout):
    deadline = time.monotonic() + timeout
    opener = build_opener(ProxyHandler({}))
    base = f"http://{HOST}:{port}"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"server exited with status {process.returncode}; see server.log")
        try:
            with opener.open(f"{base}/ready", timeout=2) as response:
                if response.status != 200:
                    raise RuntimeError(f"unexpected /ready status {response.status}")
            with opener.open(f"{base}/server_info", timeout=5) as response:
                return json.load(response)
        except (URLError, TimeoutError):
            time.sleep(1)
    raise TimeoutError(f"server startup did not complete in {timeout} s; see server.log")


def validate_server(info, expected, qwen4):
    mismatches = {key: {"expected": value, "actual": info.get(key)}
                  for key, value in expected.items() if info.get(key) != value}
    if qwen4:
        graph = info.get("cuda_graph_config") or {}
        decode_sizes = list(range(1, expected.get("max_running_requests", 4) + 1))
        for phase, backend, buckets in (
            ("prefill", "breakable", [32, 64, 128, 256]), ("decode", "full", decode_sizes),
        ):
            resolved = graph.get(phase, {})
            if (resolved.get("backend"), resolved.get("bs")) != (backend, buckets):
                mismatches[f"cuda_graph_config.{phase}"] = {
                    "expected": {"backend": backend, "bs": buckets}, "actual": resolved,
                }
    if mismatches:
        raise RuntimeError(f"unexpected /server_info settings: {json.dumps(mismatches, sort_keys=True)}")


def stop_server(process):
    # The scheduler/worker processes can outlive an already exited HTTP process.
    for sig, timeout in ((signal.SIGTERM, 15), (signal.SIGKILL, 5)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            continue
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            break
        time.sleep(1)
    return process.poll()


def load_workload(args, qwen4):
    if qwen4:
        raw = args.qwen4_prompts.read_bytes()
        prompts = json.loads(raw)
        if not isinstance(prompts, list) or len(prompts) < 32 or any(
            not valid_prompt(prompt, token_ids=True) for prompt in prompts[:32]
        ):
            raise ValueError("expected 8 warmup and 24 measured Qwen4 token-ID prompts")
        warm, indices = list(range(8)), list(MEASURED)
        metadata = {"file_sha256": sha256(raw), "prompt_sha256": sha256(json.dumps(prompts[:32]).encode())}
    else:
        raw = (args.tendem_receipts / "release-prompts.ids.json").read_bytes()
        meta = (args.tendem_receipts / "release-prompts.meta.json").read_bytes()
        prompts, families = json.loads(raw), json.loads(meta)["families"]
        groups = [[i for i, label in enumerate(families) if label == name] for name in ("code", "math", "chat")]
        if len(prompts) != len(families) or min(map(len, groups)) < 20 or any(
            not valid_prompt(prompt, token_ids=True) for prompt in prompts
        ):
            raise ValueError("expected aligned Tendem token-ID prompts and at least 20 examples per family")
        warm = [group[8] for group in groups] + [groups[0][9]]
        indices = [index for trio in zip(*(group[:8] for group in groups)) for index in trio]
        metadata = {"prompt_sha256": sha256(raw), "family_metadata_sha256": sha256(meta)}
    metadata.update(warm_indices=warm, timed_indices=indices, seed=SEED, output_tokens=OUTPUT_TOKENS)
    return prompts, metadata


def measure_lane(path, args, qwen4, prompts, workload):
    url = f"http://{HOST}:{args.port}/v1/completions"
    sequence = QWEN4_SEQUENCE if qwen4 else TENDEM_SEQUENCE
    warm, indices = workload["warm_indices"], workload["timed_indices"]

    def run(prompt_indices, clients):
        if qwen4:
            return stream_pass(prompts, prompt_indices, clients, url, MODEL, length=OUTPUT_TOKENS, seed=SEED)
        return measure(prompts, prompt_indices, clients, url, MODEL)

    passes, first_at_concurrency = [], {}
    if not qwen4:
        for clients in dict.fromkeys(sequence):
            run(warm, clients)
    for pass_number, clients in enumerate(sequence * args.passes, start=1):
        if qwen4:
            run(warm, clients)
        result = run(indices, clients)
        result.update(pass_number=pass_number, prompt_sha256=workload["prompt_sha256"],
                      max_tokens=OUTPUT_TOKENS, seed=SEED)
        first = first_at_concurrency.setdefault(clients, result)
        if first is not result:
            if qwen4:
                result["repeat"] = compare_tokens(first, result)
            else:
                a, b = first["requests"], result["requests"]
                matches = sum(x["text_sha256"] == y["text_sha256"] for x, y in zip(a, b))
                result["repeat"] = {"identical": matches, "total": len(b)}
        passes.append(result)
        write_json(path / "passes.json", passes)
        print(f"{path.name} C{clients} pass {pass_number}: {result['tok_s']:.2f} output tok/s", flush=True)
    groups = defaultdict(list)
    for result in passes:
        groups[result["c"]].append(result)
    return {
        str(clients): {
            "passes": len(rows),
            "median_output_tok_s": median(row["tok_s"] for row in rows),
            "pooled_output_tok_s": sum(req["tokens"] for row in rows for req in row["requests"]) /
            sum(row["wall_s"] for row in rows),
        }
        for clients, rows in sorted(groups.items())
    }


def run_lane(args, lane, versions):
    path = args.out / lane
    path.mkdir(exist_ok=False)
    command, env, expected = launch_config(args, lane)
    qwen4 = lane.startswith("qwen4-")
    write_json(path / "launch.json", {
        "argv": command, "environment": env, "expected_server_info": expected, "versions": versions,
        "planned_passes": list((QWEN4_SEQUENCE if qwen4 else TENDEM_SEQUENCE) * args.passes),
    })
    status = {"lane": lane, "status": "running", "started_at": utc_now(), "stage": "preflight"}
    write_json(path / "status.json", status)
    process = None
    start = time.monotonic()
    try:
        prompts, workload = load_workload(args, qwen4)
        write_json(path / "workload.json", workload)
        ensure_free_port(args.port)
        # Isolate the launch from previous AX tuning and plugin selection in the shell.
        launch_env = {key: value for key, value in os.environ.items()
                      if not key.startswith(("AX_", "FC1_", "SGLANG_"))}
        launch_env.update(env)
        status["stage"] = "startup"
        write_json(path / "status.json", status)
        with (path / "server.log").open("wb") as log:
            process = subprocess.Popen(command, env=launch_env, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            info = wait_for_server(process, args.port, args.startup_timeout)
            write_json(path / "server_info.json", info)
            status["stage"] = "server validation"
            validate_server(info, expected, qwen4)
            status["stage"] = "warmup or timing"
            write_json(path / "status.json", status)
            summary = measure_lane(path, args, qwen4, prompts, workload)
            if process.poll() is not None:
                raise RuntimeError(f"server exited with status {process.returncode} during timing")
            write_json(path / "summary.json", summary)
        status.update(status="complete", stage="complete")
    except KeyboardInterrupt:
        status.update(status="interrupted", error="interrupted by operator")
        raise
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        status.update(status="failed", error=f"{type(error).__name__}: {error}")
        if isinstance(error, HTTPError):
            try:
                status["http_error_body"] = error.read(16384).decode(errors="replace")
            finally:
                error.close()
        print(f"{lane} failed during {status['stage']}: {status['error']}", file=sys.stderr, flush=True)
    finally:
        if process is not None:
            status["server_exit_before_cleanup"] = process.poll()
            status["server_exit_after_cleanup"] = stop_server(process)
        status.update(finished_at=utc_now(), wall_s=time.monotonic() - start)
        write_json(path / "status.json", status)
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory for the host run")
    parser.add_argument("--host-label", default=socket.gethostname(), help="human-readable Thor label")
    parser.add_argument("--lanes", nargs="+", choices=LANES, default=LANES, help="lanes in launch order")
    parser.add_argument("--passes", type=int, default=1, help="repeat each historical timed-pass sequence this many times")
    parser.add_argument("--port", type=int, default=31579)
    parser.add_argument("--startup-timeout", type=int, default=1800, help="seconds per server launch")
    for name in ("tendem-target", "tendem-bf", "tendem-nv", "tendem-receipts",
                 "qwen4-target", "qwen4-draft", "qwen4-prompts"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args(argv)
    if len(set(args.lanes)) != len(args.lanes):
        parser.error("lanes must be unique")
    if not 0 < args.port < 65536 or args.passes < 1 or args.startup_timeout < 1:
        parser.error("port, passes and startup timeout must be positive and port must be below 65536")
    required = set()
    if any(lane.startswith(("stock-", "ax-")) for lane in args.lanes):
        required.update(("tendem_target", "tendem_receipts"))
        required.update("tendem_nv" if lane.endswith("-nvfp4") else "tendem_bf"
                        for lane in args.lanes if not lane.startswith("qwen4-"))
    if any(lane.startswith("qwen4-") for lane in args.lanes):
        required.update(("qwen4_target", "qwen4_draft", "qwen4_prompts"))
    for name in sorted(required):
        if getattr(args, name) is None:
            parser.error(f"--{name.replace('_', '-')} is required for the selected lanes")
    versions = installed_versions()
    mismatches = {name: versions[name] for name, expected in VERSIONS.items() if versions[name] != expected}
    args.out.mkdir(parents=True, exist_ok=False)
    run = {"host": args.host_label, "started_at": utc_now(), "versions": versions,
           "required_versions": VERSIONS, "lanes": list(args.lanes), "statuses": []}
    write_json(args.out / "run.json", run)
    if mismatches:
        run.update(status="incompatible_environment", actual_version_mismatches=mismatches, finished_at=utc_now())
        write_json(args.out / "run.json", run)
        parser.error(f"installed package version mismatch: {mismatches}")
    install_opener(build_opener(ProxyHandler({})))
    try:
        for lane in args.lanes:
            run["statuses"].append(run_lane(args, lane, versions))
            write_json(args.out / "run.json", run)
    except KeyboardInterrupt:
        run.update(status="interrupted", finished_at=utc_now())
        write_json(args.out / "run.json", run)
        raise
    success = all(status["status"] == "complete" for status in run["statuses"])
    run.update(status="complete" if success else "lane_failures", finished_at=utc_now())
    write_json(args.out / "run.json", run)
    return int(not success)


if __name__ == "__main__":
    sys.exit(main())
