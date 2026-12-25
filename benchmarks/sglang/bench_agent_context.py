"""Agent-shaped serving benchmark: one client, long cached context, sampled multi-turn requests.

    # 1. which rounds does each setting get? (one session, not a speed measurement)
    python benchmarks/sglang/bench_agent_context.py routes --out results/agent_context/raw/routes
    # 2. the timed comparison
    python benchmarks/sglang/bench_agent_context.py run --out results/agent_context/raw/run
    # 3. the tables again, without a GPU
    python benchmarks/sglang/bench_agent_context.py summarize results/agent_context/raw/run

The published speed tables use short greedy prompts with the radix cache off. Recorded AX Code requests are
sampled, carry about 100,000 tokens and read most of them from the cache (axcode_tree_eligibility.py). This
tool measures that shape on Qwen3.8-27B NVFP4 with the radix cache on.

Lanes, all with --min-free-slots-delay 1:
  stock8, stock16     SGLang without the plugin, DFlash2 with a draft block of 8 or 16
  ax                  ax-engine-sglang serve --ax-auto with AX_TREE_SAMPLING=0
  ax-tree-sampling    the same with AX_TREE_SAMPLING=1, which lets a sampled request use the tree at any length

Workload. A session is a prompt of --context-tokens tokens of Python source. The cache is flushed, and a
one-token request loads that context (the cold prefill). Then every sampling setting continues from the same
context for --turns turns. A turn appends the server's own previous answer and a new tool result of
--tool-tokens tokens, and generates exactly --output-tokens tokens. The source comes from the installed SGLang
package, so no private text is used and the prompts repeat on every host with that version.

Every lane runs with --hybrid-cache-checkpoints-level 3. SGLang's default, 2, keeps one recurrent state per
conversation path. A conversation that continues still hits the cache there, but a second one that branches from
the same context finds its KV without a state and prefills everything again. The run stops if a turn misses the
loaded context.

Settings (what the server applies):
  axcode          temperature 0.55, top-p 1, top-k 20: AX Code's values for Qwen, with the model's top-k
  model-default   temperature 1.0, top-p 0.95, top-k 20: a request that sends no sampling parameters
  greedy          temperature 0: the setting of the published tables, as a control

Every round starts a new server per lane, in a rotated lane order. A finished lane is kept when the same
command runs again, so an interrupted run can continue. Sampled answers differ between lanes: compare the
means over all sessions and their intervals, not single turns. The 95% intervals resample whole sessions. They
do not cover differences between servers or GPUs.

On a Jetson the memory columns are the whole host's, and a guard stops the server when free memory runs low. Pass
--server-arg=--mem-fraction-static=0.70 there: SGLang's own default leaves too little for the host.
"""
import argparse
import ast
from hashlib import sha256
from importlib import metadata, util
import json
import os
from pathlib import Path
import random
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_27b_nvfp4 import stop_server, write_json  # noqa: E402

TARGET, DRAFT = "RadixArk/Qwen3.8-27B-NVFP4", "incoai/Qwen3.8-27B-DFlash2"
# name: (draft block of a stock server or None for AX, extra environment)
LANES = {
    "stock8": (8, {}),
    "stock16": (16, {}),
    # Set by hand, so that the lanes stay the same on a GPU whose launch defaults set them.
    "ax": (None, {"AX_TREE_SAMPLING": "0", "AX_TREE_MAX_CONTEXT": "0"}),
    "ax-tree-sampling": (None, {"AX_TREE_SAMPLING": "1", "AX_TREE_MAX_CONTEXT": "0"}),
}
DEFAULT_LANES = ("stock8", "ax", "ax-tree-sampling")
SETTINGS = {
    "axcode": {"temperature": 0.55, "top_p": 1.0, "top_k": 20},
    "model-default": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
    "greedy": {"temperature": 0},
}
SYSTEM = ("<|im_start|>system\nYou are a coding agent. You read files and tool results, then write code.<|im_end|>\n"
          "<|im_start|>user\nThese files are in the repository.\n")
# The empty thinking block of the template (enable_thinking=False).
ANSWER = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
TOOL_RESULT, TOOL_END = "<|im_end|>\n<|im_start|>user\n<tool_response>\n", "\n</tool_response>\n"
TASKS = (
    "Rewrite the last class or function shown above with full type hints and error handling. Output the code.",
    "Write a unittest module that covers the last file shown above. Output the whole module.",
    "Find the most likely defect in the last file shown above. Explain it, then output the corrected code.",
    "Split the longest function shown in the last file into smaller ones. Output the new code.",
)
END = "<|im_end|>"
RESAMPLES = 10000


# ---- workload ----

def corpus_files(folder):
    files = sorted(path for path in folder.rglob("*.py") if 4096 <= path.stat().st_size <= 200_000)
    if not files:
        raise SystemExit(f"no Python files of 4 to 200 kB under {folder}")
    return files


def default_corpus():
    spec = util.find_spec("sglang")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("SGLang is not installed here: pass --corpus DIRECTORY")
    return Path(next(iter(spec.submodule_search_locations)))


def build_sessions(encode, folder, args):
    """[{"base": ids, "tools": [ids, ...]}]. No file is used twice within one call."""
    files = corpus_files(folder)
    random.Random(args.seed).shuffle(files)
    remaining = iter(files)

    def take(count):
        ids = []
        while len(ids) < count:
            path = next(remaining, None)
            if path is None:
                raise SystemExit(f"{folder} is too small for these sessions: lower --sessions or --context-tokens")
            # The parsers in the corpus name chat markers. Encoded as they are, they would end the message.
            text = path.read_text(encoding="utf-8", errors="replace").replace("<|", "< |")
            ids += encode(f"\n### {path.relative_to(folder).as_posix()}\n{text}\n")
        return ids[:count]

    system = encode(SYSTEM)
    return [{"base": system + take(args.context_tokens - len(system)),
             "tools": [take(args.tool_tokens) for _ in range(args.turns - 1)]} for _ in range(args.sessions)]


def longest_request(encode, args):
    """Tokens of the last turn with its answer, the most a session needs."""
    fixed = max(len(encode("\n\n" + task + ANSWER)) for task in TASKS) + len(encode(TOOL_RESULT)) + len(encode(TOOL_END))
    return args.context_tokens + args.turns * (fixed + args.output_tokens) + (args.turns - 1) * args.tool_tokens


# ---- requests ----

def generate(base_url, ids, sampling, tokens, rid):
    """One streamed request. SGLang repeats all output IDs in every event unless told otherwise."""
    body = {"input_ids": ids, "stream": True, "rid": rid,
            "sampling_params": {**sampling, "max_new_tokens": tokens, "ignore_eos": True}}
    request = urllib.request.Request(base_url + "/generate", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    first = last = None
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=1800) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(f"{rid}: {event['error']}")
            if event.get("output_ids"):
                first = first or time.perf_counter()
                last = event
    ended = time.perf_counter()
    if last is None:
        raise RuntimeError(f"{rid}: the server sent no tokens")
    meta, output = last["meta_info"], last["output_ids"]
    if len(output) != tokens or (meta.get("finish_reason") or {}).get("type") != "length":
        raise RuntimeError(f"{rid}: expected {tokens} tokens, got {len(output)} and {meta.get('finish_reason')}")
    if tokens > 1 and not meta.get("spec_verify_ct"):
        raise RuntimeError(f"{rid}: no speculative verification was reported")
    row = {"prompt_tokens": len(ids), "cached_tokens": meta.get("cached_tokens") or 0, "output_tokens": tokens,
           "seconds": ended - started, "ttft_s": first - started, "verifications": meta.get("spec_verify_ct")}
    return row, output


def flush(base_url):
    # SGLang refuses while a request is still being cleaned up, so let it wait for an idle scheduler.
    with urllib.request.urlopen(urllib.request.Request(base_url + "/flush_cache?timeout=30", method="POST"),
                                timeout=60) as response:
        response.read()


def rotated(items, by):
    by %= len(items)
    return [*items[by:], *items[:by]]


def run_session(base_url, encode, session, index, round_index, args):
    """The cold load and the turns of every setting. The setting that goes first rotates with the session."""
    flush(base_url)
    load, _ = generate(base_url, session["base"], {"temperature": 0}, 1, f"load-{index}")
    if load["cached_tokens"]:
        raise RuntimeError(f"session {index}: the flushed cache still served {load['cached_tokens']} tokens")
    end = encode(END)[0]
    turns = []
    for setting in rotated(args.settings, index + round_index):
        ids = list(session["base"])
        for turn in range(args.turns):
            if turn:
                ids += encode(TOOL_RESULT) + session["tools"][turn - 1] + encode(TOOL_END)
            ids += encode("\n\n" + TASKS[(index + turn) % len(TASKS)] + ANSWER)
            row, output = generate(base_url, ids, SETTINGS[setting], args.output_tokens, f"{setting}-{index}-{turn}")
            if row["cached_tokens"] < 0.9 * len(session["base"]):
                raise RuntimeError(f"{setting}, session {index}, turn {turn}: only {row['cached_tokens']} of "
                                   f"{row['prompt_tokens']} prompt tokens came from the cache")
            # ignore_eos keeps the length equal; text after an end marker is no longer an agent's answer.
            turns.append({"session": index, "setting": setting, "turn": turn, **row, "early_end": end in output[:-1]})
            ids += output
    return {"session": index, **load}, turns


# ---- servers ----

def launch(lane, args):
    """(command, environment settings) of one lane."""
    block, extra = LANES[lane]
    common = ["--host", "127.0.0.1", "--port", str(args.port), "--max-running-requests", str(args.slots),
              "--context-length", str(args.context_length), "--random-seed", "42",
              "--hybrid-cache-checkpoints-level", "3", *args.server_arg]
    if block is None:
        command = [sys.executable, "-m", "ax_engine_sglang.cli", "serve", args.target, "--ax-auto",
                   "--speculative-draft-model-path", args.draft]
        return command + common, dict(extra)
    command = [sys.executable, "-m", "sglang.launch_server", "--model-path", args.target,
               "--speculative-algorithm", "DFLASH", "--speculative-draft-model-path", args.draft,
               "--speculative-num-draft-tokens", str(block), "--min-free-slots-delay", "1"]
    return command + common, {"SGLANG_PLUGINS": "none", **extra}


def gpu_query(fields, gpu):
    result = subprocess.run(["nvidia-smi", "-i", str(gpu), f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, check=True, timeout=30)
    return [value.strip() for value in result.stdout.strip().split(",")]


def host_memory(path=Path("/proc/meminfo")):
    """(total, available) MiB of the host."""
    fields = dict(re.findall(r"^(\w+):\s+(\d+) kB", path.read_text(), re.MULTILINE))
    return int(fields["MemTotal"]) // 1024, int(fields["MemAvailable"]) // 1024


def memory_used(gpu):
    """(MiB in use, whether the GPU shares the host's memory). A Jetson reports no GPU memory of its own."""
    value = gpu_query("memory.used", gpu)[0]
    if value.isdigit():
        return int(value), False
    total, available = host_memory()
    return total - available, True


class MemoryGuard(threading.Thread):
    """Stops the server when the host runs low. A Jetson that exhausts its shared memory hangs and reboots."""

    def __init__(self, process, limit_mib, log_path):
        super().__init__(daemon=True)
        self.process, self.limit, self.log_path = process, limit_mib, log_path
        self.lowest, self.tripped, self.done = None, False, threading.Event()

    def run(self):
        with self.log_path.open("w", buffering=1) as log:
            while not self.done.wait(1):
                available = host_memory()[1]
                self.lowest = available if self.lowest is None else min(self.lowest, available)
                log.write(f"{time.strftime('%T')} {available} MiB available\n")
                if available < self.limit:
                    self.tripped = True
                    log.write(f"below {self.limit} MiB: stopping the server\n")
                    stop_server(self.process)
                    return


def wait_for_idle_gpu(gpu, timeout=90):
    deadline = time.monotonic() + timeout
    while True:
        used, shared = memory_used(gpu)
        if used < (16000 if shared else 2000):     # shared memory also holds the system
            return shared
        if time.monotonic() > deadline:
            raise SystemExit(f"GPU {gpu} already uses {used} MiB: stop the other process first")
        time.sleep(2)


def wait_until_ready(process, base_url, lane, timeout):
    deadline = time.monotonic() + timeout
    while True:
        if process.poll() is not None:
            raise RuntimeError(f"{lane}: the server exited with status {process.returncode}")
        try:
            with urllib.request.urlopen(base_url + "/health_generate", timeout=30):
                break
        except (urllib.error.URLError, OSError):
            if time.monotonic() > deadline:
                raise TimeoutError(f"{lane}: not ready after {timeout:g} s") from None
            time.sleep(2)
    with urllib.request.urlopen(base_url + "/get_server_info", timeout=30) as response:
        info = json.load(response)
    expected = "DFLASH" if LANES[lane][0] else "FC1_DFLASH_TREE"
    if info.get("speculative_algorithm") != expected:
        raise RuntimeError(f"{lane}: expected {expected}, the server runs {info.get('speculative_algorithm')}")
    if info.get("disable_radix_cache"):
        raise RuntimeError(f"{lane}: the radix cache is off")
    keep = ("version", "context_length", "max_running_requests", "max_total_num_tokens", "max_total_tokens",
            "mem_fraction_static", "chunked_prefill_size", "min_free_slots_delay", "attention_backend",
            "max_mamba_cache_size", "speculative_num_draft_tokens")
    return {key: info[key] for key in keep if key in info}


def round_counts(log):
    """The plugin's last cumulative round statistics. It prints them every 1,000 rounds."""
    found = re.findall(r"^.*\[ax_chain\] rounds? (?:\d+ )?(\{.*\})\s*$", log, re.MULTILINE)
    if not found:
        return None
    stats = ast.literal_eval(found[-1])
    return {key: stats.get(key) for key in ("tree", "btree", "chain", "tree_eligible", "tree_fallback")}


def run_lane(lane, folder, encode, sessions, round_index, args, dump=None):
    folder.mkdir(parents=True, exist_ok=True)
    command, flags = launch(lane, args)
    if dump:
        dump.unlink(missing_ok=True)
        flags["AX_ROUND_DUMP"] = str(dump.resolve())
    write_json(folder / "launch.json", {"command": command, "flags": flags})
    env = {key: value for key, value in os.environ.items() if not key.startswith(("FC1_", "AX_", "SGLANG_"))}
    env.update(flags, HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES=str(args.gpu),
               CUDA_DEVICE_ORDER="PCI_BUS_ID",   # the order nvidia-smi uses
               PATH=str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", os.defpath))
    shared = wait_for_idle_gpu(args.gpu)
    limit = args.min_free_mib if args.min_free_mib is not None else 12000 if shared else 0
    base_url = f"http://127.0.0.1:{args.port}"
    log_path, started = folder / "server.log", time.monotonic()
    with log_path.open("w") as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        guard = MemoryGuard(process, limit, folder / "memory.log") if limit else None
        try:
            if guard:
                guard.start()
            info = wait_until_ready(process, base_url, lane, args.ready_timeout)
            startup, ready_mib = time.monotonic() - started, memory_used(args.gpu)[0]
            print(f"{folder.name}: ready after {startup:.0f} s, {ready_mib} MiB", flush=True)
            # Warm-up at full length, not recorded: the first long prefill and first rounds load kernels.
            for setting in args.settings:
                generate(base_url, sessions[-1]["base"], SETTINGS[setting], 64, f"warm-{setting}")
            loads, turns = [], []
            for index, session in enumerate(sessions):
                load, rows = run_session(base_url, encode, session, index, round_index, args)
                loads.append(load)
                turns += rows
                print(f"{folder.name}: session {index + 1}/{len(sessions)}, cold load {load['seconds']:.1f} s, "
                      f"mean turn {statistics.mean(row['seconds'] for row in rows):.2f} s", flush=True)
            used_mib = memory_used(args.gpu)[0]
        except (OSError, RuntimeError) as error:
            if guard and guard.tripped:
                raise SystemExit(f"{folder.name}: stopped, the host fell below {limit} MiB of free memory") from error
            raise
        finally:
            if guard:
                guard.done.set()
            stop_server(process)
    return {"lane": lane, "round": round_index, "server": info, "startup_s": startup,
            "gpu_mib_ready": ready_mib, "gpu_mib_end": used_mib, "host_mib_lowest": guard.lowest if guard else None,
            "rounds": round_counts(log_path.read_text(errors="replace")), "loads": loads, "turns": turns}


# ---- summary ----

def interval(reference, candidate, seed=0):
    """Speedup of the candidate, sum(reference) / sum(candidate) - 1, with a 95% interval over sessions.

    Both arguments are {session: seconds}, summed over the same turns and rounds."""
    if reference.keys() != candidate.keys():
        raise SystemExit("the lanes ran different sessions")
    keys = sorted(reference)
    rng = random.Random(seed)
    ratio = lambda chosen: sum(reference[k] for k in chosen) / sum(candidate[k] for k in chosen) - 1  # noqa: E731
    samples = sorted(ratio(rng.choices(keys, k=len(keys))) for _ in range(RESAMPLES))
    return ratio(keys), samples[int(0.025 * RESAMPLES)], samples[int(0.975 * RESAMPLES) - 1]


def by_session(rows, value):
    totals = {}
    for row in rows:
        totals[row["session"]] = totals.get(row["session"], 0.0) + value(row)
    return totals


def summarize(results, reference):
    """Per lane and setting: means over every turn, and the speedup over the reference lane."""
    lanes = {}
    for result in results:
        lanes.setdefault(result["lane"], []).append(result)
    if reference not in lanes:
        raise SystemExit(f"no finished {reference} lane to compare with")
    cells = {lane: sorted((row["setting"], row["session"], row["turn"], result["round"])
                          for result in runs for row in result["turns"]) for lane, runs in lanes.items()}
    if any(cell != cells[reference] for cell in cells.values()):
        raise SystemExit("the lanes did not finish the same turns: let every lane complete the same rounds")
    settings = [name for name in SETTINGS if any(cell[0] == name for cell in cells[reference])]
    pick = lambda lane, setting: [row for run in lanes[lane] for row in run["turns"]  # noqa: E731
                                  if row["setting"] == setting]
    decode = lambda row: row["seconds"] - row["ttft_s"]  # noqa: E731
    report = {"reference": reference, "lanes": {}, "settings": {}}
    for lane, runs in lanes.items():
        report["lanes"][lane] = {
            "servers": len(runs), "cold_load_s": statistics.median(x["seconds"] for run in runs for x in run["loads"]),
            "gpu_mib": max(run["gpu_mib_end"] for run in runs), "rounds": [run["rounds"] for run in runs]}
    for setting in settings:
        base, table = pick(reference, setting), {}
        for lane in lanes:
            rows = pick(lane, setting)
            table[lane] = {
                "turns": len(rows), "turn_s": statistics.mean(row["seconds"] for row in rows),
                "ttft_s": statistics.median(row["ttft_s"] for row in rows),
                "decode_tok_s": sum(row["output_tokens"] - 1 for row in rows) / sum(map(decode, rows)),
                "tokens_per_verify": sum(row["output_tokens"] for row in rows) / sum(row["verifications"] for row in rows),
                "cached_share": sum(row["cached_tokens"] for row in rows) / sum(row["prompt_tokens"] for row in rows),
                "cached_share_min": min(row["cached_tokens"] / row["prompt_tokens"] for row in rows),
                "early_end": sum(row["early_end"] for row in rows)}
            if lane != reference:
                table[lane]["turn_speedup"] = interval(*(by_session(x, lambda row: row["seconds"]) for x in (base, rows)))
                table[lane]["decode_speedup"] = interval(*(by_session(x, decode) for x in (base, rows)))
        report["settings"][setting] = table
    return report


def show(report):
    change = lambda value: "-" if value is None else "{:+.1%} [{:+.1%}, {:+.1%}]".format(*value)  # noqa: E731
    print(f"\nFaster than {report['reference']} is positive. 95% intervals resample sessions.")
    for setting, table in report["settings"].items():
        print(f"\n### {setting}\n\n| Lane | Turns | Mean turn (s) | TTFT p50 (s) | Decode tok/s | Tokens per verification | "
              "Cached prompt (min) | Early ends | Turn time | Decode |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for lane, row in table.items():
            print(f"| {lane} | {row['turns']} | {row['turn_s']:.2f} | {row['ttft_s']:.3f} | {row['decode_tok_s']:.1f} | "
                  f"{row['tokens_per_verify']:.2f} | {row['cached_share']:.1%} ({row['cached_share_min']:.1%}) | "
                  f"{row['early_end']} | {change(row.get('turn_speedup'))} | {change(row.get('decode_speedup'))} |")
    print("\n| Lane | Servers | Cold load p50 (s) | GPU memory (MiB) | Tree / chain rounds per server |\n|---|---:|---:|---:|---|")
    for lane, row in report["lanes"].items():
        rounds = ", ".join(f"{r['tree']:,} / {r['chain']:,}" if r else "-" for r in row["rounds"])
        print(f"| {lane} | {row['servers']} | {row['cold_load_s']:.1f} | {row['gpu_mib']:,} | {rounds} |")


# ---- routes ----

def expected_route(lane, setting):
    return "tree" if setting == "greedy" or LANES[lane][1].get("AX_TREE_SAMPLING") == "1" else "chain"


def route_shares(lines, settings):
    """{setting: {"tree": rounds, "chain": rounds}} from AX_ROUND_DUMP, by request ID."""
    counts = {setting: {"tree": 0, "chain": 0} for setting in settings}
    for line in lines:
        row = json.loads(line)
        match = re.fullmatch(r"(.+)-\d+-\d+", row["rid"])
        if match and match[1] in counts:
            counts[match[1]][row["kind"]] += 1
    return counts


def check_routes(args, encode, sessions):
    failed = False
    for lane in (lane for lane in args.lanes if LANES[lane][0] is None):
        folder = args.out / lane
        dump = folder / "rounds.jsonl"
        write_json(folder / "result.json", run_lane(lane, folder, encode, sessions, 0, args, dump))
        counts = route_shares(dump.read_text().splitlines(), args.settings)
        write_json(folder / "routes.json", counts)
        for setting, kinds in counts.items():
            route, total = expected_route(lane, setting), sum(kinds.values())
            share = kinds[route] / total if total else 0.0
            passed = share >= 0.9
            failed |= not passed
            print(f"{'ok  ' if passed else 'FAIL'} {lane} {setting}: expected {route}, {share:.1%} of {total} rounds")
    if failed:
        raise SystemExit("a setting did not get its route: do not start the timed run")


# ---- command line ----

def finished_results(out):
    results = [json.loads(path.read_text()) for path in sorted(out.glob("r*-*/result.json"))]
    if not results:
        raise SystemExit(f"no finished lanes under {out}")
    return results


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    summary = commands.add_parser("summarize", help="print the tables of a finished run")
    summary.add_argument("out", type=Path)
    summary.add_argument("--reference", choices=LANES, default="stock8")
    for name, text in (("run", "timed comparison"), ("routes", "check which rounds each setting gets")):
        command = commands.add_parser(name, help=text)
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--target", default=TARGET)
        command.add_argument("--draft", default=DRAFT)
        command.add_argument("--corpus", type=Path, help="directory of Python files (default: the installed SGLang)")
        command.add_argument("--lanes", nargs="+", choices=LANES, default=list(DEFAULT_LANES))
        command.add_argument("--settings", nargs="+", choices=SETTINGS, default=list(SETTINGS))
        command.add_argument("--reference", choices=LANES, default="stock8")
        command.add_argument("--sessions", type=int, default=16 if name == "run" else 1)
        command.add_argument("--turns", type=int, default=6 if name == "run" else 2)
        command.add_argument("--rounds", type=int, default=2 if name == "run" else 1, help="servers per lane")
        command.add_argument("--context-tokens", type=int, default=98304)
        command.add_argument("--tool-tokens", type=int, default=2048)
        command.add_argument("--output-tokens", type=int, default=512)
        command.add_argument("--context-length", type=int, default=131072, help="server context limit")
        command.add_argument("--slots", type=int, default=8)
        command.add_argument("--server-arg", action="append", default=[],
                             help="extra argument for every server, e.g. --server-arg=--mem-fraction-static=0.85")
        command.add_argument("--gpu", type=int, default=0)
        command.add_argument("--port", type=int, default=30517)
        command.add_argument("--min-free-mib", type=int,
                             help="stop the server below this much free host memory (default: 12000 where the GPU "
                                  "shares the host's memory, as on a Jetson, else off)")
        command.add_argument("--seed", type=int, default=20261223, help="order of the corpus files")
        command.add_argument("--ready-timeout", type=float, default=2400,
                             help="seconds; a first start with empty caches compiles kernels")
    args = parser.parse_args(argv)
    if args.command == "summarize":
        return args
    if min(args.sessions, args.turns, args.rounds, args.tool_tokens, args.slots) < 1 or args.output_tokens < 2:
        parser.error("counts must be positive, and --output-tokens at least 2")
    if args.context_tokens < 256:
        parser.error("--context-tokens must be at least 256")
    if len(set(args.lanes)) != len(args.lanes) or len(set(args.settings)) != len(args.settings):
        parser.error("--lanes and --settings take each name once")
    if args.command == "run" and args.reference not in args.lanes:
        parser.error(f"--lanes must include the reference {args.reference}")
    if args.command == "routes" and all(LANES[lane][0] for lane in args.lanes):
        parser.error("routes needs an AX lane")
    if any("radix-cache" in value for value in args.server_arg):
        parser.error("this benchmark needs the radix cache")
    return args


def installed_versions():
    versions = {}
    for name in ("ax-engine-sglang", "sglang", "torch", "flashinfer-python", "triton", "transformers"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def run_config(args, sessions):
    """What must not change between the lanes of one output directory."""
    keep = ("target", "draft", "lanes", "settings", "reference", "sessions", "turns", "rounds", "context_tokens",
            "tool_tokens", "output_tokens", "context_length", "slots", "server_arg", "seed")
    name, driver, limit = gpu_query("name,driver_version,power.limit", args.gpu)
    return {**{key: getattr(args, key) for key in keep}, "sampling": {name: SETTINGS[name] for name in args.settings},
            "prompt_sha256": sha256(json.dumps(sessions).encode()).hexdigest(), "versions": installed_versions(),
            "gpu": name, "driver": driver, "power_limit_w": limit}


def run(args, encode, sessions):
    for round_index in range(args.rounds):
        for lane in rotated(args.lanes, round_index):
            folder = args.out / f"r{round_index}-{lane}"
            if (folder / "result.json").exists():
                print(f"{folder.name}: already finished", flush=True)
                continue
            write_json(folder / "result.json", run_lane(lane, folder, encode, sessions, round_index, args))
    report = summarize(finished_results(args.out), args.reference)
    write_json(args.out / "summary.json", report)
    show(report)


def main(argv=None):
    args = parse_args(argv)
    if args.command == "summarize":
        show(summarize(finished_results(args.out), args.reference))
        return
    # A terminated run must still stop its server.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.target)
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)  # noqa: E731
    needed = longest_request(encode, args)
    if needed > args.context_length:
        raise SystemExit(f"the last turn needs {needed} tokens: raise --context-length or lower the turn sizes")
    sessions = build_sessions(encode, args.corpus or default_corpus(), args)
    args.out.mkdir(parents=True, exist_ok=True)
    config, path = run_config(args, sessions), args.out / "config.json"
    if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(config)):
        raise SystemExit(f"{path} belongs to another configuration: choose a new --out")
    write_json(path, config)
    (check_routes if args.command == "routes" else run)(args, encode, sessions)


if __name__ == "__main__":
    main()
