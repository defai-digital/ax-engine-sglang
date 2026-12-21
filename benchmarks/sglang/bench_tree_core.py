"""Measure SGLang 1.0's Python or Rust radix index with the same AX 27B tree server."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from types import SimpleNamespace
from urllib.request import Request, urlopen

import bench_27b_nvfp4 as bench

BACKENDS = {"python": "UnifiedTreeCore", "rust": "RustUnifiedTreeCore"}
SELECTOR = "SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND"
PREFIX = 1024
CLIENTS = 8
TRACK = 256
EXPECTED = dict(
    disable_radix_cache=False, uses_mamba_radix_cache=True, mamba_radix_cache_strategy="extra_buffer",
    mamba_track_interval=TRACK, max_mamba_cache_size=80, max_running_requests=CLIENTS,
    speculative_algorithm="FC1_DFLASH_TREE", speculative_num_draft_tokens=32,
    fp4_gemm_runner_backend="flashinfer_cutlass", kv_cache_dtype="bfloat16", mamba_ssm_dtype="float32",
    context_length=4096, max_total_tokens=16384, chunked_prefill_size=512, random_seed=42,
    disable_overlap_schedule=False, disable_cuda_graph=False, attention_backend="triton",
    enable_linear_replayssm_spec=True, incremental_streaming_output=False,
)


def workloads(prompts):
    """Use the same tokens and lengths in two different prefix layouts."""
    long = max(prompts, key=len)
    short = [p for p in prompts if 0 < len(p) < TRACK - 128][:CLIENTS]
    if len(long) <= PREFIX or len(short) != CLIENTS:
        raise ValueError("need one long prompt and eight short prompts")
    prefix = long[:PREFIX]
    cold = [p + prefix for p in short]
    hot = [prefix + p for p in short]
    if len({tuple(p[:TRACK]) for p in cold}) != CLIENTS:
        raise ValueError("cold requests must have distinct first checkpoints")
    return long[:PREFIX + 1], {"cold": cold, "shared": hot}


def launch_config(target, draft, port, backend):
    args = SimpleNamespace(target=target, draft=draft, port=port, slots=CLIENTS, verified_profile=False,
                           verify_parity=False, context_length=EXPECTED["context_length"],
                           kv_tokens=EXPECTED["max_total_tokens"], mem_fraction_static=0.70,
                           attention_backend="triton", fp4_gemm_backend="flashinfer_cutlass",
                           kv_cache_dtype="bfloat16")
    command, flags, algorithm = bench.launch_config(args, "tree32")
    command.remove("--disable-radix-cache")
    command.extend(["--max-mamba-cache-size", str(EXPECTED["max_mamba_cache_size"])])
    flags.update(AX_BTREE_NODES_BY_BATCH="0", SGLANG_RUST_BUILD_MODE="never")
    flags[SELECTOR] = backend
    return command, flags, algorithm


def check_backend(backend, log, info):
    cores = re.findall(r"Tree Core: (\w+)", log)
    if set(cores) != {BACKENDS[backend]}:
        raise RuntimeError(f"requested {backend}, found Tree Core entries {cores}")
    mismatches = {k: info.get(k) for k, v in EXPECTED.items() if info.get(k) != v}
    if mismatches:
        raise RuntimeError(f"unexpected server settings {mismatches}")
    return cores[0]


def checked_row(result, elapsed, prompt, tokens, expected_cached, *, speculative=True):
    row = bench.generation_row(result, elapsed, tokens, speculative)
    meta = result["meta_info"]
    if "completion_tokens" in meta:
        count = meta["completion_tokens"]
        if type(count) is not int or count != tokens:
            raise ValueError(f"expected {tokens} completion tokens, got {count}")
    if (type(meta.get("prompt_tokens")) is not int or meta["prompt_tokens"] != len(prompt)
            or type(meta.get("cached_tokens")) is not int or meta["cached_tokens"] != expected_cached):
        raise ValueError(f"prompt/cache mismatch: expected {len(prompt)}/{expected_cached}, "
                         f"got {meta.get('prompt_tokens')}/{meta.get('cached_tokens')}")
    row.update(prompt_tokens=len(prompt), cached_tokens=meta["cached_tokens"])
    return row


def stream(base_url, prompt, tokens, expected_cached, *, speculative=True, group_start=None):
    body = dict(input_ids=prompt, stream=True,
                sampling_params=dict(temperature=0, max_new_tokens=tokens, ignore_eos=True))
    request = Request(base_url + "/generate", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    ttft = last = None
    first_chunk = 0
    ids = []
    with urlopen(request, timeout=360) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            now = time.perf_counter() - started
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            last = json.loads(data)
            last_time = now
            current = last.get("output_ids")
            if not isinstance(current, list) or current[:len(ids)] != ids:
                raise ValueError("expected cumulative output IDs from /generate")
            if current and ttft is None:
                ttft = now
                first_chunk = len(current)
            ids = current
        else:
            raise ValueError("stream ended without [DONE]")
    elapsed = time.perf_counter() - started
    if last is None or ttft is None:
        raise ValueError("stream returned no tokens")
    row = checked_row(last, elapsed, prompt, tokens, expected_cached, speculative=speculative)
    row.update(ttft_s=ttft, first_chunk_tokens=first_chunk)
    if group_start is not None:
        # Use the last data event, independent of how long [DONE] took.
        offset = started - group_start
        row.update(start_s=offset, first_s=offset + ttft, last_s=offset + last_time)
    return row


def measure(base_url, prime, inputs, layout, clients, tokens, *, fixed_groups=False):
    prompts = inputs[layout]
    if fixed_groups and (clients != CLIENTS or len(prompts) != clients):
        raise ValueError("fixed cache trials require one full eight-request group")
    # Keep flushing and the priming request outside every timing interval.
    with urlopen(Request(base_url + "/flush_cache?timeout=30", data=b""), timeout=60) as response:
        if not response.read().startswith(b"Cache flushed."):
            raise ValueError("cache flush failed")
    if layout == "shared":
        result, elapsed = bench.request_generation(base_url, prime, 1)
        bench.generation_row(result, elapsed, 1, False)
        if result["meta_info"].get("cached_tokens") != 0:
            raise ValueError("priming request found a warm cache")
    expected = PREFIX if layout == "shared" else 0
    if fixed_groups:
        batch, wall = bench.request_generation(base_url, prompts, tokens)
        if not isinstance(batch, list) or len(batch) != clients:
            raise ValueError("unexpected /generate batch size")
        rows = [checked_row(item, wall, prompt, tokens, expected)
                for item, prompt in zip(batch, prompts, strict=True)]
    else:
        with ThreadPoolExecutor(max_workers=clients) as pool:
            started = time.perf_counter()
            rows = list(pool.map(lambda prompt: stream(base_url, prompt, tokens, expected), prompts))
            wall = time.perf_counter() - started
    return dict(layout=layout, concurrency=clients, length=tokens, rows=rows, wall_s=wall,
                output_tokens=tokens * len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--input-ids", type=Path, required=True)
    parser.add_argument("--backend", choices=BACKENDS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", type=int, default=30517)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--fixed-groups", action="store_true",
                        help="submit one nonstreaming group of eight requests per trial and measure batch latency")
    parser.add_argument("--tokens", type=int, choices=(8, 128), nargs="+", default=[8, 128])
    parser.add_argument("--seed", type=int, default=42, help="order of workloads within a repeat")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    raw = args.input_ids.read_bytes()
    if hashlib.sha256(raw).hexdigest() != bench.PROMPT_SHA256:
        parser.error("expected the frozen 27B input file")
    prime, inputs = workloads(json.loads(raw))
    digest = hashlib.sha256(json.dumps([prime, inputs], separators=(",", ":")).encode()).hexdigest()
    plan = []
    rng = random.Random(args.seed)
    widths = (CLIENTS,) if args.fixed_groups else (1, CLIENTS)
    for _ in range(args.repeats):
        block = [(layout, c, n) for layout in inputs for c in widths for n in args.tokens]
        rng.shuffle(block)
        plan.extend(block)
    args.out.mkdir(parents=True)
    command, flags, algorithm = launch_config(args.target, args.draft, args.port, args.backend)
    bench.write_json(args.out / "launch.json", dict(command=command, flags=flags, seed=args.seed,
                                                   prompt_sha256=digest, schedule=plan, fixed_groups=args.fixed_groups))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("FC1_", "AX_", "SGLANG_"))}
    env.update(flags, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PATH=str(Path(sys.executable).parent) + os.pathsep + (env.get("PATH") or os.defpath))
    base_url = f"http://127.0.0.1:{args.port}"
    log_path = args.out / "server.log"
    with log_path.open("w") as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            info = bench.wait_for_server(proc, base_url, args.target, algorithm)
            bench.write_json(args.out / "server-info.json", info)
            core = check_backend(args.backend, log_path.read_text(), info)
            for layout in inputs:
                measure(base_url, prime, inputs, layout, CLIENTS, 8, fixed_groups=args.fixed_groups)
            passes = []
            for layout, clients, tokens in plan:
                result = measure(base_url, prime, inputs, layout, clients, tokens, fixed_groups=args.fixed_groups)
                passes.append(result)
                rate = result["output_tokens"] / result["wall_s"]
                print(f"{core} {layout} C{clients} {tokens} tokens, {rate:.2f} output tok/s", flush=True)
            bench.write_json(args.out / "passes.json", passes)
        finally:
            bench.stop_server(proc)


if __name__ == "__main__":
    main()
