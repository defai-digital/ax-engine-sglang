"""Measure DFlash2's draft vocabulary subset against the native full draft head."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

import bench_27b_nvfp4 as bench


PATH = "draft_vocab"
FEATURE = "AX_DFLASH_DRAFT_VOCAB"


def launch_config(args):
    if args.thor_qwen4_width is None:
        command, flags, algorithm = bench.launch_config(args, "replay8")
        command += ["--watchdog-timeout", "1200"]
        flags["SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND"] = "python"
        return command, flags, algorithm
    # Exercise the same server used in the Qwen4 width sweep.
    launcher = Path(__file__).resolve().with_name("run_qwen4_5090.sh")
    flags = dict(TARGET=str(args.target.resolve()), DRAFT=str(args.draft.resolve()),
                 PYTHON=sys.executable, PORT=str(args.port), QWEN4_BENCH_PROFILE="thor",
                 QWEN4_TUNE_WIDTH=str(args.thor_qwen4_width), QWEN4_TUNE_PREFILL="bounded",
                 QWEN4_TUNE_SLOTS=str(args.thor_qwen4_slots),
                 QWEN4_TUNE_DRAFT_ATTENTION=args.thor_draft_attention or "auto",
                 AX_QWEN4_STABLE_HC="1", AX_QSA_SHORT_CONTEXT="1", AX_DFLASH_BENCH_ACTIVITY="1")
    return ["bash", str(launcher), "ax-tune"], flags, "DFLASH"


def check_server(args, info):
    if args.thor_qwen4_width is None:
        if not info.get("enable_linear_replayssm_spec"):
            raise RuntimeError("Expected native DFlash2 with accepted-prefix replay")
        return
    from bench_thor_v1_refresh import validate_server

    expected = dict(speculative_num_draft_tokens=args.thor_qwen4_width,
                    speculative_dflash_block_size=args.thor_qwen4_width,
                    speculative_draft_model_path=str(args.draft.resolve()),
                    attention_backend="flashinfer", kv_cache_dtype="bf16",
                    enable_linear_replayssm_spec=False,
                    speculative_draft_attention_backend=args.thor_draft_attention or "flashinfer",
                    speculative_draft_kv_cache_dtype="bf16", moe_runner_backend="flashinfer_cutlass",
                    max_running_requests=args.thor_qwen4_slots, max_total_tokens=args.kv_tokens,
                    context_length=args.context_length, disable_radix_cache=True)
    if args.thor_qwen4_slots == 8:
        expected["min_free_slots_delay"] = 1
    validate_server(info, expected, qwen4=True)


@contextmanager
def server(args, dest, lane):
    dest.mkdir(parents=True)
    command, env_flags, algorithm = launch_config(args)
    if lane == "subset":
        env_flags[FEATURE] = "1"
    if args.graph_timing:
        env_flags["AX_DFLASH_BENCH_GRAPH_TIMING"] = "1"
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("AX_", "FC1_", "SGLANG_"))}
    env.update(env_flags, HF_HUB_OFFLINE="1")
    url = f"http://127.0.0.1:{args.port}"
    bench.write_json(dest / "launch.json", {"command": command, "flags": env_flags,
                                            "prompt_sha256": args.prompt_sha256,
                                            "arrival_mode": args.arrival_mode, "repeats": args.repeats})
    with (dest / "server.log").open("w") as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            info = bench.wait_for_server(process, url, args.target, algorithm)
            check_server(args, info)
            yield url
        finally:
            bench.stop_server(process)


def tally(before, after):
    subset_before = before["optimized"].get(PATH, {})
    subset_after = after["optimized"].get(PATH, {})
    return {size: {"total": total - before["rounds"].get(size, 0),
                   "subset": subset_after.get(size, 0) - subset_before.get(size, 0)}
            for size, total in sorted(after["rounds"].items(), key=lambda pair: int(pair[0]))
            if total > before["rounds"].get(size, 0)}


def replay_shapes(before, after):
    shapes = {}
    for phase, counts in after["graphs"].items():
        earlier = before["graphs"].get(phase, {})
        shapes[phase] = []
        for shape, total in sorted(counts.items()):
            if total > earlier.get(shape, 0):
                live, slots, width = map(int, shape.split(":"))
                shapes[phase].append({"live_requests": live, "graph_slots": slots,
                                      "live_rows": live * width, "graph_rows": slots * width,
                                      "replays": total - earlier.get(shape, 0)})
    return shapes


def run_batched_pass(url, prompts, concurrency, length, speculative):
    rows = []
    start = time.perf_counter()
    for offset in range(0, len(prompts), concurrency):
        wave = prompts[offset:offset + concurrency]
        body = {"input_ids": wave, "sampling_params": {
            "temperature": 0, "max_new_tokens": length, "ignore_eos": True,
        }}
        request = urllib.request.Request(url + "/generate", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        started = time.perf_counter()
        with urllib.request.urlopen(request, timeout=240 + length) as response:
            results = json.load(response)
        elapsed = time.perf_counter() - started
        if not isinstance(results, list) or len(results) != len(wave):
            raise RuntimeError(f"Expected {len(wave)} responses to the batched request")
        for result in results:
            rows.append(bench.generation_row(result, elapsed, length, speculative))
    return bench.summarize_pass(rows, time.perf_counter() - start, concurrency, length, speculative)


def decode_profile(graphs, concurrency):
    rounds = sum(row["total"] for row in graphs.values())
    if not rounds:
        raise RuntimeError("No decode rounds were recorded")
    return {
        "rounds": rounds,
        "mean_live_requests": sum(int(size) * row["total"] for size, row in graphs.items()) / rounds,
        "full_batch_rounds": graphs.get(str(concurrency), {}).get("total", 0),
        "subset_rounds": sum(row["subset"] for row in graphs.values()),
    }


def timing_delta(before, after, key):
    rows = {}
    for name, (count, total) in after.get(key, {}).items():
        earlier = before.get(key, {}).get(name, (0, 0.0))
        if count > earlier[0]:
            rows[name] = {"count": count - earlier[0], "mean_us": (total - earlier[1]) / (count - earlier[0])}
    return rows


def measure(url, prompts, concurrency, length, run_pass=bench.run_pass):
    before = bench.hotpath_snapshot(url)
    result = run_pass(url, prompts, concurrency, length, True)
    after = bench.hotpath_snapshot(url)
    if "graph_us" in after:
        result["graph_us"] = timing_delta(before, after, "graph_us")
        result["host_us"] = timing_delta(before, after, "host_us")
    result["draft_graphs"] = tally(before, after)
    result["replay_shapes"] = replay_shapes(before, after)
    result["decode_profile"] = decode_profile(result["draft_graphs"], concurrency)
    return result


def sampled_fallback(url, input_ids, greedy_peer=None):
    sampled = dict(temperature=0.8, top_k=20, top_p=0.9, max_new_tokens=32, ignore_eos=True)
    body = dict(input_ids=input_ids, sampling_params=sampled)
    if greedy_peer is not None:
        greedy = dict(temperature=0, max_new_tokens=32, ignore_eos=True)
        body = dict(input_ids=[input_ids, greedy_peer], sampling_params=[sampled, greedy])
    request = urllib.request.Request(url + "/generate", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    before = bench.hotpath_snapshot(url)
    with urllib.request.urlopen(request, timeout=240) as response:
        result = json.load(response)
    graphs = tally(before, bench.hotpath_snapshot(url))
    # After the sampled request finishes, the remaining greedy request may
    # use the subset again. Check only rounds when both requests were live.
    if greedy_peer is not None:
        if not isinstance(result, list) or len(result) != 2:
            raise RuntimeError("Expected two results for the mixed sampling check")
        for item in result:
            bench.generation_row(item, 0, 32, True)
        size = "2"
    else:
        bench.generation_row(result, 0, 32, True)
        size = "1"
    if size not in graphs or graphs[size]["subset"]:
        raise RuntimeError(f"Expected a full-head sampling round at B{size}: {graphs}")
    return graphs


def compare(args, prompts, fallback_prompts):
    summary = {}
    first_order = None
    run_pass = run_batched_pass if args.arrival_mode == "batch" else bench.run_pass
    timed_prompts = prompts * args.repeats
    for order in (("full", "subset"), ("subset", "full")):
        label = order[0] + "-first"
        results = {}
        for lane in order:
            dest = args.out / label / lane
            results[lane] = {}
            with server(args, dest, lane) as url:
                # Warm every timed live-batch shape, not only the largest.
                for clients in sorted(set(args.concurrency)):
                    run_pass(url, prompts[:clients], clients, 32, True)
                for clients in args.concurrency:
                    result = measure(url, timed_prompts, clients, args.output_tokens, run_pass)
                    graphs = result["draft_graphs"]
                    if lane == "full" and any(row["subset"] for row in graphs.values()):
                        raise RuntimeError(f"Full-head control replayed a subset graph: {graphs}")
                    if lane == "subset" and not graphs.get(str(clients), {}).get("subset"):
                        raise RuntimeError(f"No subset graph replay at C{clients}. Recorded rounds: {graphs}")
                    bench.write_json(dest / f"c{clients}.json", result)
                    results[lane][clients] = result
                    print(f"{label} {lane} C{clients}: {result['output_tokens'] / result['wall_s']:.2f} tok/s",
                          flush=True)
                if fallback_prompts:
                    fallback = measure(url, fallback_prompts, 1, 32)
                    if not fallback["draft_graphs"] or any(x["subset"] for x in fallback["draft_graphs"].values()):
                        raise RuntimeError("Out-of-subset prompts did not use the full draft head")
                    bench.write_json(dest / "multilingual-fallback.json", fallback)
                if args.check_sampling:
                    bench.write_json(dest / "sampled-fallback.json", sampled_fallback(url, prompts[0]))
                    if args.slots >= 2:
                        bench.write_json(dest / "mixed-fallback.json", sampled_fallback(url, prompts[0], prompts[1]))
        summary[label] = {}
        for clients in args.concurrency:
            full, subset = (results[lane][clients] for lane in ("full", "subset"))
            matches = bench.report_matches(f"{label} C{clients}",
                                           (row["output_ids"] for row in full["rows"]), subset["rows"])
            summary[label][clients] = {
                "matches": matches, "prompts": len(timed_prompts),
                "arrival_mode": args.arrival_mode,
                "latency_scope": "batch response" if args.arrival_mode == "batch" else "individual response",
                "throughput_change_pct": 100 * (full["wall_s"] / subset["wall_s"] - 1),
                **{lane: {"output_tok_s": run["output_tokens"] / run["wall_s"],
                          **{key: run[key] for key in ("p95_request_s", "tokens_per_verify", "draft_graphs",
                                                     "replay_shapes", "decode_profile")}}
                   for lane, run in (("full", full), ("subset", subset))},
            }
            if first_order is not None:
                summary[label][clients]["matches_against_first_order"] = {
                    lane: bench.report_matches(
                        f"{lane} C{clients} across orders",
                        (row["output_ids"] for row in first_order[lane][clients]["rows"]),
                        results[lane][clients]["rows"],
                    ) for lane in order
                }
        bench.write_json(args.out / "summary.json", summary)
        first_order = results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--input-ids", type=Path, required=True)
    parser.add_argument("--fallback-ids", type=Path, help="Tokenized prompts with an excluded ID in the last 32 tokens")
    parser.add_argument("--check-sampling", action="store_true",
                        help="Check sampled fallback alone and with a greedy peer when testing two or more clients")
    parser.add_argument("--thor-qwen4-width", type=int, choices=range(2, 9),
                        help="Use the Thor Qwen4 day-0 profile with stable HC and short-context QSA")
    parser.add_argument("--thor-qwen4-slots", type=int, choices=(4, 8),
                        help="Thor server capacity, default 4. Eight slots use immediate admission")
    parser.add_argument("--thor-draft-attention", choices=("flashinfer", "triton"),
                        help="Pin draft attention for both heads on the Qwen4 Thor profile")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--arrival-mode", choices=("refill", "batch"), default="refill",
                        help="Send independent requests or submit each wave in one API call")
    parser.add_argument("--repeats", type=int, default=1, help="Repeat the frozen cohort in each timed pass")
    parser.add_argument("--graph-timing", action="store_true",
                        help="Record CUDA event time for each draft and verify graph replay")
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--context-length", type=int)
    parser.add_argument("--kv-tokens", type=int)
    parser.add_argument("--mem-fraction-static", type=float)
    parser.add_argument("--port", type=int, default=30517)
    parser.set_defaults(verify_parity=False, verified_profile=False, attention_backend="flashinfer",
                        fp4_gemm_backend="flashinfer_cutlass", kv_cache_dtype=None)
    args = parser.parse_args(argv)
    args.slots = max(args.concurrency)
    if len(set(args.concurrency)) != len(args.concurrency):
        parser.error("Specify each client count once and use --repeats to repeat the cohort")
    if args.thor_qwen4_width is not None:
        args.thor_qwen4_slots = args.thor_qwen4_slots or 4
        capacity = 2048 * args.thor_qwen4_slots
        if (args.slots > args.thor_qwen4_slots or args.kv_tokens not in (None, capacity)
                or args.context_length not in (None, 1792)
                or args.mem_fraction_static not in (None, 0.60)):
            parser.error(f"The Thor Qwen4 profile uses {args.thor_qwen4_slots} slots, {capacity} KV tokens, "
                         "context 1792 and fraction 0.60")
        args.kv_tokens = capacity
        args.context_length, args.mem_fraction_static = 1792, 0.60
    else:
        if args.thor_draft_attention is not None or args.thor_qwen4_slots is not None:
            parser.error("--thor-draft-attention and --thor-qwen4-slots require --thor-qwen4-width")
        if args.kv_tokens is None:
            args.kv_tokens = 8192
        if args.context_length is None:
            args.context_length = 4096
        if args.mem_fraction_static is None:
            args.mem_fraction_static = 0.82
    data = args.input_ids.read_bytes()
    prompts = json.loads(data)
    fallback = json.loads(args.fallback_ids.read_bytes()) if args.fallback_ids else []
    if (min(args.concurrency) < 1 or args.output_tokens < 1 or args.repeats < 1
            or not isinstance(prompts, list) or not isinstance(fallback, list)
            or len(prompts) < args.slots or any(
                not isinstance(prompt, list) or not prompt or any(type(i) is not int or i < 0 for i in prompt)
                for prompt in prompts + fallback
            )):
        parser.error("Provide valid token-ID lists, one prompt per client, and positive output length and repeats")
    lengths = sorted(map(len, prompts + fallback), reverse=True)
    length = max(args.output_tokens, 32)
    if lengths[0] + length > args.context_length or sum(lengths[:args.slots]) + args.slots * length > args.kv_tokens:
        parser.error("Increase context and KV limits to fit the requested workload")
    args.prompt_sha256 = hashlib.sha256(data).hexdigest()
    args.out.mkdir(parents=True)
    compare(args, prompts, fallback)


if __name__ == "__main__":
    main()
