"""Check Thor at the context limit, including live KV occupancy, retractions and output stability.

Run on the server host with a dedicated, idle server and an append-only server log.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from os import fstat
from pathlib import Path
from random import Random
import re
from threading import Event
import time
from urllib.request import urlopen
from uuid import uuid4

from bench_qwen4_dflash2 import valid_token_ids
from bench_thor_sustained import available_memory_mib, digest, is_tendem_chain, prompt_slice, server_settings, write_checkpoint
from bench_tree_core import stream
from check_stream_reuse import idle, load
from stress_multiuser import generation_result, post


# Hash the selected ID rows in generation order, independent of JSON whitespace.
TENDEM_DIGESTS = {
    20: "2140400777a5e37aff932e6412e79b7409fdf9a940e31e58d0355e0c8f48005a",
    32: "6adfb7ffc2d58377ad406331f603aec3b6e6bddce97dc3d359668cd31448e956",
}


def cases(context, slots, indices, source):
    """Use the first group on both sides of the last page, then rotate the input rows."""
    end = context - 64
    # Longer prefills need more decode steps to observe all the slots in use.
    burst = 128 if context == 8192 else 64
    initial = {1792: 1664, 4096: 3904, 8192: 8128}
    if context not in initial:
        raise ValueError("unsupported context length")
    lengths = [
        ([initial[context]] * 8, 64, True),
        ([context - burst] * 8, burst, True),
        ([context - 2 * burst] * 8, 2 * burst, True),
        ([end] * 8, 64, False),
        ([end - d for d in (33, 31, 25, 18, 16, 8, 1, 0)], 64, True),
        ([end - d for d in (0, 3, 5, 9, 12, 19, 22, 30)], 64, True),
    ]
    if context == 1792:
        lengths.extend([
            ([63, 128, 255, 257, 511, 1025, 1537, 1727], 64, True),
            ([1601, 1727, 127, 311, 1675, 959, 1071, 1701], 64, False),
            ([1571, 819, 1601, 702, 1027, 67, 1001, 1391], 96, True),
            ([1693, 1447, 1319, 1097, 1127, 339, 219, 1411], 96, True),
        ])
    elif context == 4096:
        lengths.extend([
            ([63, 961, 1023, 1025, 1985, 2047, 3073, 4031], 64, True),
            ([2049, 4031, 127, 3911, 3775, 2559, 3071, 2047], 64, False),
            ([3971, 1819, 1601, 702, 2127, 67, 2001, 3171], 96, True),
            ([3997, 3751, 3623, 3501, 3107, 339, 219, 3411], 96, True),
        ])
    else:
        lengths.extend([
            ([63, 2047, 2049, 8127, 4095, 4097, 6143, 6145], 64, True),
            ([2049, 8127, 127, 8007, 7871, 6655, 7167, 2047], 64, False),
            ([8067, 1819, 5697, 702, 6223, 67, 6097, 7267], 96, True),
            ([8093, 7847, 7719, 339, 7203, 7597, 219, 7507], 96, True),
        ])
    shuffled = list(range(len(source)))
    Random(128).shuffle(shuffled)
    for k, (sizes, budget, ignore) in enumerate(lengths):
        rows = range(slots) if k < 5 else [shuffled[(i + (k - 5) * slots) % len(source)] for i in range(slots)]
        batch = []
        for i, size in zip(rows, sizes[:slots], strict=True):
            tokens = source[i]
            batch.append((tokens * (1 + size // len(tokens)))[:size])
        yield dict(lengths=sizes[:slots], indices=[indices[i] for i in rows], n=budget,
                   ignore=ignore, input_digest=digest(batch), runs=[]), batch


def fixed(base, batch, order, budget, ignore, speculative, *, stop_id=None):
    names = [uuid4().hex for _ in order]
    payload = dict(rid=names, input_ids=[batch[i] for i in order],
                   sampling_params=dict(temperature=0, max_new_tokens=budget, ignore_eos=ignore))
    if stop_id is not None:
        payload["sampling_params"]["stop_token_ids"] = [stop_id]
    replies = post(base + "/generate", payload, timeout=400)
    if not isinstance(replies, list) or len(replies) != len(order):
        raise ValueError("expected one reply per input")
    for i, name, reply in zip(order, names, replies, strict=True):
        tokens, reason = generation_result(reply, budget)
        meta = reply["meta_info"]
        count = meta["completion_tokens"]
        # A stop token can be counted but omitted from output_ids.
        if (meta["id"] != name or meta["prompt_tokens"] != len(batch[i]) or meta["cached_tokens"] != 0
                or type(count) is not int or count > budget or count - len(tokens) not in (0, 1)
                or (ignore and reason != "length")
                or (reason == "length" and ((meta.get("spec_verify_ct") or 0) > 0) != speculative)):
            raise ValueError("unexpected request, cache, completion or verification metadata")
        yield tokens, reason, count


def streaming(base, tokens, budget, speculative, group_start=None):
    row = stream(base, tokens, budget, 0, speculative=speculative, group_start=group_start)
    if not valid_token_ids(row["output_ids"]) or ((row.get("spec_verify_ct") or 0) > 0) != speculative:
        raise ValueError("unexpected stream IDs or verification count")
    times = None
    if group_start is not None:
        times = {k: row[k] for k in ("start_s", "first_s", "last_s", "ttft_s", "wall_s")}
    return (row["output_ids"], "length", budget), times


def force_stop(base, prompt, control, speculative):
    """Exercise early termination even if all the near-limit prompts reached their caps."""
    pos = next((i for i in range(4, 32) if control[i] not in control[:i]), None)
    if pos is None:
        raise ValueError("no suitable stop ID in the control reply")
    reply, = fixed(base, [prompt], [0], 64, False, speculative, stop_id=control[pos])
    ids, reason, count = reply
    if reason != "stop" or count not in (pos, pos + 1) or ids not in (control[:pos], control[:pos + 1]):
        raise ValueError("expected an early stop at the selected token of the serial control")
    return dict(position=pos, completion_tokens=count, output_sha256=digest(ids))


def monitor(base, done):
    samples = []
    memory = []
    while not done.wait(.12):
        samples.append(load(base))
        mib = available_memory_mib()
        if mib is not None:
            memory.append(mib)
    return samples, min(memory, default=None)


def probe(base, batch, case, mode, order, speculative, paced, reference):
    slots = len(batch)
    budget = case["n"]

    def request(i):
        # The original staggered workload assigns delays to prompts, independent
        # of worker submission order. Record the actual send time as well.
        delay = 0
        if paced:
            delay = (0, .06, .11, .22, .30, .39, .55, .68)[i]
            time.sleep(delay)
        if mode == "stream":
            reply, times = streaming(base, batch[i], budget, speculative, start)
            times["delay_s"] = delay
            return reply, times
        return next(fixed(base, batch, [i], budget, case["ignore"], speculative))

    before = idle(base)
    done = Event()
    with ThreadPoolExecutor(max_workers=1) as observer:
        future = observer.submit(monitor, base, done)
        try:
            start = time.perf_counter()
            if mode == "stream":
                with ThreadPoolExecutor(max_workers=slots) as pool:
                    replies, times = zip(*pool.map(request, order), strict=True)
            elif mode == "serial":
                replies = [request(i) for i in order]
            else:
                replies = list(fixed(base, batch, order, budget, case["ignore"], speculative))
            elapsed = time.perf_counter() - start
        finally:
            done.set()
        samples, min_mem_mib = future.result()
    after = idle(base)
    if not samples or before["num_used_tokens"] or after["num_used_tokens"]:
        raise ValueError("missing load observations or KV tokens still allocated while idle")
    rows = dict(zip(order, replies, strict=True))
    outputs = [rows[i] for i in range(slots)]
    changes = []
    if reference is not None:
        for i, (row, ref) in enumerate(zip(outputs, reference, strict=True)):
            if row != ref:
                first = next((j for j, (a, b) in enumerate(zip(row[0], ref[0])) if a != b),
                             min(len(row[0]), len(ref[0])))
                changes.append([i, first])
    full = [s["num_used_tokens"] for s in samples if s["num_running_reqs"] == slots]
    record = dict(mode=mode, order=order, paced=paced, seconds=round(elapsed, 6),
                  total_tokens=sum(r[2] for r in outputs), length_finishes=sum(r[1] == "length" for r in outputs),
                  early_stops=sum(r[1] == "stop" and r[2] < budget for r in outputs),
                  output_sha256=digest(outputs), differences=changes, samples=len(samples),
                  full_samples=len(full), max_at_full=max(full, default=None), min_mem_mib=min_mem_mib,
                  idle_before=before["num_used_tokens"], idle_after=after["num_used_tokens"])
    for field in samples[0]:
        record["max_" + field] = max(s[field] for s in samples)
    if mode == "stream":
        # Align times with input lengths even when submission order was reversed.
        by_input = dict(zip(order, times, strict=True))
        record["stream_times"] = [by_input[i] for i in range(slots)]
        record["stream_overlap_s"] = max(0, min(t["last_s"] for t in times) - max(t["first_s"] for t in times))
    case["runs"].append(record)
    return outputs


def allocations(log, server, speculative):
    """Verify the scheduler and recurrent pools in the log of this server start."""
    pools = []
    recurrent = total = None
    with log.open("rb") as handle:
        for line in handle:
            if match := re.search(rb"Mamba Cache is allocated. max_mamba_cache_size: (\d+),", line):
                recurrent = int(match[1])
            if match := re.search(rb"KV Cache is allocated. dtype: torch\.(\w+), #tokens: (\d+)", line):
                pools.append(dict(dtype=match[1].decode(), tokens=int(match[2])))
            if match := re.search(rb"max_total_num_tokens=(\d+),", line):
                total = int(match[1])
    if (len(pools) != 1 + int(speculative) or total != server["max_total_tokens"]
            or any(p["tokens"] != total for p in pools) or recurrent != server["max_running_requests"]):
        raise ValueError("expected one fresh launch log with matching target, draft and recurrent capacities")
    return dict(kv=pools, recurrent_slots=recurrent, total_tokens=total)


def retractions(log, start):
    with log.open("rb") as handle:
        end = fstat(handle.fileno())
        if (start.st_dev, start.st_ino) != (end.st_dev, end.st_ino) or end.st_size <= start.st_size:
            raise ValueError("expected the same server log to grow during the test")
        handle.seek(start.st_size)
        count = 0
        prefill = False
        for line in handle:
            if b"Prefill batch, #new-seq:" in line:
                prefill = True
            if b"Retract requests" in line:
                match = re.search(rb"#retracted_reqs: (\d+)", line)
                if not match:
                    raise ValueError("unrecognized retraction message")
                count += int(match[1])
    if not prefill:
        raise ValueError("no scheduler prefill messages during the test")
    return count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--qwen4", type=Path, metavar="HOLDOUT_JSON")
    group.add_argument("--tendem", type=Path, metavar="RECEIPTS_DIR")
    parser.add_argument("--tendem-start", type=int, choices=(20, 32))
    parser.add_argument("--context-length", type=int, choices=(1792, 4096, 8192),
                        help="expect the launcher's context (Qwen4 1792, Tendem 4096) or test 8192")
    parser.add_argument("--target-only", action="store_true")
    parser.add_argument("--require-exact", action="store_true", help="also require concurrent replies to match C1")
    parser.add_argument("--server-log", type=Path, required=True)
    parser.add_argument("--base-url")
    parser.add_argument("out", type=Path, help="new JSON file, updated after each group")
    args = parser.parse_args(argv)
    if args.out.exists() or not args.out.parent.is_dir() or not args.server_log.is_file():
        parser.error("use a new output file and an existing server log")
    if args.qwen4 and args.tendem_start is not None:
        parser.error("--tendem-start requires --tendem")
    first = args.tendem_start or 32
    indices, source = prompt_slice(args.qwen4, args.tendem, first, first + 8)
    if args.tendem and digest(source) != TENDEM_DIGESTS[first]:
        parser.error("expected the Tendem release prompt IDs in code, math, chat order")
    base = (args.base_url or ("http://127.0.0.1:31857" if args.qwen4 else "http://127.0.0.1:30517")).rstrip("/")
    with urlopen(base + "/server_info", timeout=30) as response:
        info = json.load(response)
    slots = info["max_running_requests"]
    default_context = 1792 if args.qwen4 else 4096
    context = args.context_length or default_context
    if context not in (default_context, 8192):
        parser.error("use the selected model's default context length or 8192")
    expected = None if args.target_only else ("DFLASH" if args.qwen4 or is_tendem_chain(info) else "FC1_DFLASH_TREE")
    if (slots not in (4, 8) or info["context_length"] != context or info["page_size"] not in (1, 64)
            or info["random_seed"] != 42 or not info["disable_radix_cache"] or info["speculative_algorithm"] != expected):
        parser.error("expected the matching Thor server with four or eight slots, seed 42 and no radix cache")
    speculative = not args.target_only
    start = args.server_log.stat()
    pools = allocations(args.server_log, info, speculative)
    control, _ = streaming(base, source[0], 64, speculative)
    server = server_settings(info)
    for key in ("moe_runner_backend", "speculative_num_steps", "speculative_eagle_topk"):
        server[key] = info.get(key)
    exact = args.require_exact or info["enable_deterministic_inference"]
    result = dict(server=server, allocations=pools, sentinel=digest(control), require_exact=exact,
                  source_sha256=digest(source), tests=[])
    for k, (case, batch) in enumerate(cases(context, slots, indices, source)):
        result["tests"].append(case)
        order = list(range(slots))
        if k % 2:
            order.reverse()
        reference = None
        for mode, seq in (("serial", order), ("fixed", order), ("stream" if case["ignore"] else "fixed", order[::-1])):
            replies = probe(base, batch, case, mode, seq, speculative, mode == "stream" and k >= 8, reference)
            if reference is None:
                reference = replies
            write_checkpoint(args.out, result)
    result["forced_stop"] = force_stop(base, source[0], control[0], speculative)
    replay, _ = streaming(base, source[0], 64, speculative)
    result["recovered"] = control == replay
    if idle(base)["num_used_tokens"]:
        raise ValueError("KV tokens still allocated after the final replay")
    result["retracted_requests"] = retractions(args.server_log, start)
    full = sum(r["full_samples"] > 0 and r["max_at_full"] >= sum(case["lengths"])
               for case in result["tests"][1:3] for r in case["runs"][1:])
    serial = all(case["runs"][0]["max_num_running_reqs"] == 1 for case in result["tests"])
    changes = sum(len(r["differences"]) for case in result["tests"] for r in case["runs"][1:])
    stops = sum(r["early_stops"] for case in result["tests"] if not case["ignore"]
                for r in case["runs"][1:])
    result.update(full_bursts=full, serial_isolated=serial, concurrent_stops=stops)
    result["passed"] = (full == 4 and serial and result["recovered"] and not result["retracted_requests"]
                        and not (exact and changes))
    write_checkpoint(args.out, result)
    print(f"full occupancy {full}/4, serial isolated {serial}, early stops {stops}, "
          f"retracted {result['retracted_requests']}, recovered {result['recovered']}, "
          f"changed {changes}/{20 * slots}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
