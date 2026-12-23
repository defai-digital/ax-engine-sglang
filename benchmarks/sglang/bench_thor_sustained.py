"""Measure sustained streaming throughput, output repeatability and state reuse on Thor."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile
from threading import Event, Thread
import time
from urllib.request import urlopen

from bench_qwen4_dflash2 import MEASURED, valid_token_ids
from bench_tendem import measure_ids, select_indices
from check_qwen4_determinism import WORKLOADS


def digest(value):
    return sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def is_tendem_chain(info):
    """Distinguish the Thor replay profile from Qwen4's native DFLASH."""
    return (info.get("speculative_algorithm") == "DFLASH" and info.get("version") == "1.0.1"
            and info.get("context_length") == 4096 and info.get("enable_deterministic_inference") is True
            and type(info.get("speculative_num_draft_tokens")) is int and info["speculative_num_draft_tokens"] == 8
            and info.get("speculative_dflash_block_size") in (None, 8)
            and info.get("enable_linear_replayssm_spec") is True
            and info.get("speculative_use_block_verification") is False
            and info.get("attention_backend") == info.get("speculative_draft_attention_backend") == "triton")


def server_settings(info):
    """Record the resolved benchmark options without saving paths or credentials."""
    settings = {k: info.get(k) for k in (
        "version", "random_seed", "max_running_requests", "disable_radix_cache", "enable_deterministic_inference",
        "speculative_algorithm", "speculative_num_draft_tokens", "speculative_dflash_block_size",
        "speculative_use_block_verification", "enable_linear_replayssm_spec",
        "attention_backend", "speculative_draft_attention_backend", "min_free_slots_delay", "context_length",
        "max_total_tokens", "page_size", "chunked_prefill_size", "max_prefill_tokens")}
    # Automatic sizes can differ from the unset command-line argument.
    prefill = (info.get("cuda_graph_config") or {}).get("prefill") or {}
    settings["prefill_graph_sizes"] = prefill.get("bs", info.get("cuda_graph_bs_prefill"))
    return settings


def prompt_slice(qwen4, tendem, start=32, stop=56):
    if qwen4:
        prompts = json.loads(qwen4.read_bytes())
        if sha256(json.dumps(prompts).encode()).hexdigest() != WORKLOADS["holdout"]:
            raise ValueError("expected the 32 Qwen4 holdout prompts")
        indices = list(MEASURED)
    else:
        prompts = json.loads((tendem / "release-prompts.ids.json").read_bytes())
        families = json.loads((tendem / "release-prompts.meta.json").read_bytes())["families"]
        if len(prompts) != len(families):
            raise ValueError("prompt IDs and family labels differ in length")
        _, indices = select_indices(families, start, stop)
    selected = [prompts[i] for i in indices]
    if any(not ids or not valid_token_ids(ids) for ids in selected):
        raise ValueError("expected nonempty token-ID inputs")
    return indices, selected


def inputs(qwen4, tendem):
    return prompt_slice(qwen4, tendem)[1]


def write_checkpoint(out, data):
    """Keep the last complete pass readable if a later pass is interrupted."""
    payload = json.dumps(data, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile(mode="w", dir=out.parent, delete=False) as tmp:
        tmp.write(payload)
    Path(tmp.name).replace(out)


def available_memory_mib():
    """Read the host's estimate of available memory, including reclaimable cache."""
    try:
        for row in Path("/proc/meminfo").read_text().splitlines():
            if row.startswith("MemAvailable:"):
                return int(row.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def telemetry():
    """Take a best-effort local sample on a single-GPU host."""
    sample = {}
    memory = available_memory_mib()
    if memory is not None:
        sample["system_available_mib"] = memory
    try:
        query = ["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,utilization.gpu",
                 "--format=csv,noheader,nounits"]
        line, = subprocess.check_output(query, text=True, timeout=5, stderr=subprocess.DEVNULL).splitlines()
        temp, watts, usage = line.split(",")
        if math.isfinite(float(watts)):
            sample.update(temp_c=int(temp), gpu_w=float(watts), gpu_pct=int(usage))
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return sample


def measure(base, prompts, clients, passes, *, sample=False, checkpoint=None):
    def run(batch, count, length):
        return measure_ids(batch, range(len(batch)), count, base, "stream", length)

    def sentinels():
        return [digest(row["output_ids"]) for row in run(prompts[:12], 1, 64)["requests"]]

    run(prompts[:clients], clients, 64)
    before = sentinels()
    report = dict(prompt_ids_sha256=sha256(json.dumps(prompts).encode()).hexdigest(), requests=len(prompts),
                  before_digest=digest(before), passes=[], telemetry=[])
    stop = Event()
    start = time.perf_counter()

    def monitor():
        while not stop.wait(10):
            report["telemetry"].append(dict(elapsed_s=round(time.perf_counter() - start, 2), **telemetry()))

    thread = Thread(target=monitor, daemon=True)
    if sample:
        thread.start()
    first = None
    try:
        for _ in range(passes):
            offset = time.perf_counter() - start
            measured = run(prompts, clients, 128)
            rows = measured["requests"]
            outputs = [digest(row["output_ids"]) for row in rows]
            counts = [row["spec_verify_ct"] for row in rows]
            if first is None:
                first = outputs
            changed = [i for i, pair in enumerate(zip(outputs, first, strict=True)) if pair[0] != pair[1]]
            # Keep timings aligned with the prompts and verification counts.
            # A high pass p95 alone cannot identify the slow requests.
            ttft = [row["ttft_s"] for row in rows]
            latency = [row["wall_s"] for row in rows]
            ordered_ttft = sorted(ttft)
            p95 = math.ceil(.95 * len(rows)) - 1
            report["passes"].append(dict(
                start_s=round(offset, 3), seconds=round(measured["wall_s"], 6),
                rate=round(measured["tok_s"], 4), tokens=measured["output_tokens"],
                verifications=sum(counts), verification_counts=counts, clients=clients,
                outputs=digest(outputs), matched=len(outputs) - len(changed), changed_indices=changed,
                request_start_s=[row["start_s"] for row in rows],
                request_ttft_s=ttft, request_wall_s=latency,
                first_chunk_tokens=[row["first_chunk_tokens"] for row in rows],
                ttft_p50_ms=round(1000 * ordered_ttft[(len(rows) - 1) // 2], 2),
                ttft_p95_ms=round(1000 * ordered_ttft[p95], 2),
                latency_p95_ms=round(1000 * sorted(latency)[p95], 2)))
            if checkpoint:
                checkpoint(dict(report, telemetry=report["telemetry"].copy()))
    finally:
        stop.set()
        if sample:
            thread.join()
    after = sentinels()
    report.update(after_digest=digest(after), sentinel_matches=sum(a == b for a, b in zip(before, after, strict=True)))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--qwen4", type=Path, metavar="HOLDOUT_JSON")
    group.add_argument("--tendem", type=Path, metavar="RECEIPTS_DIR")
    parser.add_argument("out", type=Path, help="new JSON file, updated after each pass")
    parser.add_argument("--base-url")
    parser.add_argument("--passes", type=int)
    parser.add_argument("--telemetry", action="store_true", help="sample local host memory and GPU every ten seconds")
    parser.add_argument("--require-exact", action="store_true", help="also require all concurrent repeats to match")
    args = parser.parse_args(argv)
    passes = args.passes if args.passes is not None else (40 if args.qwen4 else 28)
    if passes < 2 or args.out.exists() or not args.out.parent.is_dir():
        parser.error("use at least two passes and a new output file")
    base = (args.base_url or ("http://127.0.0.1:31857" if args.qwen4 else "http://127.0.0.1:30517")).rstrip("/")
    prompts = inputs(args.qwen4, args.tendem)
    with urlopen(base + "/server_info", timeout=30) as response:
        info = json.load(response)
    clients = info.get("max_running_requests")
    algorithm = info.get("speculative_algorithm")
    valid = ((algorithm == "DFLASH" and not is_tendem_chain(info)) if args.qwen4
             else (algorithm == "FC1_DFLASH_TREE" or is_tendem_chain(info)))
    if clients not in (4, 8) or info.get("random_seed") != 42 or not info.get("disable_radix_cache") or not valid:
        parser.error("expected the selected Thor server, four or eight slots, seed 42 and no radix cache")
    server = server_settings(info)

    def write(record):
        data = dict(record, server=server, requested_passes=passes, require_exact=args.require_exact)
        write_checkpoint(args.out, data)

    result = measure(base, prompts, clients, passes, sample=args.telemetry, checkpoint=write)
    runs = result["passes"]
    repeated = sum(row["matched"] for row in runs[1:])
    total = (passes - 1) * len(prompts)
    rate = sum(row["tokens"] for row in runs) / sum(row["seconds"] for row in runs)
    result.update(passed=result["sentinel_matches"] == 12 and (not args.require_exact or repeated == total),
                  pooled_tokens_s=round(rate, 4))
    write(result)
    print(f"{clients} clients, {rate:.2f} output tok/s, {repeated}/{total} repeats, "
          f"{result['sentinel_matches']}/12 serial checks")
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
