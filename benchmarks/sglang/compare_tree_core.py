"""Compare bench_tree_core.py receipts, allowing only a change of radix index backend."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from bench_tree_core import BACKENDS, CLIENTS, EXPECTED, PREFIX, SELECTOR, check_backend
from compare_27b_runs import compare_passes, valid_ids, valid_time


def read_run(root):
    launch = json.loads((root / "launch.json").read_text())
    info = json.loads((root / "server-info.json").read_text())
    passes = json.loads((root / "passes.json").read_text())
    backend = launch["flags"].pop(SELECTOR)
    fixed = launch.setdefault("fixed_groups", False)
    if (type(fixed) is not bool or backend not in BACKENDS or launch["flags"].get("SGLANG_RUST_BUILD_MODE") != "never"
            or not launch["command"] or not re.fullmatch("[a-f0-9]{64}", launch["prompt_sha256"])):
        raise ValueError(f"invalid TreeCore launch in {root}")
    check_backend(backend, (root / "server.log").read_text(), info)
    if not passes or len(passes) != len(launch["schedule"]):
        raise ValueError(f"incomplete TreeCore run in {root}")
    for trial, plan in zip(passes, launch["schedule"], strict=True):
        case, c, length = trial["layout"], trial["concurrency"], trial["length"]
        if ([case, c, length] != plan or case not in ("cold", "shared")
                or type(c) is not int or c not in (1, CLIENTS) or (fixed and c != CLIENTS) or length not in (8, 128)
                or len(trial["rows"]) != CLIENTS or trial["output_tokens"] != CLIENTS * length
                or not valid_time(trial["wall_s"])):
            raise ValueError(f"unexpected workload in {root}")
        cached = PREFIX if case == "shared" else 0
        for row in trial["rows"]:
            if (not valid_ids(row["output_ids"], length) or row["cached_tokens"] != cached
                    or not PREFIX < row["prompt_tokens"] < PREFIX + EXPECTED["mamba_track_interval"] - 128
                    or not valid_time(row["wall_s"]) or row["wall_s"] > trial["wall_s"]
                    or type(row["spec_verify_ct"]) is not int or row["spec_verify_ct"] <= 0):
                raise ValueError(f"invalid tokens, latency or cache counters in {root}")
            if fixed:
                if row["wall_s"] != trial["wall_s"] or "ttft_s" in row or "first_chunk_tokens" in row:
                    raise ValueError(f"inconsistent batch timing in {root}")
            elif (type(row.get("first_chunk_tokens")) is not int or not 1 <= row["first_chunk_tokens"] <= length
                  or not valid_time(row.get("ttft_s")) or row["ttft_s"] > row["wall_s"]):
                raise ValueError(f"invalid streaming timing in {root}")
    return backend, launch, passes


def compare(reference, candidate):
    old, a, left = read_run(reference)
    new, b, right = read_run(candidate)
    if a != b:
        raise ValueError("different launches or schedules")
    grouped = defaultdict(list)
    for p, q in zip(left, right, strict=True):
        if [r["prompt_tokens"] for r in p["rows"]] != [r["prompt_tokens"] for r in q["rows"]]:
            raise ValueError("different prompt lengths")
        grouped[p["layout"], p["length"], p["concurrency"]].append((p, q))
    results = []
    fixed = a["fixed_groups"]
    for (case, length, c), pairs in sorted(grouped.items()):
        before, after = zip(*pairs)
        point = compare_passes(before, after, fixed)[c]
        if not fixed:
            for key, passes in (("reference", before), ("candidate", after)):
                point[key]["first_chunk_tokens"] = dict(Counter(
                    row["first_chunk_tokens"] for trial in passes for row in trial["rows"]
                ))
        results.append(dict(layout=case, clients=c, output_tokens_per_request=length,
                            cached_tokens_per_request=before[0]["rows"][0]["cached_tokens"], **point))
    return dict(reference=old, candidate=new, prompt_sha256=a["prompt_sha256"],
                latency_unit="batch" if fixed else "request", groups=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.candidate), indent=2, allow_nan=False))
