"""Compare two builds on the same bench_27b_nvfp4 lane and ordered inputs."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import statistics


def read_run(path):
    launch = json.loads((path / "launch.json").read_text())
    passes = json.loads((path / "passes.json").read_text())
    if not re.fullmatch("[a-f0-9]{64}", launch.get("prompt_sha256", "")):
        raise ValueError(f"missing or invalid prompt digest in {path}")
    if not launch.get("command") or not isinstance(launch.get("flags"), dict) or not passes:
        raise ValueError(f"incomplete run in {path}")
    # Earlier drivers recorded the latency unit before they recorded fixed_groups.
    fixed = launch.get("fixed_groups", "median_batch_s" in passes[0])
    unit = "batch" if fixed else "request"
    length = len(passes[0]["rows"][0]["output_ids"]) if passes[0]["rows"] else 0
    for result in passes:
        c, rows, wall = result["concurrency"], result["rows"], result["wall_s"]
        if type(c) is not int or c < 1 or not rows or (fixed and len(rows) % c):
            raise ValueError(f"invalid group size in {path}")
        if (type(fixed) is not bool or result.get("fixed_groups", fixed) is not fixed
                or f"median_{unit}_s" not in result):
            raise ValueError(f"inconsistent submission mode in {path}")
        if (not math.isfinite(wall) or wall <= 0 or not length or result["output_tokens"] != len(rows) * length
                or any(len(row["output_ids"]) != length or not 0 < row["wall_s"] <= wall for row in rows)):
            raise ValueError(f"invalid token count or timing in {path}")
        if fixed and any(row["wall_s"] != rows[i - i % c]["wall_s"] for i, row in enumerate(rows)):
            raise ValueError(f"inconsistent batch timing in {path}")
    return {**launch, "fixed_groups": fixed}, passes


def summarize(passes, fixed):
    rows = [row for result in passes for row in result["rows"]]
    tokens = sum(result["output_tokens"] for result in passes)
    wall = sum(result["wall_s"] for result in passes)
    counts = [row["spec_verify_ct"] for row in rows]
    if not all(n is None for n in counts) and not all(type(n) is int and n > 0 for n in counts):
        raise ValueError("invalid verification counts")
    rounds = sum(counts) if counts[0] is not None else None
    step = passes[0]["concurrency"] if fixed else 1
    times = sorted(row["wall_s"] for row in rows[::step])
    return {
        "wall_s": wall, "output_tokens": tokens, "output_tok_s": tokens / wall,
        "pass_output_tok_s": [p["output_tokens"] / p["wall_s"] for p in passes],
        "median_s": statistics.median(times), "p95_s": times[math.ceil(.95 * len(times)) - 1],
        "verify_rounds": rounds, "tokens_per_verify": tokens / rounds if rounds else None,
    }


def compare_runs(reference, candidate):
    launch, before = read_run(reference)
    other, after = read_run(candidate)
    for key in ("prompt_sha256", "fixed_groups", "command", "flags"):
        if launch[key] != other[key]:
            raise ValueError(f"mismatched {key}")
    fixed = launch["fixed_groups"]
    by_clients = defaultdict(list)
    for i, (left, right) in enumerate(zip(before, after, strict=True)):
        if (any(left[k] != right[k] for k in ("concurrency", "output_tokens"))
                or len(left["rows"]) != len(right["rows"])):
            raise ValueError(f"mismatched workload at pass {i}")
        by_clients[left["concurrency"]].append((i, left, right))

    points = {}
    for c, pairs in by_clients.items():
        base = summarize([left for _, left, _ in pairs], fixed)
        new = summarize([right for _, _, right in pairs], fixed)
        diffs = []
        requests = changed_counts = 0
        for i, left, right in pairs:
            for j, (a, b) in enumerate(zip(left["rows"], right["rows"], strict=True)):
                requests += 1
                changed_counts += a["spec_verify_ct"] != b["spec_verify_ct"]
                if a["output_ids"] != b["output_ids"]:
                    first = next(k for k, (x, y) in enumerate(zip(a["output_ids"], b["output_ids"])) if x != y)
                    diffs.append({"pass": i, "row": j, "first_token": first})
        points[c] = dict(reference=base, candidate=new, requests=requests, exact=requests - len(diffs),
                         differences=diffs, changed_verify_counts=changed_counts,
                         throughput_change_pct=100 * (new["output_tok_s"] / base["output_tok_s"] - 1))
    return dict(prompt_sha256=launch["prompt_sha256"], fixed_groups=fixed,
                latency_unit="batch" if fixed else "request", by_clients=points)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--require-exact", action="store_true", help="exit nonzero on any output token difference")
    args = parser.parse_args()
    result = compare_runs(args.reference, args.candidate)
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.require_exact and any(p["differences"] for p in result["by_clients"].values()):
        raise SystemExit("output token differences found")


if __name__ == "__main__":
    main()
