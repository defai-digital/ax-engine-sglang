"""Compare two builds on the same bench_27b_nvfp4 lane and ordered inputs."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import statistics


def valid_ids(ids, length):
    return (isinstance(ids, list) and len(ids) == length
            and all(type(token) is int and token >= 0 for token in ids))


def valid_time(seconds):
    return type(seconds) in (int, float) and math.isfinite(seconds) and seconds > 0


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
        if (not valid_time(wall) or not length or result["output_tokens"] != len(rows) * length
                or any(not valid_ids(row["output_ids"], length) or not valid_time(row["wall_s"])
                       or row["wall_s"] > wall for row in rows)):
            raise ValueError(f"invalid token count or timing in {path}")
        if fixed and any(row["wall_s"] != rows[i - i % c]["wall_s"] for i, row in enumerate(rows)):
            raise ValueError(f"inconsistent batch timing in {path}")
    return {**launch, "fixed_groups": fixed}, passes


def read_stream(path, launch, prompt_count):
    """Validate each probe independently. A probe always refills clients, even after fixed groups."""
    probes = json.loads((path / "stream-probes.json").read_text())
    if not isinstance(probes, list) or not probes:
        raise ValueError(f"missing streaming probes in {path}")
    required = {"c", "max_tokens", "requests", "wall_s", "prompt_sha256", "seed"}
    plan, results = [], []
    for i, probe in enumerate(probes):
        if not isinstance(probe, dict) or not required.issubset(probe):
            raise ValueError(f"incomplete streaming probe {i} in {path}")
        clients, length = probe["c"], probe["max_tokens"]
        rows, wall = probe["requests"], probe["wall_s"]
        if (not isinstance(rows, list) or type(clients) is not int or not 1 <= clients <= len(rows)
                or type(length) is not int or length < 1 or len(rows) % prompt_count
                or probe["prompt_sha256"] != launch["prompt_sha256"] or probe["seed"] is not None
                or not valid_time(wall)):
            raise ValueError(f"invalid streaming probe {i} in {path}")
        for j, row in enumerate(rows):
            if (not isinstance(row, dict) or type(row.get("index")) is not int or row["index"] != j % prompt_count
                    or row.get("tokens") != length or not valid_ids(row.get("output_ids"), length)
                    or not valid_time(row.get("ttft_s")) or not valid_time(row.get("seconds"))
                    or not row["ttft_s"] <= row["seconds"] <= wall):
                raise ValueError(f"invalid request {j} in streaming probe {i} in {path}")
        plan.append([clients, length, len(rows) // prompt_count])
        results.append(dict(concurrency=clients, wall_s=wall, output_tokens=len(rows) * length,
                            rows=[dict(r, wall_s=r["seconds"], spec_verify_ct=None) for r in rows]))
    # Older receipts did not declare a schedule. Still require matching observed passes.
    if plan != launch.get("stream_probes", plan):
        raise ValueError(f"incomplete or mismatched streaming schedule in {path}")
    return plan, results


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
    summary = {
        "wall_s": wall, "output_tokens": tokens, "output_tok_s": tokens / wall,
        "pass_output_tok_s": [p["output_tokens"] / p["wall_s"] for p in passes],
        "median_s": statistics.median(times), "p95_s": times[math.ceil(.95 * len(times)) - 1],
        "verify_rounds": rounds, "tokens_per_verify": tokens / rounds if rounds else None,
        # A batched step can contribute one verification per active request.
        "request_verifications_s": rounds / wall if rounds else None,
    }
    if "ttft_s" in rows[0]:
        ttft = sorted(row["ttft_s"] for row in rows)
        summary.update(median_ttft_s=statistics.median(ttft), mean_ttft_s=statistics.fmean(ttft),
                       p95_ttft_s=ttft[math.ceil(.95 * len(ttft)) - 1])
    if len(passes) > 1 and all(len(p["rows"]) == len(passes[0]["rows"]) for p in passes):
        summary["repeat_vs_first"] = []
        for p in passes[1:]:
            pairs = zip(passes[0]["rows"], p["rows"], strict=True)
            exact = sum(a["output_ids"] == b["output_ids"] for a, b in pairs)
            summary["repeat_vs_first"].append(dict(requests=len(p["rows"]), exact=exact))
    return summary


def compare_passes(before, after, fixed, *, stream=False):
    by_clients = defaultdict(list)
    for i, (left, right) in enumerate(zip(before, after, strict=True)):
        if (any(left[k] != right[k] for k in ("concurrency", "output_tokens"))
                or len(left["rows"]) != len(right["rows"])):
            raise ValueError(f"mismatched workload at pass {i}")
        key = left["concurrency"]
        if stream:
            key = (key, len(left["rows"][0]["output_ids"]), len(left["rows"]))
        by_clients[key].append((i, left, right))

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
                         differences=diffs, changed_verify_counts=None if stream else changed_counts,
                         throughput_change_pct=100 * (new["output_tok_s"] / base["output_tok_s"] - 1))
    return points


def compare_runs(reference, candidate, *, stream=False):
    launch, before = read_run(reference)
    other, after = read_run(candidate)
    for key in ("prompt_sha256", "fixed_groups", "command", "flags"):
        if launch[key] != other[key]:
            raise ValueError(f"mismatched {key}")
    fixed = launch["fixed_groups"]
    result = dict(prompt_sha256=launch["prompt_sha256"], fixed_groups=fixed,
                  latency_unit="batch" if fixed else "request", by_clients=compare_passes(before, after, fixed))
    if stream:
        # The leading serial pass sends one copy of the complete prompt list.
        plan, left = read_stream(reference, launch, len(before[0]["rows"]))
        other_plan, right = read_stream(candidate, other, len(after[0]["rows"]))
        if plan != other_plan:
            raise ValueError("mismatched streaming schedules")
        probes = compare_passes(left, right, False, stream=True)
        result["stream"] = [dict(clients=c, output_tokens=length, requests_per_pass=n, **point)
                            for (c, length, n), point in probes.items()]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--stream", action="store_true", help="also compare the ordered streaming probes")
    parser.add_argument("--require-exact", action="store_true", help="exit nonzero on any output token difference")
    args = parser.parse_args()
    result = compare_runs(args.reference, args.candidate, stream=args.stream)
    print(json.dumps(result, indent=2, allow_nan=False))
    points = [*result["by_clients"].values(), *result.get("stream", [])]
    if args.require_exact and any(p["differences"] for p in points):
        raise SystemExit("output token differences found")


if __name__ == "__main__":
    main()
