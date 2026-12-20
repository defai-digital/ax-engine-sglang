"""Compare two saved Qwen4 token-stream benchmarks in the expected pass order."""
import argparse
from collections import Counter, defaultdict, deque
import json
import math
from pathlib import Path
import re
from statistics import mean, median

from bench_qwen4_dflash2 import compare_tokens, validate_reference


def timing(result):
    wall = result.get("wall_s")
    if type(wall) not in (float, int) or not math.isfinite(wall) or wall <= 0:
        raise ValueError("invalid pass wall time")
    durations = []
    tokens = 0
    for row in result["requests"]:
        count = row.get("tokens")
        if type(count) is not int or count != len(row["output_ids"]):
            raise ValueError(f"invalid token count at prompt {row['index']}")
        seconds = row.get("seconds")
        if type(seconds) not in (float, int) or not 0 < seconds <= wall:
            raise ValueError(f"invalid request time at prompt {row['index']}")
        tokens += count
        durations.append(seconds)
    summary = dict(wall_s=wall, output_tok_s=tokens / wall, mean_request_s=mean(durations))
    rows = result["requests"]
    if ("request_verifications" in result or "tokens_per_verify" in result
            or any("spec_verify_ct" in row for row in rows)):
        counts = [row.get("spec_verify_ct") for row in rows]
        if any(type(n) is not int or n <= 0 for n in counts):
            raise ValueError("invalid or missing per-request verification count")
        total = sum(counts)
        if type(result.get("request_verifications")) is not int or result["request_verifications"] != total:
            raise ValueError("inconsistent request_verifications")
        ratio = result.get("tokens_per_verify")
        if type(ratio) not in (int, float) or not math.isclose(ratio, tokens / total):
            raise ValueError("inconsistent tokens_per_verify")
        summary.update(request_verifications=total, tokens_per_verify=tokens / total)
    if any("ttft_s" in row for row in rows):
        ttft = [row.get("ttft_s") for row in rows]
        if any(type(t) not in (int, float) or not 0 <= t <= s for t, s in zip(ttft, durations)):
            raise ValueError("invalid or missing per-request TTFT")
        summary["p95_ttft_s"] = sorted(ttft)[math.ceil(0.95 * len(ttft)) - 1]
    if any("first_chunk_tokens" in row for row in rows):
        chunks = [row.get("first_chunk_tokens") for row in rows]
        if any(type(n) is not int or not 1 <= n <= row["tokens"] for n, row in zip(chunks, rows)):
            raise ValueError("invalid or missing first chunk token count")
        summary["first_chunk_token_counts"] = dict(sorted(Counter(chunks).items()))
    return summary


def compare_runs(reference, candidate, concurrency, candidate_concurrency=None):
    if candidate_concurrency is None:
        candidate_concurrency = concurrency
    for schedule in (concurrency, candidate_concurrency):
        if not schedule or any(type(c) is not int or c < 1 for c in schedule):
            raise ValueError("expected positive pass concurrency")
    if Counter(concurrency) != Counter(candidate_concurrency):
        raise ValueError("schedules must have equal pass counts at every concurrency")
    if not isinstance(reference, list) or not reference or not isinstance(reference[0], dict):
        raise ValueError("expected a nonempty reference token-stream receipt")
    first = reference[0]
    sha, length, seed = (first.get(key) for key in ("prompt_sha256", "max_tokens", "seed"))
    if not isinstance(sha, str) or not re.fullmatch("[0-9a-f]{64}", sha):
        raise ValueError("invalid reference prompt SHA-256")
    if type(length) is not int or length < 1 or (seed is not None and type(seed) is not int):
        raise ValueError("invalid reference token limit or seed")
    times = {}
    for name, receipt, schedule in (("reference", reference, concurrency),
                                    ("candidate", candidate, candidate_concurrency)):
        try:
            validate_reference(receipt, schedule, sha, length, seed)
            times[name] = [timing(result) for result in receipt]
        except ValueError as error:
            raise ValueError(f"{name} receipt: {error}") from error
    by_clients = defaultdict(deque)
    for j, clients in enumerate(candidate_concurrency):
        by_clients[clients].append(j)
    passes = []
    for i, ref in enumerate(reference):
        j = by_clients[ref["c"]].popleft()
        cand = candidate[j]
        tokens = compare_tokens(ref, cand)
        prefixes = [d["output_position"] for d in tokens["differences"]] + [length] * tokens["identical"]
        row = dict(pass_number=i + 1, candidate_pass_number=j + 1, c=ref["c"], tokens=tokens,
                   median_common_prefix_tokens=median(prefixes),
                   reference=times["reference"][i], candidate=times["candidate"][j])
        if "p95_ttft_s" in row["reference"] and "p95_ttft_s" in row["candidate"]:
            row["median_paired_ttft_delta_s"] = median(
                b["ttft_s"] - a["ttft_s"] for a, b in zip(ref["requests"], cand["requests"]))
        if "request_verifications" in row["reference"] and "request_verifications" in row["candidate"]:
            row["median_paired_verification_delta"] = median(
                b["spec_verify_ct"] - a["spec_verify_ct"] for a, b in zip(ref["requests"], cand["requests"]))
        passes.append(row)
    return dict(prompt_sha256=sha, max_tokens=length, seed=seed, passes=passes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--concurrency", nargs="+", type=int, required=True,
                        help="complete planned sequence, including repeated client counts")
    parser.add_argument("--candidate-concurrency", nargs="+", type=int,
                        help="candidate's planned sequence if different; pair occurrences within concurrency")
    args = parser.parse_args()
    try:
        if args.reference.samefile(args.candidate):
            raise ValueError("reference and candidate point to the same file")
        reference, candidate = (json.loads(path.read_text()) for path in (args.reference, args.candidate))
        comparison = compare_runs(reference, candidate, args.concurrency, args.candidate_concurrency)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    comparison.update(reference_file=str(args.reference), candidate_file=str(args.candidate))
    print(json.dumps(comparison, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
