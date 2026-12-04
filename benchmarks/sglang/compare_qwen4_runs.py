"""Compare two saved Qwen4 token-stream benchmarks in the expected pass order."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import mean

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
    return dict(wall_s=wall, output_tok_s=tokens / wall, mean_request_s=mean(durations))


def compare_runs(reference, candidate, concurrency):
    if not concurrency or any(type(c) is not int or c < 1 for c in concurrency):
        raise ValueError("expected positive pass concurrency")
    if not isinstance(reference, list) or not reference or not isinstance(reference[0], dict):
        raise ValueError("expected a nonempty reference token-stream receipt")
    first = reference[0]
    sha, length, seed = (first.get(key) for key in ("prompt_sha256", "max_tokens", "seed"))
    if not isinstance(sha, str) or not re.fullmatch("[0-9a-f]{64}", sha):
        raise ValueError("invalid reference prompt SHA-256")
    if type(length) is not int or length < 1 or (seed is not None and type(seed) is not int):
        raise ValueError("invalid reference token limit or seed")
    times = {}
    for name, receipt in (("reference", reference), ("candidate", candidate)):
        try:
            validate_reference(receipt, concurrency, sha, length, seed)
            times[name] = [timing(result) for result in receipt]
        except ValueError as error:
            raise ValueError(f"{name} receipt: {error}") from error
    passes = [
        dict(pass_number=i + 1, c=ref["c"], tokens=compare_tokens(ref, cand),
             reference=times["reference"][i], candidate=times["candidate"][i])
        for i, (ref, cand) in enumerate(zip(reference, candidate))
    ]
    return dict(prompt_sha256=sha, max_tokens=length, seed=seed, passes=passes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--concurrency", nargs="+", type=int, required=True,
                        help="complete planned sequence, including repeated client counts")
    args = parser.parse_args()
    try:
        if args.reference.samefile(args.candidate):
            raise ValueError("reference and candidate point to the same file")
        reference, candidate = (json.loads(path.read_text()) for path in (args.reference, args.candidate))
        comparison = compare_runs(reference, candidate, args.concurrency)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    comparison.update(reference_file=str(args.reference), candidate_file=str(args.candidate))
    print(json.dumps(comparison, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
