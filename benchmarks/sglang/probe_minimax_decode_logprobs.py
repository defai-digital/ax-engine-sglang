#!/usr/bin/env python3
"""Compare two greedy tokens from frozen MiniMax prefixes via /generate.

Compare the second-token ranking only when the first token matches. This is
a local distribution check, not a substitute for scoring complete answers.
"""

import argparse
import json
import math
from pathlib import Path
import statistics

from bench_minimax_thor import read_json, write


def collect(url, prompts):
    rows = []
    for index, tokens in enumerate(prompts[:8]):
        for width in sorted({min(len(tokens), 16), min(len(tokens), 96), len(tokens)}):
            if width <= 8:
                continue
            case = f"{index}-{width}"
            response = read_json(url + "/generate", {
                "input_ids": tokens[:width], "return_logprob": True, "top_logprobs_num": 10,
                "sampling_params": {"temperature": 0, "max_new_tokens": 2, "ignore_eos": True},
            }, timeout=60)
            meta = response["meta_info"]
            top = meta["output_top_logprobs"]
            ids = [entry[1] for entry in meta["output_token_logprobs"]]
            if len(ids) != 2 or len(top) != 2 or len(top[1]) != 10 or not all(math.isfinite(x[0]) for x in top[1]):
                raise ValueError(f"{case} did not return two complete tokens and ten log probabilities")
            rows.append({"case": case, "generated": ids, "second_top10": [(x[1], x[0]) for x in top[1]]})
    return rows


def compare(reference, candidate):
    left = {row["case"]: row for row in reference}
    right = {row["case"]: row for row in candidate}
    if not left or left.keys() != right.keys() or len(left) != len(reference) or len(right) != len(candidate):
        raise ValueError("require the same distinct prompt cases in both arms")
    same_prefix = same_top1 = 0
    overlaps = []
    deltas = []
    for case, expected in left.items():
        actual = right[case]
        if expected["generated"][0] != actual["generated"][0]:
            continue
        same_prefix += 1
        same_top1 += expected["generated"][1] == actual["generated"][1]
        a, b = dict(expected["second_top10"]), dict(actual["second_top10"])
        shared = a.keys() & b.keys()
        overlaps.append(len(shared))
        deltas.extend(abs(a[token] - b[token]) for token in shared)
    return {
        "cases": len(left), "same_prefix": same_prefix, "same_next_top1": same_top1,
        "overlap_top10_median": statistics.median(overlaps) if overlaps else None,
        "abs_logp_diff_median": statistics.median(deltas) if deltas else None,
        "abs_logp_diff_max": max(deltas) if deltas else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    run = sub.add_parser("collect")
    run.add_argument("--url", required=True)
    run.add_argument("--token-ids", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    paired = sub.add_parser("compare")
    paired.add_argument("reference", type=Path)
    paired.add_argument("candidate", type=Path)
    args = parser.parse_args()
    if args.mode == "collect":
        write(args.out, collect(args.url, json.loads(args.token_ids.read_text())))
    else:
        print(json.dumps(compare(json.loads(args.reference.read_text()), json.loads(args.candidate.read_text())), indent=2))


if __name__ == "__main__":
    main()
