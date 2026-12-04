"""Compare greedy Qwen4 generation and one-token prefill at the same generated prefix."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

from bench_qwen4_dflash2 import valid_token_ids
from radix_multiturn import post

WIDTH = 16
REPEATS = 6


def first_difference(samples):
    return next((i for i, tokens in enumerate(zip(*(s["ids"] for s in samples)))
                 if len(set(tokens)) > 1), None)


def scores(entries):
    if not isinstance(entries, list) or len(entries) != 4:
        raise ValueError("expected four top logprobs")
    result = {}
    for entry in entries:
        if not isinstance(entry, list) or len(entry) < 2:
            raise ValueError("expected [logprob, token ID] entries")
        score, token = entry[:2]
        if (type(token) is not int or token < 0 or token in result
                or type(score) not in (int, float) or not -sys.float_info.max <= score <= 0):
            raise ValueError("invalid top logprob or duplicate token ID")
        result[token] = score
    # Top-four probabilities are a subset of a normalized FP32 distribution.
    if sum(math.exp(score) for score in result.values()) > 1 + 1e-5:
        raise ValueError("top-four probability mass exceeds one")
    return result


def check_sample(sample, width):
    if not isinstance(sample, dict) or not valid_token_ids(sample.get("ids")) or len(sample["ids"]) != width:
        raise ValueError(f"expected {width} generated IDs")
    rows = sample.get("candidates")
    if not isinstance(rows, list) or len(rows) != width:
        raise ValueError("incomplete top logprobs")
    for row in rows:
        scores(row)


def choices_at(samples, position, observed_tokens):
    counts = Counter()
    gaps = []
    deficits = {token: [] for token in sorted(observed_tokens)}
    outside_top_four = below_max = 0
    for sample in samples:
        chosen = sample["ids"][position]
        counts[chosen] += 1
        ranked = scores(sample["candidates"][position])
        first, second = sorted(ranked.values(), reverse=True)[:2]
        gaps.append(first - second)
        for token in deficits:
            if token in ranked:
                deficits[token].append(first - ranked[token])
        if chosen not in ranked:
            outside_top_four += 1
        elif ranked[chosen] < first:
            below_max += 1
    candidates = {token: dict(in_top_four=len(values),
                              gap_to_top_nats=[min(values), max(values)] if values else None)
                  for token, values in deficits.items()}
    return dict(token_counts=dict(counts), candidate_scores=candidates, top_two_gap_nats=[min(gaps), max(gaps)],
                top_score_ties=gaps.count(0), chosen_below_reported_max=below_max,
                chosen_outside_top_four=outside_top_four)


def summarize(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected a nonempty prefix probe receipt")
    pairs = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("expected a probe row")
        index, width = row.get("index"), row.get("width")
        if type(index) is not int or index < 0 or type(width) is not int or width not in (1, WIDTH):
            raise ValueError("invalid prompt index or probe width")
        arms = pairs.setdefault(index, {})
        if width in arms or not valid_token_ids(row.get("prefix")) or (width == WIDTH and row["prefix"]):
            raise ValueError(f"duplicate arm or invalid generated prefix at prompt {index}")
        if not isinstance(row.get("samples"), list) or len(row["samples"]) != REPEATS:
            raise ValueError(f"expected {REPEATS} trials per arm at prompt {index}")
        for sample in row["samples"]:
            check_sample(sample, width)
        arms[width] = row

    result = []
    for index, arms in pairs.items():
        if len(arms) != 2:
            raise ValueError(f"missing probe arm at prompt {index}")
        decode, replay = arms[WIDTH], arms[1]
        prefix = replay["prefix"]
        position = len(prefix)
        samples = decode["samples"]
        if position >= WIDTH or any(s["ids"][:position] != prefix for s in samples):
            raise ValueError(f"replay prefix does not identify a shared next token at prompt {index}")
        inputs_recorded = "input_ids" in decode or "input_ids" in replay
        if inputs_recorded and (not valid_token_ids(decode.get("input_ids")) or not decode["input_ids"]
                                or not valid_token_ids(replay.get("input_ids"))
                                or replay["input_ids"] != decode["input_ids"] + prefix):
            raise ValueError(f"mismatched replay input IDs at prompt {index}")
        diff = first_difference(samples)
        observed = {s["ids"][position] for s in samples} | {s["ids"][0] for s in replay["samples"]}
        result.append(dict(index=index, prefix=prefix, input_ids_verified=inputs_recorded,
                           first_divergent_token=None if diff is None else diff + 1,
                           compared_token=position + 1, decode=choices_at(samples, position, observed),
                           replay=choices_at(replay["samples"], 0, observed)))
    return result


def generate(url, ids, width):
    response = post(url, "/generate", dict(input_ids=ids, return_logprob=True, top_logprobs_num=4,
                    sampling_params=dict(temperature=0, top_p=1, ignore_eos=True,
                                         sampling_seed=42, max_new_tokens=width)))
    meta = response.get("meta_info") if isinstance(response, dict) else None
    if not isinstance(meta, dict):
        raise ValueError("missing generation metadata")
    finish = meta.get("finish_reason")
    if isinstance(finish, dict):
        finish = finish.get("type")
    for key, expected in (("prompt_tokens", len(ids)), ("completion_tokens", width), ("cached_tokens", 0)):
        if type(meta.get(key)) is not int or meta[key] != expected:
            raise ValueError(f"expected {key}={expected} on the uncached probe")
    if finish != "length":
        raise ValueError(f"unexpected finish reason {finish!r}")
    sample = dict(ids=response.get("output_ids"), candidates=meta.get("output_top_logprobs"))
    check_sample(sample, width)
    return sample


def collect(url, prompts, indices):
    if (not isinstance(prompts, list) or len(set(indices)) != len(indices)
            or any(i < 0 or i >= len(prompts) or not valid_token_ids(prompts[i]) or not prompts[i] for i in indices)):
        raise ValueError("expected distinct indices of nonempty tokenized prompts")
    rows = []
    for index in indices:
        prompt = prompts[index]
        samples = [generate(url, prompt, WIDTH) for _ in range(REPEATS)]
        rows.append(dict(index=index, width=WIDTH, input_ids=prompt, prefix=[], samples=samples))
        position = first_difference(samples)
        # With no observed divergence, test the first incremental decode step.
        prefix = samples[0]["ids"][:1 if position is None else position]
        ids = prompt + prefix
        rows.append(dict(index=index, width=1, input_ids=ids, prefix=prefix,
                         samples=[generate(url, ids, 1) for _ in range(REPEATS)]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collect_cmd = commands.add_parser("collect")
    collect_cmd.add_argument("prompts", type=Path)
    collect_cmd.add_argument("out", type=Path)
    collect_cmd.add_argument("--url", default="http://127.0.0.1:30000")
    collect_cmd.add_argument("--indices", type=int, nargs="+", default=[8, 10, 14])
    commands.add_parser("summarize").add_argument("receipt", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "collect":
            if args.out.exists():
                parser.error(f"output already exists: {args.out}")
            rows = collect(args.url, json.loads(args.prompts.read_text()), args.indices)
        else:
            rows = json.loads(args.receipt.read_text())
        summary = summarize(rows)
        if args.command == "collect":
            with args.out.open("x") as out:
                json.dump(rows, out, allow_nan=False)
                out.write("\n")
        print(json.dumps(summary, indent=2, allow_nan=False))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
