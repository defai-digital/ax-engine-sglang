"""Compare two bench_thor_answers runs by question and submission mode."""

import argparse
import json
import math
from pathlib import Path
import re


MODES = ("fixed", "refill")


def valid_hash(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def valid_row(row, cap, ar, scored):
    length, finish, count = row["tokens"], row["finish"], row["verify"]
    omitted = row.get("omitted_stop", False)
    if (not valid_hash(row["sha256"]) or type(length) is not int or not 1 <= length <= cap
            or finish not in ("stop", "length") or (finish == "length" and length != cap)
            or type(omitted) is not bool or (omitted and (finish != "stop" or length >= cap))):
        return False
    # A one-token prefill stop can have zero speculative steps. An omitted
    # stop consumes one extra token beyond the returned IDs.
    if type(count) is not int or count < 0 or (ar and count != 0):
        return False
    if not ar and count == 0 and length + omitted != 1:
        return False
    if scored:
        return (row["task"] in ("gsm8k", "python-trace")
                and type(row["correct"]) is bool and type(row["strict"]) is bool
                and (row["correct"] or not row["strict"]))
    return row["task"] == "open" and "correct" not in row and "strict" not in row


def validated_modes(run):
    cap, slots, server = run["cap"], run["slots"], run["server"]
    if (type(cap) is not int or cap < 2 or type(slots) is not int or slots not in (4, 8)
            or type(run["seed"]) is not int or run["seed"] != 42 or type(run["scored"]) is not bool
            or type(server["random_seed"]) is not int or server["random_seed"] != 42
            or type(server["max_running_requests"]) is not int or server["max_running_requests"] != slots
            or server["disable_radix_cache"] is not True
            or server["speculative_algorithm"] not in (None, "DFLASH", "FC1_DFLASH_TREE")
            or run["ar"] is not (server["speculative_algorithm"] is None)
            or not valid_hash(run["prompt_sha256"])):
        raise ValueError("invalid Thor answer settings")
    modes = {}
    for result in run["results"]:
        mode, rows = result["mode"], result["rows"]
        if mode not in MODES or mode in modes or not isinstance(rows, list) or not rows or len(rows) % slots:
            raise ValueError("expected complete fixed and refill passes")
        seconds, durations = result["seconds"], result["rpc_s"]
        expected = len(rows) // slots if mode == "fixed" else len(rows)
        if (not isinstance(durations, list) or len(durations) != expected
                or any(type(t) not in (float, int) or not math.isfinite(t) or not 0 < t <= seconds
                       for t in [seconds, *durations])):
            raise ValueError(f"invalid {mode} timings")
        seen = set()
        for i, row in enumerate(rows):
            key = row["id"]
            if (type(key) not in (int, str) or key in seen
                    or not valid_row(row, cap, run["ar"], run["scored"])):
                raise ValueError(f"invalid or duplicate {mode} answer at index {i}")
            seen.add(key)
        modes[mode] = result
    if set(modes) != set(MODES):
        raise ValueError("expected one fixed and one refill pass")
    return modes


def differences(before, after, scored, compare_counts):
    outputs, metadata = [], []
    counts = [] if compare_counts else None
    scores = {key: {"lost": [], "gained": []} for key in ("correct", "strict")} if scored else {}
    for a, b in zip(before["rows"], after["rows"], strict=True):
        key = a["id"]
        if (key, a["task"]) != (b["id"], b["task"]):
            raise ValueError("question IDs or tasks differ in content or order")
        if a["sha256"] != b["sha256"]:
            outputs.append(key)
        changed = [k for k in ("tokens", "finish", "omitted_stop") if a.get(k, False) != b.get(k, False)]
        if changed:
            metadata.append(dict(id=key, fields=changed))
        if compare_counts and a["verify"] != b["verify"]:
            counts.append(dict(id=key, before=a["verify"], after=b["verify"]))
        for field, changes in scores.items():
            if a[field] != b[field]:
                changes["lost" if a[field] else "gained"].append(key)
    return dict(changed_outputs=outputs, changed_metadata=metadata, changed_verifications=counts, scores=scores)


def summary(result, scored):
    rows, seconds = result["rows"], result["seconds"]
    tokens = sum(r["tokens"] for r in rows)
    durations = sorted(result["rpc_s"])
    metrics = dict(seconds=seconds, requests_per_minute=60 * len(rows) / seconds,
                   mean_rpc_s=sum(durations) / len(durations),
                   p95_rpc_s=durations[math.ceil(0.95 * len(durations)) - 1],
                   tokens=tokens, tokens_s=tokens / seconds,
                   capped=sum(r["finish"] == "length" for r in rows),
                   verifications=sum(r["verify"] for r in rows))
    if scored:
        metrics.update({field: sum(r[field] for r in rows) for field in ("correct", "strict")})
    return metrics


def compare_runs(reference, candidate):
    left, right = validated_modes(reference), validated_modes(candidate)
    for name in ("prompt_sha256", "seed", "cap", "slots", "scored"):
        if reference[name] != candidate[name]:
            raise ValueError(f"different {name}")
    scored = reference["scored"]
    keys = [run["answer_key_sha256"] for run in (reference, candidate) if "answer_key_sha256" in run]
    if keys and (not scored or not all(map(valid_hash, keys)) or len(set(keys)) != 1):
        raise ValueError("invalid or different answer key digests")
    counts = not reference["ar"] and not candidate["ar"]
    pairs = {}
    for mode in MODES:
        a, b = left[mode], right[mode]
        pairs[mode] = dict(reference=summary(a, scored), candidate=summary(b, scored),
                           request_rate_gain_pct=100 * (a["seconds"] / b["seconds"] - 1),
                           **differences(a, b, scored, counts))
    # Also check question alignment between the two modes in each receipt.
    within = {name: differences(modes["fixed"], modes["refill"], scored, not run["ar"])
              for name, modes, run in (("reference", left, reference), ("candidate", right, candidate))}
    a, b = reference["server"], candidate["server"]
    changed = sorted(k for k in a.keys() | b.keys() if k not in a or k not in b or a[k] != b[k])
    return dict(prompt_sha256=reference["prompt_sha256"], questions=len(left["fixed"]["rows"]),
                slots=reference["slots"], cap=reference["cap"], seed=reference["seed"],
                order=dict(reference=list(left), candidate=list(right)),
                answer_key_verified=len(keys) == 2 if scored else None,
                changed_server_settings=changed,
                pairs=pairs, fixed_to_refill=within)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--require-exact", action="store_true", help="fail on changed output IDs or stop metadata")
    parser.add_argument("--require-counts", action="store_true", help="fail on any changed speculative step count")
    parser.add_argument("--no-score-loss", action="store_true", help="fail if any previously correct answer loses credit")
    args = parser.parse_args(argv)
    try:
        if args.reference.samefile(args.candidate):
            raise ValueError("use two different files")
        comparison = compare_runs(json.loads(args.reference.read_bytes()), json.loads(args.candidate.read_bytes()))
        pairs = comparison["pairs"].values()
        if args.require_counts and any(p["changed_verifications"] is None for p in pairs):
            raise ValueError("--require-counts needs two speculative runs")
        if args.no_score_loss and not comparison["answer_key_verified"]:
            raise ValueError("--no-score-loss needs two scored runs with matching answer key digests")
        print(json.dumps(comparison, indent=2, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError, OverflowError, AttributeError) as exc:
        parser.error(f"cannot compare Thor answers: {exc}")
    for pair in pairs:
        if (args.require_exact and (pair["changed_outputs"] or pair["changed_metadata"])
                or args.require_counts and pair["changed_verifications"]
                or args.no_score_loss and any(v["lost"] for v in pair["scores"].values())):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
