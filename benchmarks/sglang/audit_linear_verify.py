#!/usr/bin/env python3
"""Audit fixed-input greedy linear verification receipts without a GPU."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ax-engine-sglang"))
from ax_engine_sglang.contracts import plan_greedy_commit

SCHEMA = "ax.sglang.linear-verify.v1"


def integer(value, field, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field}: expected an integer >= {minimum}")
    return value


def ids(value, field):
    if not isinstance(value, list):
        raise ValueError(f"{field}: expected a list")
    return [integer(token, field) for token in value]


def audit(receipt):
    """Compare observed worker and scheduler fields to a fixed-token oracle."""
    if not isinstance(receipt, dict) or receipt.get("schema") != SCHEMA:
        raise ValueError(f"expected schema {SCHEMA}")
    batches = receipt["batches"]
    if not isinstance(batches, list) or not batches:
        raise ValueError("expected a nonempty batch list")

    # Each active request is continuous across batches even if its batch row changes.
    active, finished = {}, set()
    rounds = 0
    for i, batch in enumerate(batches):
        if not isinstance(batch, list) or not batch:
            raise ValueError(f"batch {i}: expected nonempty live rows")
        seen, width = set(), None
        for row in batch:
            if not isinstance(row, dict):
                raise ValueError(f"batch {i}: expected a request object")
            request = row["request"]
            where = f"batch {i}, request {request!r}"
            if not isinstance(request, str) or not request or request in seen or request in finished:
                raise ValueError(f"{where}: invalid, duplicate or already finished request")
            seen.add(request)
            anchor = integer(row["anchor"], "anchor")
            pre = integer(row["pre_len"], "pre_len")
            budget = integer(row["budget"], "budget", minimum=1)
            eos = set(ids(row["eos"], "eos"))
            if request in active and (anchor, pre, budget, eos) != active[request]:
                raise ValueError(f"{where}: next round did not carry the previous anchor, length, budget and EOS")

            draft, predicted = ids(row["draft"], "draft"), ids(row["predicted"], "predicted")
            if width is None:
                width = len(draft)
            elif width != len(draft):
                raise ValueError(f"{where}: expected a fixed verify width within the batch")
            worker = plan_greedy_commit(draft, predicted, len(predicted), ())
            visible = plan_greedy_commit(draft, predicted, budget, eos)
            count = worker.accepted_drafts + 1
            done = len(visible.emitted) == budget or visible.emitted[-1] in eos
            expected = {
                "worker_tokens": worker.emitted,
                "commit_len": count,
                "post_len": pre + count,
                "gdn_step": count - 1,
                "draft_kv_positions": list(range(pre, pre + count)),
                "draft_kv_input_ids": [anchor, *draft[:worker.accepted_drafts]],
                "visible_tokens": visible.emitted,
                "finished": done,
            }
            for field, want in expected.items():
                got = row[field]
                if isinstance(want, list):
                    got = ids(got, field)
                if type(got) is not type(want) or got != want:
                    raise ValueError(f"{where}: {field} expected {want}, got {got}")

            if done:
                active.pop(request, None)
                finished.add(request)
            else:
                active[request] = (worker.emitted[-1], pre + count, budget - count, eos)
            rounds += 1

    return {"batches": len(batches), "request_rounds": rounds,
            "finished_requests": len(finished), "open_requests": len(active)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    try:
        result = audit(json.loads(args.receipt.read_text()))
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
