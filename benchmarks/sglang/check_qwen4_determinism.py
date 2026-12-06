"""Fail a Qwen4 within-GPU parity check when any fixed-work pass changes tokens."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from bench_qwen4_dflash2 import compare_tokens, validate_reference
from probe_qwen4_prefill_canary import EXPECTED_WORKLOAD


PASS_ORDER = (1, 4, 4, 1)
WORKLOADS = {
    "screen": EXPECTED_WORKLOAD,
    "holdout": "3e3c08e274438ba3c4d76b62cad16cbb0df84e0bc7a6c3a15e55bfe5d7a4a033",
}


def audit(ar, dflash, length, *, workload="screen"):
    """Compare every pass in both routes against the same first AR pass."""
    for passes in (ar, dflash):
        validate_reference(passes, PASS_ORDER, WORKLOADS[workload], length, 42)
    matrices = {}
    for route, passes in (("ar", ar), ("dflash", dflash)):
        outcomes = []
        for observed in passes:
            # The only deliberately different workload field is client count.
            reference = {**ar[0], "c": observed["c"]}
            parity = compare_tokens(reference, observed)
            digest = sha256()
            for row in observed["requests"]:
                digest.update(json.dumps([row["index"], row["output_ids"]]).encode() + b"\n")
            outcomes.append({"clients": observed["c"], "output_sha256": digest.hexdigest(),
                             "throughput_tok_s": observed.get("tok_s"), **parity})
        matrices[route] = outcomes
    return matrices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ar", type=Path)
    parser.add_argument("dflash", type=Path)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--workload", choices=WORKLOADS, default="screen",
                        help="require the selected pinned prompt-list digest on both routes")
    args = parser.parse_args()
    if args.max_tokens < 1:
        parser.error("output length must be positive")
    results = audit(json.loads(args.ar.read_text()), json.loads(args.dflash.read_text()), args.max_tokens,
                    workload=args.workload)
    print(json.dumps(results, indent=2, allow_nan=False))
    if any(row["differences"] for passes in results.values() for row in passes):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
