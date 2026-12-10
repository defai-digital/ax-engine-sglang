"""Build the Qwen4 MTP3 chart receipt from a complete single-GPU run."""

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from bench_qwen4_dflash2 import compare_tokens
from bench_qwen4_mtp3 import LANES, LENGTH, PASS_ORDER, SEED
from check_qwen4_determinism import WORKLOADS
from summarize_qwen4_engine_matrix import summarize_passes


def metric_total(samples, name):
    values = [float(line.rsplit(None, 1)[1]) for line in samples
              if line.startswith((name + "{", name + " "))]
    if not values or not all(isfinite(value) and value >= 0 for value in values):
        raise ValueError(f"missing or invalid {name} metric")
    return sum(values)


def mtp_signals(lane, result):
    before, after = (result[key] for key in ("metrics_before", "metrics_after"))
    output = sum(row["tokens"] for row in result["requests"])
    if lane == "vllm":
        counts = {}
        for key in ("drafts", "draft_tokens", "accepted_tokens"):
            name = f"vllm:spec_decode_num_{key}_total"
            counts[key] = int(metric_total(after, name) - metric_total(before, name))
        if not (counts["drafts"] > 0 and 0 < counts["accepted_tokens"] <= counts["draft_tokens"] <= 3 * counts["drafts"]):
            raise ValueError(f"incomplete or implausible vLLM MTP3 counters: {counts}")
        return {**counts, "output_tokens_per_reported_draft": output / counts["drafts"]}
    for key, expected in (("steps", 3), ("draft_tokens", 4)):
        if metric_total(after, f"sglang:spec_num_{key}") != expected:
            raise ValueError(f"{lane} did not report MTP3 {key}={expected}")
    accept_length = metric_total(after, "sglang:spec_accept_length")
    name = "sglang:spec_verify_calls_total"
    verify = int(metric_total(after, name) - metric_total(before, name))
    if not 1 < accept_length <= 4 or verify <= 0:
        raise ValueError(f"{lane} did not report positive MTP3 draft acceptance")
    # This metric is a recent-window gauge, not a counter over the timed pass.
    return {"verify_calls": verify, "output_tokens_per_reported_verify_call": output / verify,
            "recent_acceptance_length_including_bonus_token": accept_length}


def summarize(root, metadata):
    if not metadata.get("gpu") or set(metadata.get("runtimes", {})) != set(LANES):
        raise ValueError("expected GPU metadata and pinned versions for each route")
    raw, routes = {}, {}
    for lane in LANES:
        directory = root / lane
        launch = json.loads((directory / "launch.json").read_text())
        flags = launch["flags"]
        if lane == "ax" and flags != {"SGLANG_PLUGINS": "ax-engine", "AX_QWEN4_MTP3": "1"}:
            raise ValueError("expected the scoped AX native MTP3 profile")
        if lane == "sglang" and flags != {"SGLANG_PLUGINS": "none"}:
            raise ValueError("the stock SGLang lane must disable AX")
        if lane != "vllm":
            for flag, expected in (("--speculative-algorithm", "NEXTN"), ("--speculative-num-steps", "3"),
                                   ("--speculative-eagle-topk", "1"), ("--speculative-num-draft-tokens", "4")):
                if launch["command"][launch["command"].index(flag) + 1] != expected:
                    raise ValueError(f"incorrect {flag} for {lane}")
        else:
            server_args = launch["command"]
            spec = json.loads(server_args[server_args.index("--speculative-config") + 1])
            if spec.get("method") != "mtp" or spec.get("num_speculative_tokens") != 3:
                raise ValueError("expected native vLLM MTP3")
        log = (directory / "server.log").read_bytes()
        if lane == "ax" and b"Qwen4 native MTP3: use SGLang's MTP worker" not in log:
            raise ValueError("the AX server did not confirm the dedicated profile")
        raw_receipt = (directory / "passes.json").read_bytes()
        raw[lane] = passes = json.loads(raw_receipt)
        rates = summarize_passes(passes)
        for client, item in rates.items():
            item["repeat"].pop("differences", None)
            item["mtp_signals"] = [mtp_signals(lane, p) for p in passes if p["c"] == int(client)]
        routes[lane] = {"by_clients": rates, "launch": launch, "receipt_sha256": sha256(raw_receipt).hexdigest(),
                        "server_log_sha256": sha256(log).hexdigest()}
    if routes["sglang"]["launch"]["command"] != routes["ax"]["launch"]["command"]:
        raise ValueError("stock and AX did not use identical SGLang arguments")
    tokens = [compare_tokens(a, b) for a, b in zip(raw["sglang"], raw["ax"], strict=True)]
    return {**metadata, "concurrency_pass_order": PASS_ORDER, "prompt_sha256": WORKLOADS["screen"],
            "tokens_per_request": LENGTH, "seed": SEED, "routes": routes,
            "ax_vs_stock_equal_outputs": [{"equal": p["identical"], "total": p["total"]} for p in tokens]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="directory containing raw lane subdirectories")
    parser.add_argument("metadata", type=Path, help="pinned runtime and hardware details (JSON)")
    args = parser.parse_args()
    print(json.dumps(summarize(args.run, json.loads(args.metadata.read_text())), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
