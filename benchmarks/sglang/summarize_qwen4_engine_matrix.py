"""Summarize matched Qwen4 streaming receipts for one GPU, including failed routes."""

import argparse
from hashlib import sha256
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import median

from bench_qwen4_dflash2 import compare_tokens, validate_reference
from check_qwen4_determinism import PASS_ORDER, WORKLOADS


ROUTES = ("sglang", "tensorrt", "vllm", "ax")


def checked_rate(value):
    if type(value) not in (float, int) or not isfinite(value) or value <= 0:
        raise ValueError("expected a finite positive throughput")
    return value


def summarize_passes(passes):
    """Check the four full-ID passes and recompute rates and pooled latency."""
    validate_reference(passes, PASS_ORDER, WORKLOADS["screen"], 128, 42)
    summary = {}
    for clients in (1, 4):
        a, b = [p for p in passes if p["c"] == clients]
        rows = a["requests"] + b["requests"]
        ttft = sorted(checked_rate(row["ttft_s"]) * 1000 for row in rows)
        rates = []
        for result in (a, b):
            wall = checked_rate(result["wall_s"])
            rate = len(result["requests"]) * 128 / wall
            if abs(rate - checked_rate(result["tok_s"])) > rate * 1e-6:
                raise ValueError("throughput disagrees with receipts and pass wall time")
            rates.append(rate)
        summary[str(clients)] = {
            "median_output_tok_s": median(rates),
            "per_pass_output_tok_s": rates,
            "pooled_ttft_ms_p95": ttft[ceil(0.95 * len(ttft)) - 1],
            "repeat": compare_tokens(a, b),
        }
    return summary


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def summarize(manifest, root):
    gpu = manifest["gpu"]
    if gpu not in ("B200", "H200") or set(manifest["routes"]) != set(ROUTES):
        raise ValueError("expected one measured GPU and all four engine routes")
    raw, routes = {}, {}
    for name in ROUTES:
        lane = manifest["routes"][name]
        route = {key: lane[key] for key in ("runtime", "decoding", "status")}
        log = root / lane["log"]
        if not log.is_file() or log.stat().st_size == 0:
            raise ValueError(f"{name}: missing launch log")
        route["server_log_sha256"] = digest(log)
        if route["status"] == "measured":
            receipt = root / lane["receipt"]
            raw[name] = json.loads(receipt.read_text())
            route.update(by_clients=summarize_passes(raw[name]), receipt_sha256=digest(receipt))
        elif route["status"] == "not_measured":
            if not lane.get("reason") or lane.get("receipt"):
                raise ValueError(f"{name}: an unmeasured route needs a reason and no receipt")
            route["reason"] = lane["reason"]
        else:
            raise ValueError(f"{name}: invalid route status")
        routes[name] = route
    same_runtime = {"sglang", "ax"} <= raw.keys()
    return {
        "gpu": gpu, "target": manifest["target"], "draft": manifest["draft"],
        "prompt_sha256": WORKLOADS["screen"], "output_tokens_per_request": 128,
        "concurrency_pass_order": list(PASS_ORDER), "routes": routes,
        "ax_vs_stock_sglang_tokens": [
            compare_tokens(ref, ax) for ref, ax in zip(raw["sglang"], raw["ax"], strict=True)
        ] if same_runtime else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="lane labels, versions, server logs, and raw receipt filenames")
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.manifest.read_text()), args.manifest.parent),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
