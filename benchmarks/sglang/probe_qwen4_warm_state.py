#!/usr/bin/env python3
"""Compare active and idle conditioning on unchanged RTX 5090 Qwen4 defaults."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
import time

from bench_qwen4_dflash2 import compare_tokens
from compare_qwen4_runs import timing
from tune_qwen4_optuna import (
    BASELINE, Bench, TrialError, gpu_info, gpu_lease, load_prompts, prompt_hash,
    quality_checked, require_idle, write_json,
)

CLIENTS = 4
SCHEDULE = ("active", "idle", "idle", "active")
BLOCK = [CLIENTS] * 4


def block_metrics(passes):
    rates = [timing(p)["output_tok_s"] for p in passes]
    ttft = sorted(r["ttft_s"] for p in passes for r in p["requests"])
    return dict(pass_output_tok_s=rates, median_output_tok_s=median(rates),
                p95_ttft_ms=1000 * ttft[(95 * len(ttft) + 99) // 100 - 1])


def compare_blocks(before, after):
    a, b = block_metrics(before), block_metrics(after)
    parity = [compare_tokens(x, y) for x, y in zip(before, after, strict=True)]
    return dict(before=a, after=b, after_before_ratio=b["median_output_tok_s"] / a["median_output_tok_s"],
                exact_outputs=sum(p["identical"] for p in parity), comparisons=sum(p["total"] for p in parity))


class WarmStateBench(Bench):
    def measure(self, lane, prompts, concurrency, env):
        if concurrency != BLOCK + BLOCK:
            raise ValueError("warm-state control expects four pre- and post-condition passes")
        condition = lane.name.split("-", 1)[1]
        sha = prompt_hash(json.loads(prompts.read_text()))

        def run_phase(name):
            dest = lane / name
            dest.mkdir()
            super(WarmStateBench, self).measure(dest, prompts, BLOCK, env)
            return quality_checked(json.loads((dest / "passes.json").read_text()), BLOCK, sha)

        before = run_phase("before")
        started = time.monotonic()
        if condition == "active":
            run_phase("condition")
        elif condition != "idle":
            raise ValueError(f"unknown condition {condition}")
        active_s = time.monotonic() - started
        if active_s > self.args.condition_seconds:
            raise TrialError("active block exceeded the declared conditioning interval")
        time.sleep(self.args.condition_seconds - active_s)
        interval_s = time.monotonic() - started
        after = run_phase("after")
        write_json(lane / "condition.json", dict(kind=condition, active_s=active_s if condition == "active" else 0,
                                                 elapsed_s=interval_s))
        # Bench validates the retained measurement as one chronological receipt.
        passes = [dict(p, pass_number=i) for i, p in enumerate(before + after, 1)]
        write_json(lane / "passes.json", passes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "draft", "prompts", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--port", type=int, default=31993)
    parser.add_argument("--condition-seconds", type=int, default=45)
    args = parser.parse_args()
    if args.gpu_index < 0 or not 1 <= args.port <= 65535 or args.condition_seconds <= 0:
        parser.error("expected a valid GPU index, port and conditioning interval")
    args.profile, args.max_idle_mib, args.startup_timeout, args.client_timeout = "rtx5090", 512, 1500, 600
    try:
        args.target, args.draft, args.out = (p.resolve() for p in (args.target, args.draft, args.out))
        inputs = load_prompts(args.prompts, 1792)
        gpu = gpu_info(args.gpu_index, args.profile)
        with gpu_lease(gpu["uuid"]):
            require_idle(gpu["uuid"], args.max_idle_mib)
            args.out.mkdir(parents=True)
            frozen = args.out / "prompts.json"
            write_json(frozen, inputs)
            write_json(args.out / "manifest.json", dict(
                gpu=gpu, prompt_sha256=prompt_hash(inputs), schedule=SCHEDULE, condition_seconds=args.condition_seconds,
                config_sha256={key: hashlib.sha256((path / "config.json").read_bytes()).hexdigest()
                               for key, path in (("target", args.target), ("draft", args.draft))},
            ))
            bench = WarmStateBench(args, gpu)
            results = []
            resolved = None
            for index, condition in enumerate(SCHEDULE, 1):
                lane = args.out / f"{index:02d}-{condition}"
                passes = bench.run(BASELINE, lane, frozen, BLOCK + BLOCK)
                fields = json.loads((lane / "resolved.json").read_text())
                if resolved is None:
                    resolved = fields
                elif fields != resolved:
                    raise TrialError(f"{lane}: resolved settings differ from the first launch")
                row = dict(launch=index, condition=condition, **compare_blocks(passes[:4], passes[4:]))
                results.append(row)
                write_json(args.out / "results.json", results)
                print(f"Launch {index} {condition}: {row['after_before_ratio']:.4f} after/before", flush=True)
    except (OSError, ValueError, subprocess.SubprocessError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    import signal

    def interrupted(_signal, _frame):
        raise KeyboardInterrupt

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupted)
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
