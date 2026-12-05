#!/usr/bin/env python3
"""Compare Qwen4 MoE backends, or collect verify routing in a separate instrumented launch."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from pickle import UnpicklingError
from secrets import token_urlsafe
import signal
from statistics import median
import subprocess
import time
from urllib.request import Request

from tune_qwen4_optuna import (
    BASELINE, Bench, LOOPBACK, TrialError, compare_pair, gpu_info, gpu_lease, load_prompts, prompt_hash,
    require_idle, write_json,
)

EXPERTS, TOP_K, WIDTH = 256, 8, 4
BACKENDS = ("auto", "flashinfer_cutlass")


def routing_layer(tokens):
    """Summarize *observed IDs*, not the scheduler's padded GEMM operands."""
    loads = Counter()
    if not tokens:
        raise ValueError("no expert IDs were recorded")
    for row in tokens:
        if len(row) != TOP_K or len(set(row)) != TOP_K or any(not 0 <= x < EXPERTS for x in row):
            raise ValueError("missing or invalid top-k expert IDs")
        loads.update(row)
    singleton = sum(n == 1 for n in loads.values())
    return dict(assignments=sum(loads.values()), experts=len(loads), max_rows_per_expert=max(loads.values()),
                singleton_experts=singleton, slots_if_each_expert_padded_to_8=sum((n+7)//8*8 for n in loads.values()))


def summarize_routing(records, verify_mode):
    windows = defaultdict(list)
    forward_counts = Counter()
    for record in records:
        if record["forward_mode"] != verify_mode:
            continue
        rows = len(record["input_ids"])
        if not rows or rows % WIDTH or rows > 4 * WIDTH:
            raise ValueError(f"unexpected target verify row count: {rows}")
        layers = record["topk_ids_of_layer"]
        if len(layers) != 40 or any(len(layer) != rows for layer in layers):
            raise ValueError("expected 40 routed layers and the recorded forward's token rows")
        windows[rows].extend(routing_layer(layer) for layer in layers)
        forward_counts[rows] += 1
    if not windows:
        raise ValueError("expert recorder returned no target-verify passes")
    return {str(rows): dict(forwards=forward_counts[rows], layer_windows=len(samples),
                            median_active_experts=median(s["experts"] for s in samples),
                            median_max_rows_per_expert=median(s["max_rows_per_expert"] for s in samples),
                            max_rows_per_expert=max(s["max_rows_per_expert"] for s in samples),
                            singleton_expert_share=sum(s["singleton_experts"] for s in samples) /
                            sum(s["experts"] for s in samples),
                            hypothetical_padding_ratio=sum(s["slots_if_each_expert_padded_to_8"] for s in samples) /
                            sum(s["assignments"] for s in samples))
            for rows, samples in sorted(windows.items())}


class MoEBench(Bench):
    def __init__(self, args, gpu, backend, record=False):
        super().__init__(args, gpu)
        self.backend, self.record = backend, record
        self.admin_key = token_urlsafe(32) if record else None

    def private_server_env(self):
        return {"QWEN4_MOE_ADMIN_KEY": self.admin_key} if self.admin_key else {}

    def verify_resolved(self, resolved):
        if resolved.get("moe_runner_backend") != self.backend:
            raise TrialError(f"serving did not resolve the requested MoE runner flag: {self.backend}")

    def launch_options(self, cfg, lane):
        assert cfg == BASELINE
        return "ax-moe", dict(QWEN4_MOE_BACKEND=self.backend,
                              MAX_JOBS=str(self.args.compile_jobs),
                              QWEN4_MOE_RECORD_DIR=str(lane / "routing") if self.record else "")

    def endpoint(self, action):
        request = Request(self.url + f"/{action}_expert_distribution_record", data=b"",
                          headers={"Authorization": f"Bearer {self.admin_key}"})
        with LOOPBACK.open(request, timeout=60) as response:
            response.read()

    def measure(self, lane, prompts, concurrency, env):
        if not self.record:
            return super().measure(lane, prompts, concurrency, env)
        self.endpoint("start")
        try:
            super().measure(lane, prompts, concurrency, env)
        finally:
            self.endpoint("stop")
        self.endpoint("dump")
        record_dir = lane / "routing"
        # HTTP control messages are not the dump itself. Wait for the worker's
        # write to complete, then parse only this launch's own receipt.
        import torch
        from sglang.srt.model_executor.forward_mode import ForwardMode

        for _ in range(30):
            files = list(record_dir.glob("*.pt"))
            if len(files) > 1:
                raise TrialError("expected one expert routing receipt")
            if files:
                try:
                    data = torch.load(files[0], map_location="cpu", weights_only=True)
                except (EOFError, RuntimeError, UnpicklingError):
                    pass
                else:
                    rows = [dict(r, topk_ids_of_layer=r["topk_ids_of_layer"].tolist()) for r in data["records"]
                            if r["forward_mode"] == ForwardMode.TARGET_VERIFY.value]
                    write_json(lane / "routing-summary.json", summarize_routing(rows, ForwardMode.TARGET_VERIFY.value))
                    return
            time.sleep(1)
        raise TrialError("no readable expert routing receipt")


def validate_comparison(first, second):
    def without_backend(config):
        return {k: v for k, v in config.items() if k != "moe_runner_backend"}

    if any(config.get("moe_runner_backend") != expected
           for config, expected in zip((first, second), BACKENDS, strict=True)):
        raise ValueError("serving did not resolve the expected MoE backend flag")
    if without_backend(first) != without_backend(second):
        raise ValueError("resolved serving fields differ beyond the MoE backend flag")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("target", "draft", "prompts", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--record", action="store_true", help="record native routing, never use these rates for speed")
    parser.add_argument("--smoke", action="store_true", help="single startup and C4 pass for the candidate")
    parser.add_argument("--port", type=int, default=31994)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--compile-jobs", type=int, default=2, help="FlashInfer JIT build concurrency")
    args = parser.parse_args()
    if args.smoke and args.record:
        parser.error("choose at most one diagnostic mode")
    if args.gpu_index < 0 or not 1 <= args.port <= 65535 or args.compile_jobs < 1:
        parser.error("expected a valid GPU index, port and positive compile job count")
    args.profile, args.max_idle_mib, args.startup_timeout, args.client_timeout = "rtx5090", 512, 1500, 600
    try:
        args.target, args.draft, args.out = (p.resolve() for p in (args.target, args.draft, args.out))
        inputs = load_prompts(args.prompts, 1792)
        gpu = gpu_info(args.gpu_index, args.profile)
        with gpu_lease(gpu["uuid"]):
            require_idle(gpu["uuid"], args.max_idle_mib)
            args.out.mkdir(parents=True, mode=0o700 if args.record else 0o755)
            prompts = args.out / "prompts.json"
            write_json(prompts, inputs)
            write_json(args.out / "manifest.json", dict(
                gpu=gpu, prompt_sha256=prompt_hash(inputs), instrumented=args.record, smoke=args.smoke,
                model_configs={key: hashlib.sha256((path / "config.json").read_bytes()).hexdigest()
                               for key, path in (("target", args.target), ("draft", args.draft))}))
            if args.record:
                for c in (1, 4):
                    MoEBench(args, gpu, "auto", record=True).run(BASELINE, args.out / f"c{c}", prompts, [c])
            elif args.smoke:
                MoEBench(args, gpu, "flashinfer_cutlass").run(BASELINE, args.out / "candidate", prompts, [4])
            else:
                benches = {b: MoEBench(args, gpu, b) for b in BACKENDS}
                benches["flashinfer_cutlass"].run(BASELINE, args.out / "feasibility", prompts, [4])
                pairs = []
                for i, order in enumerate((BACKENDS, tuple(reversed(BACKENDS))), 1):
                    folder = args.out / f"pair-{i}"
                    seq = [1, 4, 4, 1] if i == 1 else [4, 1, 1, 4]
                    rates = {b: benches[b].run(BASELINE, folder / b, prompts, seq) for b in order}
                    configs = [json.loads((folder / b / "resolved.json").read_text()) for b in BACKENDS]
                    validate_comparison(*configs)
                    pairs.append(compare_pair(*(rates[b] for b in BACKENDS), 4, 1.10, 0.03))
                write_json(args.out / "pairs.json", pairs)
    except (OSError, ValueError, TypeError, subprocess.SubprocessError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    def interrupted(_signal, _frame):
        raise KeyboardInterrupt

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupted)
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
