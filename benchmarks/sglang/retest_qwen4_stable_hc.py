"""Compare native and stable Qwen4 HC on a single Thor or RTX 5090."""

import argparse
import csv
import json
from pathlib import Path
import re
import time

from bench_qwen4_dflash2 import compare_tokens
from tune_qwen4_optuna import (
    BASELINE, PROFILES, Bench, TrialError, compare_pair, gpu_info, gpu_lease,
    by_clients, load_prompts, nvidia_smi, prompt_hash, write_json,
)

PASSES = [1, 2, 4, 4, 2, 1]
FEATURE = "AX_QWEN4_STABLE_HC"
BUDGET_FRACTIONS = {"tight": 0.31, "roomy": 0.75}


def compare_concurrency(passes):
    """Compare matched tokenized prompts across client counts, not across guessed GPU batch sizes."""
    groups = by_clients(passes)
    result = {}
    for low, high in ((1, 2), (1, 4), (2, 4)):
        comparisons = []
        for a, b in zip(groups[low], groups[high], strict=True):
            comparison = compare_tokens(a, dict(b, c=low))
            starts = [item["output_position"] for item in comparison["differences"]]
            comparisons.append(dict(exact=comparison["identical"], total=comparison["total"],
                                    diverged_at_first_token=starts.count(0)))
        result[f"{low}-{high}"] = comparisons
    return result


def thor_gpu_info(index):
    fields = "uuid,name,driver_version"
    rows = list(csv.reader(nvidia_smi(f"--id={index}", f"--query-gpu={fields}").splitlines(),
                           skipinitialspace=True))
    if len(rows) != 1 or len(rows[0]) != 3 or not rows[0][0].startswith("GPU-") or "Thor" not in rows[0][1]:
        raise ValueError("expected a Thor GPU")
    uuid, name, driver = rows[0]
    return dict(uuid=uuid, name=name, driver=driver, memory_kind="shared")


class HCBench(Bench):
    profiles = {**PROFILES, "thor": (4, 1792), "rtx-pro-6000": (4, 1792)}

    def __init__(self, args, gpu):
        super().__init__(args, gpu)
        config = json.loads((args.target / "config.json").read_text())
        self.expected_mixers = 2 * config["text_config"]["num_hidden_layers"] + 1
        self.resolved_settings = None
        self.moe_backend = args.moe_backend or ("flashinfer_cutlass" if args.profile == "thor" else "auto")

    def launch_options(self, cfg, lane):
        options = {FEATURE: "1" if lane.name == "stable" else "0", "QWEN4_HC_MOE_BACKEND": self.moe_backend}
        if self.args.profile == "rtx-pro-6000":
            options.update(QWEN4_BENCH_PROFILE="rtx-pro-6000-hc", QWEN4_HC_MEMORY_BUDGET=self.args.memory_budget)
        return "ax-hc", options

    def check_idle(self):
        if self.args.profile != "thor":
            return super().check_idle()
        # Thor's NVML per-device memory counter is unavailable. Record process
        # ownership via NVML and do not treat missing VRAM as zero.
        for _ in range(10):
            workers = nvidia_smi(f"--id={self.gpu['uuid']}", "--query-compute-apps=pid").split()
            if not workers:
                return
            if not all(pid.isdecimal() for pid in workers):
                raise TrialError("Thor NVML did not provide usable compute-process data")
            time.sleep(1)
        raise TrialError("Thor GPU already has an active compute process")

    def verify_resolved(self, resolved):
        if self.args.profile == "rtx-pro-6000" and (
            resolved.get("mem_fraction_static") != BUDGET_FRACTIONS[self.args.memory_budget]
            or resolved.get("max_total_tokens") != 8192
        ):
            raise TrialError("PRO 6000 memory-budget comparison needs the requested fraction and the fixed KV cap")
        if self.moe_backend != "auto" and resolved.get("moe_runner_backend") != self.moe_backend:
            raise TrialError(f"expected MoE backend {self.moe_backend}")
        if self.resolved_settings is None:
            self.resolved_settings = resolved
        elif self.resolved_settings != resolved:
            raise TrialError("resolved serving settings differ between the HC routes")

    def verify_launch(self, lane):
        counts = re.findall(rf"{FEATURE}=1 selected non-atomic HC mix for (\d+) target mixers",
                            (lane / "server.log").read_text(errors="replace"))
        if counts != ([str(self.expected_mixers)] if lane.name == "stable" else []):
            raise TrialError("server did not confirm the requested HC route and mixer coverage")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("target", "draft", "prompts", "out"):
        parser.add_argument(f"--{field}", required=True, type=Path)
    parser.add_argument("--profile", required=True, choices=tuple(HCBench.profiles))
    parser.add_argument("--memory-budget", choices=tuple(BUDGET_FRACTIONS),
                        help="SGLang static allocator budget, required only for the PRO 6000 profile")
    parser.add_argument("--first", required=True, choices=("native", "stable"))
    parser.add_argument("--moe-backend", choices=("auto", "flashinfer_cutlass"),
                        help="use the same backend in both lanes (Thor defaults to flashinfer_cutlass)")
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--port", type=int, default=31886)
    args = parser.parse_args()
    if (args.profile == "rtx-pro-6000") != (args.memory_budget is not None):
        parser.error("--memory-budget is required for rtx-pro-6000 and unsupported on other profiles")
    args.max_idle_mib, args.startup_timeout, args.client_timeout = 512, 1800, 1000
    args.target, args.draft, args.out = (path.resolve() for path in (args.target, args.draft, args.out))
    gpu = thor_gpu_info(args.gpu_index) if args.profile == "thor" else gpu_info(args.gpu_index, args.profile)
    bench = HCBench(args, gpu)
    inputs = load_prompts(args.prompts, bench.context)
    order = (args.first, "stable" if args.first == "native" else "native")
    with gpu_lease(gpu["uuid"]):
        args.out.mkdir(parents=True)
        prompts = args.out / "prompts.json"
        write_json(prompts, inputs)
        study = dict(gpu=gpu, order=order, concurrency=PASSES, prompt_sha256=prompt_hash(inputs),
                     memory_budget=args.memory_budget)
        write_json(args.out / "study.json", study)
        lanes = {name: bench.run(BASELINE, args.out / name, prompts, PASSES) for name in order}
        pair = compare_pair(lanes["native"], lanes["stable"], bench.slots, 1.10, 0.03)
        result = dict(study=study, matched_configuration=bench.resolved_settings, by_clients=pair["by_clients"],
                      cross_concurrency={name: compare_concurrency(passes) for name, passes in lanes.items()},
                      lane_environment={name: bench.launch_options(BASELINE, args.out / name)[1] for name in order})
        write_json(args.out / "summary.json", result)
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
