"""Run a matched stock/AX Qwen4 RTX 5090 ABBA throughput retest."""

import argparse
import json
from pathlib import Path

from tune_qwen4_optuna import (
    BASELINE, Bench, compare_pair, gpu_info, gpu_lease, load_prompts, prompt_hash, write_json,
)

SCHEDULE = (("stock-matched", 1), ("ax-defaults", 1), ("ax-defaults", 2), ("stock-matched", 2))
PASSES = {1: [1, 2, 4, 4, 2, 1], 2: [4, 2, 1, 1, 2, 4]}


class MatchedBench(Bench):
    def launch_options(self, cfg, lane):
        return lane.name.rsplit("-", 1)[0], {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("target", "draft", "prompts", "out"):
        parser.add_argument(f"--{field}", required=True, type=Path)
    parser.add_argument("--ax-revision", required=True)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--port", type=int, default=31886)
    args = parser.parse_args()
    args.profile, args.max_idle_mib = "rtx5090", 512
    args.startup_timeout, args.client_timeout = 1500, 600
    args.target, args.draft, args.out = (path.resolve() for path in (args.target, args.draft, args.out))
    inputs = load_prompts(args.prompts, 1792)
    gpu = gpu_info(args.gpu_index, args.profile)
    with gpu_lease(gpu["uuid"]):
        args.out.mkdir(parents=True)
        prompts = args.out / "prompts.json"
        write_json(prompts, inputs)
        write_json(args.out / "study.json", dict(ax_revision=args.ax_revision, gpu=gpu,
                                                prompt_sha256=prompt_hash(inputs), schedule=SCHEDULE,
                                                pass_order=PASSES))
        bench = MatchedBench(args, gpu)
        lanes = {}
        for route, launch in SCHEDULE:
            name = f"{route}-{launch}"
            lanes[name] = bench.run(BASELINE, args.out / name, prompts, PASSES[launch])
        pairs = [compare_pair(lanes[f"stock-matched-{n}"], lanes[f"ax-defaults-{n}"], 4, 1.10, 0.03)
                 for n in (1, 2)]
        result = dict(pairs=[pair["by_clients"] for pair in pairs], matched_configuration=bench.common)
        write_json(args.out / "summary.json", result)
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
