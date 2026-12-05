#!/usr/bin/env python3
"""Measure backend preferences for the checkpoint's BF16 output head in isolation."""

import argparse
import json
from pathlib import Path
from statistics import median

from tune_qwen4_optuna import gpu_info, gpu_lease, require_idle, write_json

BACKENDS = ("default", "cublas", "cublaslt")
ROWS = (4, 8, 12, 16)
SEED = 42


def probe(target, gpu, reps, rounds):
    import torch
    from safetensors import safe_open

    torch.cuda.set_device(0)
    index = json.loads((target / "model.safetensors.index.json").read_text())["weight_map"]
    name = "lm_head.weight"
    with safe_open(target / index[name], framework="pt", device="cpu") as handle:
        w = handle.get_tensor(name)
        if w.dtype != torch.bfloat16 or tuple(w.shape) != (248320, 2048):
            raise ValueError(f"unexpected Qwen4 head: {tuple(w.shape)} {w.dtype}")
        w = w.cuda()
    pref = torch.backends.cuda.preferred_blas_library
    original = pref()
    gen = torch.Generator(device="cuda").manual_seed(SEED)
    summary = dict(gpu=gpu, torch=torch.__version__, initial_blas_preference=str(original), seed=SEED, dtype="BF16",
                   weight_shape=list(w.shape), reps=reps, rounds=rounds, shapes=[])
    try:
        for m in ROWS:
            inp = [torch.randn((m, w.shape[1]), device="cuda", dtype=w.dtype, generator=gen) for _ in range(8)]
            pref(original)
            reference = [torch.mm(x, w.T) for x in inp]
            graphs = {}
            stats = {}
            for backend in BACKENDS:
                pref(backend)
                try:
                    actual = [torch.mm(x, w.T) for x in inp]
                    stats[backend] = dict(
                        equal_matrices=sum(torch.equal(a, b) for a, b in zip(reference, actual)),
                        tested_matrices=len(inp),
                        matching_argmax_rows=sum(int((a.argmax(-1) == b.argmax(-1)).sum())
                                                 for a, b in zip(reference, actual)),
                        tested_rows=m * len(inp),
                        max_abs_logit_diff=max((a.float() - b.float()).abs().max().item()
                                               for a, b in zip(reference, actual)),
                        timed_us=[],
                    )
                    out = torch.empty_like(reference[0])
                    torch.mm(inp[0], w.T, out=out)
                    torch.cuda.synchronize()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        for i in range(reps):
                            torch.mm(inp[i % len(inp)], w.T, out=out)
                    g.replay()
                    last = (reps - 1) % len(inp)
                    stats[backend]["graph_last_matches_eager"] = torch.equal(out, actual[last])
                    stats[backend]["graph_last_matches_initial"] = torch.equal(out, reference[last])
                    graphs[backend] = (g, out)
                except RuntimeError as error:
                    stats[backend] = {"error": str(error)}
            if "default" not in graphs:
                raise RuntimeError(f"no default timing graph at M={m}: {stats['default']}")
            for trial in range(rounds):
                order = BACKENDS[trial % len(BACKENDS):] + BACKENDS[:trial % len(BACKENDS)]
                for backend in order:
                    if backend not in graphs:
                        continue
                    g, _ = graphs[backend]
                    g.replay()
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    g.replay()
                    end.record()
                    end.synchronize()
                    stats[backend]["timed_us"].append(1000 * start.elapsed_time(end) / reps)
            for metrics in stats.values():
                if "timed_us" in metrics:
                    metrics["median_us"] = median(metrics["timed_us"])
            summary["shapes"].append(dict(m=m, n=w.shape[0], k=w.shape[1], backends=stats))
            print(f"M={m}: " + " ".join(f"{b}={v['median_us']:.1f}us" if "median_us" in v else f"{b}=unavailable"
                                       for b, v in stats.items()), flush=True)
    finally:
        pref(original)
    return summary


def main():
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--reps", type=int, default=12)
    parser.add_argument("--rounds", type=int, default=9)
    args = parser.parse_args()
    if min(args.reps, args.rounds) < 1 or args.gpu_index < 0:
        parser.error("expected positive repeats and a valid GPU index")
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    gpu = gpu_info(args.gpu_index, "rtx5090")
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu["uuid"]
    with gpu_lease(gpu["uuid"]):
        require_idle(gpu["uuid"], 512)
        result = probe(args.target, gpu, args.reps, args.rounds)
    write_json(args.out, result)


if __name__ == "__main__":
    main()
