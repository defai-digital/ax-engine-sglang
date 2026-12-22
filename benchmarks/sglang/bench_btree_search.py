"""Check and time both DFlash2 batched search graphs on Jetson Thor.

Run with PYTHONPATH=ax-engine-sglang. Optionally replay all the lattices
from a diagnostic AX_LATTICE_TRACE file. Timing uses synthetic inputs.
"""
import argparse
import json
from pathlib import Path
import random
from statistics import median

import torch

from ax_engine_sglang.ax_btree import build_trees, can_fuse_search, lattice_logc_batched
from bench_tree_finish import compiler_info
from simulate_lattice_tree import decode_lattice


def trace_inputs(path):
    if path is None:
        return ()
    with path.open() as f:
        rows = [decode_lattice(json.loads(line)) for line in f]
    if not rows or any(row is None or (row.positions, row.top_k) != (15, 16) for row in rows):
        raise ValueError("expected a complete 15-position top-16 trace")
    return tuple(torch.tensor([getattr(row, field) for row in rows], device="cuda")
                 for field in ("cand", "lat", "tail"))


@torch.inference_mode()
def measure(nodes, batch, seed, trace, ranked=False):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    cand = torch.empty(batch, 15, 16, dtype=torch.long, device="cuda")
    lat = torch.empty(batch, 15, 16, 16, device="cuda")
    tail = torch.empty(batch, 15, device="cuda")
    root = torch.arange(batch, device="cuda")
    cand.zero_()
    lat.zero_()
    tail.zero_()

    def search(fused):
        c0, logc = lattice_logc_batched(lat, tail, temp=1.55)
        if fused and not can_fuse_search(cand, c0, logc, root, nodes, False, None, 99,
                                         torch.cuda.get_device_capability()):
            raise RuntimeError("the fused beam search requires a supported SM110 layout")
        return build_trees(cand, c0, logc, root, nodes, with_rank=ranked, fused=fused)

    graphs, outputs = {}, {}
    for name in ("torch", "fused"):
        search(name == "fused")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            outputs[name] = search(name == "fused")
        graphs[name] = graph

    def check():
        for graph in graphs.values():
            graph.replay()
        for left, right in zip(outputs["torch"], outputs["fused"], strict=True):
            torch.testing.assert_close(left, right, rtol=0, atol=0)

    if trace:
        for start in range(0, len(trace[0]), batch):
            count = min(batch, len(trace[0]) - start)
            for buf, data in zip((cand, lat, tail), trace, strict=True):
                buf[:count].copy_(data[start:start + count])
            check()
    for step in range(40):
        lat.normal_(std=1 + step % 6)
        tail.normal_()
        cand.random_(0, 248000)
        root.random_(0, 248000)
        if step == 0:
            lat.zero_()
        elif step == 1:
            lat[:, :, :, 1:] = float("-inf")
        elif step == 2:
            lat.round_()
        elif step == 3:
            lat.fill_(float("-inf"))
        check()
    for _ in range(50):
        for graph in graphs.values():
            graph.replay()
    samples = {name: [] for name in graphs}
    order = list(graphs)
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(12):
        rng.shuffle(order)
        for name in order:
            start.record()
            for _ in range(25):
                graphs[name].replay()
            stop.record()
            stop.synchronize()
            samples[name].append(start.elapsed_time(stop) * 1000 / 25)
    return dict(nodes=nodes, batch=batch, seed=seed, ranked=ranked, synthetic_checks=40,
                median_us={k: median(v) for k, v in samples.items()}, samples_us=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = []
    with torch.cuda.stream(torch.cuda.Stream()):
        trace = trace_inputs(args.trace)
        for nodes in (16, 32):
            for batch in range(1, 9):
                row = measure(nodes, batch, args.seed + nodes + batch, trace, ranked=(batch % 2 == 1))
                results.append(row)
                print(nodes, batch, row["median_us"], flush=True)
    data = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, compiler=compiler_info(),
                trace_rows=len(trace[0]) if trace else 0, samples=12, replays=25, results=results)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
