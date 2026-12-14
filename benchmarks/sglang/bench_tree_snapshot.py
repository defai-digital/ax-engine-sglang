"""Compare in-place GDN snapshot tiles on a Jetson Thor.

    python benchmarks/sglang/bench_tree_snapshot.py --out /tmp/snapshot.json

CUDA events measure a single launch spanning all 48 layers. The validity
checks replay both graphs on the same inputs and compare the entire pool.
"""
import argparse
import json
from pathlib import Path
import random
import statistics
import sys

import torch

PACKAGE = Path(__file__).resolve().parents[2] / "ax-engine-sglang"
sys.path[:0] = [str(PACKAGE), str(PACKAGE / "ax_engine_sglang")]

LAYERS, HEADS, DIM, WIDTH = 48, 48, 128, 16
CHECKS, SAMPLES, REPLAYS = 6, 15, 3


def launch(state, keys, values, gains, ancestors, path, ends, slots, tile):
    import ax_btree_kernels as kernels

    nodes = keys.shape[3]
    if path.shape[0] == 1:
        import fc1_fused

        grid = kernels.snapshot_grid(LAYERS * HEADS, 1, tile)
        fc1_fused.snapshots[grid](
            state, keys[:, 0], values[:, 0], gains[:, 0], ancestors[0], path, ends, slots, slots,
            state, nodes, WIDTH, *state.stride(), *state.stride()[:2], 0, *state.stride()[2:],
            GH=HEADS, BV=tile, num_warps=4)
    else:
        out = state.unsqueeze(2).expand(*state.shape[:2], nodes, *state.shape[2:])
        kernels.snapshots(state, keys, values, gains, ancestors, path, ends, slots, slots,
                          out, HEADS, nodes, value_tile=tile)


@torch.inference_mode()
def measure(seed, batch, nodes):
    from ax_engine_sglang.ax_gdn_verify_tiles import tree_snapshot_tile

    torch.manual_seed(seed)
    rng = random.Random(seed)
    capacity = 1 if batch == 1 else 8
    state = torch.empty(LAYERS, 9, HEADS, DIM, DIM, device="cuda", dtype=torch.float32)
    keys = state.new_empty(LAYERS, capacity, HEADS, nodes, DIM)
    values = torch.empty_like(keys)
    gains = state.new_empty(LAYERS, capacity, HEADS, nodes)
    ancestors = state.new_ones(capacity, nodes, nodes).tril_()
    path = torch.empty(batch, WIDTH, device="cuda", dtype=torch.int32)
    ends = torch.empty(batch, device="cuda", dtype=torch.int32)
    slots = torch.empty_like(ends)
    selected = tree_snapshot_tile(torch.cuda.get_device_capability(), nodes, state, path, torch)
    if selected != 128:
        raise RuntimeError(f"No tuned snapshot for batch={batch}, nodes={nodes} on this device")

    # An all-ancestor chain permits every prefix length up to the path width.
    indices = torch.arange(WIDTH, device="cuda", dtype=path.dtype)
    offsets = torch.arange(batch, device="cuda", dtype=path.dtype)[:, None] * nodes

    def prepare(change):
        for tensor in (state, keys, values, gains):
            tensor.normal_(std=0.1)
        gains.abs_().neg_()
        slots.copy_(torch.randperm(8, device="cuda", dtype=slots.dtype)[:batch] + 1)
        if change == 0:
            lengths = [6, 2, 5, 8, 3, 6, 12, 1][:batch]
        else:
            lengths = [rng.randint(1, WIDTH) for _ in range(batch)]
            lengths[0] = WIDTH if change % 2 else 1
            if batch > 1 and change % 2:
                slots[-1] = -1
        ends.copy_(torch.tensor(lengths, device="cuda", dtype=ends.dtype) - 1)
        path.copy_(torch.where(indices <= ends[:, None], indices + offsets, -1))

    prepare(0)
    args = state, keys, values, gains, ancestors, path, ends, slots
    graphs = {}
    for name, tile in (("stock", 32), ("wide", selected)):
        launch(*args, tile)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            launch(*args, tile)
        graphs[name] = graph

    initial, expected = torch.empty_like(state), torch.empty_like(state)
    for change in reversed(range(CHECKS)):
        prepare(change)
        initial.copy_(state)
        graphs["stock"].replay()
        expected.copy_(state)
        state.copy_(initial)
        graphs["wide"].replay()
        if not torch.equal(state.view(torch.int32), expected.view(torch.int32)):
            raise ValueError(f"unequal state bits {batch=} {nodes=} {change=}")

    # The final input has no padding. Warm up with comparable work at
    # every batch size. A few B1 launches leave Thor's clocks ramping up.
    order = list(graphs)
    samples = {name: [] for name in graphs}
    warmup = 192 // batch
    for _ in range(warmup):
        for graph in graphs.values():
            graph.replay()
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(SAMPLES):
        rng.shuffle(order)
        for name in order:
            state.copy_(initial)
            start.record()
            for _ in range(REPLAYS):
                graphs[name].replay()
            stop.record()
            stop.synchronize()
            samples[name].append(start.elapsed_time(stop) * 1000 / REPLAYS)
    return dict(nodes=nodes, batch=batch, seed=seed, checks=CHECKS, warmup=warmup,
                median_us={name: statistics.median(x) for name, x in samples.items()}, samples_us=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for nodes in (16, 32):
            for batch in range(1, 9):
                row = measure(args.seed + nodes + batch, batch, nodes)
                results.append(row)
                print(nodes, batch, row["median_us"], flush=True)
    data = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, layers=LAYERS, heads=HEADS,
                samples=SAMPLES, replays=REPLAYS, results=results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
