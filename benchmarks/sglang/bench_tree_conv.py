"""Compare one and four nodes per tree convolution block on Jetson Thor.

    python benchmarks/sglang/bench_tree_conv.py --out /tmp/conv.json

Use the projection pitch, state slots and dense windows of the 27B tree
server. CUDA events measure microseconds per layer across eight layers.
"""
import argparse
import json
from pathlib import Path
import random
import statistics

import torch

from bench_tree_finish import CHANGES, LAYERS, REPLAYS, SAMPLES, compiler_info, time_graph

CHANNELS, PITCH, SLOTS = 10240, 16384, 9


@torch.inference_mode()
def measure(seed, batch, nodes):
    from ax_engine_sglang.ax_btree import tree_arrays
    from ax_engine_sglang.ax_btree_kernels import tree_conv
    from ax_engine_sglang.ax_gdn_verify_tiles import tree_conv_tile

    rng = random.Random(seed)
    torch.manual_seed(seed)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    def new_slots():
        return torch.randperm(SLOTS - 1, device="cuda", dtype=torch.int32)[:batch] + 1

    def paths():
        parents = [[-1] + [rng.randrange(i) for i in range(1, nodes)] for _ in range(batch)]
        return tree_arrays(torch.tensor(parents, device="cuda"))[-1].int()

    slots, dst = new_slots(), new_slots()
    indices = paths()
    inputs = [(rand(batch, nodes, PITCH)[:, :, :CHANNELS].transpose(1, 2),
               rand(SLOTS, CHANNELS, 3), rand(CHANNELS, 4)) for _ in range(LAYERS)]
    initial = rand(SLOTS, nodes, CHANNELS, 3)
    x, state, weight = inputs[0]
    tile = tree_conv_tile(torch.cuda.get_device_capability(), x, state, weight, None, initial, torch)
    if tile != 4:
        raise RuntimeError(f"No tuned tree convolution for batch={batch}, nodes={nodes} on this device")

    def run(row, window, group):
        return tree_conv(*row, None, indices[0] if batch == 1 else indices, slots, dst, window, node_tile=group)

    graphs, outputs, windows = {}, {}, {}
    for name, group in (("stock", 1), ("grouped", tile)):
        buffers = windows[name] = [initial.clone() for _ in inputs]
        run(inputs[0], buffers[0], group)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            outputs[name] = [run(row, window, group) for row, window in zip(inputs, buffers, strict=True)]
        graphs[name] = graph

    for change in range(CHANGES + 1):
        if change:
            slots.copy_(new_slots())
            dst.copy_(new_slots())
            indices.copy_(paths())
            for row in inputs:
                for tensor in row:
                    tensor.normal_()
            if change % 2 and batch > 1:
                slots[-1] = -1
            if change % 4 == 3:
                dst[0] = -1
        for name, graph in graphs.items():
            for window in windows[name]:
                window.copy_(initial)
            graph.replay()
        for field, result in (("output", outputs), ("history", windows)):
            for layer, (a, b) in enumerate(zip(result["stock"], result["grouped"], strict=True)):
                if not torch.equal(a.view(torch.int16), b.view(torch.int16)):
                    raise ValueError(f"unequal bits {field=} {layer=} {change=} {batch=} {nodes=}")

    # Finish with all slots active, then let clocks settle before sampling.
    slots.copy_(new_slots())
    dst.copy_(new_slots())
    for _ in range(1024 // batch):
        for graph in graphs.values():
            graph.replay()
    order = list(graphs)
    samples = {name: [] for name in order}
    for _ in range(SAMPLES):
        rng.shuffle(order)
        for name in order:
            samples[name].append(time_graph(graphs[name]))
    return dict(nodes=nodes, batch=batch, seed=seed, checks=LAYERS * (CHANGES + 1),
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
                row = measure(args.seed + batch + nodes, batch, nodes)
                results.append(row)
                print(nodes, batch, row["median_us"], flush=True)
    data = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, compiler=compiler_info(),
                layers=LAYERS, channels=CHANNELS, pitch=PITCH, samples=SAMPLES, replays=REPLAYS, results=results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
