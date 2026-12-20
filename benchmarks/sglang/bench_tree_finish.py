"""Compare GDN tree launches on a Jetson Thor, including exact graph-replay checks.

    python benchmarks/sglang/bench_tree_finish.py --out /tmp/finish.json

CUDA events cover preparation, inverse and finish. The default varies the finish launch.
Use --compare-inverse to hold the selected finish fixed and change the inverse.
The reported unit is microseconds per layer, with no server, model weights or HTTP.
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

KEYS, VALUES, DIM = 16, 48, 128
LAYERS, CHANGES, SAMPLES, REPLAYS = 8, 8, 15, 8


def compiler_info():
    """Triton may use a different assembler from the one on PATH."""
    import triton

    major, minor = torch.cuda.get_device_capability()
    info = dict(sm=major * 10 + minor, cuda=torch.version.cuda, triton=triton.__version__, ptxas=None)
    try:
        from triton.backends.nvidia.compiler import get_ptxas_version
    except ImportError:
        return info
    info["ptxas"] = get_ptxas_version(info["sm"]).strip().splitlines()[-1]
    return info


def make_inputs(rng, batch, nodes, layer):
    from ax_engine_sglang.ax_btree import tree_arrays

    def rand(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, dtype=dtype, device="cuda")

    pool = rand(9, VALUES, DIM, DIM, dtype=torch.float32).mul_(0.1)
    slots = torch.randperm(8, device="cuda", dtype=torch.int32)[:batch] + 1
    parents = torch.tensor([[-1] + [rng.randrange(j) for j in range(1, nodes)] for _ in range(batch)],
                           device="cuda")
    if layer % 3 == 1:
        parents[:] = torch.arange(-1, nodes - 1, device="cuda")
    elif layer % 3 == 2:
        parents[:, 1:] = 0
    ancestors = tree_arrays(parents)[0]
    y = rand(batch * nodes, (2 * KEYS + VALUES) * DIM)
    a, b = (rand(batch * nodes, VALUES) for _ in range(2))
    decay, bias = (rand(VALUES, dtype=torch.float32) for _ in range(2))
    return y, a, b, decay, bias, pool, slots, ancestors, -decay.exp()


def verify_layer(inputs, launch):
    from ax_engine_sglang import ax_btree_kernels, tree_kernels

    y, a, b, decay, bias, pool, slots, ancestors, neg_exp = inputs
    batch, nodes = ancestors.shape[:2]
    keys = torch.empty(batch * VALUES, nodes, DIM, device="cuda", dtype=torch.float32)
    aux = (keys, torch.empty_like(keys), torch.empty(keys.shape[:2], device="cuda", dtype=torch.float32))
    common = (y, a, b, decay, bias, pool[0].transpose(-1, -2))
    shape = (KEYS, VALUES, DIM, DIM)
    kwargs = dict(aux=aux, neg_exp_A=neg_exp, state_indices=slots, state_slot_stride=pool.stride(0))
    if batch == 1:
        out = tree_kernels.tree_gdn_split(*common, ancestors[0], *shape, **kwargs, **launch)
    else:
        out = ax_btree_kernels.tree_gdn(*common, ancestors, batch, *shape, **kwargs, **launch)
    return (out, *aux)


def verify_with_inverse(inputs, launch):
    """Retain the actual intermediate at capture without adding GPU copies."""
    from unittest.mock import patch
    import fc1_block_inverse

    invert = fc1_block_inverse.invert_blocks
    matrices = []

    def record(matrix, nodes, *, direct_rows):
        if direct_rows != launch.get("direct_rows", False):
            raise ValueError("GDN did not dispatch the requested inverse")
        invert(matrix, nodes, direct_rows=direct_rows)
        matrices.append(matrix)

    # Both production callers import invert_blocks inside their launch.
    # The hook lives only in this single-threaded benchmark during capture.
    with patch.object(fc1_block_inverse, "invert_blocks", record):
        result = verify_layer(inputs, launch)
    matrix, = matrices
    return (*result, matrix)


def time_graph(graph):
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(REPLAYS):
        graph.replay()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) * 1000 / (LAYERS * REPLAYS)


def check_inverse(batch, nodes):
    """Compare every bit of the in-place FP32 matrices after changing graph inputs."""
    from fc1_block_inverse import invert_blocks

    original = torch.empty(batch * VALUES, nodes, nodes, device="cuda", dtype=torch.float32)
    candidate = torch.empty_like(original)

    def run():
        invert_blocks(original, nodes)
        invert_blocks(candidate, nodes, direct_rows=True)

    original.zero_()
    candidate.zero_()
    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        run()
    for trial in range(CHANGES):
        original.normal_(std=0.125).tril_(-1)
        if trial % 2:
            original.masked_fill_(torch.rand_like(original) < 0.6, 0.0)
        if trial == 0:
            for offset in range(0, nodes, 16):
                original[:, offset + 2, offset] = -0.0
                original[:, offset + 3, offset + 1] = -2.0 ** -149
                original[:, offset + 4, offset + 2] = 2.0 ** -149
        if trial == 1:
            original.zero_().neg_()
        candidate.copy_(original)
        graph.replay()
        if not torch.isfinite(original).all():
            raise ValueError(f"non-finite inverse reference {batch=} {nodes=} {trial=}")
        if not torch.equal(original.view(torch.uint8), candidate.view(torch.uint8)):
            count = (original.view(torch.int32) != candidate.view(torch.int32)).sum().item()
            raise ValueError(f"unequal inverse bits {batch=} {nodes=} {trial=} {count=}")
    return CHANGES * original.numel()


@torch.inference_mode()
def measure(seed, batch, nodes, *, compare_inverse=False):
    from ax_engine_sglang.ax_gdn_verify_tiles import tree_finish_launch

    rng = random.Random(seed)
    torch.manual_seed(seed)
    inputs = [make_inputs(rng, batch, nodes, layer) for layer in range(LAYERS)]
    y, _, _, _, _, pool, *_ = inputs[0]
    q = y[:, :KEYS * DIM].view(1, -1, KEYS, DIM)
    v = y[:, 2 * KEYS * DIM:].view(1, -1, VALUES, DIM)
    selected = tree_finish_launch(torch.cuda.get_device_capability(), nodes, q, v, pool, torch)
    if not selected:
        raise RuntimeError(f"No tuned launch for batch={batch}, nodes={nodes} on this device")
    if compare_inverse:
        launches = {"reference": selected, "direct": dict(selected, direct_rows=True)}
        words = check_inverse(batch, nodes)
    else:
        launches = {"stock": {}, "bv64": {"BV": 64, "finish_warps": 4}, "bv128": {"BV": 128, "finish_warps": 4}}
    baseline, *variants = launches
    capture = verify_with_inverse if compare_inverse else verify_layer
    graphs, results = {}, {}
    for name, config in launches.items():
        verify_layer(inputs[0], config)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            results[name] = [capture(row, config) for row in inputs]
        graphs[name] = graph

    for change in range(CHANGES + 1):
        if change:
            for y, a, b, _, _, pool, slots, *_ in inputs:
                for tensor in (y, a, b, pool):
                    tensor.normal_()
                if compare_inverse and change == 1:
                    # Large positive activations force some negative decays to underflow.
                    a[:, ::2] = 1000
                slots.copy_(torch.randperm(8, device="cuda", dtype=slots.dtype)[:batch] + 1)
                if change % 2 and batch > 1:
                    slots[-1] = -1
        for graph in graphs.values():
            graph.replay()
        for layer, reference in enumerate(results[baseline]):
            for field, want in enumerate(reference):
                if not torch.isfinite(want).all():
                    raise ValueError(f"non-finite reference {batch=} {nodes=} {change=} {layer=} {field=}")
                for name in variants:
                    got = results[name][layer][field]
                    if not torch.equal(want.view(torch.uint8), got.view(torch.uint8)):
                        raise ValueError(f"unequal bits {batch=} {nodes=} {name=} {change=} {layer=} {field=}")

    # Finish verification with a full batch. Let clocks recover from the
    # synchronized bit comparisons before taking any event samples.
    for _ in range(32):
        for graph in graphs.values():
            graph.replay()
    samples = {name: [] for name in graphs}
    order = list(graphs)
    for _ in range(SAMPLES):
        rng.shuffle(order)
        for name in order:
            samples[name].append(time_graph(graphs[name]))
    result = dict(batch=batch, nodes=nodes, seed=seed, selected=selected, checks=LAYERS * (CHANGES + 1),
                  median_us={name: round(statistics.median(x), 3) for name, x in samples.items()}, samples_us=samples)
    if compare_inverse:
        result["inverse_words"] = words
        result["pipeline_inverse_words"] = (CHANGES + 1) * sum(row[-1].numel() for row in results[baseline])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compare-inverse", action="store_true", help="Compare direct row loads at fixed finish tiles")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for nodes in (16, 32):
            for batch in range(1, 9):
                result = measure(args.seed + batch + nodes, batch, nodes, compare_inverse=args.compare_inverse)
                rows.append(result)
                print(nodes, batch, result["median_us"], flush=True)
    data = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, compiler=compiler_info(),
                layers=LAYERS, replays=REPLAYS, samples=SAMPLES, results=rows)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
