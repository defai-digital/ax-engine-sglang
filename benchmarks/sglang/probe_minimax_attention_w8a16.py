#!/usr/bin/env python3
"""Compare BF16 and Marlin W8A16 on MiniMax M2.7 attention projections.

Run on Thor inside the pinned SGLang image with the checkpoint mounted.
The model's expert weights and BF16 KV cache are outside this kernel probe.
"""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import random
import statistics
import sys

from probe_minimax_nvfp4_moe import measure

checkout_module = Path(__file__).resolve().parents[2] / "ax-engine-sglang"
if checkout_module.is_dir():
    sys.path.insert(0, str(checkout_module))
from ax_engine_sglang.ax_minimax_attention_w8a16 import apply_attention_weight, pack_attention_weight


def read_projections(checkpoint, layer_ids):
    from safetensors import safe_open
    import torch

    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    files = {}
    with ExitStack() as stack:
        def read_weight(name):
            shard = index[name]
            if shard not in files:
                files[shard] = stack.enter_context(
                    safe_open(str(checkpoint / shard), framework="pt", device="cpu")
                )
            return files[shard].get_tensor(name)

        layers = []
        for layer_id in layer_ids:
            prefix = f"model.layers.{layer_id}.self_attn."
            # The NVIDIA checkpoint stores these in FP32. The timed SGLang
            # profile loads the projections in BF16, which is the reference here.
            qkv = torch.cat([read_weight(f"{prefix}{key}_proj.weight") for key in "qkv"])
            output = read_weight(f"{prefix}o_proj.weight")
            if qkv.shape != (8192, 3072) or output.shape != (3072, 6144):
                raise ValueError("expected MiniMax M2.7 TP1 attention projection shapes")
            layers.append((qkv.to("cuda", torch.bfloat16), output.to("cuda", torch.bfloat16)))
    return layers


def make_graph(forward, operands):
    import torch

    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        expected = [forward(pair) for pair in operands]
    torch.cuda.current_stream().wait_stream(warm)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = [forward(pair) for pair in operands]
    graph.replay()
    torch.cuda.synchronize()
    return graph, actual, all(torch.equal(x, y) for x, y in zip(expected, actual))


def run(args):
    import torch
    from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
    from sglang.srt.layers.quantization.utils import get_scalar_types

    if torch.cuda.get_device_capability() != (11, 0):
        raise ValueError("this probe targets Jetson Thor SM110")
    layers = read_projections(args.checkpoint, args.layers)
    _, scalar_types = get_scalar_types()
    workspace = marlin_make_workspace(torch.device("cuda"))
    groups = (-1, 64, 128)
    output = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "layers": args.layers,
              "seed": args.seed, "warmup_ms": 700, "rounds": 6, "replays_per_round": 80, "cases": {}}
    for weight_index, family in enumerate(("qkv", "o")):
        weights = [layer[weight_index] for layer in layers]
        packed = {group: [pack_attention_weight(w, group) for w in weights] for group in groups}
        for rows in args.rows:
            generator = torch.Generator(device="cuda").manual_seed(args.seed + rows)
            xs = [torch.randn((rows, w.shape[1]), device="cuda", dtype=torch.bfloat16,
                              generator=generator) for w in weights]
            operands = list(enumerate(xs))
            functions = {"bf16": lambda batch: torch.nn.functional.linear(batch[1], weights[batch[0]])}

            def w8_forward(batch, group):
                index, x = batch
                return apply_attention_weight(x, packed[group][index], workspace, scalar_types.uint8b128)

            functions.update({str(group): lambda batch, g=group: w8_forward(batch, g) for group in groups})
            graphs = {key: make_graph(f, operands) for key, f in functions.items()}
            reference = graphs["bf16"][1]
            result = {}
            for key, (_, ys, equal) in graphs.items():
                pairs = [(y.float() - ref.float(), ref.float()) for y, ref in zip(ys, reference)]
                if not all(bool(torch.isfinite(d).all()) for d, _ in pairs):
                    raise RuntimeError(f"non-finite result for {family}, {rows} rows, {key}")
                result[key] = {
                    "absolute_error_max": max(d.abs().max().item() for d, _ in pairs),
                    "rel_l2_max": max(d.norm().item() / ref.norm().item() for d, ref in pairs),
                    "graph_bitwise_eager": equal, "time_us": [],
                }
            warm_us = 0.0
            while warm_us < output["warmup_ms"] * 1000:
                warm_us += measure(graphs["bf16"][0], len(xs), 80) * 80 * len(xs)
            order = list(graphs)
            schedule = random.Random(rows)
            for round_id in range(output["rounds"]):
                if round_id % 2 == 0:
                    schedule.shuffle(order)
                for key in order if round_id % 2 == 0 else reversed(order):
                    result[key]["time_us"].append(measure(graphs[key][0], len(xs), 80))
            for record in result.values():
                record["median_us"] = statistics.median(record["time_us"])
            output["cases"][f"{family}-{rows}"] = result
            args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
            print(family, rows, [(k, round(v["median_us"], 2), round(v["rel_l2_max"] * 100, 2))
                                 for k, v in result.items()], flush=True)
            del graphs, reference


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layers", type=int, nargs="+", default=(1, 11, 23, 34, 47, 59))
    parser.add_argument("--rows", type=int, nargs="+", default=(1, 2, 4, 8))
    parser.add_argument("--seed", type=int, default=2718)
    with torch.inference_mode():
        run(parser.parse_args())


if __name__ == "__main__":
    main()
