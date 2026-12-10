#!/usr/bin/env python3
"""Measure MiniMax M2.7's real NVFP4 expert weights on an NVIDIA Thor.

Run inside the pinned SGLang container with the local checkpoint mounted.
This is a one-layer CUDA-graph probe, not a serving or quality benchmark.
"""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import json
from pathlib import Path
import random
import statistics
from types import SimpleNamespace
from unittest.mock import patch


@dataclass(frozen=True)
class Variant:
    name: str
    profiles: tuple[int, int] | None = None
    finalize: bool | None = None


def select_variants(stage1, stage2, selection, explicit_pairs):
    yield Variant("stock")
    yield Variant("fallback", (-1, -1))
    yield Variant("finalize_on", (-1, -1), True)
    yield Variant("finalize_off", (-1, -1), False)
    yield from (Variant(f"pair_{a}_{b}", (a, b)) for a, b in explicit_pairs)
    if selection == "staged":
        yield from (Variant(f"g1_{a}", (a, -1)) for a in stage1)
        yield from (Variant(f"g2_{b}", (-1, b)) for b in stage2)


def load_layer(checkpoint, layer_id):
    import torch
    from safetensors import safe_open
    from sglang.srt.layers import moe
    from sglang.srt.layers.moe import MoeRunnerBackend
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.quantization import modelopt_quant

    config = json.loads((checkpoint / "config.json").read_text())
    dims = (config["num_local_experts"], config["hidden_size"],
            config["intermediate_size"], config["num_experts_per_tok"])
    if (config["model_type"], *dims) != ("minimax_m2", 256, 3072, 1536, 8) or (
        config["quantization_config"]["quant_algo"] != "NVFP4"
    ):
        raise ValueError("expected the MiniMax M2.7 256-expert NVFP4 checkpoint")
    experts, hidden, intermediate, top_k = dims
    if not 0 <= layer_id < config["num_hidden_layers"]:
        raise ValueError("layer is outside the checkpoint")
    layer = torch.nn.Module()
    layer.num_local_experts = layer.num_experts = experts
    layer.moe_ep_rank = 0
    layer._mega_moe_nvfp4 = False
    layer.moe_runner_config = MoeRunnerConfig(
        num_experts=experts, num_local_experts=experts, hidden_size=hidden,
        intermediate_size_per_partition=intermediate, top_k=top_k,
    )
    layer.dispatcher = SimpleNamespace(set_quant_config=lambda value: None)
    backend = MoeRunnerBackend.FLASHINFER_CUTLASS
    prefix = f"model.layers.{layer_id}.block_sparse_moe."
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    with (
        patch.object(modelopt_quant, "get_moe_runner_backend", return_value=backend),
        patch.object(moe, "get_moe_runner_backend", return_value=backend),
        torch.device("cuda"),
        torch.no_grad(),
        ExitStack() as files,
    ):
        shards = {}

        def read(name):
            shard = index[name]
            if shard not in shards:
                shards[shard] = files.enter_context(
                    safe_open(str(checkpoint / shard), framework="pt", device="cpu")
                )
            return shards[shard].get_tensor(name)

        qconfig = modelopt_quant.ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True, group_size=16,
            use_per_token_activation=False,
        )
        method = modelopt_quant.ModelOptNvFp4FusedMoEMethod(qconfig)
        method.moe_runner_config = layer.moe_runner_config
        method._moe_runner_backend = backend
        method.create_weights(layer, experts, hidden, intermediate, torch.bfloat16)
        for expert in range(experts):
            for src, dst, half in (("w1", "w13", 0), ("w3", "w13", 1), ("w2", "w2", None)):
                for suffix in ("weight", "weight_scale", "weight_scale_2", "input_scale"):
                    dest = getattr(layer, f"{dst}_{suffix}")[expert]
                    if half is not None:
                        dest = (dest[half * intermediate:(half + 1) * intermediate]
                                if dest.ndim == 2 else dest[half])
                    dest.copy_(read(f"{prefix}experts.{expert}.{src}.{suffix}").reshape_as(dest))
        gate = read(prefix + "gate.weight").to(device="cuda", dtype=torch.float32)
        bias = (read(prefix + "e_score_correction_bias").to(device="cuda", dtype=torch.float32)
                if config["use_routing_bias"] else None)
        method.process_weights_after_loading(layer)
        method.runner = SimpleNamespace(run=lambda dispatch, payload: payload)
        weights = method.apply(layer, None)
    return weights, gate, bias, dims, sorted(shards)


def bench_inputs(gate, bias, rows, route, bank, seed, top_k):
    import torch

    rng = torch.Generator(device="cuda").manual_seed(seed)
    hidden = gate.shape[1]
    batches = []
    with torch.no_grad():
        for _ in range(bank):
            x = torch.randn((rows, hidden), generator=rng, device="cuda")
            if route == "paired":
                # Correlated adjacent rows approximate draft/target tokens sharing a prompt.
                x[1::2] = x[::2][:rows // 2] * 0.8 + x[1::2] * 0.6
            x = x.to(torch.bfloat16)
            scores = torch.sigmoid(x.float() @ gate.T)
            if route == "disjoint":
                ids = torch.randperm(gate.shape[0], device="cuda", generator=rng)[:rows * top_k]
                ids = ids.reshape(rows, top_k)
            else:
                ids = (scores + bias if bias is not None else scores).topk(top_k).indices
            selected = scores.gather(1, ids)
            batches.append((x, ids.to(torch.int32), selected / selected.sum(1, keepdim=True)))
    return batches


def cutlass_forward(quant, tune_max_tokens, stock_finalize):
    import torch
    from flashinfer.fused_moe import cutlass_fused_moe

    w13 = quant.w13_weight.view(torch.int64)
    w2 = quant.w2_weight.view(torch.int64)
    scales = [v.view(torch.int32) if i in (1, 4) else v for i, v in enumerate(quant.quant_scales)]

    def forward(batch, variant):
        x, ids, scores = batch
        return cutlass_fused_moe(
            input=x, token_selected_experts=ids, token_final_scales=scores,
            fc1_expert_weights=w13, fc2_expert_weights=w2, output_dtype=torch.bfloat16,
            quant_scales=scales, swiglu_alpha=quant.swiglu_alpha, swiglu_beta=quant.swiglu_beta,
            swiglu_limit=quant.swiglu_limit, tune_max_num_tokens=tune_max_tokens,
            use_fused_finalize=stock_finalize if variant.finalize is None else variant.finalize,
            profile_ids=None if variant.profiles is None else list(variant.profiles),
        )[0]

    return forward


def native_tactics(quant, batches, stock_finalize):
    import torch
    from flashinfer.fused_moe.core import ActivationType, get_cutlass_fused_moe_module
    from flashinfer.utils import device_support_pdl

    x, ids, _ = batches[0]
    runner = get_cutlass_fused_moe_module("110").MoERunner(
        x_dtype=x.dtype, weight_dtype=torch.int64, output_dtype=torch.bfloat16, top_k=ids.size(1),
        tp_size=1, tp_rank=0, ep_size=1, ep_rank=0, cluster_size=1, cluster_rank=0,
        enable_alltoall=False, use_deepseek_fp8_block_scale=False, use_w4_group_scaling=False,
        use_mxfp8_act_scaling=False, min_latency_mode=False, enable_pdl=device_support_pdl(x.device),
        activation_type=ActivationType.Swiglu, use_packed_weights=False,
        use_fused_finalize=stock_finalize, use_wfp4afp8_humming=False,
    )
    valid = []
    for stage in (1, 2):
        runner.gemm_idx_for_tuning = stage
        valid.append(runner.get_valid_tactics([x, quant.w13_weight, None, quant.w2_weight, None], None))
    return valid


def prepare_graph(forward, batches, variant):
    import torch

    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        expected = [forward(batch, variant) for batch in batches]
    torch.cuda.current_stream().wait_stream(warm)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = [forward(batch, variant) for batch in batches]
    graph.replay()
    eager_equal = all(torch.equal(out, ref) for out, ref in zip(outputs, expected))
    # Change all three inputs of one captured call. Restore them before timing.
    saved = tuple(tensor.clone() for tensor in batches[0])
    for tensor, replacement in zip(batches[0], batches[1]):
        tensor.copy_(replacement)
    changed = forward(batches[0], variant)
    graph.replay()
    changed_equal = torch.equal(outputs[0], changed)
    for tensor, value in zip(batches[0], saved):
        tensor.copy_(value)
    graph.replay()
    torch.cuda.synchronize()
    return graph, outputs, eager_equal, changed_equal


def measure(graph, calls, replays):
    import torch

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / (calls * replays)


def compare(outputs, reference):
    import torch

    finite = all(bool(torch.isfinite(out).all()) for out in outputs)
    max_abs = max((out.float() - ref.float()).abs().max().item()
                  for out, ref in zip(outputs, reference))
    rel_l2 = max((out.float() - ref.float()).norm().item() / max(ref.float().norm().item(), 1e-12)
                 for out, ref in zip(outputs, reference))
    return {"finite": finite, "bitwise_stock": all(torch.equal(o, r) for o, r in zip(outputs, reference)),
            "max_abs_stock": max_abs if finite else None, "max_rel_l2_stock": rel_l2 if finite else None}


def parse_pair(value):
    try:
        a, b = (int(x) for x in value.split(","))
        if min(a, b) >= -1:
            return a, b
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("profile pairs must be GEMM1,GEMM2 with -1 for fallback")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=1)
    parser.add_argument("--rows", type=int, nargs="+", choices=range(1, 9), default=[1, 2, 4, 8])
    parser.add_argument("--routes", choices=("paired", "independent", "disjoint"),
                        nargs="+", default=["paired", "independent"])
    parser.add_argument("--selection", choices=("controls", "staged"), default="controls")
    parser.add_argument("--pair", type=parse_pair, action="append", default=[])
    parser.add_argument("--bank", type=int, default=16)
    parser.add_argument("--replays", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--warm-ms", type=int, default=700)
    parser.add_argument("--seed", type=int, default=2718)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.bank < 2 or args.replays < 1 or args.rounds < 2 or args.warm_ms < 200:
        parser.error("need at least two input batches and rounds, one replay, and 200 ms of warmup")

    import flashinfer
    import torch
    from sglang.srt.environ import envs

    if torch.cuda.get_device_capability() != (11, 0):
        parser.error("this probe targets SM110")
    quant, gate, bias, dims, shards = load_layer(args.checkpoint, args.layer)
    finalize = envs.SGLANG_FLASHINFER_MOE_FUSED_FINALIZE.get()
    forward = cutlass_forward(quant, 512, finalize)
    sample = bench_inputs(gate, bias, 2, "independent", 2, args.seed, dims[-1])
    stage1, stage2 = native_tactics(quant, sample, finalize)
    for a, b in args.pair:
        if (a != -1 and a not in stage1) or (b != -1 and b not in stage2):
            parser.error(f"invalid profile pair {(a, b)}")
    variants = list(select_variants(stage1, stage2, args.selection, args.pair))
    response = {
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "flashinfer": flashinfer.__version__, "layer": args.layer, "shards": shards,
        "dims_experts_hidden_intermediate_topk": dims, "stock_fused_finalize": finalize,
        "stage1_profiles": stage1, "stage2_profiles": stage2,
        "seed": args.seed, "bank": args.bank, "rounds": args.rounds, "replays": args.replays,
        "warm_ms": args.warm_ms,
        "cases": [],
    }
    print({k: v for k, v in response.items() if k != "cases"}, flush=True)
    for rows in args.rows:
        for route in args.routes:
            batches = bench_inputs(gate, bias, rows, route, args.bank, args.seed, dims[-1])
            results = []
            case = {"rows": rows, "route": route, "results": results,
                    "active_experts": [ids.unique().numel() for _, ids, _ in batches]}
            graphs = []
            for variant in variants:
                graph, outputs, eager_equal, changed_equal = prepare_graph(forward, batches, variant)
                if not graphs:
                    reference = [out.clone() for out in outputs]
                graphs.append((graph, outputs))
                stats = compare(outputs, reference)
                results.append({"variant": variant.name, "profile_ids": variant.profiles,
                                "fused_finalize": finalize if variant.finalize is None else variant.finalize,
                                "eager_graph_bitwise": eager_equal, "changed_graph_bitwise": changed_equal,
                                **stats, "cuda_us": []})
            warm_us = 0.0
            while warm_us < args.warm_ms * 1000:
                warm_us += measure(graphs[0][0], args.bank, args.replays) * args.bank * args.replays
            order = list(range(len(graphs)))
            schedule = random.Random(args.seed + 31 * rows + len(response["cases"]))
            for round_id in range(args.rounds):
                if round_id % 2 == 0:
                    schedule.shuffle(order)
                for idx in (order if round_id % 2 == 0 else reversed(order)):
                    results[idx]["cuda_us"].append(measure(graphs[idx][0], args.bank, args.replays))
            for result in results:
                result["median_cuda_us"] = statistics.median(result["cuda_us"])
            response["cases"].append(case)
            args.out.write_text(json.dumps(response, indent=2, allow_nan=False) + "\n")
            print(f"{rows} rows, {route}: " + ", ".join(
                f"{r['variant']} {r['median_cuda_us']:.1f} us" for r in sorted(
                    results, key=lambda r: r["median_cuda_us"])[:6]), flush=True)
            del graphs, graph, outputs, reference


if __name__ == "__main__":
    main()
