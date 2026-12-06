"""Repeat Qwen4 layer-zero attention preparation with frozen checkpoint inputs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path


def summarize_runs(comparisons):
    """Report differences within a route, not between numerically different routes."""
    totals = defaultdict(lambda: dict(comparisons=0, exact=0, max_abs=0.0, max_unequal=0))
    for route, metric in comparisons:
        entry = totals[route]
        entry["comparisons"] += 1
        entry["exact"] += int(metric["unequal"] == 0)
        entry["max_abs"] = max(entry["max_abs"], metric["max_abs"])
        entry["max_unequal"] = max(entry["max_unequal"], metric["unequal"])
    return dict(totals)


def receipt_cases(receipts):
    """Use the exact token rows from each traced next-forward comparison."""
    cases = {}
    for path in receipts:
        for line in path.read_text().splitlines():
            record = json.loads(line)
            if (pair := record.get("next_logits_reference")) is not None:
                ids = pair["input_ids"]
                if (len(ids) not in (4, 16) or len(ids) != 4 * len(record["rows"])
                        or any(type(token) is not int or token < 0 for token in ids)):
                    raise ValueError("expected four tokens per request in a C1/C4 verify frame")
                key = f"{path.parent.name}/batch-{len(ids) // 4}"
                if key in cases:
                    raise ValueError(f"duplicate frozen input case {key}")
                cases[key] = ids
    if receipts and not cases:
        raise ValueError("no paired token rows in supplied receipts")
    return cases


def repeat(target, *, reps, seed, cases, graph=False):
    import torch
    from safetensors import safe_open
    from torch.nn import functional as F
    from sglang.kernels.ops.gemm.hc_mix import fused_hc_mix, fused_hc_mix_supported
    from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm import grouped_gemma_rmsnorm
    import sglang
    from qwen4_state_reference import metrics

    cfg = json.loads((target / "config.json").read_text())["text_config"]
    index = json.loads((target / "model.safetensors.index.json").read_text())["weight_map"]
    hs, hc, eps = cfg["hidden_size"], cfg["hc_count"], cfg["rms_norm_eps"]
    prefix = "model.language_model.layers.0.attn_hyper_connection."

    def load(name, selection=None):
        with safe_open(target / index[name], framework="pt", device="cpu") as handle:
            value = handle.get_tensor(name) if selection is None else handle.get_slice(name)[selection]
        return value.cuda()

    with torch.inference_mode():
        norm, down, up = [load(prefix + name) for name in
                          ("hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight")]
        gen = torch.Generator(device="cuda").manual_seed(seed)
        ids = torch.randint(4096, (16,), generator=gen, device="cuda").tolist()
        cases = {"seeded/rows-4": ids[:4], "seeded/rows-16": ids, **cases}
        if down.shape != (cfg["hc_lowrank"], hc * hs) or up.shape != (hc * hs, cfg["hc_lowrank"]):
            raise ValueError("unexpected checkpoint HC projection shape")

        def norm_native(x):
            return grouped_gemma_rmsnorm(x, norm, hs, eps)

        def mix_eager(x):
            gate = F.linear(F.silu(F.linear(x, down) / hc), up).sigmoid().unflatten(-1, (hc, hs))
            return (gate * x.unflatten(-1, (hc, hs))).mean(dim=-2)

        def mix_native(x):
            return fused_hc_mix(x, down, up, hc, hs)

        def capture(run):
            # Each route holds its own graph and output allocation. Warm
            # before capture so the Triton kernels and counters are ready.
            for _ in range(3):
                run()
            torch.cuda.synchronize()
            captured = torch.cuda.CUDAGraph()
            with torch.cuda.graph(captured):
                output = run()

            def replay():
                captured.replay()
                return output

            return replay

        result = {}
        emb_name = "model.language_model.embed_tokens.weight"
        with safe_open(target / index[emb_name], framework="pt", device="cpu") as handle:
            emb = handle.get_slice(emb_name)
            embeddings = {token: emb[token:token + 1] for seq in cases.values() for token in set(seq)}
        for case_name, seq in cases.items():
            x = torch.cat([embeddings[i] for i in seq]).cuda().repeat(1, hc).contiguous()
            frozen_x = x.clone()
            normalized = norm_native(x).clone()
            frozen_norm = normalized.clone()
            if not fused_hc_mix_supported(normalized, down, up):
                raise ValueError("checkpoint shapes do not select native fused HC mix")
            routes = {
                "native_rmsnorm": lambda: norm_native(x),
                "native_fused_mix_only": lambda: mix_native(normalized),
                "native_rmsnorm_and_mix": lambda: mix_native(norm_native(x)),
                "eager_mix_only": lambda: mix_eager(normalized),
                "eager_rmsnorm_and_mix": lambda: mix_eager(norm_native(x)),
            }
            if graph:
                routes = {name: capture(run) for name, run in routes.items()}
            # Warm every route and retain owned copies. No synthetic tolerance.
            refs = {name: run().clone() for name, run in routes.items()}
            torch.cuda.synchronize()
            comparisons = []
            for _ in range(reps):
                for name, run in routes.items():
                    comparisons.append((name, metrics(refs[name], run())))
            if not torch.equal(x, frozen_x) or not torch.equal(normalized, frozen_norm):
                raise RuntimeError("an invocation mutated a frozen input")
            result[case_name] = dict(token_ids=seq, rows=len(seq), routes=summarize_runs(comparisons))
        return dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, sglang=sglang.__version__,
                    seed=seed, execution="cuda_graph" if graph else "eager",
                    repeats_after_warmup=reps, results=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--reps", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--receipt", type=Path, action="append", default=[])
    parser.add_argument("--cuda-graph", action="store_true", help="repeat each frozen route with CUDA graph replay")
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("reps must be positive")
    print(json.dumps(repeat(args.target, reps=args.reps, seed=args.seed, cases=receipt_cases(args.receipt),
                            graph=args.cuda_graph),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
