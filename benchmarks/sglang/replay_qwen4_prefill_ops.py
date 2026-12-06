"""Replay Qwen4 layer-zero captures in a fresh CUDA process without the model."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


def fingerprint(tensor):
    import torch

    x = tensor.detach().contiguous().cpu()
    return sha256(x.view(torch.uint8).numpy().tobytes()).hexdigest()


def difference(x, ref):
    import torch

    if x.shape != ref.shape or x.dtype != ref.dtype or not torch.isfinite(x).all() or not torch.isfinite(ref).all():
        raise ValueError("expected finite tensors with matching shapes and dtypes")
    actual, expected = fingerprint(x), fingerprint(ref)
    return {"sha256": actual, "exact": actual == expected,
            "different": int(torch.count_nonzero(x != ref)), "elements": x.numel(),
            "max_abs": float((x.float() - ref.float()).abs().max())}


def replay_shape(op, solo, real, expected_solo, expected_group, *, detail=False):
    import torch

    if not difference(real[:len(solo)], solo)["exact"]:
        raise ValueError("first grouped rows do not match the singleton input")
    inputs = {
        "solo": solo,
        "real": real,
        "clone": real.clone(),
        "zeros": torch.cat((solo, torch.zeros_like(real[len(solo):]))),
        "duplicate": solo.repeat((len(real) + len(solo) - 1) // len(solo), 1)[:len(real)].contiguous(),
        "tail": torch.cat((real[len(solo):], solo)),
    }
    measurements, canary, internals = {}, None, None
    for lane, x in inputs.items():
        offset = len(real) - len(solo) if lane == "tail" else 0
        rows = slice(offset, offset + len(solo))
        y = op(x)
        if detail:
            y, *stages = y
            stage_rows = [stage[rows] for stage in stages]
            if internals is None:
                internals = stage_rows
        a = y[rows]
        if canary is None:
            canary = a
        measurements[lane] = {
            "vs_replay_solo": difference(a, canary),
            "vs_live_solo": difference(a, expected_solo),
            "vs_live_group": difference(a, expected_group),
            "repeat_exact": fingerprint(a) == fingerprint((op(x)[0] if detail else op(x))[rows]),
        }
        if detail:
            measurements[lane]["intermediates_vs_replay_solo"] = [
                difference(stage, ref) for stage, ref in zip(stage_rows, internals, strict=True)
            ]
    return measurements


def read_pair(root, name, grouped_lane):
    import torch

    def load(lane):
        return torch.load(root / f"{name}-{lane}.pt", weights_only=True, map_location="cuda")

    solo, group = load("solo"), load(grouped_lane)
    for capture, size in ((solo, 128), (group, 752)):
        x, y = capture["inputs"], capture["output"]
        if (x.ndim != 2 or y.ndim != 2 or len(x) != size or len(y) != size
                or x.dtype != torch.bfloat16 or y.dtype != torch.bfloat16
                or not x.is_contiguous() or not y.is_contiguous()):
            raise ValueError(f"unexpected {name} tensor layout for {size} rows")
    return solo, group


def replay(root, *, use_invariant=False):
    import torch
    import torch.nn.functional as F

    def no_weight_change(solo, group, keys):
        for name in keys:
            if not difference(solo[name], group[name])["exact"]:
                raise ValueError(f"{name} changed across captures")

    def compare(op, solo, group, **kw):
        return replay_shape(op, solo["inputs"], group["inputs"], solo["output"],
                            group["output"][:128], **kw)

    torch.set_float32_matmul_precision("highest")
    with torch.inference_mode():
        s, g = read_pair(root, "gdn-project", "replace")
        no_weight_change(s, g, ("weight",))
        w = s["weight"]
        if w.shape != (2048, 4096) or w.dtype != torch.bfloat16:
            raise ValueError("unexpected GDN output projection weight")
        gdn = {"native": compare(lambda x: F.linear(x, w), s, g)}
        w_fp32 = w.float()
        gdn["fp32_round_bf16"] = compare(lambda x: F.linear(x.float(), w_fp32).bfloat16(), s, g)
        if use_invariant:
            from sglang.srt.batch_invariant_ops.batch_invariant_ops import mm_batch_invariant

            gdn["sglang_invariant_mm"] = compare(lambda x: mm_batch_invariant(x, w.T), s, g)

        s, g = read_pair(root, "ffn-hc", "replace_project")
        no_weight_change(s, g, ("down", "up"))
        count = s["streams"]
        if count != g["streams"] or s["inputs"].shape[-1] != count * s["output"].shape[-1]:
            raise ValueError("unexpected FFN hyperconnection width")
        down, up, width = s["down"], s["up"], s["output"].shape[-1]

        def decompose(x, linear=F.linear):
            first = linear(x, down)
            reduced = F.silu(first / count)
            second = linear(reduced, up)
            out = (torch.sigmoid(second).unflatten(-1, (count, width))
                   * x.unflatten(-1, (count, width))).mean(dim=-2)
            return out.bfloat16(), first, reduced, second

        ffn = {
            "eager": compare(decompose, s, g, detail=True),
        }
        if use_invariant:
            ffn["sglang_invariant_mm"] = compare(
                lambda x: decompose(x, linear=lambda a, b: mm_batch_invariant(a, b.T)),
                s, g, detail=True)
        return {
            "device": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "gdn_weight_sha256": fingerprint(w),
            "gdn": gdn,
            "ffn_residual_group_vs_solo": difference(g["residual"][:128], s["residual"]),
            "ffn_hc": ffn,
            "ffn_hc_intermediate_order": ["linear_down", "scaled_silu", "linear_up"],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    parser.add_argument("--sglang-invariant-mm", action="store_true",
                        help="also try the pinned SGLang batch-invariant GEMM")
    args = parser.parse_args()
    print(json.dumps(replay(args.captures, use_invariant=args.sglang_invariant_mm), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
