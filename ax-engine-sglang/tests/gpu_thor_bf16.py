"""Compare the installed Thor tile override with the original kernel on one GPU.

Run in a fresh process on the pinned Thor image. No checkpoints or server
are required. Test Qwen4 by default or pass --tendem for the 27B tree.
Both cover every supported M, including graph padding.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re

os.environ["SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM"] = "0"
os.environ["SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT"] = "0"

import sglang
from sglang.srt.batch_invariant_ops import batch_invariant_ops as ops
import torch
import triton

from ax_engine_sglang import ax_thor_bf16 as mm
from ax_engine_sglang.compat import QWEN4_DAY0_SGLANG, TENDEM_BF16_SGLANG, installation, patch_attribute


QWEN4 = [(256, 8192), (256, 2048), (512, 2048), (640, 2048),
         (1024, 2048), (2048, 512), (2048, 2048), (2048, 4096),
         (2048, 6144), (8192, 256)]
TENDEM = [(96, 5120, 256), (256, 5120, 128), (1280, 5120, 64)]
BF16 = torch.bfloat16
STOCK = (128, 128, 8)


class LaunchTrace:
    """Record the grid kernel's actual launch configuration, including fallback."""

    def __init__(self, kernel):
        self.kernel = kernel
        self.last = None
        self.counts = Counter()
        self.instructions = {}

    def __getitem__(self, grid):
        run = self.kernel[grid]

        def launch(*args, **kwargs):
            compiled = run(*args, **kwargs)
            tile = kwargs["BLOCK_SIZE_M"], kwargs["BLOCK_SIZE_N"], kwargs["num_warps"]
            self.last = tile
            self.counts[tile] += 1
            if tile not in self.instructions:
                self.instructions[tile] = sorted(set(re.findall(
                    r"\b(?:mma\.sync\.aligned|tcgen05\.mma|wgmma\.mma_async)\.[\w.]+", compiled.asm["ptx"])))
            return compiled

        return launch


def populate(x, weight, case):
    x.normal_()
    weight.normal_()
    if case == "range":
        x[:, ::4] *= 4096
        x[:, 1::4] *= 1e-5
        weight[:, ::3] *= 0.0002
        weight[1::2] *= 256
    elif case == "cancellation":
        x[:, ::2] *= 65536
        x[:, 1::2] = x[:, ::2]
        weight[1::2] = -weight[::2]
        weight[-1] *= 1.0078125
    elif case == "nonfinite":
        x[:, ::8] = -0.
        x[:, 1::7] = torch.finfo(BF16).tiny / 2
        weight[3, :4] = float("inf")
        weight[7, 4:8] = -float("inf")
        weight[8, 8:12] = float("nan")
    elif case == "padding":
        x[(len(x) + 1) // 2:] = float("nan")
        if len(x) > 1:
            x[-1].copy_(x[0])


def check_shape(m, n, k, original, trace, expected):
    offset = 8 if m % 2 else 16
    x = torch.empty((m + 2) * k + offset, device="cuda", dtype=BF16)[offset:].view(m + 2, k)
    x[0].fill_(float("nan"))
    x[-1].fill_(float("inf"))
    x = x[1:-1]
    w = torch.empty(n * k + offset, device="cuda", dtype=BF16)[offset:].view(n, k).t()
    words = 0

    def compare(ref, got):
        nonlocal words
        if not torch.equal(ref.view(torch.int16), got.view(torch.int16)):
            raise AssertionError(f"BF16 mismatch for {m}x{n}x{k}, {case}")
        words += ref.numel()

    def pair():
        ref = original(x, w, BF16)
        if trace.last != STOCK:
            raise AssertionError(f"Unexpected control kernel {trace.last}")
        trace.last = None
        got = torch.mm(x, w)
        if trace.last != expected:
            raise AssertionError(f"Expected {expected} for {m}x{n}x{k}")
        return ref, got

    case = "warmup"
    populate(x, w, case)
    compare(*pair())
    graph = torch.cuda.CUDAGraph()
    graph.capture_begin()
    try:
        baseline, tiled = pair()
    finally:
        graph.capture_end()
    for case in ("random", "range", "cancellation", "nonfinite", "padding"):
        populate(x, w, case)
        ref, got = pair()
        compare(ref, got)
        for _ in range(2):
            baseline.zero_()
            tiled.fill_(float("inf"))
            graph.replay()
            compare(ref, baseline)
            compare(ref, tiled)
        if case == "padding":
            single = original(x[:1], w, BF16)
            compare(single, tiled[:1])
            compare(single, tiled[-1:])
    if m in (1, 16, 32, 64, 128, 256):
        case = "layout fallback"
        for pad, off in ((0, 1), (8, 0)):
            def matrix(rows):
                storage = torch.randn(rows * (k + pad) + off, device="cuda", dtype=BF16)
                return storage[off:].view(rows, k + pad)[:, :k]

            a, b = matrix(m), matrix(n).t()
            ref = original(a, b, BF16)
            trace.last = None
            compare(ref, torch.mm(a, b))
            if trace.last != STOCK:
                raise AssertionError(f"Unexpected tile {trace.last} on offset {off}, padding {pad}")
    return words


def check_transitions(n, k, limit, original, trace, tiles):
    """Replay different live prefixes with both stock and tiled launches in one graph."""
    x = torch.empty(limit + 1, k, dtype=BF16, device="cuda")
    w = torch.randn(n, k, dtype=BF16, device="cuda").t()
    bias = torch.randn(n, dtype=BF16, device="cuda")
    offset = torch.empty(limit * k + 1, dtype=BF16, device="cuda")[1:].view(limit, k)
    padded = torch.empty(limit, k + 8, dtype=BF16, device="cuda")[:, :k]
    cases = [
        (x, BF16, None, STOCK),
        (x[:limit], BF16, None, tiles(limit, n, k)),
        (offset, BF16, None, STOCK),
        (padded, BF16, None, STOCK),
        (x[:limit], BF16, bias, STOCK),
        (x[:limit], torch.float32, None, STOCK),
        (x[:1], BF16, None, tiles(1, n, k)),
    ]

    def update(live):
        x[:live].normal_()
        x[live:].fill_(float("nan"))
        offset.copy_(x[:limit])
        padded.copy_(x[:limit])

    def run():
        results = []
        for a, dtype, shift, tile in cases:
            trace.last = None
            results.append(ops._matmul_persistent_triton(a, w, dtype, shift))
            if trace.last != tile:
                raise AssertionError(f"Expected {tile} at {a.shape}, got {trace.last}")
        return results

    counts = Counter()

    def check(outputs):
        for (a, dtype, shift, _), out in zip(cases, outputs, strict=True):
            ref = original(a, w, dtype, shift)
            if not torch.equal(ref.view(torch.uint8), out.view(torch.uint8)):
                raise AssertionError(f"Mixed graph mismatch at {a.shape}, {dtype}, bias={shift is not None}")
            counts[str(dtype)] += out.numel()

    update(limit)
    check(run())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        captured = run()
    for live in (1, limit // 2 - 1, limit - 1, limit, 1):
        update(live)
        for y in captured:
            y.zero_()
        graph.replay()
        check(captured)
        prefix = original(x[:live], w, BF16)
        if not torch.equal(prefix.view(torch.int16), captured[1][:live].view(torch.int16)):
            raise AssertionError(f"Padding affected the first {live} rows for N={n}, K={k}")
        counts[str(BF16)] += prefix.numel()
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--tendem", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new output path")
    version = TENDEM_BF16_SGLANG if args.tendem else QWEN4_DAY0_SGLANG
    if sglang.__version__ != version:
        parser.error(f"requires SGLang {version}")
    tiles = mm.tendem_tiles if args.tendem else mm.qwen4_tiles
    products = TENDEM if args.tendem else [(n, k, 64) for n, k in QWEN4]
    device = torch.device("cuda", torch.cuda.current_device())
    gpu = torch.cuda.get_device_properties(device)
    if (gpu.major, gpu.minor, gpu.multi_processor_count) != (11, 0, 20):
        parser.error("requires one Jetson Thor GPU with 20 SMs")
    torch.manual_seed(args.seed)
    original = ops._matmul_persistent_triton
    trace = LaunchTrace(ops.matmul_kernel_persistent)
    shapes = words = 0
    transitions = Counter()
    with installation() as patches, torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        mm._install_backend(ops, device, tendem=args.tendem)
        patch_attribute(ops, "matmul_kernel_persistent", trace)
        with ops.set_batch_invariant_mode():
            for n, k, limit in products:
                for m in range(1, limit + 2):
                    expected = tiles(m, n, k) if m <= limit else STOCK
                    words += check_shape(m, n, k, original, trace, expected)
                    shapes += 1
                transitions.update(check_transitions(n, k, limit, original, trace, tiles))
                print(f"Checked N={n}, K={k}", flush=True)
        patches.rollback()
    if ops._matmul_persistent_triton is not original:
        raise AssertionError("installed hook leaked outside the test")
    receipt = dict(seed=args.seed, policy=tiles.__name__, torch=torch.__version__, triton=triton.__version__,
                   sglang=sglang.__version__, gpu=gpu.name, shapes=shapes, words=words,
                   transition_checks=transitions,
                   launches={str(key): count for key, count in trace.counts.items()},
                   instructions={str(key): ops for key, ops in trace.instructions.items()})
    with args.output.open("x") as out:
        json.dump(receipt, out, indent=2)
        out.write("\n")
    print(f"PASS {shapes} shapes, {words} identical BF16 words")


if __name__ == "__main__":
    main()
