"""Time Qwen4 short-context index construction on fixed inputs under CUDA graphs."""

import json
from statistics import median

import torch
from sglang.srt.layers.attention.qsa.kernel import expand_qsa_block_indices

from ax_engine_sglang.qsa_prefill import paged_blocks, prefill_indices


def relative_blocks(counts):
    ids = torch.arange(512, dtype=torch.int32, device=counts.device)
    return torch.where(ids < counts[:, None], ids, -1)


def expanded_blocks(positions, lengths):
    counts = torch.minimum(positions.int() + 1, lengths) // 4
    blocks = relative_blocks(counts)
    return expand_qsa_block_indices(blocks, positions, lengths, 4, 2048)


def capture(operation):
    for _ in range(3):
        operation()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(32):
            output = operation()
    return graph, output


def time_graph(graph):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(32):
        graph.replay()
    end.record()
    end.synchronize()
    return 1000 * start.elapsed_time(end) / (32 * 32)


def compare(phase, rows, reference, candidate):
    baseline, expected = capture(reference)
    fused, actual = capture(candidate)
    baseline.replay()
    fused.replay()
    if not torch.equal(expected, actual):
        raise ValueError(f"{phase} index mismatch for {rows} rows")
    samples = {"baseline": [], "fused": []}
    for _ in range(3):
        for name, graph in (("baseline", baseline), ("fused", fused),
                            ("fused", fused), ("baseline", baseline)):
            samples[name].append(time_graph(graph))
    print(json.dumps(dict(phase=phase, rows=rows, samples_us=samples,
                          median_us={k: median(v) for k, v in samples.items()})), flush=True)


def main():
    for rows in (19, 32, 128, 256):
        positions = torch.arange(rows, device="cuda", dtype=torch.long)
        lengths = torch.full((rows,), rows, device="cuda", dtype=torch.int32)
        compare("prefill", rows, lambda: expanded_blocks(positions, lengths),
                lambda: prefill_indices(positions, lengths, 4, 2048))
    for rows in (1, 4, 8, 12, 16, 32):
        counts = torch.arange(rows, dtype=torch.int32, device="cuda") * 17
        compare("paged", rows, lambda: relative_blocks(counts), lambda: paged_blocks(counts))


if __name__ == "__main__":
    main()
