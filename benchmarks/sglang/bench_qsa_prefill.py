"""Time Qwen4 short-context prefill index construction on fixed inputs under CUDA graphs."""

import json
from statistics import median

import torch
from sglang.srt.layers.attention.qsa.kernel import expand_qsa_block_indices

from ax_engine_sglang.qsa_prefill import prefill_indices


def expanded_blocks(positions, lengths):
    counts = torch.minimum(positions.int() + 1, lengths) // 4
    ids = torch.arange(512, dtype=torch.int32, device=lengths.device)
    blocks = torch.where(ids < counts[:, None], ids, -1)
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


def main():
    for rows in (19, 32, 128, 256):
        positions = torch.arange(rows, device="cuda", dtype=torch.long)
        lengths = torch.full((rows,), rows, device="cuda", dtype=torch.int32)
        baseline, expected = capture(lambda: expanded_blocks(positions, lengths))
        fused, actual = capture(lambda: prefill_indices(positions, lengths, 4, 2048))
        baseline.replay()
        fused.replay()
        if not torch.equal(expected, actual):
            raise ValueError(f"prefill index mismatch for {rows} rows")
        samples = {"baseline": [], "fused": []}
        for _ in range(3):
            for name, graph in (("baseline", baseline), ("fused", fused),
                                ("fused", fused), ("baseline", baseline)):
                samples[name].append(time_graph(graph))
        print(json.dumps(dict(rows=rows, samples_us=samples,
                              median_us={k: median(v) for k, v in samples.items()})), flush=True)


if __name__ == "__main__":
    main()
