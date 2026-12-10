#!/usr/bin/env python3
"""Time CUDA-graph NCCL all-reduces for MiniMax TP2 message sizes.

Launch the same script on each Thor with its rank and a rendezvous address
on the tested interface. Use one GPU and the same environment per rank.
"""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import statistics
import time


def run(rank, rendezvous, out, graph_ops, samples):
    import torch
    import torch.distributed as dist

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", init_method=f"tcp://{rendezvous}", rank=rank, world_size=2,
                            timeout=timedelta(seconds=90), device_id=device)
    try:
        known = torch.full((4,), rank + 1, device=device, dtype=torch.bfloat16)
        dist.all_reduce(known)
        if any(v != 3 for v in known.tolist()):
            raise RuntimeError("NCCL eager sum failed")
        result = {"rank": rank, "torch": torch.__version__, "nccl": torch.cuda.nccl.version(),
                  "graph_ops": graph_ops, "samples": samples, "sizes": [],
                  "nccl_env": {k: os.environ[k] for k in (
                      "NCCL_SOCKET_IFNAME", "NCCL_NET", "NCCL_IB_DISABLE", "NCCL_PROTO", "NCCL_ALGO",
                  ) if k in os.environ}}
        for rows in (1, 2, 4, 8):
            # MiniMax attention Q/K sum of squares is 2 FP32 elements per row.
            # Attention and expert TP output buffers each have 3,072 BF16 columns.
            for kind, columns, dtype in (("qk_stats", 2, torch.float32), ("hidden", 3072, torch.bfloat16)):
                value = torch.zeros((rows, columns), device=device, dtype=dtype)
                warm = torch.cuda.Stream()
                warm.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(warm):
                    for _ in range(5):
                        dist.all_reduce(value)
                torch.cuda.current_stream().wait_stream(warm)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for _ in range(graph_ops):
                        dist.all_reduce(value)
                value.fill_(rank + 1)
                graph.replay()
                expected = 3 * 2 ** (graph_ops - 1)
                if not bool(value.eq(expected).all()):
                    raise RuntimeError("NCCL captured sum failed")
                value.zero_()
                for _ in range(12):
                    graph.replay()
                torch.cuda.synchronize()
                times = []
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                for _ in range(samples):
                    start.record()
                    graph.replay()
                    end.record()
                    end.synchronize()
                    times.append(start.elapsed_time(end) * 1000 / graph_ops)
                result["sizes"].append({
                    "rows": rows, "kind": kind, "bytes": value.numel() * value.element_size(),
                    "gpu_us_per_call": times, "median_gpu_us_per_call": statistics.median(times),
                    "p95_gpu_us_per_call": statistics.quantiles(times, n=20, method="inclusive")[18],
                })
                # Keep both workers aligned before measuring a different size.
                dist.barrier()
                torch.cuda.synchronize()
                del graph
        out.write_text(json.dumps(result, indent=2) + "\n")
        print("AX_COLLECTIVE_RESULT_READY", flush=True)
        # Let the controller validate live sockets before destroying the group.
        if (release := out.with_suffix(".release")).exists():
            raise RuntimeError(f"stale release marker: {release}")
        deadline = time.monotonic() + 60
        while not release.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError("controller did not acknowledge the measurement")
            time.sleep(0.1)
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=int, choices=(0, 1), required=True)
    parser.add_argument("--rendezvous", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--graph-ops", type=int, choices=(8, 16, 32), default=16)
    parser.add_argument("--samples", type=int, default=60)
    args = parser.parse_args()
    if args.samples < 20:
        parser.error("need at least 20 samples")
    run(args.rank, args.rendezvous, args.out, args.graph_ops, args.samples)


if __name__ == "__main__":
    main()
