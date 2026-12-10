# Separate MiniMax PP microbatch admission from relay capacity

Read-only review. Do not edit files, contact the Thor hosts, start programs,
or make network calls. This is a lab-only prototype, not a default.

## Reading order

1. `results/minimax_thor_speed/REPORT.md`, especially the depth-1 PP trace and
   the separate 34/28-layer results.
2. `benchmarks/sglang/sglang-1.0.0-minimax-compact-slots-lab.patch`, the only
   scheduler change in the test container.
3. `ax-engine-sglang/ax_engine_sglang/ax_minimax_pp_eagle3.py` for the target
   feature relay left unchanged.

## Experiment

The extra async PP slot previously cut the front-rank wait substantially,
but split C4 work across more microbatches. In the 34/28 run, only eight of
24 verify steps were size two. In this prototype the native ring remains
size three but only slots zero and one can launch a batch. Slot two still
participates in request ingest, communication, result processing and ring
order. It starts empty and asserts it stays empty. Both ranks make the
same decision from the slot index. Verification, KV bookkeeping, rank
shape, graph buckets, and speculation width are unchanged.

The frozen NVIDIA NVFP4 checkpoint, BF16 KV, one-step 32K EAGLE3 draft,
34/28 split, CUDA graph sizes and the temporary QSFP RX-only setting are
held fixed against the otherwise identical three-admission-slot run.
Also compare with stock on that same NIC setting. Use C1/C2/C4 fixed
outputs, warm-up, TTFT, actual acceptance counters, both ranks' graph and
socket evidence and independent objective answer checks. Do not use a
change in per-step batch size alone as evidence of better serving.

## Answer

Identify any possible stall, late-request or cancellation edge case from
skipping admission in one slot. Say which invariants need test coverage if
the lab variant improves throughput, and what observation would falsify
the batch-packing hypothesis. Keep engine-only effects distinct from the
temporary NIC tuning and treat any same-workload quality drop as a failure.
