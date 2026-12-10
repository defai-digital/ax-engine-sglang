# MiniMax PP2 exact verify-output packing

Read-only review. Do not edit files, contact the Thor hosts, start programs,
or make network calls. This is a lab-only trial, not a serving default.

## Reading order

1. `results/minimax_thor_speed/REPORT.md`, especially the C4 GPU cadence and
   dedicated QSFP measurements.
2. `benchmarks/sglang/sglang-1.0.0-minimax-packed-output-lab.patch`, the
   complete change in the test container.
3. `ax-engine-sglang/ax_engine_sglang/ax_minimax_pp_eagle3.py`, whose target
   feature relay and graph checks the trial leaves unchanged.

## Evidence and experiment

In 27 rank-zero C4 output-receive spans with the pinned SGLang image,
stock issued exactly three `c10d::recv_` calls per span. The one-step AX
route with the extra slot and 34/28 split issued a median of 12 (6–12).
These are calls, not physical packets. Native `send_tensor_dict` sends
metadata over the CPU group and then each nonempty tensor separately.
On the PP speculative verify path, `_pp_prep_batch_result` returns before
reading the tail's three draft-extend tensors. It uses the accepted token
IDs, sequence lengths and next chain instead.

The candidate removes those unused tensors only from PP verify results.
On the PP communication stream, after the native ready event, it packs
the named `int32` and `int64` CUDA output tensors into one byte tensor.
It preserves shape and dtype in the existing metadata message. Sorting by
element size aligns every slice. The receiver restores views before the
native result handler consumes them. Logprobs, auxiliary output, prefill,
target feature proxies, NCCL ordering and the target verifier are unchanged.
Both ranks load the same trial source. No change to target or draft weights.

## Answer

Review transport lifetime and stream ordering, especially graph-owned output
buffers and metadata or view lifetimes on the receive-and-forward hop.
Identify a condition in which native code might still consume a removed
field. Specify checks for end-to-end equivalence after prefill, cancellation
and interleaved batches. Recommend evidence to measure reduced receives and
serving throughput at C1/C2/C4 separately using the same NIC setting.
