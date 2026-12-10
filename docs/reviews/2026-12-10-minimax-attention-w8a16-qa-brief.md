# MiniMax M2.7 small-row W8A16 attention on Thor

Read-only review. Do not edit files, contact the hosts, run code, or make
network calls. The server trial is optional and not a serving default.

## Reading order

1. `results/minimax_thor_speed/REPORT.md` for the matched PP2 controls and the
   projected bottleneck, including earlier quality and transport evidence.
2. `benchmarks/sglang/probe_minimax_attention_w8a16.py` for the real-weight
   CUDA graph probe and group-size comparison.
3. `benchmarks/sglang/sglang-1.0.0-minimax-attention-w8a16-lab.patch` for the
   serving trial's mount-only patch to the pinned model definition.

The patch is the original review artifact. Its temporary probe helper
is replaced by the shared packing code in the
[AX plugin](../../ax-engine-sglang/ax_engine_sglang/ax_minimax_attention_w8a16.py).
Use the [launch profile](../minimax-thor.md) to reproduce the source run.

## Experiment

The pinned NVIDIA M2.7 NVFP4 checkpoint stores Q, K, V and O projections
in FP32 and the matched Thor server loads them in BF16. The trial retains
those BF16 tensors and builds group-64 signed INT8 copies with BF16 scales.
It uses Marlin for 1–8 BF16 input rows on those two MiniMax projections
only, with larger forwards still using BF16. It keeps NVFP4 MoE, BF16 KV,
the target checkpoint, PP2, the stock sampling path and the temporary
same-link RX setting. Both serving arms run autoregressively.

With six real layer weights per host, and 1, 2, 4 and 8 synthetic rows,
group-64 QKV fell from 208–214 to 104–106 µs. The output projection fell
from 155–159 to 83–84 µs. Relative L2 errors against BF16 were about
0.7% and the chosen kernel matched its own eager result in CUDA graph
replay. These are kernel-level results, not serving or quality outcomes.

The full A/B uses the same frozen capped workload, C1/C2/C4, throughput,
TTFT and live socket evidence. Quality checks include eight objective
questions with EOS, six complete-answer tasks with the same sampling
and a separate paired decode-logprob check against BF16. Count incomplete
answers rather than silently omitting them. Any advantage must be named
as a mixed-precision runtime option, not as unchanged-weight parity.

## Answer

Review arithmetic scope, runtime weight ownership, workspace reuse under
CUDA graph capture and how to preserve native fallback. Identify the most
informative additional guard against accuracy regressions if the serving
test is faster, and the evidence needed before shipping this option.
