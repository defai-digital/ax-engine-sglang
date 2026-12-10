# MiniMax M2.7 Thor execution after the grouped-MoE measurement

Read-only. Do not edit files, contact the hosts, start a model, or use the network.
Separate measurements, estimates, and hypotheses in your answer.

## Reading order

1. `results/minimax_thor_speed/REPORT.md` for the pinned dual-Thor settings, quality checks and prior comparisons.
2. `benchmarks/sglang/probe_minimax_nvfp4_moe.py` for the one-layer methodology.
3. `benchmarks/sglang/probe_thor_allreduce.py` for the independent TP2 preflight.

## Evidence and question

On the pinned M2.7 NVFP4 checkpoint, stock SGLang 1.0.0 PP2 ran 17.46 / 42.72
output tok/s at C1 / C4. The current opt-in AX EAGLE3 wins at C1 but peaks at
33.45 tok/s at C4. The C4 trace shows the larger verify input's grouped MoE
GEMMs take 26.68 ms per rank-0 step at scheduler batch size two, compared
with 15.13 ms on native decode at that shape. These are GPU-event sums, not
round-trip latency or exclusive work. The production-format one-layer probe
loads the checkpoint's full 256-expert bank and changes activations and
routing during CUDA graph replay. The first apparent tactic win disappeared
after sustained GPU warm-up. The warm sweep includes paired and independent
inputs. It is not a substitute for a full-model or live routing trace.

A TP2 collective preflight on the dedicated 10GbE QSFP lane is queued. It
uses captured NCCL Socket operations of 8 bytes and 6 KiB per token, the
shapes expected for MiniMax Q/K sums and the two hidden-state reductions.
The unchanged stock TP2 control should run before a matched AX candidate
if the measured latency makes that topology credible. Record throughput,
TTFT, exact socket path, trace/graph evidence, and objective and blinded
open-answer quality. Compare PP2 and TP2 separately. Keep BF16 KV and native
target confirmation. A native tuning option is not an AX-only gain.

Identify one measurement flaw, if any, in the probes. Recommend the most
informative engine change contingent on the collective result. Consider
capturing accepted/proposed tokens at C1 versus C4 before selecting an
adaptive EAGLE3 route, bandwidth reduction without perturbing weights, and
the need to disclose and recheck quality if a weight format is changed.
Do not recommend intentionally weakening the existing baselines.
