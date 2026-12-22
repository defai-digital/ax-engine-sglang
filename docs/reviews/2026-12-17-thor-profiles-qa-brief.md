# Thor launch ergonomics and deterministic GEMM guard

Read only the working tree. Do not edit files, run code, contact
devices, call the network, or delegate. Respond in Traditional Chinese.
Review only the behavior under discussion. The initial revision is
`ccc5db3`.

## Reading order

1. Read the Qwen4 speed, draft backend, graph eligibility and eight-slot
   sections of `results/thor_nvfp4_hotpath/REPORT.md`. Check the current
   recommendations in `benchmarks/sglang/README.md`.
2. Inspect `benchmarks/sglang/run_qwen4_5090.sh`,
   `run_tendem_thor.sh` and the relevant unit tests under
   `ax-engine-sglang/tests/test_qwen4_optuna.py` and `test_tendem.py`.
3. In `ax-engine-sglang/ax_engine_sglang/defaults.py`, follow
   `_plan_thor_invariant_mm`, `_thor_tree_pair`, early attention
   declaration, `resolve` and `plan`. Check `test_defaults.py`
   and `test_quality_profile.py`.

## Evidence

The 27B NVFP4 tree on SM110 fails during warmup with explicit Triton
attention, deterministic inference and no matmul override. The failure
is DeepGEMM reporting unsupported architecture at M=256, N=96, K=5120.
The same configuration passes with
`SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=0`. The current changes
default that variable to zero for this target and drafter. Hardware
confirmation with a clean environment is pending.

The Qwen4 throughput command needs seven settings to reproduce the
eight-slot speed path. We are considering a single explicit
`thor-throughput [4|8]` shortcut mapped to the same `ax-tune` logic,
using bounded prefill, Triton draft attention, stable HC, short-context
QSA, and the draft vocabulary subset. Four slots would use width six
and eight slots width four. Consider whether to accept a width override
for C1 or leave that to `ax-tune`. The automatic plugin and
`thor-deterministic` would remain independent. Holdout, cancellation
and accuracy tests are in progress. The fast path can change outputs.

## Answer format

In at most 350 words, give the smallest design that is useful to
operators, or recommend a documentation-only recipe and say why.
Mention environment precedence, a concrete regression check, and
which results would change the decision. Review the new GEMM default
for collateral changes or missing guards. Give file and symbol names
for any finding and distinguish evidence from hypotheses.
