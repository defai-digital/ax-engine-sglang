# Deterministic Qwen4 and optional draft vocabulary on Jetson Thor

Read only the working tree. No edits, executions, network, devices or
other reviewers. Respond in Traditional Chinese in at most 350 words.
This is a design question for the tested Qwen4 day-0 SGLang build.
Respect the existing verified profile and keep the deterministic
launcher free of inherited vocabulary overrides.

## Reading order

1. Read the deterministic, prefill and draft vocabulary results in
   `results/thor_nvfp4_hotpath/REPORT.md` and the launch decisions in
   `docs/decisions/2026-12-17-thor-nvfp4.md`.
2. In `ax-engine-sglang/ax_engine_sglang`, inspect `config.py`,
   `defaults.py`, `plugin.py`, `ax_qwen4_stable_hc.py` and
   `ax_dflash_draft_vocab.py` for the gating and lifetime assumptions.
3. Look at `benchmarks/sglang/run_qwen4_5090.sh` and the relevant
   draft vocabulary, defaults and launcher tests.

## Device evidence

A temporary diagnostic build lets native DFLASH with stable HC and the
subset use explicit deterministic inference. On-policy targets remain
excluded. AX switches to the non-atomic HC path, which the measured
build would already choose under deterministic inference. We kept
FlashInfer target attention, Triton draft attention, bounded prefill,
eight slots and width four fixed. The same holdout ran at C1, C4 and
C8 in opposite orders across an ABBA restart. The full-head rates
were 56.27/138.11/200.06 and 56.25/137.77/199.33 tok/s. The subset
rates were 57.99/140.70/201.64 and 58.01/140.66/201.56. All 288 outputs
matched the earlier four-slot deterministic reference by prompt. The
width-eight comparison is still running. This does not establish
parity with AR, or exact retained BF16 logits with batch-invariant
matmul. The production planner still rejects the combination.

## Answer format

Recommend keeping the current exclusion or testing a narrow explicit
exception. What is the smallest design with a meaningful user benefit?
State a measurable gate, the highest-risk correctness mechanism,
and what would cause rollback. If proposing support, specify how to
preserve the current fast and deterministic shortcuts, reject any
unmeasured backend combination and avoid making an AR parity claim.
Separate observed behavior from hypotheses. Include one concrete
test that would refute your recommendation.
