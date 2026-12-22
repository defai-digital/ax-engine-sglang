# Review of deterministic mixed Qwen4 DFlash2 batches on Jetson Thor

Read-only design review. No edits, network, SSH, GPU runs, or shell commands that
modify files. Use the working tree, including untracked files. Please answer in English.
Keep your answer under 550 words. Cite the files you inspect. The observations
below come from a separate isolated device harness.

## Read in order

1. `ax-engine-sglang/ax_engine_sglang/compat.py`, `defaults.py` and `plugin.py`
   for version, model recognition, config timing, and rollback.
2. `benchmarks/sglang/run_qwen4_5090.sh` and `check_qwen4_determinism.py`
   for the opt-in deterministic profile and token check.
3. `results/thor_nvfp4_hotpath/REPORT.md` sections on the deterministic profile,
   fixed per-row token equivalence and mixed stress.
4. The evidence and the proposal below.

## Observation and proposed probe

Thor SM110, SGLang 0.5.24.dev1+gcd1dc28, Qwen4-35B-A3B NVFP4 and
RadixArk DFlash2 with its selector active, width 4, single rank,
FlashInfer target, Triton draft, deterministic inference, stable HC,
short-context QSA off and full draft head. 192 held-out prompts repeated
at C1/C4/C8 matched C1. A separate set of 24 greedy holdout prompts in
four batches of six plus two sampled companions (temperature 0.8, top-k
20, top-p 0.9) matched the single-request reference only 13/24 each
way at 128 tokens, with the same first-difference indices in reverse order.
Other greedy and grammar companions were exact. This is preliminary and
does not establish the origin of the changes.

The day-0 private DFlashWorkerV2._accept_block calls _selector_sampling_accept
for mixed batches. It scatters a dense proposal buffer, invokes accept_sampling
once for all rows (using truncated target probabilities for top-k), clears
the buffer in finally, and returns accepted lengths, bonus token IDs and
cap trims. An all-greedy batch instead uses torch.argmax on the target logits.
The sibling DSpark verifier uses AcceptGreedy and SelectMixedAccept to replace
all three outputs for greedy rows in a mixed batch.

Proposed probe calls the original selector function exactly once on all rows,
then, only for mixed batches, uses torch.argmax on the same target logits,
AcceptGreedy with the original candidates and cutoff_verify_lens, and
SelectMixedAccept with a device mask (top_ks == 1) to replace the three
results. Check that sampled decisions are unchanged within each call, and
count ties at the first differing choice. Test native autoregression,
full DFlash2 without stable HC, patched and unpatched, widths 4 and 8,
several top-k choices, and early departure. The probe is isolated from
the repository. A production fix would be narrow and reversible.

## Requested answer format

1. Ship criteria and stop conditions. Distinguish numerical drift, prefill,
   tie order, sampling state and deterministic claims.
2. Smallest safe implementation, scope, rollback, and compatibility checks.
   Call out any reason to prefer avoiding this patch.
3. Two adversarial unit or device tests, including cost and stability
   gates. Do not assume that equal greedy rows prove sampled distribution
   or RNG equivalence.
