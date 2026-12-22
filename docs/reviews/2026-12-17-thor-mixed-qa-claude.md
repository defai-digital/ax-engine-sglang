**Inspected:** `ax-engine-sglang/ax_engine_sglang/compat.py:11-13,96-127`, `defaults.py:163-196,837-879`, `plugin.py:59-166`, `ax_qwen4_stable_hc.py:15-22`, `ax_rng.py:3-70`, `benchmarks/sglang/run_qwen4_5090.sh:11-43,117`, `check_qwen4_determinism.py`, `results/thor_nvfp4_hotpath/REPORT.md:238-340,418-428,584-619,672-688`. The repository doesn't wrap `_accept_block`, `accept_sampling` or `SelectMixedAccept`, so the probe would be a new patch on private day-0 code.

## 1. Ship criteria and stop conditions

- **Profile mismatch.** The observed run used stable HC. `thor-deterministic` forces `AX_QWEN4_STABLE_HC=0` (`run_qwen4_5090.sh:36`), and the planner says stable HC "is not an exact-output profile" (`defaults.py:876`). Any deterministic claim must come from the shipped profile. Stable-HC results are diagnostic only.
- **Ship only if** greedy rows in mixed batches match the C1 single-request reference 24/24, in both orders, at widths 4 and 8, on cold starts. The 192-prompt all-greedy C1/C4/C8 result must stay 100%.
- **Tie order.** A top-k=1 path is mathematically argmax. A real difference therefore needs (a) a tie or near-tie that the top-k selection orders differently from `torch.argmax`, or (b) a truncated probability that renormalizes to slightly below 1, so a uniform draw can reject the correct token. The probe should record which one occurs at each first difference.
- **Stop if the difference isn't at accept time.** Stop if native AR with the same companions also differs, or if the logits fed to accept already differ. Either means target batch-variance or prefill/chunking, not accept-time order (compare `REPORT.md:1008-1010`).
- **Sampling state.** Stop if any sampled-row output or the post-call Philox offset changes. `ax_rng` changes offset reservation (`ax_rng.py:3-13`). The probe keeps the single `accept_sampling` call, so RNG consumption must stay bit-identical.
- **Claim scope.** Make no claim that sampled rows are deterministic across batch compositions.

## 2. Smallest safe implementation

- **Opt-in flag.** Add `AX_DFLASH_MIXED_GREEDY_ACCEPT=1`. Allow it only on `QWEN4_DAY0_SGLANG` (`compat.py:12`), only for DFLASH with a DFlash2 drafter, and only on TP/PP/DP=1.
- **Install path.** Use `rebuild_function` with count-checked edits, or a wrapper inside `installation()`, so that upstream drift fails at startup and `PatchSet.rollback` restores the original.
- **Scope.** Only mixed batches are affected. The all-greedy and all-sampled paths must stay byte-identical.
- **Same inputs as `accept_sampling`.** `argmax` must read the same processed logits, after grammar bitmask, logit bias, penalties and custom processors. Raw logits would break the exact grammar companions.
- **Cap trims.** Recompute cap trims from the same `cutoff_verify_lens` and the max-new-tokens/stop limits. Inconsistent trims can produce over-length output.
- **Greedy definition.** Use the same per-row test as upstream's `is_all_greedy`, not a separate `top_ks == 1` reading that could disagree.
- **Reasons to avoid the patch:**
  - It affects only ties or near-ties.
  - It changes accept lengths, and therefore later batch composition (`REPORT.md:426`).
  - It patches a private method that upstream is likely to fix.
  - It is unnecessary if the shipped profile without stable HC already passes.

## 3. Adversarial tests

**A. Unit test (GPU, about 1 minute).**
- Build synthetic mixed batches at widths 4 and 8 with exact ties, near-ties at 1 ULP, and renormalized top-k mass just below 1.
- Include grammar-masked, logit-biased and cap-limited rows, plus all-greedy and all-sampled controls.
- Assert that greedy rows equal `AcceptGreedy` exactly.
- Assert that sampled rows' accept lengths, bonus IDs and trims, plus the generator state after the call, are bit-identical to the unpatched function for 1,000 seeds.
- Assert that the controls are unchanged.
- Gate: added mixed-round latency of at most 3% in a CUDA-graph microbenchmark.

**B. Device A/B (about 2 hours).**
- Shipped `thor-deterministic`, widths 4 and 8, patched and unpatched in ABBA cold starts.
- Run the 24-prompt mixed set in both batch orders. Greedy rows must match the C1 reference 24/24.
- For sampled rows, use seeded fixed-composition repeats, which must be bitwise patched = unpatched.
- Also run a distribution test, such as a first-step token histogram over 2,000 seeds, with no regression against the existing distribution suite.
- Rerun the 192-prompt C1/C4/C8 matrix.
- Gate: throughput within ±1% at C1/C4/C8, which is the measured server spread.

Equal greedy rows prove nothing about sampled distribution or RNG equivalence.
