# QA brief: SGLang v1.0.0 upgrade final diff

Read-only review. Do not modify files. Focus on correctness blockers in the current uncommitted diff, not generic upgrade advice.

## Baseline and evidence

- Baseline commit: `85dde78e8a12310cc31d2125fd7078d7c171857e`.
- Target: upstream `v1.0.0` commit `168f85b3a1d85935da845cef2dd7fdd777329db1`; read-only checkout at `.upgrade-tmp/sglang-v1.0.0`.
- Review the exact current `git diff` and the prior plan reviews `2026-12-09-sglang-v1-upgrade-qa-{codex,claude,qwen4-max}.md`.
- Local suite: 623 tests OK, 9 skipped.
- Real H200 v1 checks: 623 baseline tests OK; generated worker compiles/imports; `ax_dflash_plan`, `ax_gdn_verify_views`, `ax_gdn_chain_replay`, `ax_nvfp4_humming`, and `ax_nvfp4_b12x` install successfully. CUDA runtime initially had only a stale test fixture, now fixed.
- An H200 FA3 FP8-KV server run is in progress. Do not claim it passed.

## Changes to verify

1. Version contract is only SGLang 1.0.0, including package metadata, doctor, and fixtures.
2. Generated tree worker and `fc1_branch64` / `ax_chain.narrow` now use `runner_ids.plan()` and `iteration_ids`; narrow also cuts `positions_2d`. `run_eagle_verify` receives `STOCK_SPECULATIVE_RUNTIME_HOOKS`.
3. `tree_capture_info` accepts/forwards `ragged_verify_layout`; TreeSpec overrides maximum verify-width reservation.
4. Old FA3 descale source rewrite is deleted in favor of v1 native `flash_attn_with_kvcache` expansion. Warmup mask, draft topk, and eager-width wrappers remain.
5. Fused commit is patched through both `eagle_worker_common` and `spec_utils`, with explicit rejection of unhandled `state_slots`.
6. `ax_dflash_plan` is ported to v1 `SpecInput` / window / `IterationIds` planning, including packed qo/KV IDs and host metadata.
7. `ax_gdn_verify_views` handles the new prefill condition and upstream lazy mask lambda. `ax_gdn_chain_replay` uses `self.spec_algorithm.is_dflash()` in pool construction.
8. New `ctx_swa_cache_loc` and `ax_verify_attention` runner/plan APIs are handled. Resolution hook registry is copied through `patch_item` for rollback.

## Required reading

1. Current `git diff`.
2. `ax-engine-sglang/ax_engine_sglang/worker_gen.py`, `fc1_branch64.py`, `ax_chain.py`, `fc1_fused.py`, `plugin.py`.
3. Upstream v1 `dflash_worker_v2.py` around lines 4014-4515, `eagle_worker_common.py` around 769-789, `eagle_info.py` around 17-44, and `flashattention_backend.py` around 454-467.
4. `ax_dflash_plan.py`, `ax_gdn_verify_views.py`, `ax_gdn_chain_replay.py`, `ax_verify_attention.py`, `defaults.py` and their tests.

## Questions

1. Are any confirmed v1 API blockers still unaddressed in this exact diff?
2. Do the narrowed iteration plan and tree verify keep target/draft token positions and write IDs consistent?
3. Does the fused commit change cover actual TreeSpec call sites without incorrectly changing stock DFlash behavior?
4. Are `ax_dflash_plan` and the replay/view changes semantically safe, rather than merely compiling?
5. Which remaining issues must block an H200 end-to-end run or final commit?

## Answer format

Reply in English. Use these headings only:

### Verdict
APPROVE or CHANGES

### Findings
Ordered by severity (blocker / major / minor). Cite file, observable failure, and smallest fix. If none, write "None."

### Missed risks
One short paragraph separating confirmed defects from tests still needed.
