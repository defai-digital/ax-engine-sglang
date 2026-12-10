# QA brief: SGLang v1.0.0 focused re-review

Read-only review. Do not modify files. Review the exact current uncommitted diff for correctness blockers. This is a follow-up to the CHANGES reports dated 2026-12-09; verify the fixes rather than repeating resolved findings.

## Baseline and evidence

- Baseline commit: `85dde78e8a12310cc31d2125fd7078d7c171857e`.
- Target: upstream `v1.0.0` commit `168f85b3a1d85935da845cef2dd7fdd777329db1`; read-only checkout at `.upgrade-tmp/sglang-v1.0.0`.
- Current local suite: 628 tests OK, 9 skipped. Compileall, contracts and `git diff --check` pass.
- The previous H200 FA3 FP8-KV run reached a real tree round and failed on the old `HybridReqToTokenPool.get_speculative_mamba2_params_all_layers` call. That accessor is fixed in the current diff. A clean `final-source` deployment and final H200 tests are running; do not claim they passed.

## Fixes since the last review

1. Raw GDN fold rings are physical-Mamba-slot scoped (`size + 1`), with the memory budget changed to match. KDA and native compact replay keep their previous scope.
2. Fused and replay commits use `mamba_pool.get_speculative_mamba2_params_all_layers()`. Working and checkpoint slots come from `attn_backend.forward_state_slots`; only missing-metadata test fallbacks use request-table translation.
3. FA3 warmup is installed before the SSM-cap wrapper. The cap propagates the warmup marker so later installation is idempotent and does not rebuild the wrapper.
4. NVFP4 verify uses `window_locs=window_write_locs(...)`; a test exercises the actual `set_kv_buffer` call. Tree draft-KV append passes matching `swa_cache_loc` columns.
5. TreeSpec rejects draft KV ring and non-static ragged verify on v1. `resolve_max_speculative_num_draft_tokens` handles `None`.
6. `AX_DRAFT_MODEL` is explicitly rejected on v1 because its worker integration was not ported. This is an intentional, documented support regression, not a claim of support.
7. Exact-output qualification rows are runtime-specific. Existing 0.5.23 evidence no longer admits `AX_QUALITY_PROFILE=verified` on 1.0.0.
8. GDN verify views read `backend.state_pool`; the GPU plan-reuse fixture now passes `runner_ids=`.

## Required reading

1. Current `git diff` and `docs/reviews/2026-12-09-sglang-v1-final-qa-{codex,claude}.md`.
2. `ax-engine-sglang/ax_engine_sglang/fc1_fused.py`, `ax_gdn_chain_replay.py`, `plugin.py`, `ax_state_cap.py`, `fc1_branch64.py`.
3. Upstream v1 `memory_pool.py` around 658-900 and 1422-1767, `kv_cache_configurator.py` around 3651-3775, `spec_utils.py` around 1220-1455, and `hybrid_linear_attn_backend.py` around 90-210.
4. `ax_verify_attention.py`, `ax_draft.py`, `qualification.py`, `defaults.py`, and their tests.

## Questions

1. Do the ring allocation and budget now use the same physical slot ID space without changing KDA or compact replay?
2. Are fused/replay state accessors and slots correct for normal and unified-memory pools? Does the stock EAGLE/PP commit still forward explicit `state_slots` unchanged?
3. Is FA3 warmup plus SSM cap correct under repeated backend construction?
4. Are any confirmed v1 API blockers or state/token corruption bugs still present in this exact diff?
5. Which issues must block the final H200 run or commit? Distinguish intentional support refusals from defects.

## Answer format

Reply in English. Use these headings only:

### Verdict
APPROVE or CHANGES

### Findings
Ordered by severity (blocker / major / minor). Cite file, observable failure, and smallest fix. If none, write "None."

### Missed risks
One short paragraph separating confirmed defects from tests still needed.
