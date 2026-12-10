# QA brief: SGLang v1.0.0 upgrade plan

Read-only review. Do not modify files. Review carefully; this is a hot-path compatibility upgrade, not a version-string change.

## Panel

Codex CLI, Claude Code CLI, Qwen4-Max, GLM-5.4, and MiniMax-M4. Give independent findings and identify disagreements with the proposed approach where relevant.

## Baseline and target

- AX baseline: local HEAD `85dde78e8a12310cc31d2125fd7078d7c171857e`.
- Current supported upstream: SGLang 0.5.22 / 0.5.23; package dependency `sglang==0.5.23`.
- Requested target: upstream tag `v1.0.0`, dereferenced commit `168f85b3a1d85935da845cef2dd7fdd777329db1`.
- A read-only upstream checkout is at `.upgrade-tmp/sglang-v1.0.0`; `v0.5.23` and `v1.0.0` tags are available there for diffs.
- H200 (SM90) is available for later FA3 validation. No GPU validation has been performed against v1.0.0 yet.

## Ordered reading list

1. `ax-engine-sglang/pyproject.toml` and `ax-engine-sglang/ax_engine_sglang/compat.py`: current version contract and `rebuild_function` fail-fast mechanism.
2. `ax-engine-sglang/ax_engine_sglang/plugin.py`: registration, tree installation, FA3 warmup/descale/draft handling.
3. `ax-engine-sglang/ax_engine_sglang/worker_gen.py`: six AST edits that generate `DFlashTreeWorkerV2`.
4. `.upgrade-tmp/sglang-v1.0.0/python/sglang/srt/speculative/dflash_worker_v2.py`: upstream v1 worker, now about 3,700 lines.
5. `.upgrade-tmp/sglang-v1.0.0/python/sglang/srt/layers/attention/flashattention_backend.py`: especially `flash_attn_with_kvcache` around line 454 and the cascade/suffix path around lines 1920-2050.
6. `.upgrade-tmp/sglang-v1.0.0/python/sglang/srt/model_executor/runner/base_runner.py`: `_dummy_run` around line 495 and speculative warmup around line 689.
7. `ax-engine-sglang/ax_engine_sglang/ax_gdn_chain_replay.py`, `ax_dflash_plan.py`, `ax_gdn_recurrent.py`, `fc1_fused.py`: other source-rewrite and moved-symbol risks.
8. Existing CPU tests under `ax-engine-sglang/tests/` and `ax-engine-sglang/tests/gpu_runtime_check.py`.

## Confirmed observations

- The relevant upstream diff is large (460 files in the scoped stat). Do not assume preserved imports imply preserved behavior.
- All six `worker_gen.EDITS` normalized-source anchors still occur exactly once in v1.0.0. This proves textual generation only, not that the generated module imports or runs.
- v1.0.0 FA3 changed from module-level `flash_attn_with_kvcache` calls to `self.flash_attn_with_kvcache` and moved suffix work through `_forward_suffix_attention`. The old `_rebuild_fa3_tree_extend` anchors do not port directly.
- Upstream v1.0.0 `FlashAttentionBackend.flash_attn_with_kvcache` now expands `k_descale` / `v_descale` to the batch derived from `cu_seqlens_q`; evaluate whether this fully replaces AX's tree-suffix and SWA descale injections for `TreeSpec`.
- The `_dummy_run` warmup anchor used by AX still exists. `commit_mamba_states_after_verify` moved to `spec_utils` but is re-exported by `eagle_worker_common`; `scatter_mamba_states_after_mtp_verify` is still re-exported through `hybrid_linear_attn_backend`.
- A local source-tree CPU probe was dependency-incomplete and is not evidence of v1 compatibility. Do not cite its dependency errors as AX defects.

## Proposed approach to review

1. Pin the plugin to `sglang==1.0.0` and make `1.0.0` the only tested version; do not enable `AX_ALLOW_UNTESTED_SGLANG` for qualification.
2. Keep `worker_gen` initially because all six anchors survive, but add a real v1 generated-module import/startup test before relying on it.
3. Prefer upstream v1 native FA3 descale handling over carrying the old source rewrite. Retain only warmup-mask and draft-topk fixes that are still necessary, with direct tests.
4. Audit every `rebuild_function` call and moved symbol, using fail-fast unsupported errors for paths not ported and tested rather than silently applying 0.5.23 behavior.
5. Validate in layers: v1 CPU suite, generated worker import, CUDA runtime/rollback, H200 real FA3 target+drafter server, greedy generation, mixed requests, and state reuse. Keep 0.5.23 performance claims historical until remeasured.

## Questions

1. Which parts of this plan are unsafe or insufficient for a genuine v1.0.0 upgrade?
2. Does upstream v1 native FA3 descale handling cover AX `TreeSpec` suffix and SWA paths, or is a narrower AX patch still required?
3. Which v1 API changes are most likely to break the generated DFlash tree worker, GDN replay/commit, prefill planning, or rollback despite surviving text anchors?
4. Should old SGLang support be dropped cleanly or retained behind version branches? Give the smallest defensible scope.
5. What exact CPU and H200 acceptance tests should gate completion?

## Answer format

Reply in English. Use these headings only:

### Verdict
APPROVE or CHANGES

### Findings
Ordered by severity (blocker / major / minor). For each, cite file and observable risk, then give the smallest corrective action. If none, write "None."

### Recommended plan
A concise ordered implementation and validation plan.

### Missed risks
One short paragraph, distinguishing confirmed facts from hypotheses.
