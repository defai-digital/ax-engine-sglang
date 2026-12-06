# QA request: verify Qwen4 diagnostic fixes (2026-12-05)

Review the current working tree read-only at /Volumes/Ext16TR0/code/ax-engine-sglang. Do not edit files, run servers, or change git state. Focus on concrete correctness regressions in the fixes below; no style or performance-only comments.
For ax-code reviewers: use only Read/Grep/Glob, do not call review_complete, verify_project, subagents, or shell tools, and write the final answer directly to stdout.

## Fixes to review

1. `benchmarks/sglang/qwen4_commit_probe.py` and `benchmarks/sglang/qwen4_state_reference.py` now share `live_gdn_slots()`, which applies `translate_mamba_indices(get_mamba_indices(...))`. Previously the paired-logits diagnostic omitted translation while the commit probe applied it, so non-identity slot mappings could compare or mutate the wrong state rows.
2. `qwen4_commit_probe.summarize()` now recomputes every commit with `plan_greedy_commit(row["draft"], row["predicted"], ...)` instead of trusting receipt fields named `expected_*`. Previously a receipt whose prediction was changed without updating those cached fields could pass validation.
3. `summarize()` now requires draft KV layer IDs to be exactly `0..draft_layers-1`; count-plus-uniqueness previously accepted shifted IDs such as layer 1 when layer 0 was required.
4. `summarize_reference()` now rejects `sum_abs == 0` exactly when `unequal != 0` (and nonzero `sum_abs` for exact tensors), matching the existing `max_abs` consistency check.
5. Receipt evidence flags and tensor `finite`/`equal` values must be JSON booleans, and tensor element counts must be positive integers. Previously the string `"false"` was truthy and could pass as graph replay or another successful check. Standalone `summarize_reference()` also requires `replayed_graph is False`, rejecting other falsy values such as `0`, `None`, and `""`.
6. `summarize()` requires `len(draft) == width - 1` and `len(predicted) == width`, rejecting self-consistent but shortened rows that could hide missed draft acceptance.
7. `ax-engine-sglang/tests/test_qwen4_commit_probe.py` and `test_qwen4_state_reference.py` add non-identity slot-mapping, corrupted-prediction, shifted-layer, inconsistent-metric, string-valued-boolean, and shortened-width regressions. Fixtures now supply frozen draft/prediction inputs.

## Verification already run

- `.venv/bin/python -m unittest discover -s ax-engine-sglang/tests`: 588 tests, OK, 8 skipped.
- Standalone CLI help for both Qwen4 tools and the fixed-input `audit_linear_verify.py` fixture: passed.
- Direct reproductions now reject corrupted predictions, shifted layer IDs, nonzero error sums on exact tensors, string-valued graph evidence, and shortened verification rows.

Read first:
1. The three changed files above, including all of `summarize()` and `StateReference.compare_next_logits()`.
2. `ax-engine-sglang/ax_engine_sglang/contracts.py` and `benchmarks/sglang/audit_linear_verify.py` for the shared commit contract.
3. `ax-engine-sglang/tests/test_gdn_chain_replay.py` for the established translated-slot convention.

## Answer format

Start with APPROVE if you find no concrete regression, otherwise REQUEST CHANGES. Then give numbered findings with exact `path:line`, a triggering sequence, expected versus actual behavior, and a minimal fix/test. Distinguish confirmed findings from GPU-only hypotheses. Also state explicitly whether all six reported bugs are actually fixed. Maximum 500 words.
