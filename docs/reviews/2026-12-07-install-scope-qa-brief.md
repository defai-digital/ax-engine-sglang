# QA brief: install patch-tail scope

Read-only review. Do not modify files.

## Question

Do the new `with installation():` tails close the partial-wrap hole without changing the rollback contract when an outer `installation()` is already active?

## Contract

`compat.installation()` records `patch_attribute`, `patch_item`, and `mark_installed`. If this call created the patch set, a raised body rolls it back and leaves the flag false. If a set is already active, the nested call reuses it and does not roll it back; the outer call does.

`plugin.register` already enters `installation()` before `_install_fixes`. A failure there still rolls every nested patch back once.

## What changed

These installers previously patched, then called `mark_installed`, with no scope of their own. A raise after the first patch left that wrap in place and the flag false, so a retry wrapped the same target again. Each patch tail is now inside `with installation():`, and `mark_installed` is the last statement in that block.

- `ax_btree_graph.install`
- `ax_dflash_activity.install` (the `activity is None` return stays outside)
- `ax_dflash_draft_vocab.install`
- `ax_draft.install` (`AutoConfig.register` stays outside; `_installed_directory` is inside)
- `ax_gdn_recurrent.install_value_tile` and `ax_gdn_recurrent.install`
- `ax_verify_attention.install`
- `fc1_conv.install`
- `fc1_fused.install` (includes the optional `install_btree_graph()` call)
- `fc1_plan.install`

Unchanged on purpose: installers that already had `with installation():`, plus `ax_lattice.install` and `ax_nvfp4_verify.install(rows)`.

`test_btree_graph_failure_after_the_wrap_rolls_the_patch_back` stubs `mark_installed` to raise after the backend wrap and expects the original method back and `_installed` false.

Measured with `.venv/bin/python`: `python -m unittest discover -s ax-engine-sglang/tests` — 622 tests, 8 skipped, OK. `python -m compileall -q ax-engine-sglang/ax_engine_sglang` OK. `python scripts/check_engine_contracts.py --validate-schema` OK.

## Reading order

1. `ax-engine-sglang/ax_engine_sglang/compat.py` (`installation`, `patch_attribute`, `mark_installed`).
2. The `install` tails listed above.
3. `ax-engine-sglang/tests/test_install_once.py`.

## Answer format

Reply in English. Use these headings only:

### Verdict
APPROVE or CHANGES

### Findings
Each finding: severity (blocker / major / minor), file, what observable behavior changed, and the smallest fix. If none, write "None."

### Missed risks
One short paragraph.
