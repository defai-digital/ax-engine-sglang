# QA brief: install-once follow-up

Read-only review. Do not modify files.

## Question

Does this follow-up close the minor findings from the 2026-12-06 install-once review without changing the rollback contract?

## What changed

1. `mark_installed` docstring now says rollback happens only while `installation()` is active. Without that scope, the flag is written directly and earlier patches stay.
2. `ax_draft.install(directory)` returns when the same directory is already installed, and raises `RuntimeError` when a second call passes a different directory. The directory is stored with `patch_attribute`, so an active `installation()` rolls it back with the flag.
3. Modules that call `mark_installed` now define `_installed = False` before install, so a direct attribute read does not raise `AttributeError`.
4. Tests cover: a failed body with no `installation()` keeps the earlier patch and leaves the flag false; `ax_btree_graph.install` wraps a stub backend once; `ax_draft.install` refuses a second directory.

`ax_lattice.install` and `ax_nvfp4_verify.install(rows)` are still unchanged.

Measured after the follow-up: `python -m unittest discover -s ax-engine-sglang/tests` — 621 tests, 8 skipped, OK. `python -m compileall -q ax-engine-sglang/ax_engine_sglang` OK. `python scripts/check_engine_contracts.py --validate-schema` OK.

## Answer format

Reply in English. Use these headings only:

### Verdict
APPROVE or CHANGES

### Findings
Each finding: severity (blocker / major / minor), file, what observable behavior changed, and the smallest fix. If none, write "None."

### Missed risks
One short paragraph.
