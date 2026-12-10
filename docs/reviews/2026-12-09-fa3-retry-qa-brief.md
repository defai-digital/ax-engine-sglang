# QA brief: FA3 tree extension after installation rollback

Read-only review. Do not modify files.

## Scope

Review the uncommitted fix in `ax-engine-sglang/ax_engine_sglang/plugin.py` and its regression test in `ax-engine-sglang/tests/test_maintenance.py`. Use `git diff` to see the exact change. Do not review unrelated pre-existing untracked files.

## Ordered reading list

1. `ax-engine-sglang/ax_engine_sglang/compat.py`: `installation`, `PatchSet`, and `patch_item` rollback semantics.
2. `ax-engine-sglang/ax_engine_sglang/plugin.py`: `_rebuild_fa3_tree_extend`, `_fa3_tree_extend`, and `_build_tree_fa3_backend`.
3. `ax-engine-sglang/tests/test_maintenance.py`: `test_fa3_extend_cache_restores_helper_after_rollback` and the neighboring FA3 tests.
4. The uncommitted diff via `git diff -- ax-engine-sglang/ax_engine_sglang/plugin.py ax-engine-sglang/tests/test_maintenance.py`.

## Bug and fix

Before the fix, `_fa3_tree_extend` was cached and also installed `_ax_expand_tree_fa3_descales` into the rebuilt function's globals through `patch_item`. If the surrounding `installation()` rolled back, the helper was removed but the rebuilt function stayed cached. A retry returned that cached function without reinstalling the helper, so executing `forward_extend` raised `NameError`.

The fix separates cached source compilation (`_rebuild_fa3_tree_extend`) from helper installation (`_fa3_tree_extend`). Every caller now installs the helper through `patch_item`, including a cache hit, so rollback and retry retain the existing rollback contract. The regression test executes the rebuilt `forward_extend` after a rollback and verifies both suffix and sliding-window descale expansions; it also checks that the compiled function itself remains cached.

## Verification so far

- The new test failed before the fix with `NameError: name '_ax_expand_tree_fa3_descales' is not defined` and passes after it.
- `.venv/bin/python -m unittest ax-engine-sglang/tests/test_maintenance.py`: 29 tests, OK.
- Baseline before the change: full CPU suite had 622 tests, 8 skipped, OK.
- No GPU test has been run; do not claim GPU validation.

## Questions

1. Is the root cause correctly identified and does the fix preserve caching, rollback, and normal backend construction behavior?
2. Does the test exercise the real rebuilt function sufficiently, and is any focused regression case missing?
3. Are there any blocker or major correctness regressions in this diff?

## Answer format

Reply in English. Use these headings only:

### Verdict
APPROVE or CHANGES

### Findings
Each finding: severity (blocker / major / minor), file, observable behavior, and smallest fix. If none, write "None."

### Missed risks
One short paragraph, including any validation limitation.
