# Read-only final verification after follow-up fixes

Review the current worktree diff against HEAD `d266f7b`. Do not edit files, install packages, launch servers, or create reports. This is the follow-up to the findings in `2026-12-26-fix-verification-qa-grok.md`, `2026-12-26-fix-verification-qa-agy.md`, and `2026-12-26-fresh-bug-hunt-qa-muse.md`.

## Ordered reading list

1. `2026-12-26-fix-verification-qa-brief.md` for the original four fix groups and reproductions.
2. Current diff of `ax-engine-sglang/ax_engine_sglang/defaults.py`, `doctor.py`, `auto.py`, `benchmarks/sglang/accept_oracle.py`, and `paired_ci.py`.
3. Current regressions in `test_quality_profile.py`, `test_defaults.py`, `test_auto.py`, `test_benchmark_tools.py`, and `benchmarks/sglang/test_paired_ci.py`.
4. Immediate callers needed to check accepted and rejected behavior.

## Follow-up fixes

- `gdn_shape` now returns `None` when `layer_types` is not a list/tuple. Doctor must return `unsupported`, without an uncaught exception, for `layer_types` values `5`, `True`, strings, lists with non-string members, and other malformed values. `plan`/`resolve` and `--ax-auto` must still reject them through their public error types. Valid list/tuple inputs retain their shape.
- `doctor.parse` now rejects empty, zero, and negative `--cuda-graph-bs-decode` and `--cuda-graph-bs-prefill` lists in attached and space-separated forms, exiting with argparse status 2. Space-separated integer conversion failures, including values beyond Python's digit limit, use the same argparse error instead of an uncaught `ValueError`. Positive values such as `1 8` and `=8` still parse, and the model path remains intact.

Also verify that the original paired-CI, Oracle exact-match, nested text config, and quantization fixes remain sound. Each new regression failed for the intended reason before its fix. After the follow-up fixes, the focused 192 unit tests and `test_paired_ci.py` passed. The final full plugin suite passed 967 tests with 16 environment-dependent skips; engine contracts, compileall, and `git diff --check` passed.

Keep the review focused on concrete correctness. Do not request style changes, speculate about unavailable GPU behavior, or repeat an old finding without testing its fix.

## Answer format

Start with `PASS` if all current fixes are sound and no new concrete correctness bug is confirmed, otherwise `FAIL`. For any failure give exact `path:line`, a minimal reproduction, observed versus required behavior, and a minimal fix direction. List the reproductions and test commands actually run. A concise review is sufficient; a full suite rerun is optional because it is already being run on the final diff.
