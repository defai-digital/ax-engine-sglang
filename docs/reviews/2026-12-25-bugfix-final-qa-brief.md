# Read-only final bug-fix verification

Review the current worktree. Do not edit files, install packages, launch servers, or create reports. Verify the implementation and regression tests for the six confirmed findings below. Report only concrete correctness problems introduced or left unresolved by this diff, with `path:line` and a reproduction. If the fixes are sound, say so explicitly.

## Changes to verify

1. `benchmarks/sglang/accept_oracle.py`: `match_responses` previously accepted a dump with arbitrarily more committed tokens than the saved output, then clipped them during audit. It now requires exact output equality or the one documented case where the dump lacks only the saved final bonus. Regression: `ax-engine-sglang/tests/test_benchmark_tools.py::BenchmarkToolTests::test_oracle_rejects_committed_tokens_beyond_the_saved_output`.
2. `benchmarks/sglang/paired_ci.py`: disjoint lanes with `--allow-subset --allow-unequal-repeats` previously produced an empty successful report. They now fail with `lanes have no prompts in common`. Regression is in `benchmarks/sglang/test_paired_ci.py`.
3. `ax_engine_sglang/defaults.py`: `resolve()` skipped stable-HC validation with `AX_AUTO_DEFAULTS=0`. Stable HC now goes through `plan()` even with defaults disabled. Regression: `test_explicit_stable_hc_is_validated_even_with_defaults_disabled` in `ax-engine-sglang/tests/test_defaults.py`.
4. `ax_engine_sglang/auto.py`: a model following `--ax-auto` was consumed as a drafter family whenever earlier arguments existed. Both `--ax-auto tendem` and `--ax-auto=tendem` now normalize a following positional model to the front, remove a redundant copy of an already supplied identical model, and must still reject `MODEL --ax-auto eagle`. Tests: `test_the_model_may_follow_the_option`, `test_serve_normalizes_a_model_after_auto_with_prior_arguments`, and `test_launches_it_cannot_complete_are_refused` in `ax-engine-sglang/tests/test_auto.py`.
5. `config.py` and `defaults.py`: `AX_QWEN4_MTP3=1` with `AX_QWEN4_STABLE_HC=1` was accepted even though the native MTP3 worker skips the stable-HC patch. Both configuration validation and direct launch planning now reject the combination. Tests are in `test_maintenance.py` and `test_defaults.py`.
6. `ax_chain.py`: filtering decode graph sizes could leave an empty list and `max([]) in finally` raised `ValueError`, masking capture errors. Required tree capture now raises a clear batch-size-1 error; an unused main graph with trees off and private runners calls the original capture but skips the empty `max` update. Both `_install_main_only` and `_install_graphs` need checking. Regression coverage is in `StartupTests::test_capture_routes_only_tree_runners_to_tree_metadata` in `test_maintenance.py`.

## Ordered reading list

1. The changed production files and their immediate call sites.
2. The changed tests named above.
3. Existing invalid-family, graph-capture, MTP3 registration, stable-HC, and oracle matching tests needed to check compatibility.

## Local verification already run

- `.venv/bin/python -m unittest discover -s ax-engine-sglang/tests`: 955 tests, OK, 16 environment-dependent skips.
- `.venv/bin/python benchmarks/sglang/test_paired_ci.py`: passed.
- `.venv/bin/python scripts/check_engine_contracts.py --validate-schema`: passed.
- `.venv/bin/python -m compileall -q ax-engine-sglang/ax_engine_sglang benchmarks/sglang benchmarks/baselines`: passed.
- `git diff --check`: passed.

Each regression failed for the intended reason before its fix. No NVIDIA runtime is available in this environment; graph capture was exercised through the existing mocked runner boundary.

## Answer format

Start with `PASS` if no unresolved or newly introduced correctness bug is confirmed, otherwise `FAIL`. Then give concise evidence for your assigned areas and any concrete finding with a minimal reproduction and fix direction. Do not request stylistic rewrites or speculate about unobserved GPU behavior.
