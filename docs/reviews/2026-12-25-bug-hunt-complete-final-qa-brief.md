# Read-only complete bug-hunt final verification

Review the current worktree diff. Do not edit files, install packages, launch servers, or create reports. Verify all fixes and regression tests below and inspect their immediate call sites for concrete correctness regressions. Earlier panels passed the paired-speed and branch-pages fixes separately; this is the combined final review after Grok's four doctor findings.

## Fixes to verify

1. `benchmarks/sglang/paired_speed.py`: previously compared only the intersection of result keys, accepting disjoint or partial workloads. It now applies `--sets` / `--conc`, rejects empty selections, and requires equal selected `(prompt_set, concurrency)` coverage. Regression is in `test_benchmark_tools.py`.
2. `ax_engine_sglang/ax_verify_attention.py`: `branch_pages` with `size < width` and no live mask emitted negative lengths and decreasing `indptr`. It now uses `visible.sum(dim=1)`. `size=1,width=8` must give `[0,0,0,0,0,0,0,0,1]`; exact-width and long-prefix outputs must remain unchanged. Regression is in `test_verify_attention.py`.
3. Explicit `AX_NVFP4_HUMMING=1`: `doctor` previously reported experimental with no errors when `humming` could not be imported, while installation refused. It now checks `importlib.util.find_spec` and reports the same `humming-kernels==0.1.20` dependency error.
4. Release-pinned features: with `AX_ALLOW_UNTESTED_SGLANG=1`, doctor previously accepted `AX_NVFP4_HUMMING`, `AX_NVFP4_B12X_DOWN128`, `AX_MINIMAX_ATTN_W8A16`, and `AX_GDN_CHAIN_REPLAY` on non-1.0.1 runtimes even though their installers require 1.0.1. It now rejects requested or derived enabled features on an allowed untested runtime. Generic untested-version handling and tested legacy doctor fixtures remain covered by the suite.
5. Non-object JSON: `read_json` and doctor's injected `load` boundary now accept only dictionaries. Lists, strings, and numbers follow the existing unreadable-config path instead of crashing or appearing supported. This applies to target, drafter, quantization, and pairing records.
6. String `architectures`: `target_key` no longer performs substring matching on a string, and doctor rejects non-list/non-string-member `architectures` fields. Regression tests cover both qualification and doctor status.

New tests are in `ax-engine-sglang/tests/test_quality_profile.py`: `test_explicit_humming_requires_an_importable_package`, `test_release_pinned_features_stay_unsupported_on_an_allowed_untested_runtime`, `test_non_object_model_configs_are_unreadable`, `test_architecture_strings_are_not_accepted_as_model_lists`, and the added string-architecture assertion in `test_only_the_nvfp4_27b_has_rows`. Every new rejection test failed for the intended reason before its fix.

## Verification already run

- `.venv/bin/python -m unittest discover -s ax-engine-sglang/tests`: 961 tests, OK, 16 environment-dependent skips.
- `.venv/bin/python -m unittest ax-engine-sglang/tests/test_quality_profile.py`: 61 tests, OK.
- `.venv/bin/python -m unittest ax-engine-sglang/tests/test_verify_attention.py ax-engine-sglang/tests/test_verify_combine.py ax-engine-sglang/tests/test_nvfp4_parity_rows.py`: 24 tests, OK, 4 skips.
- `.venv/bin/python -m unittest ax-engine-sglang/tests/test_benchmark_tools.py`: 41 tests, OK.
- `.venv/bin/python benchmarks/sglang/test_paired_ci.py`: passed.
- `.venv/bin/python scripts/check_engine_contracts.py --validate-schema`: passed.
- `.venv/bin/python -m compileall -q ax-engine-sglang/ax_engine_sglang benchmarks/sglang benchmarks/baselines`: passed.
- 99 `branch_pages` prefix/width combinations passed.
- `git diff --check`: passed.

No NVIDIA runtime is available here; verification uses CPU and the existing mocked installation/wrapper boundaries.

## Answer format

Start with `PASS` if all fixes are sound and no new concrete correctness bug is confirmed, otherwise `FAIL`. For any failure, provide exact `path:line`, a minimal reproduction, observed versus required behavior, and a minimal fix direction. Check both accepted and rejected cases. Do not request stylistic changes or speculate about unobserved GPU behavior.
