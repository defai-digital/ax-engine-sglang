# Read-only verification of the current bug-fix diff

Review the current worktree diff against HEAD `d266f7b`. Do not edit files, install packages, launch servers, or create reports. Verify the fixes and their immediate callers, and look for new concrete correctness bugs introduced or exposed by the diff. The earlier fresh-hunt findings are in `2026-12-26-fresh-bug-hunt-qa-grok.md`; do not merely repeat them without checking the fix.

## Ordered reading list

1. `benchmarks/sglang/paired_ci.py` and `benchmarks/sglang/test_paired_ci.py`.
2. `benchmarks/sglang/accept_oracle.py`, especially `match_responses`, and the Oracle tests in `ax-engine-sglang/tests/test_benchmark_tools.py`.
3. `ax-engine-sglang/ax_engine_sglang/defaults.py`: `text_config`, `target_config_error`, `gdn_shape`, `gdn_head_dims`, `_quantization_method_algo`, and the new validation at the start of `plan`.
4. `auto.py` and `doctor.py` validation call sites, plus `qualification.py` consumers.
5. New regressions in `test_defaults.py`, `test_auto.py`, and `test_quality_profile.py`; existing valid Qwen3.8/Qwen4 fixtures as accepted controls.

## Fixes to verify

1. `paired_ci.load_lane` rejects Boolean, non-numeric, non-finite, zero, and negative `wall_s` values instead of returning success with NaN intervals and non-standard JSON. `--resamples 0` and negative values are argparse errors before result processing. Valid positive integer/float timings and positive resample counts retain their behavior.
2. `accept_oracle.match_responses` prefers an exact output-token match. Clipping and missing-final-bonus matching apply only when no exact saved response remains. Two different saved outputs where one is a prefix of the other must match their exact dumps in either dump order. Existing repeated identical outputs, legal clipping, divergent dumps, and missing dumps retain their behavior.
3. Invalid nested target configuration is rejected without an uncaught `AttributeError`, `TypeError`, `ValueError`, or `OverflowError`: non-object `text_config`, malformed `layer_types`, non-integer GDN head counts/dimensions, non-object embedded or nested `quantization_config`, and non-object `hf_quant_config.json` `quantization`. `plan`/`resolve` raise `LaunchConfigError`, `--ax-auto` raises `AutoLaunchError`, and doctor returns an `unsupported` report. Valid mappings and numeric values retain their previous planning and qualification behavior.

Every new rejection test failed for the intended reason before its fix. Focused verification after all edits: 191 unit tests plus `benchmarks/sglang/test_paired_ci.py` passed. The final full plugin suite passed 966 tests with 16 environment-dependent skips. Engine contract validation, compileall, and `git diff --check` passed. Reviewers may rerun the suite with `.venv/bin/python -m unittest discover -s ax-engine-sglang/tests`.

No NVIDIA runtime is available here. Do not request stylistic changes or speculate about unobserved GPU behavior.

## Answer format

Start with `PASS` if the fixes are sound and no new concrete correctness bug is confirmed, otherwise `FAIL`. For each failure provide exact `path:line`, a minimal reproduction, observed versus required behavior, and a minimal fix direction. Check accepted and rejected cases. Explicitly list reproductions and test commands you actually ran.
