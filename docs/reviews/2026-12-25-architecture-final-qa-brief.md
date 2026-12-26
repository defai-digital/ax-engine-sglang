# Read-only architecture follow-up and complete final verification

Review the current worktree diff. Do not edit files, install packages, launch servers, or create reports. This follows Grok's `FAIL` in `2026-12-25-bug-hunt-complete-final-qa-grok.md`: invalid architecture members were detected but still crashed report construction. Verify that finding is fully resolved and check the combined diff for any remaining concrete correctness regression.

## Follow-up fix

`defaults.py` now provides `architecture_names(config)`, which returns the configured list/tuple only when every member is a string and otherwise returns `()`. It is used by `is_qwen4_exp`, `is_qwen4`, `drafter_kind`, Qwen target planning, `auto.py`, and `qualification.py`, replacing raw membership and string-method operations. Doctor validates both target and drafter `architectures` fields before planning.

`DoctorTests::test_invalid_architectures_are_rejected_without_crashing` covers target values `"Qwen3_5ForConditionalGeneration"`, `[1]`, `[None]`, `["Qwen3_5ForConditionalGeneration", 1]`, plus drafter `architectures=[1]`. All failed or crashed before this follow-up. Required behavior is an unsupported report containing `invalid architectures`, with no exception and no false qualification. Valid string lists must retain their prior behavior.

## Other fixes in the same diff

- `paired_speed.py` rejects empty or unequal selected workload coverage and accepts equal nonempty filters.
- `ax_verify_attention.py` uses visible page counts so short prefixes cannot create negative `indptr`.
- Doctor rejects explicit Humming when its package is unavailable and rejects release-pinned features on allowed untested runtimes.
- `read_json` and doctor's load boundary accept only JSON objects.

The complete final context and earlier review results are in `2026-12-25-bug-hunt-complete-final-qa-brief.md` and its three answers.

## Verification already run

- `.venv/bin/python -m unittest discover -s ax-engine-sglang/tests`: 961 tests, OK, 16 environment-dependent skips.
- `.venv/bin/python -m unittest ax-engine-sglang/tests/test_quality_profile.py ax-engine-sglang/tests/test_auto.py`: 73 tests, OK.
- `.venv/bin/python benchmarks/sglang/test_paired_ci.py`: passed.
- `.venv/bin/python scripts/check_engine_contracts.py --validate-schema`: passed.
- `.venv/bin/python -m compileall -q ax-engine-sglang/ax_engine_sglang benchmarks/sglang benchmarks/baselines`: passed.
- `git diff --check`: passed.

## Answer format

Start with `PASS` if the follow-up and combined diff are sound, otherwise `FAIL`. For any failure, provide exact `path:line`, a minimal reproduction, observed versus required behavior, and a minimal fix direction. Explicitly exercise target and drafter non-string members and valid configurations. Do not request stylistic changes or speculate about unobserved GPU behavior.
