# Read-only final paired-speed verification

Review the current worktree diff. Do not edit files, install packages, launch servers, or create reports. Verify the concrete bug fix and its regression test, then inspect the immediate surrounding logic for any new reachable correctness problem. Do not repeat broad reviews of unrelated modules.

## Confirmed bug and fix

`benchmarks/sglang/paired_speed.py` previously iterated only over `set(a) & set(b)`. Two result files with different workloads, including completely disjoint workloads, could therefore produce an empty or partial comparison and exit successfully. The fix applies `--sets` / `--conc` first, requires a nonempty selection, and requires both runs to cover the same selected `(prompt_set, concurrency)` keys.

Regression: `BenchmarkToolTests::test_paired_speed_rejects_different_workload_coverage` in `ax-engine-sglang/tests/test_benchmark_tools.py`. Before the fix, both rejection cases returned normally. The test also checks that selecting the shared `code` workload still succeeds when unselected coverage differs.

## Verification already run

- `.venv/bin/python -m unittest discover -s ax-engine-sglang/tests`: 956 tests, OK, 16 environment-dependent skips.
- `.venv/bin/python -m unittest ax-engine-sglang/tests/test_benchmark_tools.py`: 41 tests, OK.
- `.venv/bin/python benchmarks/sglang/test_paired_ci.py`: passed.
- `.venv/bin/python scripts/check_engine_contracts.py --validate-schema`: passed.
- `.venv/bin/python -m compileall -q ax-engine-sglang/ax_engine_sglang benchmarks/sglang benchmarks/baselines`: passed.
- `git diff --check`: passed.

## Answer format

Start with `PASS` if the fix is sound and no new concrete correctness bug is confirmed, otherwise `FAIL`. For any failure, provide exact `path:line`, a minimal reproduction, observed versus required behavior, and a minimal fix direction. Check both rejected and accepted filter cases. Do not request stylistic changes or speculate about unobserved GPU behavior.
