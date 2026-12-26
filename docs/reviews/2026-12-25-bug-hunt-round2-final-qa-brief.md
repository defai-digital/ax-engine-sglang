# Read-only final second-round bug-fix verification

Review the current worktree diff. Do not edit files, install packages, launch servers, or create reports. Verify both confirmed fixes and their regression tests, then inspect the immediate surrounding logic for new reachable correctness problems. Earlier paired-speed-only reviews passed; this review covers the combined final diff.

## Fix 1: paired-speed workload coverage

`benchmarks/sglang/paired_speed.py` previously iterated only over `set(a) & set(b)`, so disjoint or partially covered workloads could produce an empty or partial comparison and exit successfully. It now applies `--sets` / `--conc`, requires a nonempty selection, and requires both runs to cover the same selected `(prompt_set, concurrency)` keys.

Regression: `BenchmarkToolTests::test_paired_speed_rejects_different_workload_coverage` in `ax-engine-sglang/tests/test_benchmark_tools.py`. It covers mismatched coverage rejection, empty-selection rejection, and successful selection of a shared subset.

## Fix 2: short-prefix verification pages

Muse confirmed that `branch_pages(torch.tensor([10]), [0, 1], 8, None)` in `ax_engine_sglang/ax_verify_attention.py` returned `indptr=[0,-6,-11,-15,-18,-20,-21,-21,-20]` with only one page. During capture or eager execution without a live mask, a prefix shorter than the draft window produced negative candidate lengths. The no-mask path now uses `visible.sum(dim=1)`, matching the masked path. The result is `indptr=[0,0,0,0,0,0,0,0,1]`, `pages=[10]`.

Regression: `VerifyPagesTests::test_short_prefix_with_dummy_causal_mask` in `ax-engine-sglang/tests/test_verify_attention.py`. It failed with the negative values before the fix. Existing cases with prefixes at least as long as the window must retain their exact output.

## Verification already run

- `.venv/bin/python -m unittest discover -s ax-engine-sglang/tests`: 957 tests, OK, 16 environment-dependent skips.
- `.venv/bin/python -m unittest ax-engine-sglang/tests/test_verify_attention.py ax-engine-sglang/tests/test_verify_combine.py ax-engine-sglang/tests/test_nvfp4_parity_rows.py`: 24 tests, OK, 4 environment-dependent skips.
- `.venv/bin/python -m unittest ax-engine-sglang/tests/test_benchmark_tools.py`: 41 tests, OK.
- `.venv/bin/python benchmarks/sglang/test_paired_ci.py`: passed.
- `.venv/bin/python scripts/check_engine_contracts.py --validate-schema`: passed.
- `.venv/bin/python -m compileall -q ax-engine-sglang/ax_engine_sglang benchmarks/sglang benchmarks/baselines`: passed.
- 99 `branch_pages` prefix/width combinations matched the expected lengths and page counts.
- `git diff --check`: passed.

No NVIDIA runtime is available here; `branch_pages` and its wrapper boundary are exercised on CPU with the existing mocks.

## Answer format

Start with `PASS` if both fixes are sound and no new concrete correctness bug is confirmed, otherwise `FAIL`. For any failure, provide exact `path:line`, a minimal reproduction, observed versus required behavior, and a minimal fix direction. Check short, exact-width, and long prefixes, plus accepted and rejected paired-speed filters. Do not request stylistic changes or speculate about unobserved GPU behavior.
