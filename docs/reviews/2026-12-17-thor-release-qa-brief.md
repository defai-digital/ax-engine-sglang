# Jetson Thor NVFP4 release review

Read only. Do not edit files, run workloads or tests, connect to a server, contact external services or start agents. This is a review of the working tree against `ccc5db3`. Include untracked source files. Limit your response to 500 words. Prioritize concrete failures that would change the release decision. Cite file and function, triggering condition and minimal regression check. Separate observed code issues from assumptions about the runtime. Do not invent errors to fill the format.

Read in order

1. `docs/decisions/2026-12-17-thor-nvfp4.md` sections on model-specific defaults, mixed verification and prefill. Skim `results/thor_nvfp4_hotpath/REPORT.md` sections on choosing a width, installed selector, unchunked prefill budget and target-only decoding. Final launcher runs are still in progress.
2. `benchmarks/sglang/run_qwen4_5090.sh` and `run_tendem_thor.sh` with `ax-engine-sglang/tests/test_qwen4_optuna.py` and `test_tendem.py`. Check argument precedence, inherited settings, warmup, mode isolation and context limits.
3. `ax-engine-sglang/ax_engine_sglang/` changes in `config.py`, `defaults.py`, `compat.py`, `doctor.py`, `plugin.py`, `ax_dflash_mixed.py` and `ax_dflash_draft_vocab.py`. Focus on installation ordering and rollback, greedy ties, stale graph inputs, unsupported devices/versions and homogeneous-batch overhead.
4. `benchmarks/sglang/check_stream_reuse.py`, `check_qwen4_mixed.py`, `bench_thor_sustained.py` and their matching tests. Review pass criteria and the claims they can support. Look at additional source only to resolve a specific question.

The Qwen4 image is SM110 with SGLang 0.5.24.dev1+gcd1dc28. The Tendem image is SM110 with SGLang 1.0.0 and a 27B NVFP4 target. Both are single-rank benchmark profiles. Throughput settings can change token IDs. Deterministic means repeatability under the tested conditions. No claim of target-only parity.

Answer format

- Verdict (block, conditional or clear) and the strongest reason.
- Up to four findings in severity order, with the smallest safe fix or test for each.
- One regression that the current checks might miss, or a reason no added gate is needed. State whether any general default has changed beyond the tested scope.
