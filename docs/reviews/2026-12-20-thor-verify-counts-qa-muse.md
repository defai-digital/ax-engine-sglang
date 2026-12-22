Verdict: pass. I found no silent measurement error, no default-client change, and no unsupported verification-count claim.

`stream_request` in benchmarks/sglang/bench_qwen4_dflash2.py requires finish=length, usage completion_tokens=128, all 128 IDs and [DONE], and under --verify-counts exactly one positive spec_verify_ct per stream while accepting choiceless details events. The default payload omits return_spec_tokens_details, as asserted in ax-engine-sglang/tests/test_benchmark_tools.py. `stream_pass` preserves per-request attribution under concurrency and sums counts it documents as shared. The arithmetic holds (24×128=3,072; 3,072/911≈3.372), and both benchmarks/sglang/README.md and results/thor_nvfp4_hotpath/REPORT.md state a batched verification can serve several requests, so the ratio isn't presented as GPU-step cost.

No observable measurement errors. Three optional hardening suggestions, in severity order:

1. benchmarks/sglang/bench_qwen4_dflash2.py, `compare_tokens` (used by `main` and benchmarks/sglang/compare_qwen4_runs.py `compare_runs`) diffs only output IDs. Trigger: a repeat pass with identical IDs but different spec_verify_ct reports identical with no count note. Test: compare two receipts differing only in counts and assert the delta surfaces. The stored counts themselves stay correct.

2. benchmarks/sglang/bench_qwen4_dflash2.py, `stream_request` rejects explicit `"choices": null`. Trigger: `{"choices": null, "sglext": {...}}` raises "choices must be a list" and aborts the pass. Test: stream a null-choices details event and expect acceptance. Fail-loud today; the day-0 `[]`/omitted shapes are covered.

3. benchmarks/sglang/bench_qwen4_dflash2.py, `main` warmup errors lack a phase label. Trigger: a server without details support fails on discarded warmup prompt 0 with no warmup/measured tag. Test: omit details on warmup only and assert the error names the warmup phase. Diagnostics only.
