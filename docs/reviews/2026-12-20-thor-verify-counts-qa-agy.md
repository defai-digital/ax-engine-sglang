**Verdict: Pass — no silent measurement errors, no default client changes, and no unsupported claims.**

In `benchmarks/sglang/bench_qwen4_dflash2.py`, `stream_request` defaults `verify_counts=False`, omitting `return_spec_tokens_details` and `spec_verify_ct`. When `--verify-counts` is enabled, `stream_request` requires exactly one positive `int` `sglext.spec_tokens_details.spec_verify_ct` per stream, handles `choices: []` detail events without distorting `ttft_s` or `tpot_s`, and fails loudly on missing, duplicate, or invalid values. `stream_pass` sums per-request `spec_verify_ct` into `request_verifications` and computes `tokens_per_verify = total / count`, while `main` keeps the 8-request `range(8)` warmup separate from `MEASURED` (`range(8, 32)`). Other callers (`benchmarks/sglang/bench_qwen4_mtp3.py`, `benchmarks/sglang/bench_27b_nvfp4.py`, `benchmarks/sglang/bench_thor_v1_refresh.py`) invoke `stream_pass` with the default `verify_counts=False`.

Both `benchmarks/sglang/README.md` and `results/thor_nvfp4_hotpath/REPORT.md` ("Qwen4 without the plugin" and "Qwen4 at half occupancy") accurately bound the metric: `tokens_per_verify` includes the first token, reflects per-request verification counts rather than GPU graph replays because batched steps serve multiple requests, and is compared symmetrically across arms.

**Findings (Optional hardening suggestions only; zero observable measurement errors)**

1. **Optional hardening suggestion — Default-mode `sglext` regression coverage**
   - **Location:** `ax-engine-sglang/tests/test_benchmark_tools.py` (`Qwen4StreamTests`) and `benchmarks/sglang/bench_qwen4_dflash2.py` (`stream_request`).
   - **Triggering response:** A server emits `{"choices": [], "sglext": {"spec_tokens_details": {"spec_verify_ct": 2}}}` when `verify_counts=False`. `stream_request` safely ignores it, but no test exercises `sglext` under the default flag.
   - **Focused test:** Add a test in `Qwen4StreamTests` calling `stream_request(..., verify_counts=False)` on a stream containing an `sglext.spec_tokens_details` event and asserting no error is raised and `"spec_verify_ct"` is absent from the returned dict.

2. **Optional hardening suggestion — Offline comparator awareness of verification counts**
   - **Location:** `benchmarks/sglang/compare_qwen4_runs.py` (`timing`, `compare_runs`).
   - **Triggering sequence:** Comparing two `--verify-counts` receipts (or one with and one without) from `bench_qwen4_dflash2.py` ignores `spec_verify_ct`, `request_verifications`, and `tokens_per_verify`, leaving verification-count regressions unflagged offline.
   - **Focused test:** Add a test in `Qwen4OfflineTests` (`ax-engine-sglang/tests/test_benchmark_tools.py`) passing receipts with `spec_verify_ct` and `request_verifications` to `compare_runs` to verify consistent handling.
