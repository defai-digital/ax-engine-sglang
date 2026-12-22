Verdict: sound. Token IDs still decide pass/fail; verification deltas are diagnostic only. Reverse order, zero-cache, warmup exclusion, invalid counts, and canceling deltas are all handled.

No measured error found. Two possible guards:

1. `benchmarks/sglang/bench_qwen4_dflash2.py`, `stream_request`/`main` — no cache check. Trigger: radix-enabled server reusing measured prompts across passes. Consequence: cache hits could shift TTFT/verifications silently, unlike `bench_tendem.py:measure_ids` which requires `cached_tokens==0` via `checked_row`. Fix/test: query `/server_info` for `disable_radix_cache` like `bench_tendem.py:main` does for fill-context, or assert it in setup.

2. `benchmarks/sglang/README.md` Tendem section, `verification_differences` — omits the median caveat the Qwen4 section states. Trigger: per-prompt deltas `+1`/`-1`, median `0`, total unchanged. Consequence: median-only reading misses real changes. Code already emits the full list (`bench_tendem.py:paired_verifications`, covered by `test_exact_check...`); fix is a one-line doc sync.
