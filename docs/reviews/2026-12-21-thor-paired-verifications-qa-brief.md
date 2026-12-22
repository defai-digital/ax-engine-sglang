# Per-request verification counts on the two Thor clients

Read only. Work from the files in this checkout. Do not edit anything,
contact a server, use SSH, install packages or run the clients. Keep
other files, receipts, machine paths and repository history private.

Review the diagnosis of paired speculative runs. A change in the
number of draft verifications can affect throughput even when every
token ID matches. Opposite per-prompt deltas can leave the total and
median unchanged. This comparison must preserve the existing token
match criterion. Earlier receipts and target-only runs without
verification counts still serve as ID references.

Read in order

1. `benchmarks/sglang/bench_tendem.py` from `measure_ids` through
   `compare_ids`, then the reference and exit handling in `main`.
2. `benchmarks/sglang/compare_qwen4_runs.py` and
   `benchmarks/sglang/bench_qwen4_dflash2.py` for ordered alignment
   and validating a full receipt.
3. `ax-engine-sglang/tests/test_bench_tendem.py` and
   `ax-engine-sglang/tests/test_benchmark_tools.py` for changed
   counts and missing metrics.
4. `benchmarks/sglang/README.md` around `verification_differences`.

Answer in at most 250 words. Give a verdict and up to two concrete
findings with the file, function, triggering data, consequence and a
focused test or fix. Separate a measured error from a possible new
guard. Check reversed submission order, cached prompts, split
warmups, missing or invalid values and unequal counts that cancel.
Please do not suggest changing the model or the inference server.
