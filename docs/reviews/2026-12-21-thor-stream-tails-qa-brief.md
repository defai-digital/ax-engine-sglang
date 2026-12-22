# Rechecking Qwen4 first-token latency in sustained traffic

Read only. Use the named checkout files. Do not connect to a
server, edit files, run tests or inspect any private inputs.

On df-thor-01 with Qwen4 deterministic width four, eight slots,
seed 42, repeated 24-prompt passes and 128 output tokens per
request, the first long comparison improved pooled streaming
throughput from 200.76 to 206.44 tok/s. The median across the
48 pass p95 first-token times fell from 447.55 to 445.62 ms.
Two enabled passes reached 488.34 and 489.02 ms. The maximum
on the control was 457.43 ms. The complete output hashes and
verification counts were identical, with no retractions or
pool warnings. Each pass p95 is the second-slowest of 24.

Read in order

1. `benchmarks/sglang/bench_thor_sustained.py`.
2. `measure_ids` in `benchmarks/sglang/bench_tendem.py` and
   `request_generation` in `benchmarks/sglang/bench_27b_nvfp4.py`.
3. The sections "Qwen4 with smaller BF16 tiles" and "Sustained
   serving" in `results/thor_nvfp4_hotpath/REPORT.md`.

We propose four fresh servers in off, on, on, off order,
measuring the same 48 passes per launch with first-token and
wall times for each prompt. Keep the benchmark client and all
server settings except the tile flag fixed. Do not change
defaults, drop outliers or infer kernel causes from HTTP data.

Give a decision, the smallest useful design changes, suitable
tail summaries and conditions for a caution on the flag. Identify
how to retain prompt order, avoid a measurement artifact and
distinguish a few high pass percentiles from a shift in
per-request latency. Limit the answer to 220 words.
