# Reviewing per-request timings in the sustained Thor benchmark

Read only. Inspect files in this checkout. Do not edit or run
anything, inspect external data or contact a server.

The Qwen4 deterministic width-four, eight-client test showed
two unusually high per-pass p95 first-token latencies in a
48-pass run. We will repeat with both arms using the same
client and recording start, first-token and completion timings
for all 24 requests in prompt order. This review is about
measurement correctness. The inference server is unchanged.

Read in order

1. `benchmarks/sglang/bench_tree_core.py`, function `stream`.
2. `benchmarks/sglang/bench_tendem.py`, function `measure_ids`,
   and `benchmarks/sglang/bench_thor_sustained.py`, function
   `measure`. Check the working tree changes.
3. `ax-engine-sglang/tests/test_bench_tendem.py` and
   `ax-engine-sglang/tests/test_thor_sustained.py`.
4. `benchmarks/sglang/README.md`, "Sustained streaming on Thor".

Give a decision in at most 180 words and report only concrete
correctness defects or important missing checks. In particular,
check whether the timestamps refer to the correct clocks and
events, whether the arrays line up with prompts after refill,
whether numeric summaries retain their old meaning and whether
the change affects unrelated timing paths. Include file and
trigger for each finding.
