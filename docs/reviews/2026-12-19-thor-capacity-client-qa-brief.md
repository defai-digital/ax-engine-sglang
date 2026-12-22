# Testing residency on the two Jetson Thor servers

Read only. Inspect the working tree, including untracked files. Do not
change files, use other assistants, run tests, connect to the hosts,
download anything or display private configuration. This is an offline
design review for a regression test.

Read in order.

1. [KV occupancy on the tree server](../../results/thor_nvfp4_hotpath/REPORT.md#occupancy-at-the-context-limit)
   and [controls](../../results/thor_nvfp4_hotpath/REPORT.md#full-occupancy-on-a-second-tendem-prompt-set)
2. [Capacity check](../../benchmarks/sglang/check_thor_capacity.py),
   [shared input handling](../../benchmarks/sglang/bench_thor_sustained.py)
   and [load sampling](../../benchmarks/sglang/check_stream_reuse.py)
3. [CPU checks](../../ax-engine-sglang/tests/test_thor_capacity.py)
   and [usage](../../benchmarks/sglang/README.md#kv-capacity-at-the-context-limit-on-thor)

A dedicated, single-rank server with radix caching disabled supplies
/server_info, /generate and /v1/loads. Its normal output goes to a
local append-only log. We want to publish the ten-group protocol
used to select capacity. The public command must detect a missing
slot at 1,728+64 and 1,664+128 on Qwen4 or 4,032+64 and 3,968+128
on Tendem. The other groups check token repeatability and reuse,
including early EOS. Serial references come from the same process.

In English, at most 300 words, list concrete ways this check could
falsely pass or fail, severity and the smallest useful change or
validation for each. State what you would require before using
the observed occupancy to justify launch settings. Avoid suggestions
unrelated to the measured two runtimes.
