# Qwen4 draft width for short streams and complete replies

Read only. Inspect the working tree, including untracked files. Do not
modify files, use other assistants, access servers or private configuration,
run tests or fetch data. Review the CLI design and validation protocol.

Read in order.

1. [Width screen](../../results/thor_nvfp4_hotpath/REPORT.md#screening-all-draft-widths-on-thor)
   and [normal EOS](../../results/thor_nvfp4_hotpath/REPORT.md#deterministic-draft-width-with-normal-eos)
2. [Thor launcher](../../benchmarks/sglang/run_qwen4_5090.sh)
   and [shell tests](../../ax-engine-sglang/tests/test_qwen4_optuna.py)
3. [Timing client](../../benchmarks/sglang/bench_thor_answers.py)
   and [CPU checks](../../ax-engine-sglang/tests/test_thor_answers.py)

The short streaming shortcut selects six at four slots and four at
eight. A new 88-question comparison at eight slots uses ordinary EOS,
one-at-a-time refill, the same throughput settings and varying width.
Width four took 46.14 s and scored 87/88 strict, width five 40.29 s
with 85/88, width six 48.80 s with 84/88. The first width-eight start
took 37.47 s with 87/88 and fewer output tokens. Wait for the second
start before making any claim. Deterministic width eight took 45.16 s,
matched the target and scored 86/88. Keep all defaults fixed for now.

We are considering an explicit `thor-throughput 8 --width 8` option
for workload-specific tuning. Another choice is to document the
existing environment-based `ax-tune` command. Neither would inherit
a sweep variable on the shortcut. For independent validation, use
the 192 multilingual prompts with ordinary EOS and a 768-token
limit on the two slot counts. Alternate fixed groups and refill.
Check target-only token agreement, output counts, repeats, cap hits
and time. These new prompts have no answer key.

In English at most 300 words, recommend the smallest useful CLI design,
flag concrete defects and prioritize the additional measurements. State
what the latency or score results do and do not justify.
