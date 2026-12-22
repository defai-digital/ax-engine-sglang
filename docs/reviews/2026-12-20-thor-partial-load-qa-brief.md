# Qwen4 DFlash2 on SM110 at half occupancy

Read only. Do not edit files, run tests or servers, read private
settings, contact hosts, fetch data or consult other assistants.
The hardware results in the question are preliminary. The original
controls used a day-0 build with no AX plugin and explicit CUTLASS
MoE, block size, BF16 draft KV and Triton draft attention to match
the launchers. Both sides used warmup. No deterministic inference.

Read in order.

1. [Matched settings](../../results/thor_nvfp4_hotpath/REPORT.md#qwen4-without-the-plugin),
   [width sweep](../../results/thor_nvfp4_hotpath/REPORT.md#screening-all-draft-widths-on-thor)
   and [the draft head](../../results/thor_nvfp4_hotpath/REPORT.md#where-the-draft-head-saves-time).
2. [Launcher](../../benchmarks/sglang/run_qwen4_5090.sh),
   [draft head](../../ax-engine-sglang/ax_engine_sglang/ax_dflash_draft_vocab.py)
   and [short QSA](../../ax-engine-sglang/ax_engine_sglang/qsa_short_context.py).
3. [Streaming measures](../../benchmarks/sglang/bench_tree_core.py)
   and [sustained client](../../benchmarks/sglang/bench_thor_sustained.py).

The first 24-prompt comparison at four slots, width six, gave 111.85
versus 100.45 tok/s at C2 and 144.31 versus 149.65 at C4. At eight
slots, width four, it gave 156.04 versus 147.32 at C4 and 200.59
versus 205.02 at C8. No full sequence at C2 on four slots matched
the control. Even serial repeat checks before stress disagreed on
the controls. The AX throughput preset requests stable HC, short
QSA and draft subset. We plan to measure verification counts with
the same input IDs via /generate, outside the timed OpenAI protocol.

Give a verdict in at most 300 words. Which controlled comparisons
would distinguish extra verify rounds from slower steps or changed
texts? Name a practical way to improve the half-load case without
losing stable behavior. Include a negative control and a criterion
for avoiding an unwarranted launcher or code change.
