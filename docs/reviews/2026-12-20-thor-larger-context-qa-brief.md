# Jetson Thor with 8,192-token requests

Read only. Do not edit, run commands on hosts, start services, run tests,
read private settings, use other assistants or look anything up elsewhere.
Consider only the two tested checkpoints and SGLang builds.

Read in this order.

1. [Launch choices](../../results/thor_nvfp4_hotpath/REPORT.md#choosing-a-launch),
   [Qwen4 beyond 2,048](../../results/thor_nvfp4_hotpath/REPORT.md#long-context-and-repeated-prompts)
   and [Tendem capacity](../../results/thor_nvfp4_hotpath/REPORT.md#occupancy-at-the-context-limit).
2. [Qwen4](../../benchmarks/sglang/run_qwen4_5090.sh),
   [Tendem](../../benchmarks/sglang/run_tendem_thor.sh) and the
   [occupancy client](../../benchmarks/sglang/check_thor_capacity.py).
3. [Short-context QSA](../../ax-engine-sglang/ax_engine_sglang/qsa_short_context.py),
   [draft vocabulary](../../ax-engine-sglang/ax_engine_sglang/ax_dflash_draft_vocab.py)
   and [launch defaults](../../ax-engine-sglang/ax_engine_sglang/defaults.py).

The measured Qwen4 and Tendem commands cap requests at 1,792 and
4,096 tokens. We want to examine stability and latency at 8,192 tokens
on each device, without changing the defaults. We can use an equivalent
AX command, keep eight slots, budget 256 extra KV positions per slot
on Qwen4, 512 on deterministic Tendem, and keep fixed draft widths.
We can compare prefill chunk size with the same inputs, request
ordering and warmup. No change to the attention math is proposed.

In at most 350 words, answer these questions in order.

1. What might go wrong on each path? Cite a specific file or measurement.
2. Which small controlled comparison can find a useful change in
   long-prompt latency without overstating equivalence? Include one
   failure criterion, the comparison baseline and how to check occupancy.
3. What, if anything, should be exposed in the repository if it passes?
