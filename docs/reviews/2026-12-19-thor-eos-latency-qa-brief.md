# Measuring end-to-end throughput with variable-length output

Read only. Review code in the working tree, including untracked files.
Do not write files, contact the hosts, use other assistants, run tests,
fetch data or print any private configuration. This is an offline
review of single-GPU SM110 serving.

Read in order.

1. [Profile selection](../../results/thor_nvfp4_hotpath/REPORT.md#choosing-a-launch)
   and [deterministic holdout](../../results/thor_nvfp4_hotpath/REPORT.md#deterministic-target-with-triton-draft-attention)
2. [Numerical protocol and limitations](../../results/thor_nvfp4_hotpath/REPORT.md#numerical-checks)
3. [Qwen4 launcher](../../benchmarks/sglang/run_qwen4_5090.sh)
   and [native selector](../../ax-engine-sglang/ax_engine_sglang/ax_dflash_mixed.py)
4. [Variable-length benchmark](../../benchmarks/sglang/bench_thor_answers.py)
   and [CPU tests](../../ax-engine-sglang/tests/test_thor_answers.py)
5. Read only the pooled summaries under qnormal4 and qnormal8 in
   [latency aggregates](../reports/data/2026-12-17-thor-nvfp4/ordinary-latency.json).
   Modes a/d/f are target alone, deterministic DFlash2 with the optional
   mixed selector, and throughput mode. Fixed groups share an RPC. Refill
   sends one RPC per question. Each cell includes two independent starts.
   All use greedy sampling with normal EOS and cap 1536.

We plan two starts each at deterministic Triton draft widths 4, 6 and 8,
at both 4 and 8 server slots. Use the same 88 questions with both
submission patterns. Leave the optional mixed selector disabled. Only
widths 4 and 8 currently support that opt-in. We will keep all explicit
CLI choices. Consider the default attention backend and width of the
new Thor deterministic benchmark command. No changes to the general AX
launcher or non-Thor settings are proposed.

Answer in English in at most 350 words. Give a prioritized defect list
with source locations, the minimum additional evidence for a recommendation
and your preferred CLI defaults if results differ between the frozen-length
and normal-EOS workloads. Separate measured risks from hypotheses.
