# Design review of the draft-only vocabulary on Qwen4 Thor

Read-only review. Use local file reads and searches only. Do not modify
files, run tests, access external services or SSH. Review the code at
ccc5db3 for the draft vocabulary changes proposed below.

On an isolated SM110 Qwen4 NVFP4 DFlash2 server (TP1/PP1/DP1, static
checkpoint, BF16 head shared with the target, BF16 draft KV, FlashInfer
draft attention, 4 slots, width 8, stable HC), the draft head accounts for
about 4 ms of a verification cycle. The existing AX draft-only 148,736-row
subset, ported in a temporary tree, measured 67.8 output tok/s at one client
against 65.8 with the same width and 24/24 identical 128-token responses.
Further runs are underway. This is a possible opt-in, independent of GDN
replay. The target vocabulary and verifier must stay unchanged.

The Qwen4 day-0 SGLang build and 1.0.0 both drop stream_idx before
variant_label in capture_one_shape and _make_graph_key. Calls use
positional and keyword arguments. These builds export radix_topk in place
of _radix_topk and do not require enable_pdmux. We need to preserve
existing support for the old signature. Consider a narrow SM110 opt-in
with AX_QWEN4_STABLE_HC=1 and AX_DFLASH_DRAFT_VOCAB=1. The model-specific
tree sampler used by Tendem calls candidate_topk directly with a partition.

## Read in order

1. results/dflash_draft_vocab/REPORT.md and results/qwen4_thor_stable_hc/REPORT.md
2. ax-engine-sglang/ax_engine_sglang/{ax_dflash_draft_vocab,config,plugin,defaults}.py
3. ax-engine-sglang/ax_engine_sglang/{ax_lattice,ax_qwen4_stable_hc,compat}.py
4. ax-engine-sglang/tests/test_dflash_draft_vocab.py and benchmarks/sglang/ab_dflash_draft_vocab.py

## Answer format

In up to 400 words give a recommendation, the highest-risk correctness
or stability traps with file references, a minimal compatibility design
and concrete CPU and device tests. Include mixed greedy and sampled
requests, graph selection, cache refresh and any unsafe combinations.
Separate observed source behavior from hypotheses.
