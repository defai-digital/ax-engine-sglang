# QA brief: hot path and stability after the Qwen4 launch-default fixes (2026-12-05, round 2)

Read-only review. Do not edit files. Repository: ax-engine-sglang (SGLang speculative-decoding plugin).
The previous round is in docs/reviews/2026-12-05-hotpath-qa-*.md. Four commits landed since:

- `0db4f6a` SM120 batched-tree node table + Qwen4 width-four defaults (reviewed last round's proposals).
- `20e8c60` Moved Qwen4 DFlash2 resolution to a `handle_cuda_graph_config` hook so the prefill
  buckets reach SGLang before it builds cuda_graph_config (ax-engine-sglang/ax_engine_sglang/defaults.py,
  `graph_hook`, `_plan_qwen4_width`). The earlier hook ran too late; SGLang had already folded the flags.
- `1ec18f2` Matched RTX 5090 / RTX PRO 6000 launch profiles (benchmarks/sglang/run_qwen4_5090.sh).
- `8d63a1e` Paired measurements: results/sm120_qwen4_launch_defaults/REPORT.md (read this first).

## New measured facts

1. Greedy parity: ZERO of 72 128-token streams match across server restarts even for STOCK AR on both
   GPUs. AX defaults matched stock AR on 2/192 streams (PRO 6000), everything else 0. Exact greedy
   parity is unverified at the serving level, for every engine including the baseline.
2. Restart variance is large: e.g. RTX 5090 C4 AX+short QSA 716.4 vs 634.4 tok/s across two launches;
   AX defaults vs stock at PRO C4 went +4.6% then -7.1%. Protocol: 8 warmups + 24 requests per
   concurrency, ascending order first launch, descending on restart.
3. Width four is confirmed at high concurrency (PRO C8: 732.9/724.4 width-8 -> 929.5/905.5 width-4
   with identical buckets; 5090 C4 similar direction). Low-concurrency differences are within noise.
4. The opt-in AX_QSA_SHORT_CONTEXT=1 path was SLOWER than stock at PRO C4 in both runs with worse
   p95 TTFT (135.1/114.4 vs 81.5/92.1 ms). run_qwen4_5090.sh still defaults it to 1 for the `ax` route.
5. RTX 5090 batched-tree node table 2:32,4:16 (Qwen3.8-27B): C2 outputs 144/144 identical, request
   time -0.4..-1.0%; C4 -2.6..-5.4% but only 31/144 outputs matched (different tree shapes change
   accepted continuations, so the C4 time delta mixes output content).
6. Old automatic launch on the 5090 exhausted VRAM capturing prefill graphs up to 4,096 tokens; the
   bounded buckets 32/64/128/256 fixed it.

## Questions

A. Stability/correctness review of `graph_hook` in defaults.py: it now calls the full `resolve()` at
   the cuda-graph step for Qwen4 DFlash2 launches (setting `_ax_defaults_resolved` so the later MoE /
   speculative hooks no-op), except under parity or AX_GDN_CHAIN_REPLAY=1 where only
   `_plan_qwen4_dflash` runs early and the rest resolves later. Any ordering, double-resolution,
   environment-timing, or user-override hazards? Compare with `resolve()`, `resolve_attention()`,
   `declare()` and the other registered hooks.
B. Given 0/72 restart matches even for stock AR: what output-equality gate is actually meaningful for
   this project? Is cross-restart greedy divergence expected SGLang behavior (batching/reduction
   order), and what would you measure instead to catch real regressions?
C. With two launches showing +-5-10% swings, is the current benchmark protocol adequate to keep
   width four and the node table as defaults? What primary metric, launch count, or warmup change
   would make the go/no-go decisions reliable at lowest cost?
D. Should AX_QSA_SHORT_CONTEXT stay default-on in the `ax` launcher route given fact 4? Keep opt-in,
   gate by GPU/concurrency, or drop from the launcher?
E. Remaining hot-path opportunities, ranked by expected value now that width four, prefill buckets
   and the SM120 node table have landed. Previously identified and still open: GDN commit/drafting
   overlap (ax_gdn_chain_replay.py:71 synchronous fold, est. 6-9%), Qwen4 SM120 AR divergence root
   cause (AX_QSA_STABLE_TOPK=1 probe, CPU-verified only), per-request mean as primary metric.
   Already closed, do not re-propose: host plan reuse / KV direct (<=1%), draft vocab (<1%),
   FP8 tactics (measured regression), MTP batch-width table (low expected gain).

Give concrete, evidence-based answers with file/line references where possible. Flag anything in the
new commits that looks like a regression risk.
