# MiniMax M2.7 PP2 follow-up after a measured wide-verification loss

Read-only review. Do not change the repository, contact the hosts, launch inference,
or make network calls. Distinguish evidence from hypotheses.

## Reading order

1. `results/minimax_thor_speed/REPORT.md` for the matched fixed-token measurement.
2. `ax-engine-sglang/ax_engine_sglang/ax_minimax_pp_eagle3.py` for the optional
   transport, which preserves native SGLang EAGLE3 verification.
3. The conclusion of `docs/reviews/2026-12-10-minimax-pp-eagle3-qa-brief.md`
   for what was intentionally left unchanged.

## Question

Stock SGLang 1.0.0 with CUTLASS and native communication overlap achieved 17.46
and 42.72 output tok/s at C1 and C4 on two Thor systems over 10GbE QSFP with
PP2/TP1, NVIDIA M2.7 NVFP4 and BF16 KV. Full-vocabulary EAGLE3 with three draft
steps achieved 17.42 and 25.66 despite target and draft graph replay. Typical
verified advance was 2.0–2.6 tokens at a four-token target width. Stock and
the candidate completed the same eight objective answers at each load.

A one-step 32K draft is already scheduled; native EAGLE3 only samples the
available proposal at that step and runs no sequential inner draft forwards.
Recommend one small hardware experiment after it, conditional on whether C1
and C4 cross their stock controls. Consider width two, microbatch packing,
and exact decode PP transport only if the evidence points there. Specify
how to detect the bottleneck using already available logging or profiling
before rewriting more code. Do not treat target approximation or disabling
verification as a valid optimization.

## Answer

Return (1) a short interpretation of the observed loss, (2) most informative
next control and why, (3) success/failure evidence for that experiment.
