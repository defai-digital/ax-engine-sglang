# QA request: remaining hot paths, bottlenecks and unstable parts (2026-12-05)

You are reviewing code read-only in the repository at /Volumes/Ext16TR0/code/ax-engine-sglang. Do not edit files.
Goal: find the remaining hot paths, bottlenecks and unstable parts that are still worth improving.
No style comments.

## Context

ax-engine-sglang is an installable plugin that adds speculative decoding (DFlash2 lattice trees,
batched trees, GDN accepted-prefix replay, MTP widths) and serving fixes to SGLang 0.5.23 on CUDA
(B200, H200, RTX PRO 6000, RTX 5090, Jetson Thor). Targets: Qwen3.8-27B (BF16/NVFP4/FP8) and
Qwen3.8-Flash-Next / Qwen4-35B-A3B (NVFP4 MoE + MTP/DFlash2).

Read first, in this order:
1. `docs/performance.md` — current measured state per GPU.
2. `docs/decisions/2026-11-21-dflash-hotpath.md` — the hot-path decision log; check which items are
   already done before proposing them again.
3. `docs/results-history.md` section "Lessons that apply across tracks".
4. `results/qwen4_dflash2_followup/REPORT.md` — newest campaign (Qwen4 DFlash2, RTX PRO 6000).
5. Plugin source: `ax-engine-sglang/ax_engine_sglang/` (worker_gen.py, ax_gdn_*.py, ax_btree*.py,
   fc1_*.py, policy.py, defaults.py).

## Known open items (verify, then rank; do not just repeat this list)

- 27B NVFP4 at one client on B200/H200 still trails stock vLLM DFlash2 on some workloads; the gap is
  per-step cost (H200: GEMMs ~80% of a verify round, Marlin W4A16 MLP 44-50%).
- Eight-client sweeps have high pass-to-pass variance; the last request of a sweep dominates tok/s.
- Qwen4 stock AR on SM120 is not run-to-run repeatable even with deterministic flags; kernel
  attribution unresolved (results/qwen4_dflash2_followup).
- First-sweep kernel compilation (cute-dsl, prefill graphs) distorts measurements.
- Host-side per-round planning (FlashInfer verify plan rebuild, draft KV append) vs GPU span.
- GDN commit overlap with drafting (vLLM gained 1.29% at C8; not done in SGLang).
- Batched-tree node count per batch size is not implemented (16-node wins at >=4 clients on SM120).
- AX_CHAIN_WIDTH_BY_BATCH is not implemented for MTP lanes.
- FP8 verification tactics and AX_DFLASH_DRAFT_VOCAB are measured but off by default.

## Answer format

Numbered findings ordered by expected end-to-end gain, each: file:line or report section, what is
slow or unstable, why, concrete next experiment, and the measurement that would prove the gain.
Mark each CONFIRMED (traced in code or data) or SUSPECTED. Then a short list "checked, already
done or closed". Maximum 700 words.
