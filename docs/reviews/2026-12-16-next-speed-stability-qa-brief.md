# Read-only discussion: next speed and stability improvements

You are a design partner deciding what ax-engine-sglang should work on next.
This is a read-only review. Do not edit files, run formatters, start servers,
use Git mutations, install packages or change configuration. You may read
files, grep, and run read-only commands such as `git log`, `git show` and
`python -m unittest discover -s ax-engine-sglang/tests` if your sandbox allows.

## Current state (HEAD `f736ac2`, 2026-12-16)

- AX Engine 1.0.0 is a Python plugin for SGLang 1.0.0. Routes: DFlash2 tree
  for one eligible request, batched trees or chains for grouped requests,
  accepted-prefix GDN replay, Qwen4 native DFlash2, Flash Next MTP + QSA fix,
  opt-in MiniMax M2.7 PP2 on two Thor hosts.
- SGLang 1.0.0 speed (Qwen3.8-27B NVFP4, 128 greedy tokens, small prompt sets):
  - B200: AX tree 32 is +35% vs stock DFlash2 block 16 at C8, replay8 +21% vs
    stock block 8. Both AX routes only start with `AX_GDN_PREFILL_GRAPH=0`;
    the AX prefill graph was then ported to 1.0 state routing (`524e235`) and
    made opt-in on B200, but the last FlashInfer step was never measured on SM100.
  - H200: replay8 is **−4.35% at C1** vs stock block 8; tree32 +4.6%/+4.2% at C1/C2.
    Only C1/C2 measured, Marlin FP4 GEMM is the known H200 gap.
  - RTX PRO 6000: tree32 +19.6%/+11.9% at C1/C2. Only C1/C2 measured.
  - RTX 5090 (32 GB): stock DFlash2 cannot allocate KV cache, so no speculative
    number exists at all on SGLang 1.0.0.
  - Jetson Thor: tree work on 1.0.0 gave +7.8% at C8 fixed 32 nodes, +0.75% at C1;
    TTFT median rose 366 → 383 ms while p95 fell. Register-spill and Rust/asm
    studies found nothing worth porting (see decision records).
- Stability: two correctness bugs were fixed today (ancestor closure for deep
  draft trees `d5106f0`; draft-vocabulary history after truncation `f736ac2`).
  Neither was validated on GPU serving. CPU suite: 738 passed, 11 skipped.
  Greedy outputs are not token-identical under dynamic scheduling; complete-answer
  quality tests showed no stable regression.

## Ordered reading list

1. `README.md` (routes, platforms, memory) and `docs/README.md` (install matrix, model routes).
2. `docs/decisions/2026-12-13-native-performance.md` and `docs/decisions/2026-12-14-tree-verification.md`.
3. `docs/performance.md`, first ~200 lines (SGLang 1.0.0 sections).
4. `results/b200_sglang_v1_speed/REPORT.md`, `results/h200_sglang_v1_speed/REPORT.md`,
   `results/rtx_5090_sglang_v1_speed/REPORT.md`, `results/sglang_v1_tree_thor_2026-12-14/REPORT.md`.
5. Hot-path code: `ax-engine-sglang/ax_engine_sglang/defaults.py`, `fc1_branch64.py`,
   `ax_btree.py`, `ax_lattice.py`, `ax_fast.py`, `ax_gdn_prefill_graph.py`,
   `ax_dflash_draft_vocab.py`, `worker_gen.py`, `tree_ops.py`.
6. Today's fixes: `git show d5106f0 f736ac2` and their briefs in `docs/reviews/2026-12-16-*`.

## Questions

1. **Speed:** what are the top 3 next improvements, ranked by expected
   end-to-end gain per engineering week? For each, name the GPU/route/concurrency
   it targets, the mechanism, the file(s) to change, and the measurement that
   would accept or reject it (control lane, prompt count, metric).
2. **Stability:** what are the top 3 risks of a crash, hang, wrong output or
   silent fallback in production serving today? Point to concrete code
   (file:line) and a triggering sequence. Include gaps in test coverage that
   let the two bugs fixed today slip through, and what test or fuzz harness
   would have caught them.
3. **Measurement gaps:** which missing numbers block decisions (e.g. H200/PRO 6000
   at C4/C8, RTX 5090 speculative memory, B200 prefill graph on SM100)?
   Which should be run first?
4. **What to stop:** anything currently being worked on that you would drop.

## Answer format

- Start with a one-paragraph recommendation: the single next thing to do and why.
- Then sections `Speed`, `Stability`, `Measurement gaps`, `Stop`, each as a
  ranked list. Cite file:line or report sections for every claim.
- Mark each item as `evidence` (backed by a measured report or code) or
  `hypothesis` (needs a check). Keep it under ~900 words.
