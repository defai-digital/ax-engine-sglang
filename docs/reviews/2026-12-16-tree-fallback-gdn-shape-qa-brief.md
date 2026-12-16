# Read-only QA: tree fallback counting and fused GDN shape guard

Review the current uncommitted diff (`git diff` plus the new file
`ax-engine-sglang/tests/test_fused_state_guard.py`). Do not edit files, run
formatters, use Git mutations, or change configuration. This is a read-only review.

## Background

The 2026-12-16 next-steps review (`docs/reviews/2026-12-16-next-speed-stability-qa-codex.md`,
Stability 1 and 2) raised two issues:

1. An eligible tree round silently verifies as a chain when the draft graph
   missed or the drafter has no folded sampler (`ax_chain.choose`). Nothing
   counted it, so a speed run could measure chains and report a tree.
2. `fc1_fused` indexes `AX_GDN_LAYERS` x `AX_GDN_HEADS` (whole-model values from
   the target config) in SGLang's speculative GDN state. A TP2 launch with
   `--disable-radix-cache` passed every AX rule, while each TP rank holds only
   part of the value heads, so the fused snapshot kernels could write out of bounds.

## Ordered reading list

1. `ax-engine-sglang/ax_engine_sglang/ax_chain.py`: `_record_tree_fallback`, `choose`.
2. `ax-engine-sglang/ax_engine_sglang/runtime.py`: the `stats` default.
3. `ax-engine-sglang/ax_engine_sglang/config.py`: `server_args_error`, the new `FC1_FUSED` rule.
4. `ax-engine-sglang/ax_engine_sglang/fc1_fused.py`: `_spec_state` and its three call sites.
5. `ax-engine-sglang/ax_engine_sglang/worker_gen.py` (the `tree verify branch` edit that calls `choose`).
6. `ax-engine-sglang/tests/test_btree.py` (`RoutingTests`, `test_adaptive_node_setting`) and
   `ax-engine-sglang/tests/test_fused_state_guard.py`.
7. `ax-engine-sglang/README.md` diff.
8. SGLang 1.0.0 state allocation for reference:
   `results/sglang_v1_tree_thor_2026-12-14/raw/upstream/memory_pool.py` around lines 700-780 and 1146.

## Evidence already obtained

- New tests fail with the source changes stashed (7 errors in the guard test,
  3 failures/errors in `test_btree.py`) and pass with them.
- Full CPU suite: 742 passed, 11 skipped. No GPU run.

## Review focus

- Can `choose` run more than once for the same round, double-counting `tree_eligible`?
- Is `_draft_sampler is None` a correct way to tell the two fallback reasons apart?
- Does the new launch rule refuse any configuration that is valid and measured
  today (check defaults.py launch paths, DP attention, Qwen4 / Flash Next / MiniMax
  routes, `AX_NVFP4_VERIFY_PARITY` which sets `FC1_FUSED=0`)? Is its position in
  `server_args_error` right?
- Is the `_spec_state` shape check correct for every SGLang layout (envelope
  views, the `ax_state_cap` path), and is checking only once safe?
- Any path in `fc1_fused.py` (or `ax_btree_kernels.py`) that still reads the GDN
  state without the guard and would be reached first?

## Required answer format

Start with `PASS` if there are no actionable findings, otherwise `FAIL`. Then list
findings ordered by severity with file:line, a concrete triggering sequence,
expected vs actual behavior, and the smallest fix. State `No actionable findings`
when passing. Mention validation gaps separately. Keep it under ~600 words.
