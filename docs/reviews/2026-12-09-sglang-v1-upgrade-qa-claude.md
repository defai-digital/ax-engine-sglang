### Verdict
CHANGES

I only read the code. I couldn't run any probe scripts or `git diff` against the upstream checkout. Every finding below comes from reading AX HEAD `85dde78` alongside `.upgrade-tmp/sglang-v1.0.0`.

### Findings

**Blocker 1: the generated tree worker references a variable v1 no longer defines.** The "tree verify branch" edit in `worker_gen.py:47-50` passes and reassigns `kv_loc_plan`. v1's `dflash_worker_v2.py` never defines `kv_loc_plan`. It plans `iteration_ids = runner_ids.plan(...)` at line 4018 instead. Because the edit itself assigns `kv_loc_plan`, Python treats it as a local, so the first round with `FC1_BRANCH_PILOT=1` (a default) raises `UnboundLocalError`. The anchor still matching hides this. The same rename breaks three other places:
- `fc1_branch64.py:50,135` builds `EagleVerifyInput(..., kv_loc_plan=plan)`. v1's `EagleVerifyInput` has `iteration_ids` (`eagle_info.py:41`) and no `kv_loc_plan`, so this raises `TypeError`.
- `ax_chain.narrow` (`ax_chain.py:898`) still takes and returns `kv_loc_plan`.
- `ax_verify_attention.py:79` reads `batch.kv_loc_plan`.

Fix: port all four places to `IterationIds`, and make `narrow` also narrow `iteration_ids` and `positions_2d`.

**Blocker 2: every tree round's verify call is missing a new required argument.** `fc1_branch64.py:54,139` calls `run_eagle_verify(...)` without `speculative_runtime_hooks`. In v1 that is a required keyword-only parameter (`eagle_worker_common.py:769-772`), so every call raises `TypeError`. Fix: pass the stock hooks object. Also decide explicitly that `post_verify_graphs` stays `None` for TreeSpec, and add a test that compares AX's call keywords against `inspect.signature(run_eagle_verify)`.

**Blocker 3: CUDA-graph capture breaks when the branch pilot is on.** `plugin.py` replaces `DecodeCudaGraphRunner.get_spec_info` with `tree_capture_info(self, num_tokens)`. v1 calls `self.get_spec_info(num_tokens, ragged_verify_layout=...)` (`decode_cuda_graph_runner.py:1225`), which raises `TypeError` during capture. Fix: accept `ragged_verify_layout` and pass it to `original`.

**Major 4: chain-round narrowing doesn't cover v1's new verify paths.** v1's `forward_batch_generation` added several paths:
- compact verify (`_plan_verify`, then `_run_compact_verify` with `VerifyWindow(positions_2d, iteration_ids, ...)`)
- the megakernel tail and accept paths. `_tail_on_megakernel` uses `_draft_write_ids(iteration_ids)` and skips the Mamba commit when `tail_done` is set.
- hisparse accept commits
- `on_publish(..., confidence=)`

`ax_chain.narrow` only rewrites `draft_tokens`, `positions`, the cache locations and `block_size`. If any of these paths runs on a narrowed chain round, it uses full-width `positions_2d` / `iteration_ids` and can write KV to the wrong slots. Separately, `verify_branch` returns early, so it skips the hisparse commit, the grammar barrier, the acceptance estimator and the info dumper. Fix: for TreeSpec, refuse at startup if the verify planner, megakernel tail/accept, or hisparse is active, and test that check. Port them later only if needed.

**Major 5: the fused tree commit patch can be silently bypassed.** `fc1_fused.py:130,330` patches `eagle_worker_common.commit_mamba_states_after_verify`. In v1 that function lives in `spec_utils.py:1220`. `run_eagle_verify` still calls the re-exported module global, so the patch applies there. But `eagle_post_verify_graphs.py:230` and `scheduler_pp_mixin.py:1440` import it from `spec_utils` at call time, which skips AX's fused commit with no error and leaves the SSM state wrong. v1 also added a `state_slots` parameter that AX's `fused_commit` signature doesn't accept. Fix: patch both module attributes, accept `state_slots`, and fail fast when it is not `None`, until the new `ForwardStateSlots` / `ring_rows` semantics are checked.

**Major 6: pinning to 1.0.0 makes default launches fail on several GPU families.**
- `ax_gdn_chain_replay`, `ax_nvfp4_humming`, `ax_nvfp4_b12x` and `ax_draft` raise "requires SGLang 0.5.23".
- `defaults.py:538` turns `AX_GDN_CHAIN_REPLAY` on automatically, and `defaults.py:362` does the same for `AX_NVFP4_HUMMING`, on some GPU families. On v1, those default launches (SM100/SM110/SM120) fail at startup.
- Several rewrite anchors already fail on v1, which is the correct fail-fast behaviour but means those features are unusable:
  - The `KVCacheConfigurator._build_hybrid_req_pool` anchor (`and self.hybrid_kda_config is None\n    ):`) has 0 matches.
  - The FlashInfer `call_begin_forward` `DFLASH_VERIFY` anchor used by `ax_dflash_plan` has 0 matches.
  - The DFlash worker's `verify_host_seq_lens` block is now one indentation level deeper.

Fix: each feature that isn't ported should raise a clear "not ported to SGLang 1.0.0" error. `defaults`, `doctor`, `qualification` and `AX_QUALITY_PROFILE=verified` (`config.py:580`) must never select those features on v1.

**Major 7 (unverified): buffers may be sized smaller than the tree's verify width.** v1's custom-algorithm contract adds `resolve_max_speculative_num_draft_tokens` (`spec_registry.py:121`). v1 sizes KV tail slots and the speculative SSM/KV buffers from `max_speculative_num_draft_tokens()` (`kv_cache_configurator.py`, `allocation_sizing.py:49`). TreeSpec doesn't override it, so the default returns the resolved `speculative_num_draft_tokens`. AX's verify width (`current_runtime().tree_nodes`, adaptive or live tables, `draft_width_override`) can be larger than that in tree configs that aren't tree64. Fix: override it to return the largest of the configured width, `tree_nodes` and every width in the adaptive tables. Add a CPU test.

**Answer to Q2 (FA3 descales).** For FA3, v1's own handling covers both the TreeSpec suffix path and the SWA path:
- **Suffix:** `TreeSpec.is_eagle()` delegates to `DFLASH`, so it returns `False`. The tree therefore skips the fused merge and the `max_tree_depth` truncation and goes through `_forward_suffix_attention`. That function passes `cu_seqlens_q`, since the fixed-length branch applies only to FA4 with empty kwargs.
- **SWA:** SWA layers never use the cascade path, and the `swa_spec_metadata` branch passes its own `cu_seqlens_q` (line 1969). The context-parallel path passes one too.
- **Equivalence:** `flash_attn_with_kvcache` (lines 454-467) expands `k_descale[:1]` to that row count. This matches AX's `layer.k_scale.expand((rows, tp_k_head_num))`.

So drop `_rebuild_fa3_tree_extend` and `_expand_tree_fa3_descales` on v1. Replace them with a test: under FP8 KV, the descale rows reaching a stubbed `_fa_kernels[3][1]` must equal the `cu_seqlens_q` rows for the suffix and SWA calls.

**Keep these two fixes:**
- **Warmup mask.** `create_dummy_verify_input` still builds a mask-less `DFlashVerifyInput` for the DFlash family (`spec_info.py:511-515`). The `_dummy_run` anchor (line 689) and the locals it needs (`mr`, `capture_forward_mode`, `buffers.custom_mask`) still exist.
- **Drafter `topk=1`.** FA3 still reads `speculative_eagle_topk` (line 261).

**Minor:**
- `check_sglang` matches exact strings. A source checkout can report `0.0.0.dev0` or an rc string, so qualify from a built wheel.
- The `is_*` delegate loop runs at import time. It passes `_assert_custom_spec_algo_conforms`, but TreeSpec now inherits every `is_dflash_family()` branch in v1, including LiLiCorr, megakernel and DSpark planner code paths. Those branches should be audited on purpose.
- The `worker_gen` docstrings and `TESTED` still describe 0.5.22.

### Recommended plan
1. Set `TESTED_SGLANG = ("1.0.0",)` and pin `sglang==1.0.0`. Remove the 0.5.22 resolution-hook fallbacks (`defaults.py:1264-1277`, `doctor.py:211`). Keep 0.5.23 only on a v0.8.x maintenance tag. Branching on version inside the hot path would double the test matrix with no GPU coverage.
2. Port the three blockers: `IterationIds`, `speculative_runtime_hooks`, and `get_spec_info(ragged_verify_layout)`.
3. Guard TreeSpec against the paths it doesn't support: compact verify, megakernel tail/accept, hisparse, and post-verify graphs.
4. Fix the fused commit patch (both modules, plus `state_slots`). Add the `resolve_max_speculative_num_draft_tokens` override.
5. Drop the FA3 descale rewrite. Keep the warmup-mask and drafter-topk fixes.
6. Leave each other `rebuild_function` user as either ported or an explicit not-ported error. Gate `defaults` so it never selects an unported feature.
7. **CPU gates:**
   - Generate the worker from the v1 file, then run a symbol check: every name the inserted edits read must be assigned earlier in the same function.
   - Import the generated module with sglang 1.0.0 installed.
   - Signature tests for `run_eagle_verify`, `get_spec_info`, `EagleVerifyInput` / `DFlashVerifyInput` fields, `commit_mamba_states_after_verify`, `_replayssm_fold_target_verify` and `_select_recurrent_launch_config`.
   - An inventory test: each `rebuild_function` user either applies or raises the documented error.
   - TreeSpec passes the conformance check.
   - A defaults test for every GPU family.
   - The existing install/rollback tests.
   - The full suite: `python -m unittest discover -s ax-engine-sglang/tests`.
8. **H200 gates:**
   - `gpu_runtime_check.py` on v1.
   - Start the FA3 tree target plus drafter with CUDA graphs, under both BF16 and FP8 KV. Logs must show both tree and chain rounds.
   - Greedy parity against target-only decoding on about 200 prompts.
   - Mixed C1/C4/C8 traffic with grammar and logprobs.
   - Radix and Mamba-track state reuse: a multi-turn prefix hit must match a cold run.
   - An injected install failure, then a clean start in the same process.
   - Fresh performance against native v1 DFlash, labelled as a new measurement. 0.5.23 numbers stay historical.

### Missed risks
**Confirmed by reading the code:**
- the `kv_loc_plan` → `IterationIds` rename
- the new required `speculative_runtime_hooks` argument
- the new `ragged_verify_layout` argument
- the move of `commit_mamba_states_after_verify` to `spec_utils`, with callers that bypass the re-export
- the new `resolve_max_speculative_num_draft_tokens` contract
- the dead `ax_gdn_chain_replay` and `ax_dflash_plan` anchors
- v1's descale expansion inside `flash_attn_with_kvcache`

**Hypotheses I did not verify:**
- the semantics of v1's `ForwardStateSlots` / `ring_rows` versus AX's Mamba slot translation in `fc1_fused` and `ax_btree`
- whether v1's megakernel or LiLiCorr paths turn on by default on H200
- interactions between the overlap scheduler and `on_publish(confidence=)`
- a FlashInfer version bump in v1. The FlashInfer cubin must match the pinned version, and `ax_rng` is written against FlashInfer 0.7.2.
- `ax_chain`, `ax_state_cap`, `ax_qsa`, `ax_ple`, `ax_dflash_kv_*` and `ax_dflash_draft_vocab`

None of these were audited. Each needs the same anchor-plus-signature inventory before H200 runs.
