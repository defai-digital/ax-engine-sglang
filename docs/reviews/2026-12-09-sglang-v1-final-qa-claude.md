### Verdict
CHANGES

### Findings

**Blocker 1: the fused tree commit and the GDN replay commit call a pool method that v1 removed.**
- **Where:** `fc1_fused.py:224`, `:257`, `:279` (and `:285` under `AX_DBG`), plus `ax_gdn_chain_replay.py:72`. All of them call `target_worker.model_runner.req_to_token_pool.get_speculative_mamba2_params_all_layers()`.
- **Why it fails:** in v1, `HybridReqToTokenPool` (`memory_pool.py:1422-1767`) has no such method, and there is no `__getattr__` fallback. The method now exists only on `MambaPool` (`memory_pool.py:1146`) and the state layout (`kv/layout/state.py:351`). Upstream v1 reaches it through `model_runner.token_to_kv_pool.layer_router.part_view(STATE_PART)` (`spec_utils.py:1249`) or the backend's `state_pool` (`hybrid_linear_attn_backend.py:98`).
- **Observable failure:** `AttributeError` at the first state commit.
  - In a tree round: every branch of `fused_commit` that reaches its own snapshot code.
  - In a stock DFlash or tree-worker chain round with `AX_GDN_CHAIN_REPLAY=1`: as soon as `mamba_pool.replayssm_spec_fold` is true.
- **Why tests missed it:** the import/install checks never run a commit, and `test_gdn_chain_replay.py:38-39` mocks the method.
- **Smallest fix:** call `pool.mamba_pool.get_speculative_mamba2_params_all_layers()`. `_replay_commit` already holds `mamba_pool`, so it only needs that one line changed. Better still, use the state view from `layer_router.part_view(STATE_PART)`. Add a CPU test that checks the method exists on the real v1 `HybridReqToTokenPool` class instead of a Mock.

**Major 2 (gated): the fused tree commit may write to the wrong state slots.**
- **Where:** `fc1_fused.py:203`, `:225`, `:258`, `:280`. They resolve slots with `pool.translate_mamba_indices(pool.get_mamba_indices(...))`.
- **Why it can go wrong:** in v1 that call is an identity kept only for outside integrations (`memory_pool.py:1699-1704`). SGLang itself maps slots through `runner_ids.state_ids(pool.state_sub_pool)` (`hybrid_linear_attn_backend.py:110,202-207`). The verify kernels therefore read and write through `forward_metadata.mamba_cache_indices`.
- **Observable failure:** if the allocator hands out virtual slot IDs (unified memory), the accepted state silently goes to the wrong slots and corrupts state.
- **Smallest fix:** take slots from `attn_backend.forward_state_slots(bs, batch.mamba_track_indices)`, as v1's own commit does. Otherwise, reject unified memory when the tree runs.

**Minor 3: `TreeSpec.resolve_max_speculative_num_draft_tokens` can crash on an unresolved width.**
- **Where:** `plugin.py:35-43`.
- **Failure:** when `speculative_num_draft_tokens` is not resolved yet, `resolved` is `None`, so `max(None, ...)` raises `TypeError`. Upstream's contract allows `None` here (`spec_info.py:274`, `overrides.py:2205-2206`).
- **Smallest fix:** `if resolved is None or not config.tree_requested: return resolved`.

**Minor 4: two opt-in features do not work with chain narrowing in the generated worker.**
- **Draft KV ring:** `ring_block_locs` keeps the full block width, so `cache_loc.view(verify_out_cache_loc_2d.shape)` raises once `wid < block` (`dflash_worker_v2.py:4539-4547`).
- **Verify planner:** `_plan_verify` builds a ragged layout from the full-block draft confidence (`:4291`), which can exceed `wid`.
- **Smallest fix:** reject `speculative_dflash_draft_kv_ring` and the ragged verify planner when `FC1_DFLASH_TREE` is in use.

**Minor 5: the tree draft-KV append drops the new sliding-window argument.**
- **Where:** `fc1_branch64._append_draft_kv` does not pass v1's `swa_cache_loc`.
- **Failure:** a drafter with sliding-window layers would miss its window writes.
- **Smallest fix:** pass `swa_cache_loc=w._draft_write_ids(plan, IdSpaceKind.SLIDING_WINDOW)` with the same column slice, or reject sliding-window drafters for the tree.

**Minor 6: AX_GDN_VERIFY_VIEWS can turn itself off silently.**
- **Where:** `ax_gdn_verify_views.views_supported` reads `backend.req_to_token_pool.mamba_pool`.
- **Failure:** v1 backends hold `state_pool`. On a request table without `mamba_pool`, the feature quietly switches off. Outputs are unchanged; only the speed-up is lost.
- **Smallest fix:** read `backend.state_pool`.

**Minor 7: old version text remains.** `0.5.23` still appears in runtime error and docstring text, for example `ax_chain.py:466` and `ax_draft.py:97`. `doctor.py` still has the `"0.5.22"` hooks check, which is dead but harmless.

### Missed risks
**Confirmed defects:** Blocker 1 is a definite v1 API break that the current tests mock away. It should block the final commit, and any end-to-end run that uses fused tree rounds or GDN chain replay will raise at its first commit. The in-progress H200 FA3 FP8-KV run is still unconfirmed. If its configuration does tree rounds or replay commits on a GDN target, it should be expected to fail there.

**Checked and found sound:**
- Narrowing keeps tokens, positions, `positions_2d`, the write IDs (re-planned at `wid` with the same `seq_lens_cpu` source) and the shape of the draft-append IDs consistent.
- The tree commit is reached through `eagle_worker_common`'s module global, so the patch covers it.
- Stock DFlash commits through `_update_target_mamba_state_after_verify`. Patching `spec_utils` only adds a loud failure for pipeline-parallel relay or EAGLE post-verify graphs, both of which pass `state_slots`.
- The `ax_dflash_plan` edits keep the host and device KV indptr consistent, and `window is None` is the right full-attention test.
- v1's native FA3 descale expansion covers the tree-suffix and sliding-window spec calls, since both pass `cu_seqlens_q`.

**Still needs tests, not yet shown to be defects:**
- A real-pool CPU or GPU test of both commit paths.
- A GPU run of tree, batched-tree and narrowed chain rounds with `AX_GDN_CHAIN_REPLAY` and `FC1_FUSED`.
- `ax_state_cap` against v1's `MambaPool`.
- Unified memory.
- Accuracy and determinism against stock DFlash on about 200 prompts.
