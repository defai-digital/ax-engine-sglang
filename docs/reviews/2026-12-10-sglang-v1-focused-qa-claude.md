### Verdict
CHANGES

### Findings

**Blocker 1: the new `AX_GDN_CHAIN_REPLAY` anchors use the file's indentation, but they are matched against dedented source. Installation can never succeed.**
- **Where:** `ax_gdn_chain_replay.py:156-159`, `:168-170` and `:174-176`.
- **Cause:** `rebuild_function` runs `textwrap.dedent(inspect.getsource(fn))` (`compat.py:107`). Both v1 methods are indented four spaces inside their class, and no body line is shallower, so dedent removes exactly four spaces. The repo's other anchors already follow this rule: `ax_state_cap.py:98` uses 24 spaces for a line indented 28 at `memory_pool.py:933`, and the `FOLD` anchor in this same file is also four less.
- **The mismatches:**
  - The ring anchor has 20 spaces before `and (not cache_params.is_kda …`. `memory_pool.py:813` has 20, which becomes 16 after dedent.
  - The budget anchors have 20 spaces before `record_len=record_len`, 16 before `)`, and 12 before `self.hybrid_kda_config is None …`. `kv_cache_configurator.py:3699`, `:3700` and `:3706` become 16, 12 and 8 after dedent.
- **Observable failure:** every launch with `AX_GDN_CHAIN_REPLAY=1` stops at startup with `MambaPool.__init__ has 0 matches … expected 1 (SGLang changed?)`. That covers chain replay and the tree worker's chain-round replay. The failure happens before any patching, so nothing is corrupted. The CPU suite never matches anchors against real v1 source, which is why the local run passed. `gpu_runtime_check.py` reaches it only when `AX_GDN_CHAIN_REPLAY=1` is set.
- **Smallest fix:** remove four spaces from each continuation line in those three edits, in both the anchors and the replacements. Then add a CPU test that applies every `rebuild_function` edit to the pinned v1 source text, extracted with `ast` from `.upgrade-tmp/sglang-v1.0.0`.

**Major 2: dropping the GDN ring-length bypass makes tree servers larger than 16 nodes with replay fail at startup.**
- **What changed:** the latest edit removed the `not cache_params.is_kda → not self.replayssm_spec_fold` rewrite. The raw GDN fold therefore now runs v1's check that `--linear-replayssm-cache-len` is a power of two and at least max(16, D) (`memory_pool.py:789-809`).
- **Why D is large:** D is `max_speculative_num_draft_tokens()`, and `TreeSpec.resolve_max_speculative_num_draft_tokens` raises it to `tree_nodes`. Nothing in the plugin sets the cache length, so it stays at the default of 16.
- **Observable failure:** once Blocker 1 is fixed, `FC1_TREE_N=32` or `64` with `AX_GDN_CHAIN_REPLAY=1` raises `spec-verify ring too small: 16 < 32`. `config.py:361-369` accepts that combination, and 32-node tree tables are used.
- **Memory cost:** the ring is also allocated at the tree width on every physical slot, although only the width-8 chain rounds write it (about 4× per slot at 32 nodes).
- **What is correct:** since the check now guarantees the length is at least D, the new raw budget (`rawv + rawk + g + beta` at that length) never under-charges.
- **Smallest fix:** have `_plan_gdn_chain_replay` set `linear_replayssm_cache_len` to the next power of two at or above max(16, max draft tokens). Alternatively, reject tree sizes above 16 with replay explicitly. The better fix is to size the fold window by the maximum chain width.

**Minor 3: the slot fallbacks are still not upstream-equivalent.**
- `_replay_commit`'s missing-metadata branch and `track_checkpoint` still use `pool.translate_mamba_indices`, which is an identity in v1.
- The state accessor is `req_to_token_pool.mamba_pool`, while upstream uses `layer_router.part_view(STATE_PART)`. The two are the same storage on static pools.
- Neither is reachable in production on the replay lane, which requires the default layout, TP1 and no unified memory. Fix: route both through the backend's `state_pool` and `forward_state_slots`, or assert the static pool.

### Missed risks
**Confirmed:** Blocker 1 is the only confirmed defect, and it should block the commit and any replay lane. It does not affect the H200 FA3 FP8-KV lane unless that lane enables `AX_GDN_CHAIN_REPLAY`. Major 2 is a loud startup refusal, not state corruption.

**Answers to the questions:**
1. **Ring scope and budget:** the logic is right. GDN fold rings use the `size + 1` physical slots, and the budget is per slot. For KDA, `request_scoped` still equals `host_only` and the ring scope is unchanged. Native compact GDN replay cannot run while this feature is installed, which is the same as before. Blocker 1 currently prevents the patch from installing at all.
2. **Commit accessors and slots:** correct.
   - The fused and replay commits take the state from `mamba_pool.get_speculative_mamba2_params_all_layers()`. They take slots from `forward_state_slots`, which returns slots the verify step already mapped to physical IDs, including under unified memory.
   - The private chain and tree runners keep `mr.attn_backend` swapped until the next `begin_round`, so the commit reads the backend that ran the verify.
   - Non-AX rounds pass `state_slots` through unchanged, so stock EAGLE post-verify graphs and the PP relay keep working. AX tree rounds call `run_eagle_verify` without post-verify graphs.
3. **FA3 warmup with the SSM cap:** correct. The anchor occurs exactly once (`base_runner.py:689`). The warmup installs before the cap, the cap copies the marker, later backend builds return early, and a test covers the combination.

**Intentional refusals, not defects:** `AX_DRAFT_MODEL`, the TreeSpec draft-KV ring and ragged-verify rejections, and the 0.5.23-only verified rows.

**Still untested:**
- A real-pool anchor test.
- A tree → narrowed chain → tree state-parity run with replay, slot reuse and the radix-cache checkpoint path.
- An unknown that matters for the H200 run: whether its config enables replay.

These files changed during the review (latest at 00:15). The findings apply to the tree as of 00:17.
