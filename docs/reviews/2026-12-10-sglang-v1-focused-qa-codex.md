### Verdict

CHANGES

### Findings

1. **Blocker — `AX_DFLASH_KV_GRAPH=1` crashes on the first prefill.** The wrapper in `ax_dflash_kv_graph.py:66–74` does not accept `swa_cache_loc` or `projected`. Upstream v1 passes `swa_cache_loc` on every prefill append, even when it is `None` (`dflash_worker_v2.py:3819–3831`), and passes `projected` from the auxiliary graph path (`:2782–2790`). I reproduced both keyword failures against the wrapper without CUDA. Accept and forward both arguments, and bypass the AX graph when either sliding-window locations or preprojected inputs are supplied.

2. **Major — The raw GDN ring now has the right slot count, but its byte budget still prices the compact ring.** `ax_gdn_chain_replay.py:143–169` aligns allocation and budgeting on `size + 1` physical slots. Allocation uses the maximum resolved verify width and stores raw K, raw V, gate and beta (`memory_pool.py:829–892`). The budget still uses `linear_replayssm_cache_len` and the compact-ring formula (`kv_cache_configurator.py:3695–3713`, `mamba_utils.py:127–157`). It can overcharge an 8-wide chain and undercharge a 32- or 64-node tree, leaving less KV memory than planned and risking startup OOM. Price the actual raw tensors at the allocation’s resolved width using the same raw-fold predicate. Keep the existing KDA and native compact calculations.

3. **Major — Unified-memory DFlash accepts the AX replay flag but runs native compact replay.** `defaults.py:288–326` does not reject unified memory. The AX installer patches the static `MambaPool` path, but unified storage builds a `StateView` whose GDN `replayssm_spec_fold` remains false (`kv_cache_configurator.py:1183–1214`, `kv/layout/state.py:304–317`). The AX commit therefore delegates back to stock (`ax_gdn_chain_replay.py:49–53`). Reject `AX_GDN_CHAIN_REPLAY=1` with unified memory until its raw allocation and commit are ported together. This is separate from upstream’s existing refusal of `FC1_DFLASH_TREE` with unified memory (`kv_cache_hook.py:678–697`).

### Missed risks

On the ordinary pool, the fused and replay commits now use the pool accessor and the forward’s physical working and checkpoint slots. Stock EAGLE/PP still receives explicit `state_slots` unchanged. FA3 warmup is installed before the SSM cap, and repeated backend construction preserves both wrappers. The NVFP4 write API, tree SWA append, and plan-fixture keyword fixes check out by inspection. The AX Draft, draft-KV-ring, non-static ragged, and unqualified `verified` refusals are intentional. The findings block the commit as written and any H200 lane that enables the affected options, but they do not block a snapshot-backed FA3 FP8-KV diagnostic with those options off. That run has not passed yet. Before qualification, verify graph replay and eager fallback, plus token and state parity across tree → narrow chain → tree with noncontiguous acceptance, a checkpoint crossing, and physical slot reuse above the request-row limit.
