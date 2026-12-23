"""AX_SSM_POSITIONS=<p>: size the GDN intermediate SSM state cache for p draft positions.

SGLang keeps, for speculative verify on hybrid linear-attention models, one intermediate SSM state
per slot and per draft position ([layers, slots + 1, speculative_num_draft_tokens, H, V, K]). With
the 16-node tree that is 16 positions per slot: about 146 GB for Qwen3.8-27B at 64 slots, which does
not fit next to the KV cache on one B200. Only chain rounds need the cache: a tree round commits its
accepted state straight into the slot's persistent state (fc1_fused, when this cap is on), and the
chain runs at width <= p. With p = 8 the cache is the size of stock chain 8.

Conv windows keep the full draft count for rollback. Lossless tuple verify keeps its full
window, and ReplaySSM has no snapshots. The fused tree also uses POS to select its direct commit.
"""
from __future__ import annotations

from functools import partial
import sys
from ax_engine_sglang.config import get_config
from ax_engine_sglang.compat import already_installed, installation, mark_installed, patch_attribute, patch_item, rebuild_function

_rebuild = partial(rebuild_function, feature="AX_SSM_POSITIONS")

POS = get_config().ssm_positions
_installed = False


def positions(n):
    """Draft positions to reserve in the intermediate SSM cache for a draft count n."""
    if n is None or not POS:
        return n
    return min(int(n), POS)


def snapshot_bytes(cache_params, width, full_bytes):
    hv, v_dim, k_dim = cache_params.shape.temporal
    omitted = width - positions(width)
    bytes_per_position = len(cache_params.layers) * hv * v_dim * k_dim * cache_params.dtype.temporal.itemsize
    return full_bytes - omitted * bytes_per_position


_dummy_runs = [0]   # depth of BaseRunner._dummy_run (FlashInfer autotune / PP DeepGEMM warmup forwards)


def mark_dummy_run(native):
    """Count SGLang's warmup dummy forwards, the only callers allowed past guard_verify's check."""
    def _dummy_run(self, *args, **kwargs):
        _dummy_runs[0] += 1
        try:
            return native(self, *args, **kwargs)
        finally:
            _dummy_runs[0] -= 1
    _dummy_run._ax_fa3_tree = getattr(native, "_ax_fa3_tree", False)
    return _dummy_run


def guard_verify(native):
    """Keep SGLang's GDN verify kernel inside the capped intermediate SSM cache.

    The kernel writes one snapshot per draft token at row * pitch + step, with the pitch taken from
    the buffer (POS here). Chain widths fit the cap and tree hooks either bypass the cache or flatten
    its rows. The FlashInfer autotune dummy forward (BaseRunner._dummy_run, before any graph
    capture sets the round kind) verifies max_running_requests rows at the tree's full draft count:
    rows overlap and the last GDN layer writes past the end of the cache (illegal address). The dummy
    only needs the GEMM shapes, so its snapshot rows are set to -1, which the kernel skips (no
    snapshot reads or writes). Anywhere else the overflow is a bug and fails loudly."""
    def target_verify(self, *args, intermediate_states_buffer=None, intermediate_state_indices=None,
                      cache_steps=0, **kwargs):
        if (intermediate_states_buffer is not None and intermediate_state_indices is not None
                and cache_steps > intermediate_states_buffer.shape[1]):
            if not _dummy_runs[0]:
                raise RuntimeError(
                    f"ax-engine: GDN verify of {cache_steps} draft tokens per request exceeds the "
                    f"{intermediate_states_buffer.shape[1]} positions of the capped SSM cache (AX_SSM_POSITIONS)")
            intermediate_state_indices = intermediate_state_indices.new_full(intermediate_state_indices.shape, -1)
        return native(self, *args, intermediate_states_buffer=intermediate_states_buffer,
                      intermediate_state_indices=intermediate_state_indices, cache_steps=cache_steps, **kwargs)
    return target_verify


def install():
    if already_installed(sys.modules[__name__]) or not POS:
        return
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
    from sglang.srt.mem_cache.memory_pool import MambaPool

    replay = get_config().gdn_chain_replay   # ReplaySSM allocates no intermediate SSM cache to cap
    # allocation: only the intermediate SSM cache (the line before temporal_state_shape[0])
    init = None if replay else _rebuild(MambaPool, "__init__", [(
        "speculative_num_draft_tokens,\n                        temporal_state_shape[0],",
        "_ax_ssm_positions(speculative_num_draft_tokens),\n                        temporal_state_shape[0],",
        1)])
    intermediate_bytes = None if replay else _rebuild(KVCacheConfigurator, "_spec_intermediate_bytes", [(
        "return (\n"
        "            stage_per_req\n"
        "            * n_slots\n"
        "            * (\n"
        "                max_speculative_num_draft_tokens()\n"
        "                or get_spec().speculative_num_draft_tokens\n"
        "            )\n"
        "        )",
        "params = self.mambaish_config.mamba2_cache_params\n"
        "        width = max_speculative_num_draft_tokens() or get_spec().speculative_num_draft_tokens\n"
        "        topk = get_spec().speculative_eagle_topk\n"
        "        full_bytes = spec_intermediate_bytes_per_req(params, width, speculative_eagle_topk=topk)\n"
        "        return round(_ax_snapshot_bytes(params, width, full_bytes) * pp_layer_scale) * n_slots",
        1)])
    budget = None if replay else _rebuild(KVCacheConfigurator, "_handle_max_mamba_cache", [
        ("D = max_speculative_num_draft_tokens()",
         "D = max_speculative_num_draft_tokens()\n"
         "            snapshot_row = (per_req * D if self._linear_lossless_verify_enabled()\n"
         "                            else self._spec_intermediate_bytes(1, per_req, pp_layer_scale))", 1),
        ("spec_pre_alloc_rows * per_req * D", "spec_pre_alloc_rows * snapshot_row", 1),
        ("per_req * (1 + D) - extra_per_slot", "per_req - snapshot_row - extra_per_slot", 1),
        ("per_req * (1 + D / ratio) + extra_per_slot", "per_req + snapshot_row / ratio + extra_per_slot", 1),
    ])
    from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel
    from sglang.srt.model_executor.runner.base_runner import BaseRunner
    # A failed anchor must leave allocation and budget paired.
    with installation():
        if not replay:
            patch_item(init.__globals__, "_ax_ssm_positions", positions)
            patch_item(intermediate_bytes.__globals__, "_ax_snapshot_bytes", snapshot_bytes)
            patch_attribute(MambaPool, "__init__", init)
            patch_attribute(KVCacheConfigurator, "_spec_intermediate_bytes", intermediate_bytes)
            patch_attribute(KVCacheConfigurator, "_handle_max_mamba_cache", budget)
        patch_attribute(TritonGDNKernel, "target_verify", guard_verify(TritonGDNKernel.target_verify))
        patch_attribute(BaseRunner, "_dummy_run", mark_dummy_run(BaseRunner._dummy_run))
        mark_installed(sys.modules[__name__])
    if not replay:
        print(f"[ax_state_cap] snapshot cache cap is {POS} draft positions per slot", flush=True)


def check_widths(widths, nn):
    """Start-up guard: every chain width must fit the capped cache (a chain round at the tree's width
    runs SGLang's own verify, which writes one position per draft token); tree rounds bypass it."""
    if not POS:
        return
    bad = [w for w in widths if w and int(w) > POS]
    if bad:
        raise RuntimeError(f"ax-engine: AX_SSM_POSITIONS={POS} but chain widths {bad} need more positions")
