"""Accepted-prefix GDN replay for the native width-eight DFlash2 worker and the tree worker's chain rounds."""

from functools import wraps
import sys

from .ax_dflash_activity import activity
from .compat import SGLANG_RELEASE, already_installed, check_sglang, installation, mark_installed, patch_attribute, patch_item, rebuild_function
from .config import get_config
from .runtime import current_runtime

FEATURE = "AX_GDN_CHAIN_REPLAY"
COMMIT = "_update_target_mamba_state_after_verify"
FOLD = """self.replayssm_spec_fold = bool(
        enable_linear_replayssm_spec
        and (cache_params.is_kda or self.replayssm_is_mamba2)
    )"""
_installed = False
_tree_installed = False


def track_steps(seq_lens_pre_verify, seq_lens_post_verify, commit_lens, grid):
    """Chain step whose state is the radix-cache checkpoint a round crossed, -1 for a request that crossed
    none: the rule of DFlashWorkerV2._update_target_mamba_state_after_verify. Step i is the state after
    pre + i + 1 tokens, and the checkpoint is the last multiple of `grid` the round reached."""
    import torch
    point = seq_lens_post_verify // grid * grid
    step = torch.clamp(point - seq_lens_pre_verify - 1, min=0)
    crossed = (seq_lens_pre_verify // grid != seq_lens_post_verify // grid) & (step < commit_lens.to(step.dtype))
    return torch.where(crossed, step.to(torch.int64), torch.full_like(step, -1, dtype=torch.int64))


def fold_record_len(draft_tokens):
    if draft_tokens is None:
        return None
    from sglang.srt.runtime_context import get_spec
    if str(get_spec().speculative_algorithm).upper() != "FC1_DFLASH_TREE":
        return draft_tokens
    config = get_config()
    return max(config.configured_chain_widths + config.graph_widths + config.draft_widths)


def raw_gdn_ring_bytes(cache_params, record_len):
    hv, v_dim, k_dim = cache_params.shape.temporal
    h_k = cache_params.shape.num_k_heads_per_tp
    conv_bytes = cache_params.dtype.conv.itemsize
    per_layer = (hv * record_len * v_dim * conv_bytes
                 + h_k * record_len * k_dim * conv_bytes + 2 * hv * record_len * 4)
    return per_layer * len(cache_params.layers)


def _replay_commit(original, fold):
    @wraps(original)
    def commit(self, *, batch, seq_lens_pre_verify, seq_lens_post_verify, commit_lens):
        model_runner = self.target_worker.model_runner
        pool = model_runner.req_to_token_pool
        mamba_pool = getattr(pool, "mamba_pool", None)
        if (mamba_pool is None or not mamba_pool.replayssm_spec_fold
                or mamba_pool.replayssm_is_kda or mamba_pool.replayssm_is_mamba2):
            return original(self, batch=batch, seq_lens_pre_verify=seq_lens_pre_verify,
                            seq_lens_post_verify=seq_lens_post_verify, commit_lens=commit_lens)
        if batch.forward_mode.is_idle() or commit_lens.numel() == 0:
            return
        bs = commit_lens.shape[0]
        state_slots = model_runner.attn_backend.forward_state_slots(bs, batch.mamba_track_indices)
        steps = None
        if state_slots.track is not None:
            from sglang.srt.speculative.spec_utils import mamba_track_grid

            steps = track_steps(seq_lens_pre_verify[:bs], seq_lens_post_verify[:bs], commit_lens,
                                mamba_track_grid(batch.tree_cache.page_size))
        # Both upstream accept paths already produce int32 lengths. The conv
        # scatter consumes int32 step indices, so keep the subtraction in int32.
        fold(
            spec_state=mamba_pool.get_speculative_mamba2_params_all_layers(),
            state_batch_indices=state_slots.working,
            accept_lens=commit_lens,
            last_correct_step_indices=commit_lens - 1,
            mamba_track_indices=state_slots.track,
            mamba_steps_to_track=steps,
            src_indices_raw=None,
            null_block_id=-1,
        )
        if activity is not None:
            activity.paths.add("gdn_replay")

    return commit


def _tree_round_verify(original, nodes):
    """In a tree server the pool is a replay pool, but a tree round keeps the fused tree verify: it holds
    its own per-node updates and writes the accepted path's state itself (fc1_fused, AX_SSM_POSITIONS).
    A batched tree round (AX_BTREE, one tree per request) does the same for every request."""
    @wraps(original)
    def verify(self, *, layer, query, key, value, a, b, layer_cache, ssm_states, cache_indices, query_start_loc,
               retrieve_parent_token):
        if current_runtime().kind not in ("tree", "btree"):
            return original(self, layer=layer, query=query, key=key, value=value, a=a, b=b,
                            layer_cache=layer_cache, ssm_states=ssm_states, cache_indices=cache_indices,
                            query_start_loc=query_start_loc, retrieve_parent_token=retrieve_parent_token)
        return self.kernel_dispatcher.target_verify(
            A_log=layer.A_log, dt_bias=layer.dt_bias, q=query, k=key, v=value, a=a, b=b, ssm_states=ssm_states,
            cache_indices=cache_indices, query_start_loc=query_start_loc, intermediate_states_buffer=None,
            intermediate_state_indices=None, cache_steps=current_runtime().tree_nodes or nodes,
            retrieve_parent_token=retrieve_parent_token, stable_rows=False)

    return verify


def install_tree(worker, nodes):
    """Chain rounds of the tree worker (FC1_DFLASH_TREE) commit by the replay fold; tree rounds keep the
    fused tree verify. `worker` is the generated DFlashTreeWorkerV2."""
    if already_installed(sys.modules[__name__], "_tree_installed"):
        return
    from sglang.kernels.ops.attention.linear.gdn_replayssm_spec_fold import (
        commit_gdn_replayssm_fold_after_verify,
    )
    from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend

    with installation():
        patch_attribute(worker, COMMIT, _replay_commit(getattr(worker, COMMIT), commit_gdn_replayssm_fold_after_verify))
        patch_attribute(GDNAttnBackend, "_replayssm_fold_target_verify",
                        _tree_round_verify(GDNAttnBackend._replayssm_fold_target_verify, nodes))
        mark_installed(sys.modules[__name__], "_tree_installed")
    print(f"ax-engine-sglang: tree worker chain rounds commit by GDN replay ({FEATURE}=1)", flush=True)


def install():
    if already_installed(sys.modules[__name__]):
        return
    if check_sglang(get_config()).split("+")[0] != SGLANG_RELEASE:
        raise RuntimeError(f"{FEATURE} requires SGLang {SGLANG_RELEASE}")

    from sglang.kernels.ops.attention.linear.gdn_replayssm_spec_fold import (
        commit_gdn_replayssm_fold_after_verify,
    )
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
    from sglang.srt.mem_cache.memory_pool import MambaPool
    from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

    # GDN raw records are indexed by persistent state slot, as are the fold's reads.
    pool_init = rebuild_function(MambaPool, "__init__", (
        (FOLD, "self.replayssm_spec_fold = bool(enable_linear_replayssm_spec)", 1),
        ("if enable_linear_replayssm_spec and not cache_params.is_kda",
         "if enable_linear_replayssm_spec and not self.replayssm_spec_fold", 1),
        ("record_len = (\n"
         "                    speculative_num_draft_tokens",
         "record_len = (\n"
         "                    _ax_gdn_fold_width(speculative_num_draft_tokens)", 1),
        ("if enable_linear_replayssm_spec and cache_params.is_kda:",
         "if enable_linear_replayssm_spec and self.replayssm_spec_fold:", 1),
        ("enable_linear_replayssm_spec\n"
         "                and (not cache_params.is_kda or replayssm_request_ring)",
         "enable_linear_replayssm_spec\n"
         "                    and cache_params.is_kda and replayssm_request_ring", 1),
    ), feature=FEATURE)
    replay_model = rebuild_function(KVCacheConfigurator, "_replayssm_spec_model", (
        ("self.hybrid_gdn_config is not None",
         "(self.hybrid_gdn_config is not None and self.spec_algorithm.is_dflash())", 1),
    ), feature=FEATURE)

    budget = rebuild_function(KVCacheConfigurator, "_handle_max_mamba_cache", (
        ("record_len = get_exec().mamba.linear_replayssm_cache_len",
         "record_len = (_ax_gdn_fold_width(max_speculative_num_draft_tokens())\n"
         "                      if self.hybrid_gdn_config is not None\n"
         "                      else get_exec().mamba.linear_replayssm_cache_len)", 1),
        ("config.mamba2_cache_params.replayssm_ring_bytes_per_req(\n"
         "                record_len=record_len\n"
         "            )",
         "(_ax_raw_gdn_ring_bytes(config.mamba2_cache_params, record_len)\n"
         "                 if self.hybrid_gdn_config is not None else\n"
         "                 config.mamba2_cache_params.replayssm_ring_bytes_per_req(record_len=record_len))", 1),
        ("request_scoped = (\n"
         "        replayssm_active\n"
         "        and not mamba2_replay\n"
         "        and (self.hybrid_kda_config is None or host_only_mamba_checkpoint())\n"
         "    )",
         "request_scoped = (\n"
         "        replayssm_active\n"
         "        and not mamba2_replay\n"
         "        and self.hybrid_kda_config is not None\n"
         "        and host_only_mamba_checkpoint()\n"
         "    )", 1),
    ), feature=FEATURE)
    commit = _replay_commit(getattr(DFlashWorkerV2, COMMIT), commit_gdn_replayssm_fold_after_verify)

    with installation():
        patch_item(pool_init.__globals__, "_ax_gdn_fold_width", fold_record_len)
        patch_item(budget.__globals__, "_ax_gdn_fold_width", fold_record_len)
        patch_item(budget.__globals__, "_ax_raw_gdn_ring_bytes", raw_gdn_ring_bytes)
        patch_attribute(MambaPool, "__init__", pool_init)
        patch_attribute(KVCacheConfigurator, "_replayssm_spec_model", replay_model)
        patch_attribute(KVCacheConfigurator, "_handle_max_mamba_cache", budget)
        patch_attribute(DFlashWorkerV2, COMMIT, commit)
        mark_installed(sys.modules[__name__])
