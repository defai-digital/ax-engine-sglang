# SPDX-License-Identifier: Apache-2.0
# See NOTICE for upstream attribution.
# ax-engine-sglang (`SGLANG_PLUGINS=ax-engine`); adapted from DForkTree v0.1.0 fc1_plugin.py.
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_registry import CustomSpecAlgo
from .config import get_config, server_args_error, startup_config
from .compat import check_sglang, installation, patch_attribute
from .runtime import current_runtime
_registered = False
_tree_installed = False

class TreeSpec(CustomSpecAlgo):

    def handle_server_args(self, server_args):
        from sglang.srt.arg_groups.overrides import declare_resolution, resolving_view

        config = get_config()
        # The native handler can resolve the block size from the drafter checkpoint.
        SpeculativeAlgorithm.DFLASH.handle_server_args(server_args)
        error = server_args_error(config, resolving_view(server_args))
        if error:
            raise ValueError(error)
        _install_tree()
        # A chain-only server captures its main graph with the same backend mode it uses at replay.
        declare_resolution(server_args, 'fc1_chain_tree', speculative_eagle_topk=2 if config.tree else 1)
        if config.tree64:
            declare_resolution(server_args, 'fc1_tree64', speculative_num_draft_tokens=config.tree_nodes, speculative_num_steps=config.draft_block - 1)
for name, value in vars(SpeculativeAlgorithm).items():
    if name.startswith(('is_', 'supports_')) or name in ('need_topk', 'has_draft_kv', 'carries_draft_hidden_states', 'create_future_map', 'build_disagg_draft_input', 'get_num_tokens_per_req_for_target_verify'):

        def delegate(self, *args, _name=name, **kwargs):
            return getattr(SpeculativeAlgorithm.DFLASH, _name)(*args, **kwargs)
        setattr(TreeSpec, name, delegate)

def register():
    global _registered
    if _registered:
        return
    # Validate every cross-option constraint before changing upstream objects.
    config, provisional = startup_config()
    check_sglang(config)
    with installation():
        from . import defaults   # ax-engine-sglang: model/GPU-derived launch defaults (AX_AUTO_DEFAULTS=0 disables)
        defaults.install()
        _install_fixes(config)
        # A provisional launcher config still lacks the resolved defaults; TreeSpec.handle_server_args
        # installs the tree after resolution. Scheduler processes inherit the resolved environment.
        if config.tree_requested and not provisional:
            _install_tree()

        @SpeculativeAlgorithm.register('FC1_DFLASH_TREE', supports_overlap=True, spec_class=TreeSpec)
        def factory(server_args):
            _install_tree()
            from fc1_dflash_worker import DFlashTreeWorkerV2
            return DFlashTreeWorkerV2
    _registered = True


def _install_fixes(config):
    import sys
    directory = str(__import__('pathlib').Path(__file__).resolve().parent)
    patch_attribute(sys, 'path', [directory, *(p for p in sys.path if p != directory)])
    import ax_rng   # ax-engine-sglang: flashinfer sampling offset reuse (sampled decoding), AX_FI_OFFSET_FIX
    ax_rng.install()
    if config.gdn_chain_replay:
        from . import ax_gdn_chain_replay
        ax_gdn_chain_replay.install()
    if config.ax_draft_model:
        from . import ax_draft
        ax_draft.install(config.ax_draft_model)
    if config.dflash_kv_graph:
        from . import ax_dflash_kv_graph
        ax_dflash_kv_graph.install()
    if config.dflash_kv_direct:
        from . import ax_dflash_kv_direct
        ax_dflash_kv_direct.install()
    if config.dflash_plan_reuse:
        from . import ax_dflash_plan
        ax_dflash_plan.install()
    if config.dflash_draft_vocab:
        from . import ax_dflash_draft_vocab
        ax_dflash_draft_vocab.install()
    if config.nvfp4_b12x_down128:
        from . import ax_nvfp4_b12x
        ax_nvfp4_b12x.install()
    if config.nvfp4_humming:
        from . import ax_nvfp4_humming
        ax_nvfp4_humming.install()
    if config.norm_fp4:
        from . import ax_norm_fp4
        ax_norm_fp4.install()
    if config.gdn_verify_tiles:
        from . import ax_gdn_verify_tiles
        ax_gdn_verify_tiles.install()
    if config.gdn_verify_views:
        from . import ax_gdn_verify_views
        ax_gdn_verify_views.install()
    if config.gdn_verify_conv:   # after the tiles: it wraps their conv launch
        from . import ax_gdn_verify_conv
        ax_gdn_verify_conv.install()
    if config.gdn_prefill_pool:
        from . import ax_gdn_prefill_pool
        ax_gdn_prefill_pool.install()
    if config.gdn_prefill_graph:
        from . import ax_gdn_prefill_graph
        ax_gdn_prefill_graph.install()
    if config.gdn_chain_replay:
        from . import ax_dflash_activity
        ax_dflash_activity.install()
    if config.nvfp4_verify_parity:
        from . import ax_nvfp4_verify, ax_verify_attention
        ax_nvfp4_verify.install(config.nvfp4_parity_rows)
        ax_verify_attention.install()
    if config.eagle_joint_sampling:
        from . import ax_eagle_sampling
        ax_eagle_sampling.install()
    if config.gdn_unpacked_decode:
        from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel
        patch_attribute(TritonGDNKernel, "supports_packed_decode", False)
    if config.nvfp4_verify_parity:
        from .ax_gdn_recurrent import install_value_tile
        install_value_tile()
    import ax_qsa   # ax-engine-sglang: AX_QSA_RING widens the QSA pending ring (Qwen4-Exp verify windows)
    ax_qsa.install()
    import ax_ple   # ax-engine-sglang: fresh sparse PLE table file per boot (AX_PLE_FRESH_FILE=0 disables)
    ax_ple.install()
    import ax_adaptive_live   # ax-engine-sglang: AX_ADAPTIVE_LIVE reloads the adaptive spec policy at runtime
    ax_adaptive_live.install()


def _install_tree():
    global _tree_installed
    if _tree_installed:
        return
    config = get_config()
    check_sglang(config)
    with installation():
        _install_tree_hooks(config)
        patch_attribute(__import__('sys').modules[__name__], '_tree_installed', True)


def _install_tree_hooks(config):
    if config.lattice:
        from sglang.srt.models import dflash
        from .tendem import enable_tendem_quantization
        enable_tendem_quantization(getattr(dflash, "DFlash2DraftModel", None))
    if config.dflash_joint_sampling:
        from . import ax_dflash_sampling
        ax_dflash_sampling.install()
    import ax_state_cap   # ax-engine-sglang: AX_SSM_POSITIONS caps the intermediate SSM cache (64 slots)
    ax_state_cap.install()
    import worker_gen   # ax-engine-sglang: the tree worker is built from the installed SGLang
    worker = worker_gen.install()
    if config.gdn_chain_replay:   # chain rounds of the tree worker commit by the replay fold
        from . import ax_gdn_chain_replay
        ax_gdn_chain_replay.install_tree(worker.DFlashTreeWorkerV2, config.tree_nodes)
    if config.fused:
        from fc1_fused import install
        install()
        from fc1_conv import install as install_conv
        install_conv()
    if config.gdn_recurrent_verify:
        from . import ax_gdn_recurrent
        ax_gdn_recurrent.install()
    if config.fused or config.gdn_recurrent_verify:
        from fc1_plan import install as install_plan
        install_plan()
    import ax_lattice   # ax-engine-sglang: wraps the DFlash2 selector sampler when AX_LATTICE=1
    ax_lattice.install()
    import ax_chain   # ax-engine-sglang: several running requests (chain rounds)
    ax_chain.install()
    from sglang.srt.speculative.dflash_info import DFlashVerifyInput
    for attr in ('retrieve_next_token', 'retrieve_next_sibling', 'retrieve_parent_token'):
        if not hasattr(DFlashVerifyInput, attr):
            patch_attribute(DFlashVerifyInput, attr, None)
    if config.branch_pilot:
        from sglang.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner
        from sglang.srt.speculative.eagle_info import EagleVerifyInput
        from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
        original = DecodeCudaGraphRunner.get_spec_info

        def tree_capture_info(self, num_tokens):
            if (not ax_chain.is_tree_runner(self) or self.model_runner.is_draft_worker
                    or not config.tree or getattr(self, '_ax_chain_width', None) is not None
                    or current_runtime().kind == 'chain'):
                return original(self, num_tokens)   # ax-engine-sglang: chain runners capture the stock input
            nodes = current_runtime().tree_nodes or self.speculative_num_draft_tokens
            return EagleVerifyInput(draft_token=None, custom_mask=self.buffers.custom_mask, positions=None, retrieve_index=None, retrieve_next_token=None, retrieve_next_sibling=None, retrieve_cum_len=None, spec_steps=config.draft_block - 1, topk=2, draft_token_num=nodes, capture_hidden_mode=CaptureHiddenMode.FULL, seq_lens_sum=None, seq_lens_cpu=None)
        patch_attribute(DecodeCudaGraphRunner, 'get_spec_info', tree_capture_info)

def _verify_width(self, num_draft_tokens, is_draft_worker):
    config = get_config()
    if not is_draft_worker and current_runtime().kind in ("tree", "btree"):
        return current_runtime().tree_nodes or num_draft_tokens
    if config.tree64 and is_draft_worker:
        override = current_runtime().draft_width_override
        if override is not None:   # ax-engine-sglang: a narrower drafter graph (ax_chain._build_draft_runners)
            return int(override)
        return config.draft_block
    return num_draft_tokens
TreeSpec.get_num_tokens_per_req_for_target_verify = _verify_width
