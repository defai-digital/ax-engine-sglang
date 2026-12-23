"""Feed SGLang's fp32 ReplaySSM DFlash verify from the GDN projection itself (AX_GDN_VERIFY_VIEWS).

Ordinary prefill already takes strided views of the projection. The fp32 Triton ReplaySSM verify
can also read these views through the conv, recurrent verify and gated norm. The bf16 CuTe DSL fold
requires packed inputs.
"""

import sys

from .compat import already_installed, mark_installed, patch_attribute, rebuild_function

FEATURE = "AX_GDN_VERIFY_VIEWS"
_installed = False

# rebuild_function edits the dedented method source (four spaces less than the file).
VIEW_EDIT = (
    "        ) and forward_batch.logical_forward_mode.is_extend_without_speculative()\n",
    "        ) and (forward_batch.logical_forward_mode.is_extend_without_speculative()\n"
    "             or _ax_gdn_verify_views(forward_batch))\n",
    1,
)


def views_supported(backend, torch) -> bool:
    """Whether this linear-attention backend verifies through the fp32-state GDN ReplaySSM fold."""
    pool = backend.state_pool
    cache = pool.mamba_cache
    return (pool.replayssm_spec_fold and not pool.replayssm_is_kda and not pool.replayssm_is_mamba2
            and cache.replayssm_rawv is not None and cache.temporal.dtype == torch.float32)


def _verify_views(get_attn_backend, torch):
    def _ax_gdn_verify_views(forward_batch) -> bool:
        if not forward_batch.forward_mode.is_target_verify():
            return False
        backend = get_attn_backend()
        return views_supported(getattr(backend, "linear_attn_backend", backend), torch)

    return _ax_gdn_verify_views


def install():
    if already_installed(sys.modules[__name__]):
        return
    import torch
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.models import qwen3_5

    forward = rebuild_function(qwen3_5.Qwen3_5GatedDeltaNet, "forward", (VIEW_EDIT,), feature=FEATURE)
    patch_attribute(qwen3_5, "_ax_gdn_verify_views", _verify_views(get_attn_backend, torch))
    patch_attribute(qwen3_5.Qwen3_5GatedDeltaNet, "forward", forward)
    mark_installed(sys.modules[__name__])
    print(f"ax-engine-sglang: fp32 GDN ReplaySSM verify reads projection views ({FEATURE}=1)", flush=True)
