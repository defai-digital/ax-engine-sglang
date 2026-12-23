"""Run SGLang's FlashInfer Gated-DeltaNet prefill in place on the state pool (AX_GDN_PREFILL_POOL).

On SM100, SGLang 1.0.1's FlashInferGDNKernel.extend gathers each request's SSM state out of the pool
(`ssm_states[idx]`), widens the slot indices and cu_seqlens to int64, runs FlashInfer's chunked prefill
into a fresh state buffer and copies it back with `index_copy_`. Every Gated-DeltaNet layer does this on
every prefill, eagerly: SGLang's breakable prefill CUDA graph runs attention and linear attention outside
the graph. A B200 27B NVFP4 profile spent 22 ms of host time per prefill step in those eager layers
(about 0.4 ms per GDN layer) against about 10 ms of GPU work, so prefill steps are bound by launches.

FlashInfer's chunk_gated_delta_rule takes the pool itself: with `state_indices` it reads each sequence's
initial state from its pool row and writes the final state back in place (any positive, non-overlapping
pool strides on SM100; int32 cu_seqlens and indices accepted). This replaces the gather, the two int64
casts and the scatter with nothing, and the Q/K/V prepare runs as one launch (ax_gdn_qkv_prepare). The
kernels compute the same values, so outputs and states are bitwise unchanged.
Used only for the fp32 state pool without state checkpoints and with a caller output buffer; anything else keeps SGLang's path.
"""

import sys
from functools import wraps

from .compat import already_installed, mark_installed, patch_attribute

FEATURE = "AX_GDN_PREFILL_POOL"
_installed = False


def pool_call(kernel, q, v, ssm_states, num_state_checkpoints, output, torch) -> bool:
    """Whether this extend call can run in place on the pool."""
    return bool(not kernel._prefill_needs_fp32_state and num_state_checkpoints == 0
                and ssm_states.dtype == torch.float32 and output is not None
                and tuple(output.shape) == (1, q.shape[1], v.shape[2], v.shape[3])
                and output.dtype == v.dtype and output.device == v.device and output[0].is_contiguous())


def _wrap_extend(original, prepare, torch):
    @wraps(original)
    def extend(self, q, k, v, g, beta, *, ssm_states, cache_indices, query_start_loc,
               state_checkpoint_cu_starts=None, num_state_checkpoints=0, state_checkpoint_every_n_tokens=0,
               **kwargs):
        output = kwargs.get("output")
        if not pool_call(self, q, v, ssm_states, num_state_checkpoints, output, torch):
            return original(self, q, k, v, g, beta, ssm_states=ssm_states, cache_indices=cache_indices,
                            query_start_loc=query_start_loc,
                            state_checkpoint_cu_starts=state_checkpoint_cu_starts,
                            num_state_checkpoints=num_state_checkpoints,
                            state_checkpoint_every_n_tokens=state_checkpoint_every_n_tokens, **kwargs)
        q_fi, k_fi, v_fi = prepare(q[0], k[0], v[0])
        output_fi = output[0]
        # Negative indices mark unassigned slots; they go to the reserved slot 0, as in SGLang. Passing
        # output_state_indices as well would turn off FlashInfer's context-parallel kernels.
        self._prefill_fn(
            q=q_fi, k=k_fi, v=v_fi, g=torch.exp(g[0].to(torch.float32)), beta=beta[0].to(torch.float32),
            scale=None, initial_state=ssm_states, output_final_state=True, cu_seqlens=query_start_loc,
            use_qk_l2norm_in_kernel=False, output=output_fi, output_state=ssm_states,
            state_indices=cache_indices.clamp(min=0))
        return output_fi.view(1, q.shape[1], v.shape[2], v.shape[3]), None, None

    return extend


def install():
    if already_installed(sys.modules[__name__]):
        return
    import torch
    from sglang.kernels.ops.attention.fla.l2norm import gdn_prefill_qkv_prepare_fwd
    from sglang.srt.layers.attention.linear.kernels import gdn_flashinfer

    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        raise RuntimeError(f"{FEATURE} is measured on SM100 only")
    cls = gdn_flashinfer.FlashInferGDNKernel
    from .ax_gdn_qkv_prepare import make_prepare

    patch_attribute(cls, "extend", _wrap_extend(cls.extend, make_prepare(gdn_prefill_qkv_prepare_fwd), torch))
    mark_installed(sys.modules[__name__])
    print(f"ax-engine-sglang: FlashInfer GDN prefill in place on the fp32 state pool ({FEATURE}=1)", flush=True)
