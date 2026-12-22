"""Gated-DeltaNet verify launch choices (AX_GDN_VERIFY_TILES and AX_GDN_TREE_FINISH).

On SM110, the fused tree path can tune the final projection and load diagonal rows
directly during the inverse. Both choices are independent of the ring and conv wrappers.

Two Triton kernels of SGLang 0.5.23's fp32-state ReplaySSM verify are launched with tiles sized for
other paths, and on a B200 both are latency-bound at eight requests x eight draft tokens:

- The ring verify (fused_sigmoid_gating_delta_rule_update with cache_ring=True; the CuTe DSL kernel covers
  bf16 states only) runs a 32-wide value tile on one warp: a [128, 32] fp32 state tile per thread block at
  255 registers. A 16-wide tile ran 33 us against 46 us (CUDA graph).
- The verify conv (causal_conv1d_update with intermediate windows) runs 256 channels on four warps and
  writes the deduplicated window view at a 20-byte channel stride. 64 channels on two warps ran 8.6 us
  against 11.8 us.

The conv tile only repartitions channels: outputs, conv states and windows were bitwise equal to the
stock launch, and served greedy outputs did not change. The ring tile writes the same ring entries (the
fold that commits the state reads only those), but it reduces over K in another order, so the verify
outputs differ in fp32 rounding: in a B200 serving retest 5 of 24 one-client greedy outputs changed, with
tokens per verify within 1% (results/b200_gdn_verify). A Qwen3.8-27B eight-client profile spent 1.9 ms of
a 12.4 ms round in the ring verify and 0.5 ms in the verify conv.
"""

from contextvars import ContextVar
from functools import wraps
import sys

from .compat import already_installed, mark_installed, patch_attribute

FEATURE = "AX_GDN_VERIFY_TILES"
RING_BLOCK_V = 16
CONV_TILE = {"BLOCK_N": 64, "num_warps": 2}
_RING_VERIFY = ContextVar(f"{FEATURE}_active", default=False)
_installed = False


def tree_conv_tile(capability, x, state, weight, bias, window, torch):
    """Nodes per convolution block for the measured Thor projection and window layouts."""
    if capability != (11, 0) or bias is not None:
        return 1
    batch, channels, nodes = x.shape
    if (1 <= batch <= 8 and nodes in (16, 32) and channels == 10240
            and x.dtype == state.dtype == weight.dtype == window.dtype == torch.bfloat16
            and x.stride()[-2:] == (1, 16384) and weight.shape == (channels, 4)
            and state.stride()[-2:] == (3, 1) and window.stride()[-3:] == (channels * 3, 3, 1)):
        return 4
    return 1


def tree_finish_launch(capability, nodes, q, v, state, torch):
    """Override only the last launch of the measured Thor tree shapes."""
    if capability != (11, 0) or nodes not in (16, 32):
        return {}
    rows = q.shape[1]
    if (rows % nodes == 0 and 1 <= rows // nodes <= 8
            and q.shape == (1, rows, 16, 128) and v.shape == (1, rows, 48, 128)
            and q.dtype == v.dtype == torch.bfloat16 and state.dtype == torch.float32
            and state.shape[1:] == (48, 128, 128)):
        return {"BV": 128 if nodes == 32 and rows // nodes >= 4 else 64, "finish_warps": 4}
    return {}


def tree_gdn_launch(capability, nodes, q, v, state, torch, *, finish, inverse):
    """The direct-row inverse uses the same measured layouts as the finish kernel."""
    if not (finish or inverse):
        return {}
    launch = tree_finish_launch(capability, nodes, q, v, state, torch)
    if not launch or not inverse:
        return launch
    return dict(launch if finish else {}, direct_rows=True)


def tree_snapshot_tile(capability, nodes, state, path, torch):
    """Value columns per program for the persistent, in-place state update."""
    if (capability == (11, 0) and nodes in (16, 32) and state.dtype == torch.float32
            and state.shape[0] == 48 and state.shape[2:] == (48, 128, 128)
            and state.stride()[-2:] == (128, 1) and path.ndim == 2
            and 1 <= path.shape[0] <= 8 and 1 <= path.shape[1] <= 16):
        return 128
    return 32


def ring_verify_call(kwargs, torch) -> bool:
    """Whether this fused_sigmoid_gating_delta_rule_update call is a GDN fp32-state ring verify."""
    state = kwargs.get("initial_state_source")
    v = kwargs.get("v")
    return bool(kwargs.get("cache_ring") and not kwargs.get("is_kda") and not kwargs.get("match_cutedsl_decode")
                and kwargs.get("intermediate_states_buffer") is None and state is not None
                and state.dtype == torch.float32 and v is not None and v.shape[-1] >= RING_BLOCK_V)


def _wrap_ring(original, torch):
    @wraps(original)
    def fused_sigmoid_gating_delta_rule_update(*args, **kwargs):
        token = _RING_VERIFY.set(not args and ring_verify_call(kwargs, torch))
        try:
            return original(*args, **kwargs)
        finally:
            _RING_VERIFY.reset(token)

    return fused_sigmoid_gating_delta_rule_update


def _select_with_ring_tile(native):
    @wraps(native)
    def select(*args, **kwargs):
        if _RING_VERIFY.get():
            return RING_BLOCK_V, 1
        return native(*args, **kwargs)

    return select


class ConvUpdateKernel:
    """Stands in for _causal_conv1d_update_kernel: launches that save intermediate windows take CONV_TILE."""

    def __init__(self, kernel, tile=CONV_TILE):
        self.kernel, self.tile = kernel, tile

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def run(*args, **kwargs):
            if kwargs.get("SAVE_INTERMEDIATE"):
                kwargs = {**kwargs, **self.tile}
            return launch(*args, **kwargs)

        return run

    def __getattr__(self, name):
        return getattr(self.kernel, name)


def install():
    if already_installed(sys.modules[__name__]):
        return
    import torch
    from sglang.kernels.ops.attention.linear import fused_sigmoid_gating_recurrent as recurrent
    from sglang.kernels.ops.mamba import causal_conv1d_triton as conv

    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (10, 11, 12):
        raise RuntimeError(f"{FEATURE} is measured on SM100, SM110 and SM120 only")
    patch_attribute(recurrent, "_select_recurrent_launch_config",
                    _select_with_ring_tile(recurrent._select_recurrent_launch_config))
    patch_attribute(recurrent, "fused_sigmoid_gating_delta_rule_update",
                    _wrap_ring(recurrent.fused_sigmoid_gating_delta_rule_update, torch))
    patch_attribute(conv, "_causal_conv1d_update_kernel", ConvUpdateKernel(conv._causal_conv1d_update_kernel))
    mark_installed(sys.modules[__name__])
    print(f"ax-engine-sglang: GDN verify on a {RING_BLOCK_V}-wide ring tile and a {CONV_TILE['BLOCK_N']}-channel "
          f"conv tile ({FEATURE}=1)", flush=True)
