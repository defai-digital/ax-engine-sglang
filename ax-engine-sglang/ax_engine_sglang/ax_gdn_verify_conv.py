"""One store per window column in SGLang's DFlash chain verify conv on SM100 (AX_GDN_VERIFY_CONV).

SGLang 0.5.23's causal_conv1d_update saves, after every draft token, the K-1 inputs the next token's
convolution reads, so the conv state of the accepted position can be restored. On CUDA with a linear draft
chain those windows share storage (the "deduplicated" view: draft tokens + K - 2 columns per channel), and
the kernel still stores K-1 columns per token: 24 stores for 10 columns with eight draft tokens and K = 4
(SGLang documents them as idempotent overlapping stores). Before its loop it also rebuilds the conv state
through a [state_len, channels] tile that re-reads the last inputs.

This kernel covers that one case (K = 4, no tree mask, deduplicated windows, state of K-1 columns, at
least MIN_BATCH requests): it reads the state and each input once, accumulates in SGLang's order, stores
each window column once and the final state from registers: 21 stores for 35. Outputs, conv states and
windows are bitwise equal to SGLang's kernel (checked on a B200 for 1, 4 and 8 requests, with and without
bias). Any other call keeps SGLang's kernel.

B200, 10240 channels, eight draft tokens, GPU time per launch inside a CUDA graph:

    requests   SGLang 256 ch / 4 warps   AX_GDN_VERIFY_TILES 64 / 2   this kernel 128 / 4
    8          11.9 us                   9.4 us                       5.0 us
    4           8.3 us                   5.0 us                       4.0 us
    1           5.8 us                   3.5 us                       3.3 us

Launches of fewer than MIN_BATCH requests keep SGLang's kernel: served at one client the kernel made
requests 0.5% slower on every server and at every tile tried (32/1, 64/2, 128/4, 256/8), although the
launch alone measures no slower. At eight clients it lowered the mean request time 1 to 3%
(results/b200_gdn_prefill_break).
"""

import sys

from .compat import already_installed, mark_installed, patch_attribute

FEATURE = "AX_GDN_VERIFY_CONV"
TILE = {"BLOCK_N": 128, "num_warps": 4}
MIN_BATCH = 4
# Positional arguments of SGLang's _causal_conv1d_update_kernel this module reads.
ARGS = ("x_ptr", "w_ptr", "bias_ptr", "conv_state_ptr", "cache_seqlens_ptr", "conv_state_indices_ptr",
        "intermediate_conv_window_ptr", "intermediate_state_indices_ptr", "o_ptr", "batch", "dim", "seqlen",
        "state_len", "stride_x_seq", "stride_x_dim", "stride_x_token", "stride_w_dim", "stride_w_width",
        "stride_conv_state_seq", "stride_conv_state_dim", "stride_conv_state_tok", "stride_state_indices",
        "stride_inter_seq", "stride_inter_step", "stride_inter_dim", "stride_inter_win",
        "stride_intermediate_state_indices", "stride_o_seq", "stride_o_dim", "stride_o_token", "pad_slot_id")
_installed = False


def build_kernel():
    """The Triton kernel, built on install (the module stays importable without Triton)."""
    import triton
    import triton.language as tl

    @triton.jit()
    def _chain_verify_conv_kernel(
        x_ptr, w_ptr, bias_ptr, state_ptr, state_indices_ptr, window_ptr, window_indices_ptr, o_ptr,
        batch: int,
        dim: tl.constexpr,
        seqlen: tl.constexpr,
        stride_x_seq: tl.constexpr, stride_x_dim: tl.constexpr, stride_x_token: tl.constexpr,
        stride_w_dim: tl.constexpr, stride_w_width: tl.constexpr,
        stride_state_seq: tl.constexpr, stride_state_dim: tl.constexpr, stride_state_tok: tl.constexpr,
        stride_state_indices: tl.constexpr,
        stride_win_seq: tl.constexpr, stride_win_dim: tl.constexpr, stride_win_col: tl.constexpr,
        stride_window_indices: tl.constexpr,
        stride_o_seq: tl.constexpr, stride_o_dim: tl.constexpr, stride_o_token: tl.constexpr,
        pad_slot_id: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        SILU_ACTIVATION: tl.constexpr,
        USE_PAD_SLOT: tl.constexpr,
        BLOCK_N: tl.constexpr,
        USE_GDC: tl.constexpr = False,
    ):
        if USE_GDC:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        idx_seq = tl.program_id(0)
        if idx_seq >= batch:
            return
        idx_feats = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        state_coord = tl.load(state_indices_ptr + idx_seq * stride_state_indices).to(tl.int64)
        window_coord = tl.load(window_indices_ptr + idx_seq * stride_window_indices).to(tl.int64)
        if USE_PAD_SLOT:
            if state_coord == pad_slot_id:
                return
        mask = idx_feats < dim

        state_base = state_ptr + state_coord * stride_state_seq + idx_feats * stride_state_dim
        col0 = tl.load(state_base, mask, 0.0)
        col1 = tl.load(state_base + stride_state_tok, mask, 0.0)
        col2 = tl.load(state_base + 2 * stride_state_tok, mask, 0.0)

        if HAS_BIAS:
            acc_preload = tl.load(bias_ptr + idx_feats, mask=mask, other=0.0).to(tl.float32)
        else:
            acc_preload = tl.zeros((BLOCK_N,), dtype=tl.float32)
        w_base = w_ptr + idx_feats * stride_w_dim
        w_col0 = tl.load(w_base, mask, other=0.0)
        w_col1 = tl.load(w_base + stride_w_width, mask, other=0.0)
        w_col2 = tl.load(w_base + 2 * stride_w_width, mask, other=0.0)
        w_col3 = tl.load(w_base + 3 * stride_w_width, mask, other=0.0)

        x_base = x_ptr + idx_seq * stride_x_seq + idx_feats * stride_x_dim
        o_base = o_ptr + idx_seq * stride_o_seq + idx_feats * stride_o_dim
        # Window column p holds, for every draft token that still reads it, the same value: the last two
        # state columns, then the draft inputs in order.
        window_base = window_ptr + window_coord * stride_win_seq + idx_feats * stride_win_dim
        tl.store(window_base, col1, mask=mask)
        tl.store(window_base + stride_win_col, col2, mask=mask)

        for idx_token in tl.static_range(seqlen):
            x = tl.load(x_base + idx_token * stride_x_token, mask=mask)
            acc = acc_preload
            acc += col0 * w_col0
            acc += col1 * w_col1
            acc += col2 * w_col2
            acc += x * w_col3
            col0 = col1
            col1 = col2
            col2 = x
            tl.store(window_base + (idx_token + 2) * stride_win_col, x, mask=mask)
            if SILU_ACTIVATION:
                acc = acc / (1 + tl.exp(-acc))
            tl.store(o_base + idx_token * stride_o_token, acc, mask=mask)

        # The state after the whole draft is its last three inputs (the accepted prefix is restored later).
        tl.store(state_base, col0, mask)
        tl.store(state_base + stride_state_tok, col1, mask)
        tl.store(state_base + 2 * stride_state_tok, col2, mask)

    return _chain_verify_conv_kernel


def chain_dedup_call(named, meta) -> bool:
    """Whether a _causal_conv1d_update_kernel launch is the chain verify on deduplicated windows."""
    return bool(
        meta.get("SAVE_INTERMEDIATE") and meta.get("KERNEL_WIDTH") == 4
        and not meta.get("HAS_EAGLE_TREE_CUSTOM_ATTN_MASK") and not meta.get("IS_SPEC_DECODING")
        and meta.get("IS_CONTINUOUS_BATCHING") and named.get("cache_seqlens_ptr") is None
        and named.get("state_len") == 3 and named.get("seqlen", 0) >= 3 and named.get("batch", 0) >= MIN_BATCH
        and named.get("stride_inter_step") == named.get("stride_inter_win") != 0
        and named.get("intermediate_state_indices_ptr") is not None)


class ChainVerifyConv:
    """Stands in for _causal_conv1d_update_kernel: chain verify launches on deduplicated windows take
    the kernel of build_kernel(), everything else the wrapped kernel."""

    def __init__(self, kernel, arg_names, own, tile=TILE):
        self.kernel, self.arg_names, self.own, self.tile = kernel, tuple(arg_names), own, dict(tile)

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def run(*args, **meta):
            named = dict(zip(self.arg_names, args))
            if len(args) > len(self.arg_names) or not chain_dedup_call(named, meta):
                return launch(*args, **meta)
            n = named
            extra = {key: meta[key] for key in ("USE_GDC", "launch_pdl") if key in meta}
            block = self.tile["BLOCK_N"]
            return self.own[(n["batch"], -(-n["dim"] // block))](
                n["x_ptr"], n["w_ptr"], n["bias_ptr"], n["conv_state_ptr"], n["conv_state_indices_ptr"],
                n["intermediate_conv_window_ptr"], n["intermediate_state_indices_ptr"], n["o_ptr"],
                n["batch"], n["dim"], n["seqlen"],
                n["stride_x_seq"], n["stride_x_dim"], n["stride_x_token"], n["stride_w_dim"], n["stride_w_width"],
                n["stride_conv_state_seq"], n["stride_conv_state_dim"], n["stride_conv_state_tok"],
                n["stride_state_indices"],
                n["stride_inter_seq"], n["stride_inter_dim"], n["stride_inter_win"],
                n["stride_intermediate_state_indices"],
                n["stride_o_seq"], n["stride_o_dim"], n["stride_o_token"], n["pad_slot_id"],
                HAS_BIAS=meta["HAS_BIAS"], SILU_ACTIVATION=meta["SILU_ACTIVATION"],
                USE_PAD_SLOT=meta["USE_PAD_SLOT"], **self.tile, **extra)

        return run

    def __getattr__(self, name):
        return getattr(self.kernel, name)


def install():
    if already_installed(sys.modules[__name__]):
        return
    import torch
    from sglang.kernels.ops.mamba import causal_conv1d_triton as conv

    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (10, 11, 12):
        raise RuntimeError(f"{FEATURE} is measured on SM100, SM110 and SM120 only")
    kernel = conv._causal_conv1d_update_kernel
    missing = [name for name in ARGS if name not in kernel.arg_names]
    if missing:
        raise RuntimeError(f"{FEATURE}: SGLang's _causal_conv1d_update_kernel has no argument {missing}")
    patch_attribute(conv, "_causal_conv1d_update_kernel", ChainVerifyConv(kernel, kernel.arg_names, build_kernel()))
    mark_installed(sys.modules[__name__])
    print(f"ax-engine-sglang: DFlash chain verify conv stores each window column once ({FEATURE}=1)", flush=True)
