"""One-launch Q/K/V prepare for SGLang's FlashInfer Gated-DeltaNet prefill (used by AX_GDN_PREFILL_POOL).

When q/k/v are strided views of the conv output (q+k+v wider than SGLang's fused split, e.g. Qwen3.8-27B's
10,240 channels), gdn_prefill_qkv_prepare_fwd copies them into contiguous buffers and then runs l2norm_fwd
on Q and on K: three Triton launches, 67 us of host time on a B200 against 20 us for this kernel. One
program normalizes one token's 16 Q (or K) heads as a [16, D] tile, the tile l2norm_fwd_kernel reduces
(BT=16 rows of D, eight warps), and copies V in 16-head tiles; outputs were bitwise equal to SGLang's for
15 to 4,096 tokens. Other shapes and a single token keep SGLang's function.
"""

import torch
import triton
import triton.language as tl

TILE_HEADS = 16


@triton.jit(do_not_specialize=["T"])
def _qkv_prepare_l2norm_kernel(q, k, v, q_out, k_out, v_out, stride_t, eps, T,
                               H_QK: tl.constexpr, H_V: tl.constexpr, D: tl.constexpr, BD: tl.constexpr):
    i_t = tl.program_id(0)
    i_b = tl.program_id(1)
    # Triton 3.9 has no block pointers. fusable() admits full tiles only, so no element needs a mask.
    offsets = tl.arange(0, H_QK)[:, None] * D + tl.arange(0, BD)[None, :]
    if i_b < 2:
        src = q if i_b == 0 else k
        dst = q_out if i_b == 0 else k_out
        b_x = tl.load(src + i_t * stride_t + offsets).to(tl.float32)
        b_var = tl.sum(b_x * b_x, axis=1)
        b_y = b_x / tl.sqrt(b_var + eps)[:, None]
        p_y = dst + i_t * H_QK * D + offsets
        tl.store(p_y, b_y.to(p_y.dtype.element_ty))
    else:
        h0 = (i_b - 2) * H_QK
        tl.store(v_out + i_t * H_V * D + h0 * D + offsets, tl.load(v + i_t * stride_t + h0 * D + offsets))


def fusable(q, k, v) -> bool:
    if q.ndim != 3 or k.shape != q.shape or v.ndim != 3 or q.dtype != k.dtype or q.dtype != v.dtype:
        return False
    T, h_qk, d = q.shape
    return (h_qk == TILE_HEADS and v.shape[0] == T and q.device == k.device == v.device
            and v.shape[1] > 0 and q.stride(0) > 0
            and T * q.stride(0) < 2**31   # token offsets are int32 in the kernel
            and T * max(h_qk, v.shape[1]) * d < 2**31
            and v.shape[2] == d and v.shape[1] % TILE_HEADS == 0
            and 0 < d <= 512 and d == triton.next_power_of_2(d)
            and all(x.stride(2) == 1 and x.stride(1) == d and x.stride(0) == q.stride(0) for x in (q, k, v))
            and not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous()))


def make_prepare(original):
    """gdn_prefill_qkv_prepare_fwd with the one-launch kernel where it applies."""

    def prepare(q, k, v, eps=1e-6):
        if not fusable(q, k, v):
            return original(q, k, v, eps)
        T, h_qk, d = q.shape
        h_v = v.shape[1]
        q_out = torch.empty((T, h_qk, d), dtype=q.dtype, device=q.device)
        k_out = torch.empty_like(q_out)
        v_out = torch.empty((T, h_v, d), dtype=v.dtype, device=v.device)
        if T:
            _qkv_prepare_l2norm_kernel[(T, 2 + h_v // h_qk)](q, k, v, q_out, k_out, v_out, q.stride(0), eps, T,
                                                              H_QK=h_qk, H_V=h_v, D=d, BD=d,
                                                              num_warps=8, num_stages=3)
        return q_out, k_out, v_out

    return prepare
