"""Exercise v1 GDN metadata, layer routing and breakable graph replay without weights.

Run with SGLang 1.0.1 and the installed plugin. SM100 runs the FlashInfer kernel
against its eager gather/scatter path. Other CUDA devices substitute only the final
FlashInfer operation, so they check graph plumbing, not FlashInfer numerics.
"""
from types import SimpleNamespace

import numpy as np
import torch

from sglang.kernels.ops.attention.fla.l2norm import gdn_prefill_qkv_prepare_fwd
from sglang.kernels.ops.mamba import causal_conv1d_triton as conv
from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import FlashInferGDNKernel
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
    BreakableCUDAGraph, BreakableCUDAGraphCapture, eager_on_graph,
)

from ax_engine_sglang.ax_gdn_prefill_graph import _patch_backend, launch_exact, launch_padded, supported
from ax_engine_sglang.ax_gdn_qkv_prepare import fusable, make_prepare


def check_slots(*, q, k, v, g, beta, cu_seqlens, initial_state, output, output_state,
                state_indices=None, **kwargs):
    """Use all prepared inputs and record each active sequence's length in its slot."""
    output.copy_(v + (q + k).repeat_interleave(3, dim=1) * (g + beta).unsqueeze(-1))
    lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).float()
    if state_indices is None:
        output_state.copy_(initial_state)
        output_state[:, 0, 0, 0].add_(lengths)
    else:
        output_state[:, 0, 0, 0].index_add_(0, state_indices.clamp_min(0).long(),
                                             lengths.masked_fill(state_indices < 0, 0))
    return output, output_state


def eager(backend, kernel, layer, x, a, b, states, slots, lengths, prefixes):
    total = sum(lengths)
    cu = torch.tensor([0, *np.cumsum(lengths)], device="cuda", dtype=torch.int32)
    qkv = conv.causal_conv1d_fn(
        x[:total].T, layer.conv_weights, layer.bias, activation=layer.activation, conv_states=states.conv[0],
        has_initial_state=prefixes > 0, cache_indices=slots, query_start_loc=cu, seq_lens_cpu=lengths,
    ).T
    q, k, v = backend._split_prefill_qkv(layer, qkv)
    g, beta = backend._prefill_gates(layer, a[:total], b[:total])
    out = torch.empty_like(v, memory_format=torch.contiguous_format)
    result, _, _ = kernel.extend(q, k, v, g, beta, ssm_states=states.temporal, cache_indices=slots,
                                 query_start_loc=cu, output=out)
    return result


def recycle_slots(backend, work, state, ref):
    """Use v1's actual deferred clear and copy before the next graph replay."""
    pool = MambaPool.__new__(MambaPool)
    pool.mamba_cache = SimpleNamespace(conv=[state.conv[0].unsqueeze(0)], temporal=state.temporal.unsqueeze(0))
    pool._conv_fuse_ok = False
    pool.replayssm_write_pos = None
    store = SimpleNamespace(pool=pool, copy=pool.copy_from, ckpt_pool=None, own_state=None)
    runner = SimpleNamespace(
        is_draft_worker=False, req_to_token_pool=SimpleNamespace(holds_state_slots=True, state_sub_pool=0),
        runner_ids=SimpleNamespace(state_ids=lambda part: backend._state_ids),
        token_to_kv_pool_allocator=SimpleNamespace(state=store),
        token_to_kv_pool=SimpleNamespace(layer_router=SimpleNamespace(wait_for_part=lambda part: None)),
    )
    # Request 0 starts afresh in physical slot 6. Request 4 resumes
    # checkpoint 3 (physical slot 4) in virtual slot 5 (physical slot 2).
    work.mamba_clear_indices = torch.tensor([1], device="cuda")
    work.mamba_cow_src_indices = torch.tensor([3], device="cuda")
    work.mamba_cow_dst_indices = torch.tensor([5], device="cuda")
    for live, expected in ((state.conv[0], ref.conv[0]), (state.temporal, ref.temporal)):
        live[6].fill_(float("nan"))
        live[2].fill_(float("nan"))
        expected[6].zero_()
        expected[2].copy_(expected[4])
    ModelRunner._maybe_execute_deferred_mamba_cow_and_clear(runner, work)
    assert work.mamba_clear_indices is work.mamba_cow_src_indices is work.mamba_cow_dst_indices is None
    torch.testing.assert_close(state.conv[0], ref.conv[0], rtol=0, atol=0)
    torch.testing.assert_close(state.temporal, ref.temporal, rtol=0, atol=0)


@torch.inference_mode()
def check(mode):
    class Backend(GDNAttnBackend):
        pass

    torch.manual_seed(42)
    t, channels, slots = 128, 10240, 7
    bf16 = dict(device="cuda", dtype=torch.bfloat16)
    layer = SimpleNamespace(layer_id=29, num_q_heads=16, num_k_heads=16, num_v_heads=48,
                            head_q_dim=128, head_k_dim=128, head_v_dim=128,
                            q_dim=2048, k_dim=2048, v_dim=6144, bias=None, activation="silu",
                            A_log=torch.randn(48, device="cuda"), dt_bias=torch.randn(48, **bf16),
                            conv_weights=torch.randn(channels, 4, **bf16))
    x = torch.randn(t, channels, **bf16)
    a, b = torch.randn(2, t, 48, **bf16)
    out = torch.empty(1, t, 48, 128, **bf16)
    state = SimpleNamespace(conv=[torch.randn(slots, channels, 3, **bf16)],
                            temporal=torch.randn(slots, 48, 128, 128, device="cuda"))
    ref = SimpleNamespace(conv=[state.conv[0].clone()], temporal=state.temporal.clone())
    if torch.cuda.get_device_capability()[0] == 10:
        kernel = FlashInferGDNKernel()
        label = "FlashInfer"
    else:
        kernel = FlashInferGDNKernel.__new__(FlashInferGDNKernel)
        kernel._prefill_fn = check_slots
        kernel._prefill_needs_fp32_state = False
        label = "slot probe (no FlashInfer)"
    deps = dict(torch=torch, conv=conv.causal_conv1d_fn, prepare=make_prepare(gdn_prefill_qkv_prepare_fwd),
                launch=eager_on_graph(launch_exact) if mode == "break" else launch_padded)
    _patch_backend(Backend, eligible=lambda obj: supported(obj, FlashInferGDNKernel, False, torch.float32),
                   max_seqs=4, conv=conv, np=np, deps=deps)
    backend = Backend.__new__(Backend)
    backend.device = "cuda"
    backend.enable_mis = backend.is_draft_worker = backend.enable_unified_memory = False
    backend.kernel_dispatcher = SimpleNamespace(extend_kernel=kernel)
    backend.state_pool = SimpleNamespace(mamba_cache=state, mamba2_layer_cache=lambda i: {1: state}[i])
    route = SimpleNamespace(view=backend.state_pool, view_layer_id=1)
    backend.token_to_kv_pool = SimpleNamespace(layer_router=SimpleNamespace(read=lambda i, part: {29: route}[i]))
    # Request r -> virtual r + 1 -> physical slots - (r + 1). Slot 0 stays reserved.
    backend.req_to_token_pool = SimpleNamespace(size=slots - 1, get_mamba_indices=lambda ids: ids + 1)
    backend._state_ids = SimpleNamespace(ids=lambda ids: slots - ids)
    assert backend.supports_prefill_graph_extend()

    def batch(requests, lengths, prefixes, real_bs=None):
        return SimpleNamespace(req_pool_indices=torch.tensor(requests, dtype=torch.int32, device="cuda"),
                               positions=torch.arange(t, device="cuda"), forward_mode=ForwardMode.EXTEND,
                               extend_seq_lens_cpu=lengths, _original_batch_size=real_bs,
                               extend_prefix_lens=torch.tensor(prefixes, device="cuda", dtype=torch.int32),
                               mamba_track_indices=None, mamba_track_mask=None, batch_size=len(requests))

    capture = batch([0, 3], [65, 63], [0, 3])
    meta = backend.init_prefill_graph_metadata(capture)
    assert backend.prefill_graph_extend_active()

    def forward():
        return backend.forward_extend(layer, capture, x, a, b, linear_attn_output=out)

    forward()
    graph = BreakableCUDAGraph()
    with BreakableCUDAGraphCapture(graph, pool=torch.cuda.graph_pool_handle()):
        result = forward()
    assert result.data_ptr() == out.data_ptr()
    state.conv[0].copy_(ref.conv[0])
    state.temporal.copy_(ref.temporal)
    recycled = batch([0, 4], [35, 19], [0, 256])
    for work in (capture, batch([4], [17], [2]), batch([3, 0, 1], [8, 5, 0], [5, 0, 4], 2),
                 batch([4, 1, 3], [7, 9, 0], [0, 1, 8]),
                 batch([0, 1, 3, 5], [1, 9, 64, 31], [0, 13, 0, 4]), recycled):
        if work is recycled:
            recycle_slots(backend, work, state, ref)
        backend.refresh_prefill_graph_metadata(meta, work)
        n = sum(length > 0 for length in work.extend_seq_lens_cpu)
        lengths = work.extend_seq_lens_cpu[:n]
        indices = slots - 1 - work.req_pool_indices[:n]
        assert meta.num_seqs == n
        assert torch.equal(backend.forward_metadata.mamba_cache_indices[:n], indices)
        assert ((meta.state_indices[:n] > 0) & (meta.state_indices[:n] < slots)).all()
        assert (meta.state_indices[n:] == -1).all()
        assert not meta.has_initial_state[n:].any()
        assert (meta.cache_indices[n:] == conv.PAD_SLOT_ID).all()
        x.normal_()
        a.normal_()
        b.normal_()
        out.fill_(float("nan"))
        graph.replay()
        expected = eager(backend, kernel, layer, x, a, b, ref, indices, lengths, work.extend_prefix_lens[:n])
        torch.testing.assert_close(out[:, :sum(lengths)], expected, rtol=0, atol=0)
        assert not out[:, sum(lengths):].any()
        torch.testing.assert_close(state.conv[0], ref.conv[0], rtol=0, atol=0)
        torch.testing.assert_close(state.temporal, ref.temporal, rtol=0, atol=0)
    print(f"{mode} ({label}): six replays including slot reuse matched eager output and all state slots")


@torch.inference_mode()
def check_prepare():
    """The one-launch Q/K/V prepare must equal SGLang's three launches bit for bit."""
    torch.manual_seed(7)
    prepare = make_prepare(gdn_prefill_qkv_prepare_fwd)
    for width, sizes in ((128, (1, 15, 16, 17, 511, 4096)), (32, (17,)), (64, (17,)), (256, (17,)), (512, (17,))):
        for tokens in sizes:
            x = torch.randn(tokens, 80 * width, device="cuda", dtype=torch.bfloat16)
            parts = [part.view(tokens, -1, width) for part in x.split((16 * width, 16 * width, 48 * width), dim=1)]
            assert fusable(*parts) == (tokens > 1)  # one token is contiguous and keeps SGLang's function
            for ours, native in zip(prepare(*parts), gdn_prefill_qkv_prepare_fwd(*parts), strict=True):
                assert ours.is_contiguous()
                torch.testing.assert_close(ours, native, rtol=0, atol=0)
    print("one-launch Q/K/V prepare matched SGLang bit for bit for 15 to 4,096 tokens")


if __name__ == "__main__":
    check_prepare()
    with torch.cuda.stream(torch.cuda.Stream()):
        for mode in ("break", "graph"):
            check(mode)
