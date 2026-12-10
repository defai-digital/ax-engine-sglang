"""Capture the Gated-DeltaNet prefill inside SGLang's breakable prefill CUDA graphs (AX_GDN_PREFILL_GRAPH).

SGLang 0.5.23's breakable prefill graph runs every linear-attention layer eagerly between captured
segments, because the eager GDN extend sizes its launches from host sequence lengths. SGLang already
captures the KDA extend on static per-bucket tables (layers/attention/linear/kda_prefill_graph.py) through
the backend hooks supports_prefill_graph_extend / init_prefill_graph_metadata /
refresh_prefill_graph_metadata; the GDN backend does not implement them. On a B200 (Qwen3.8-27B NVFP4,
DFlash replay) the eager GDN layers cost 0.4 ms of host time each, 19 ms per prefill step against about
10 ms of GPU work, so prefill steps were bound by kernel launches.

This module gives the GDN backend those hooks for the FlashInfer SM100 extend with an fp32 state pool,
following the KDA design: per bucket, a static cu_seqlens / conv block table / slot table sized for at most
AX_GDN_PREFILL_GRAPH_SEQS sequences, rebuilt before each replay with one host-to-device copy. The captured
chain launches fixed grids over the bounds; padded sequences are empty and carry PAD_SLOT_ID (conv), and
rows past the batch are zeroed. The kernels are the ones the eager extend runs (causal conv, gating, Q/K/V
prepare, FlashInfer chunked prefill in place on the pool), so outputs and states match the eager path.
Batches with more sequences than the tables hold replay no graph (SGLang's own vote), and the eager path
is unchanged.

FlashInfer's chunked prefill is the one launch that stays out of the segments (AX_GDN_PREFILL_GRAPH_KERNEL,
default "break"): it runs between two segments over the batch's own sequences. Its GPU time follows the
sequence count, about 36 us per ceil(sequences x 48 / 148) on a B200, and an empty padded sequence costs
as much as a real one (the state round trip): captured over eight table slots it ran 121 us for a
one-sequence batch against 35 us, and about 60% of eight-client prefill steps carry one sequence. Leaving
it out raises the host time of a prefill step from 2.8 to 4.8 ms (65 segments) and lowered the mean
request time at eight clients by 5 to 6% on code, math and chat (results/b200_gdn_prefill_break). "graph"
captures it over every table slot: padded sequences then read the reserved slot 0 (FlashInfer takes no
negative slot and reads but does not change an empty sequence's state; slot 0 never holds a request).
"""

import sys
from functools import wraps

from .compat import already_installed, mark_installed, patch_attribute

FEATURE = "AX_GDN_PREFILL_GRAPH"
_installed = False


def cdiv(a, b):
    return (a + b - 1) // b


class GDNPrefillGraphMetadata:
    """Static per-bucket tables read by the captured GDN extend."""

    def __init__(self, *, num_tokens, max_seqs_cap, cache_index_dtype, device, torch, np, block_m, pad_slot_id):
        self.num_tokens = num_tokens
        self.max_seqs = max(1, min(num_tokens, max_seqs_cap))
        self.max_conv_blocks = cdiv(num_tokens, block_m) + self.max_seqs
        self.block_m, self.pad_slot_id, self.torch, self.np = block_m, pad_slot_id, torch, np
        sizes = [self.max_seqs + 1, 2 * self.max_conv_blocks, 1]
        self.packed = torch.zeros(sum(sizes), dtype=torch.int32, device=device)
        views = torch.split(self.packed, sizes)
        self.cu_seqlens = views[0]
        self.conv_block_table = views[1].view(self.max_conv_blocks, 2)
        self.num_logical_tokens = views[2]
        self.host = np.zeros(sum(sizes), dtype=np.int32)
        self.cache_indices = torch.full((self.max_seqs,), pad_slot_id, dtype=cache_index_dtype, device=device)
        self.state_indices = torch.zeros(self.max_seqs, dtype=cache_index_dtype, device=device)
        self.has_initial_state = torch.zeros(self.max_seqs, dtype=torch.bool, device=device)
        self.token_index = torch.arange(num_tokens, dtype=torch.int32, device=device)
        self.pad_mask = torch.empty(num_tokens, dtype=torch.bool, device=device)
        # The FlashInfer launch between segments reads the batch's own sequences: prefix views of the tables.
        self.num_seqs = self.max_seqs
        self.cu_views = [None] + [self.cu_seqlens[:n + 1] for n in range(1, self.max_seqs + 1)]
        self.state_views = [None] + [self.state_indices[:n] for n in range(1, self.max_seqs + 1)]

    def can_fit(self, extend_seq_lens) -> bool:
        return len(extend_seq_lens) <= self.max_seqs and sum(extend_seq_lens) <= self.num_tokens

    def host_tables(self, extend_seq_lens):
        """cu_seqlens (empty padded sequences at the end), (seq, block) conv rows, total: the packed order."""
        np = self.np
        lens = np.asarray(extend_seq_lens, dtype=np.int64)
        bs, total = lens.shape[0], int(lens.sum())
        cu = np.full(self.max_seqs + 1, total, dtype=np.int64)
        cu[0] = 0
        np.cumsum(lens, out=cu[1:bs + 1])
        counts = (lens + self.block_m - 1) // self.block_m
        n = int(counts.sum())
        table = np.empty((self.max_conv_blocks, 2), dtype=np.int64)
        if n:
            table[:n, 0] = np.repeat(np.arange(bs), counts)
            table[:n, 1] = np.arange(n) - np.repeat(np.cumsum(counts) - counts, counts)
        table[n:, 0] = self.pad_slot_id
        table[n:, 1] = 0
        return np.concatenate([cu, table.reshape(-1), np.array([total])])

    def fill(self, *, extend_seq_lens, cache_indices, extend_prefix_lens):
        torch = self.torch
        bs = len(extend_seq_lens)
        if not self.can_fit(extend_seq_lens):
            raise RuntimeError(f"{FEATURE}: batch of {bs} sequences / {sum(extend_seq_lens)} tokens exceeds the "
                               f"captured bounds ({self.max_seqs} / {self.num_tokens})")
        self.host[:] = self.host_tables(extend_seq_lens)
        # A pinned block from the caching host allocator keeps the copy asynchronous (as in kda_prefill_graph).
        self.packed.copy_(torch.from_numpy(self.host).pin_memory(), non_blocking=True)
        self.cache_indices[:bs].copy_(cache_indices[:bs])
        self.cache_indices[bs:].fill_(self.pad_slot_id)
        # FlashInfer takes no negative slot: empty padded sequences read the reserved slot 0.
        torch.clamp(self.cache_indices, min=0, out=self.state_indices)
        torch.gt(extend_prefix_lens[:bs], 0, out=self.has_initial_state[:bs])
        self.has_initial_state[bs:].fill_(False)
        torch.ge(self.token_index, self.num_logical_tokens, out=self.pad_mask)
        self.num_seqs = bs


def pool_state_dtype(backend):
    cache = getattr(getattr(getattr(backend, "req_to_token_pool", None), "mamba_pool", None), "mamba_cache", None)
    return getattr(getattr(cache, "temporal", None), "dtype", None)


def supported(backend, flashinfer_kernel_cls, extra_buffer, fp32) -> bool:
    """The FlashInfer extend on an fp32 pool (SGLang also runs FlashInfer on a bf16 pool on SM100)."""
    kernel = getattr(getattr(backend, "kernel_dispatcher", None), "extend_kernel", None)
    return bool(isinstance(kernel, flashinfer_kernel_cls) and kernel.use_state_pool
                and not kernel._prefill_needs_fp32_state and not getattr(backend, "enable_mis", False)
                and not extra_buffer and pool_state_dtype(backend) == fp32)


def launch_padded(prefill_fn, meta, q, k, v, g, beta, ssm_states, out):
    """FlashInfer over every table slot, captured in the segment (AX_GDN_PREFILL_GRAPH_KERNEL=graph)."""
    prefill_fn(q=q, k=k, v=v, g=g, beta=beta, scale=None, initial_state=ssm_states, output_final_state=True,
               cu_seqlens=meta.cu_seqlens, use_qk_l2norm_in_kernel=False, output=out, output_state=ssm_states,
               state_indices=meta.state_indices)


def launch_exact(prefill_fn, meta, q, k, v, g, beta, ssm_states, out):
    """FlashInfer over the batch's own sequences. Run between graph segments: its grid follows the sequence
    count, and a padded sequence costs it as much as a real one (the state round trip)."""
    n = meta.num_seqs
    prefill_fn(q=q, k=k, v=v, g=g, beta=beta, scale=None, initial_state=ssm_states, output_final_state=True,
               cu_seqlens=meta.cu_views[n], use_qk_l2norm_in_kernel=False, output=out, output_state=ssm_states,
               state_indices=meta.state_views[n])


def extend_in_graph(backend, layer, meta, mixed_qkv, a, b, output, deps):
    """GDNAttnBackend.forward_extend (plain extend, FlashInfer, fp32 pool) on the bucket's static tables.
    Returns [1, num_tokens, HV, V]; rows past the batch's tokens are zero."""
    torch = deps["torch"]
    cache = backend.req_to_token_pool.mamba2_layer_cache(layer.layer_id)
    conv_states, ssm_states = cache.conv[0], cache.temporal
    if ssm_states.dtype != torch.float32:
        raise RuntimeError(f"{FEATURE} needs the fp32 state pool, got {ssm_states.dtype}")
    qkv = deps["conv"](
        mixed_qkv.transpose(0, 1), layer.conv_weights, layer.bias, activation=layer.activation,
        conv_states=conv_states, has_initial_state=meta.has_initial_state, cache_indices=meta.cache_indices,
        query_start_loc=meta.cu_seqlens, seq_lens_cpu=None, block_table=meta.conv_block_table,
    ).transpose(0, 1)[: mixed_qkv.shape[0]]
    seq_len = qkv.shape[0]
    if layer.q_dim + layer.k_dim + layer.v_dim <= deps["max_fused_split"]:
        query, key, value = deps["fused_split"](qkv, layer.num_q_heads, layer.num_k_heads, layer.num_v_heads,
                                                 layer.head_q_dim, layer.head_k_dim, layer.head_v_dim)
    else:
        query, key, value = torch.split(qkv, [layer.q_dim, layer.k_dim, layer.v_dim], dim=-1)
        query = query.view(1, seq_len, layer.num_q_heads, layer.head_q_dim)
        key = key.view(1, seq_len, layer.num_k_heads, layer.head_k_dim)
        value = value.view(1, seq_len, layer.num_v_heads, layer.head_v_dim)
    g, beta = backend._prefill_gates(layer, a, b)
    q_fi, k_fi, v_fi = deps["prepare"](query[0], key[0], value[0])
    out = output[0] if output is not None else torch.empty(
        (seq_len, layer.num_v_heads, layer.head_v_dim), dtype=value.dtype, device=value.device)
    deps["launch"](backend.kernel_dispatcher.extend_kernel._prefill_fn, meta, q_fi, k_fi, v_fi,
                   torch.exp(g[0].to(torch.float32)), beta[0].to(torch.float32), ssm_states, out)
    core = out.view(1, seq_len, layer.num_v_heads, layer.head_v_dim)
    # Rows past the batch belong to no sequence; keep the padded output finite for the following layers.
    core.masked_fill_(meta.pad_mask[:seq_len].view(1, -1, 1, 1), 0)
    return core


def install():
    if already_installed(sys.modules[__name__]):
        return
    import numpy as np
    import torch
    from sglang.kernels.ops.attention.fla.l2norm import gdn_prefill_qkv_prepare_fwd
    from sglang.kernels.ops.mamba import causal_conv1d_triton as conv
    from sglang.srt.layers.attention.linear import gdn_backend
    from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import FlashInferGDNKernel
    from sglang.srt.runtime_context import get_exec

    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        raise RuntimeError(f"{FEATURE} is measured on SM100 only")
    from sglang.kernels.ops.attention.triton_gdn_fused_proj import fused_qkv_split_gdn_prefill

    cls = gdn_backend.GDNAttnBackend
    max_seqs = int(__import__("os").environ.get("AX_GDN_PREFILL_GRAPH_SEQS", "8"))
    from .ax_gdn_qkv_prepare import make_prepare

    kernel_mode = __import__("os").environ.get("AX_GDN_PREFILL_GRAPH_KERNEL", "break")
    if kernel_mode not in ("break", "graph"):
        raise RuntimeError(f"AX_GDN_PREFILL_GRAPH_KERNEL must be break or graph, got {kernel_mode!r}")
    if kernel_mode == "break":
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
            eager_on_graph,
        )

        launch = eager_on_graph(launch_exact)
    else:
        launch = launch_padded
    deps = {"torch": torch, "conv": conv.causal_conv1d_fn, "prepare": make_prepare(gdn_prefill_qkv_prepare_fwd),
            "fused_split": fused_qkv_split_gdn_prefill, "max_fused_split": gdn_backend.MAX_FUSED_QKV_SPLIT_DIM,
            "launch": launch}
    original_init = cls.init_forward_metadata
    original_extend = cls.forward_extend

    def supports_prefill_graph_extend(self):
        return supported(self, FlashInferGDNKernel, get_exec().mamba.enable_mamba_extra_buffer, torch.float32)

    def prefill_graph_extend_active(self):
        return getattr(self, "_ax_prefill_graph", None) is not None

    def cache_indices_for(self, forward_batch):
        # Same slot resolution as MambaAttnBackendBase._forward_metadata (and the KDA tables).
        indices = self._translate_mamba_indices(self.req_to_token_pool.get_mamba_indices(forward_batch.req_pool_indices))
        real_bs = forward_batch._original_batch_size
        if real_bs is not None and real_bs < indices.shape[0]:
            indices = indices.clone()
            indices[real_bs:] = -1
        return indices

    def fill(self, meta, forward_batch):
        meta.fill(extend_seq_lens=list(forward_batch.extend_seq_lens_cpu),
                  cache_indices=cache_indices_for(self, forward_batch),
                  extend_prefix_lens=forward_batch.extend_prefix_lens)
        self._init_target_verify_qkv_routing(forward_batch)
        self.mis_metadata = None
        self._ax_prefill_graph = meta

    def init_prefill_graph_metadata(self, forward_batch):
        indices = cache_indices_for(self, forward_batch)
        # The runner's synthetic capture batch may hold more context-bounded sequences than the cap.
        cap = max(max_seqs, len(forward_batch.extend_seq_lens_cpu))
        meta = GDNPrefillGraphMetadata(num_tokens=forward_batch.extend_num_tokens, max_seqs_cap=cap,
                                       cache_index_dtype=indices.dtype, device=self.device, torch=torch, np=np,
                                       block_m=conv.CAUSAL_CONV1D_FWD_BLOCK_M, pad_slot_id=conv.PAD_SLOT_ID)
        fill(self, meta, forward_batch)
        return meta

    def refresh_prefill_graph_metadata(self, meta, forward_batch):
        fill(self, meta, forward_batch)

    @wraps(original_init)
    def init_forward_metadata(self, forward_batch):
        # An eager forward never runs on a graph bucket's tables.
        self._ax_prefill_graph = None
        return original_init(self, forward_batch)

    @wraps(original_extend)
    def forward_extend(self, layer, forward_batch, mixed_qkv, a, b, **kwargs):
        meta = getattr(self, "_ax_prefill_graph", None)
        if meta is None or forward_batch.forward_mode.is_target_verify():
            return original_extend(self, layer, forward_batch, mixed_qkv, a, b, **kwargs)
        return extend_in_graph(self, layer, meta, mixed_qkv, a, b, kwargs.get("linear_attn_output"), deps)

    for name, value in (("prefill_graph_max_seqs", max_seqs),
                        ("supports_prefill_graph_extend", supports_prefill_graph_extend),
                        ("prefill_graph_extend_active", prefill_graph_extend_active),
                        ("init_prefill_graph_metadata", init_prefill_graph_metadata),
                        ("refresh_prefill_graph_metadata", refresh_prefill_graph_metadata),
                        ("init_forward_metadata", init_forward_metadata),
                        ("forward_extend", forward_extend)):
        patch_attribute(cls, name, value)
    mark_installed(sys.modules[__name__])
    where = "FlashInfer launched between segments" if kernel_mode == "break" else "FlashInfer captured"
    print(f"ax-engine-sglang: Gated-DeltaNet prefill captured in the breakable prefill graph, up to {max_seqs} "
          f"sequences per bucket, {where} ({FEATURE}=1)", flush=True)
