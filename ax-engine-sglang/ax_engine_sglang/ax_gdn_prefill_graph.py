"""Capture the Gated-DeltaNet prefill inside SGLang's breakable prefill CUDA graphs (AX_GDN_PREFILL_GRAPH).

SGLang 1.0.0 captures the Triton GDN extend itself. For the SM100 FlashInfer extend, reuse its
metadata lifecycle and state routing, changing only eligibility, bucket allocation and the layer
body. Other backends keep their own graph support, including external prefill bodies.

Each bucket has a static cu_seqlens / conv block table / slot table sized for at most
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

import os
import sys
from functools import wraps

from .compat import already_installed, mark_installed, patch_attribute

FEATURE = "AX_GDN_PREFILL_GRAPH"
_installed = False


def cdiv(a, b):
    return (a + b - 1) // b


class GDNPrefillGraphMetadata:
    """Static per-bucket tables read by the captured GDN extend."""

    # GDNAttnBackend._fill_prefill_graph_metadata owns state-index translation,
    # forward_metadata and the eager/captured transition. AX never tracks snapshots.
    track = False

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
        self.track_dst = torch.zeros(self.max_seqs, dtype=torch.int64, device=device)
        self.token_index = torch.arange(num_tokens, dtype=torch.int32, device=device)
        self.pad_mask = torch.empty(num_tokens, dtype=torch.bool, device=device)
        # The FlashInfer launch between segments reads the batch's own sequences: prefix views of the tables.
        self.num_seqs = self.max_seqs
        self.cu_views = [None] + [self.cu_seqlens[:n + 1] for n in range(1, self.max_seqs + 1)]
        self.state_views = [None] + [self.state_indices[:n] for n in range(1, self.max_seqs + 1)]

    def can_fit(self, extend_seq_lens) -> bool:
        return (len(extend_seq_lens) <= self.max_seqs and min(extend_seq_lens, default=0) >= 0
                and sum(extend_seq_lens) <= self.num_tokens)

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

    def fill(self, *, extend_seq_lens, cache_indices, extend_prefix_lens, track_rows=None):
        if track_rows is not None:
            raise RuntimeError(f"{FEATURE} does not capture state checkpoints")
        torch = self.torch
        bs = len(extend_seq_lens)
        if not self.can_fit(extend_seq_lens):
            raise RuntimeError(f"{FEATURE}: batch of {bs} sequences / {sum(extend_seq_lens)} tokens exceeds the "
                               f"captured bounds ({self.max_seqs} / {self.num_tokens})")
        self.host[:] = self.host_tables(extend_seq_lens)
        # A pinned block from the caching host allocator keeps the copy asynchronous (as in kda_prefill_graph).
        self.packed.copy_(torch.from_numpy(self.host).pin_memory(), non_blocking=True)
        # v1 may pad a plain extend with trailing empty requests. Exclude
        # their slots and initial states even when the inputs still look live.
        while bs and extend_seq_lens[bs - 1] == 0:
            bs -= 1
        self.num_seqs = bs
        self.cache_indices[:bs].copy_(cache_indices[:bs])
        self.cache_indices[bs:].fill_(self.pad_slot_id)
        # FlashInfer takes no negative slot: empty padded sequences read the reserved slot 0.
        torch.clamp(self.cache_indices, min=0, out=self.state_indices)
        torch.gt(extend_prefix_lens[:bs], 0, out=self.has_initial_state[:bs])
        self.has_initial_state[bs:].fill_(False)
        torch.ge(self.token_index, self.num_logical_tokens, out=self.pad_mask)


def supported(backend, flashinfer_kernel_cls, extra_buffer, fp32) -> bool:
    """Match v1's routed, contiguous target state and the in-place FlashInfer kernel."""
    kernel = getattr(getattr(backend, "kernel_dispatcher", None), "extend_kernel", None)
    cache = getattr(getattr(backend, "state_pool", None), "mamba_cache", None)
    temporal = getattr(cache, "temporal", None)
    conv = getattr(cache, "conv", None)
    return bool(isinstance(kernel, flashinfer_kernel_cls) and callable(getattr(kernel, "_prefill_fn", None))
                and getattr(kernel, "use_state_pool", False)
                and not getattr(kernel, "_prefill_needs_fp32_state", True) and not extra_buffer
                and not getattr(backend, "is_draft_worker", True) and not getattr(backend, "enable_mis", True)
                # Slot zero is reserved by the static MambaSlotAllocator.
                and not getattr(backend, "enable_unified_memory", True)
                and temporal is not None and temporal.dtype == fp32 and temporal.is_contiguous()
                and conv and all(t.is_contiguous() for t in conv))


def launch_padded(prefill_fn, meta, q, k, v, g, beta, ssm_states, out):
    """FlashInfer over every table slot, captured in the segment (AX_GDN_PREFILL_GRAPH_KERNEL=graph)."""
    prefill_fn(q=q, k=k, v=v, g=g, beta=beta, scale=None, initial_state=ssm_states, output_final_state=True,
               cu_seqlens=meta.cu_seqlens, use_qk_l2norm_in_kernel=False, output=out, output_state=ssm_states,
               state_indices=meta.state_indices)


def launch_exact(prefill_fn, meta, q, k, v, g, beta, ssm_states, out):
    """FlashInfer over the batch's own sequences. Run between graph segments: its grid follows the sequence
    count, and a padded sequence costs it as much as a real one (the state round trip)."""
    n = meta.num_seqs
    if n == 0:
        return  # masked_fill_ in the following segment clears the entire bucket
    prefill_fn(q=q, k=k, v=v, g=g, beta=beta, scale=None, initial_state=ssm_states, output_final_state=True,
               cu_seqlens=meta.cu_views[n], use_qk_l2norm_in_kernel=False, output=out, output_state=ssm_states,
               state_indices=meta.state_views[n])


def extend_in_graph(backend, layer, meta, mixed_qkv, a, b, output, deps):
    """GDNAttnBackend.forward_extend (plain extend, FlashInfer, fp32 pool) on the bucket's static tables.
    Returns [1, num_tokens, HV, V]; rows past the batch's tokens are zero."""
    torch = deps["torch"]
    cache = backend.state_layer_cache(layer.layer_id)
    conv_states, ssm_states = cache.conv[0], cache.temporal
    if ssm_states.dtype != torch.float32:
        raise RuntimeError(f"{FEATURE} needs the fp32 state pool, got {ssm_states.dtype}")
    seq_len = mixed_qkv.shape[0]
    if seq_len != meta.num_tokens:
        raise RuntimeError(f"{FEATURE}: captured {meta.num_tokens} tokens, got {seq_len}")
    shape = (1, seq_len, layer.num_v_heads, layer.head_v_dim)
    if output is not None and (tuple(output.shape) != shape or output.dtype != mixed_qkv.dtype
                               or output.device != mixed_qkv.device or not output.is_contiguous()):
        raise ValueError(f"{FEATURE}: expected contiguous {shape} output matching the input dtype and device")
    qkv = deps["conv"](
        mixed_qkv.transpose(0, 1), layer.conv_weights, layer.bias, activation=layer.activation,
        conv_states=conv_states, has_initial_state=meta.has_initial_state, cache_indices=meta.cache_indices,
        query_start_loc=meta.cu_seqlens, seq_lens_cpu=None, block_table=meta.conv_block_table,
    ).transpose(0, 1)[: mixed_qkv.shape[0]]
    query, key, value = backend._split_prefill_qkv(layer, qkv)
    g, beta = backend._prefill_gates(layer, a, b)
    q_fi, k_fi, v_fi = deps["prepare"](query[0], key[0], value[0])
    out = output[0] if output is not None else torch.empty(
        (seq_len, layer.num_v_heads, layer.head_v_dim), dtype=value.dtype, device=value.device)
    deps["launch"](backend.kernel_dispatcher.extend_kernel._prefill_fn, meta, q_fi, k_fi, v_fi,
                   torch.exp(g[0].to(torch.float32)), beta[0].to(torch.float32), ssm_states, out)
    core = out.view(shape)
    # Rows past the batch belong to no sequence; keep the padded output finite for the following layers.
    core.masked_fill_(meta.pad_mask.view(1, -1, 1, 1), 0)
    return core


def _patch_backend(cls, *, eligible, max_seqs, conv, np, deps):
    """Keep SGLang's own refresh, active test and eager reset for every kind of bucket."""
    original_supports = cls.supports_prefill_graph_extend
    original_init = cls.init_prefill_graph_metadata
    original_extend = cls.forward_extend

    @wraps(original_supports)
    def supports_prefill_graph_extend(self):
        self._ax_flashinfer_prefill = eligible(self)
        if not self._ax_flashinfer_prefill:
            return original_supports(self)
        # v1 assigns an instance cap at construction. The hybrid backend reads
        # it immediately after this vote to limit the number of live requests.
        self.prefill_graph_max_seqs = min(self.req_to_token_pool.size, max_seqs)
        return True

    @wraps(original_init)
    def init_prefill_graph_metadata(self, forward_batch):
        if not getattr(self, "_ax_flashinfer_prefill", False):
            return original_init(self, forward_batch)
        indices = self._prefill_graph_cache_indices(forward_batch)
        # Synthetic capture splits a large bucket into context-bounded rows.
        # Its table may be wider than the live replay limit voted above.
        cap = max(self.prefill_graph_max_seqs, len(forward_batch.extend_seq_lens_cpu))
        meta = GDNPrefillGraphMetadata(num_tokens=forward_batch.positions.shape[0], max_seqs_cap=cap,
                                       cache_index_dtype=indices.dtype, device=self.device, torch=deps["torch"], np=np,
                                       block_m=conv.CAUSAL_CONV1D_FWD_BLOCK_M, pad_slot_id=conv.PAD_SLOT_ID)
        self._fill_prefill_graph_metadata(meta=meta, forward_batch=forward_batch, cache_indices=indices)
        return meta

    @wraps(original_extend)
    def forward_extend(self, layer, forward_batch, mixed_qkv, a, b, **kwargs):
        meta = self.prefill_graph_metadata
        if not isinstance(meta, GDNPrefillGraphMetadata) or not forward_batch.forward_mode.is_extend_without_speculative():
            return original_extend(self, layer, forward_batch, mixed_qkv, a, b, **kwargs)
        return extend_in_graph(self, layer, meta, mixed_qkv, a, b, kwargs.get("linear_attn_output"), deps)

    patch_attribute(cls, "supports_prefill_graph_extend", supports_prefill_graph_extend)
    patch_attribute(cls, "init_prefill_graph_metadata", init_prefill_graph_metadata)
    patch_attribute(cls, "forward_extend", forward_extend)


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
    from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import external_prefill_body

    max_seqs = int(os.environ.get("AX_GDN_PREFILL_GRAPH_SEQS", "8"))
    if max_seqs < 1:
        raise RuntimeError("AX_GDN_PREFILL_GRAPH_SEQS must be positive")
    from .ax_gdn_qkv_prepare import make_prepare

    kernel_mode = os.environ.get("AX_GDN_PREFILL_GRAPH_KERNEL", "break")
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
            "launch": launch}

    def eligible(backend):
        return (supported(backend, FlashInferGDNKernel, get_exec().mamba.enable_mamba_extra_buffer, torch.float32)
                and backend.mamba_chunk_size == gdn_backend.FLA_CHUNK_SIZE
                and external_prefill_body(backend._model_runner.model) is None)

    _patch_backend(gdn_backend.GDNAttnBackend, eligible=eligible, max_seqs=max_seqs, conv=conv, np=np, deps=deps)
    mark_installed(sys.modules[__name__])
    where = "FlashInfer launched between segments" if kernel_mode == "break" else "FlashInfer captured"
    print(f"ax-engine-sglang: Gated-DeltaNet prefill captured in the breakable prefill graph, up to {max_seqs} "
          f"sequences per bucket, {where} ({FEATURE}=1)", flush=True)
