"""Use a smaller draft-only vocabulary for eligible native DFlash2 batches."""

from contextvars import ContextVar
from functools import wraps
from importlib import import_module
from inspect import signature
import logging
import sys
import time
from types import SimpleNamespace

from .ax_dflash_activity import activity
from .compat import QWEN4_DAY0_SGLANG, already_installed, installation, mark_installed, patch_attribute


FEATURE = "AX_DFLASH_DRAFT_VOCAB"
_installed = False
PATH = "draft_vocab"
GRAPH_VARIANT = "ax-dflash-draft-vocab"
# Round the Qwen leading and special-token ranges outward to NVFP4 scale tiles.
VOCAB_SIZE = 248_320
LEADING_ROWS = 148_352
TAIL_START = 247_936
TAIL_ROWS = VOCAB_SIZE - TAIL_START
SUBSET_SIZE = LEADING_ROWS + TAIL_ROWS
# On Thor, projecting just 384 rows changed BF16 rounding on some batch
# shapes. A 1024-row view matched the full projection in the device sweep.
DENSE_TAIL_ROWS = 1024
HISTORY = 64

logger = logging.getLogger(__name__)
_capture_subset = ContextVar("ax_dflash_vocab_capture", default=None)
_replay_subset = ContextVar("ax_dflash_vocab_replay", default=None)


def in_subset(token):
    return 0 <= token < LEADING_ROWS or TAIL_START <= token < VOCAB_SIZE


def history_in_subset(prompt_ids, output_ids):
    remaining = max(0, HISTORY - len(output_ids))
    recent_prompt = prompt_ids[-remaining:] if remaining else ()
    return bool(recent_prompt or output_ids) and all(
        in_subset(token) for part in (recent_prompt, output_ids[-HISTORY:]) for token in part
    )


def request_in_subset(req):
    # Both sides of the boundary can be truncated or refilled in place.
    # Scan at most HISTORY tokens, without keeping another reference to a request.
    return history_in_subset(req.origin_input_ids, req.output_ids)


def use_subset(batch, *, day0=False):
    mode = batch.forward_mode
    sampling = batch.sampling_info
    if (mode.is_idle() or mode.is_extend() or batch.is_extend_in_batch or batch.has_grammar
            or sampling is None):
        return False
    if not (sampling.is_all_greedy if day0 else sampling.facts.all_greedy):
        return False
    return bool(batch.reqs) and all(request_in_subset(req) for req in batch.reqs)


def pack_weight(weight):
    import torch

    return torch.cat((weight[:LEADING_ROWS], weight[TAIL_START:VOCAB_SIZE]), dim=0)


def _supported_head(head):
    # Neither the packed matmul nor the two BF16 views apply a bias.
    weight = getattr(head, "weight", None)
    return (getattr(head, "bias", None) is None and weight is not None and weight.is_cuda
            and weight.ndim == 2 and weight.shape[0] >= VOCAB_SIZE
            and getattr(head, "org_vocab_size", None) == VOCAB_SIZE)


def subset_topk(hidden, head, k, topk):
    import torch

    if head.quant_method is None:
        hidden = hidden.to(head.weight.dtype)
        logits = torch.matmul(hidden, head.weight.T)
        if hasattr(head, "tail_weight"):
            tail = torch.matmul(hidden, head.tail_weight.T)
            logits = torch.cat((logits, tail[..., -TAIL_ROWS:]), dim=-1)
    else:
        logits = head.quant_method.apply(head, hidden, None)
    values, indexes = topk(logits, k)
    indexes = indexes.long()
    # CandidateSelector uses global IDs to index its transition tables.
    ids = torch.where(indexes < LEADING_ROWS, indexes, indexes + TAIL_START - LEADING_ROWS)
    return ids, values


def pack_nvfp4_head(head):
    import torch

    # CUTLASS interleaves scales within groups of 128 output rows. Each
    # selected interval starts and ends on a group boundary.
    scale = head.weight_scale_interleaved.detach()
    return SimpleNamespace(
        quant_method=head.quant_method, weight=pack_weight(head.weight.detach()),
        weight_scale_interleaved=pack_weight(scale.view(torch.uint8)).view(scale.dtype),
        output_size_per_partition=SUBSET_SIZE, weights_padding_cols=head.weights_padding_cols,
        alpha=head.alpha, input_scale_inv=head.input_scale_inv,
    )


def _layout(weight):
    return weight.data_ptr(), weight.shape, weight.stride(), weight.dtype, weight.device


def dense_views(weight):
    """Use views so both BF16 graphs see the same in-place weight updates."""
    return SimpleNamespace(quant_method=None, weight=weight[:LEADING_ROWS].detach(),
                           tail_weight=weight[VOCAB_SIZE - DENSE_TAIL_ROWS:VOCAB_SIZE].detach(),
                           layout=_layout(weight))


def _triton_buffers(runner, size):
    """Return the shared storage layout and whether this capture can use it.

    The Qwen4 day-0 backend recreates ForwardMetadata on capture, then
    refills backend-owned buffers in place on replay. Check ownership
    independently of the current size's eligibility. A new allocation
    would invalidate graphs already captured for other sizes.
    """
    import torch

    backend = runner.attn_backend
    try:
        width, row = runner.captured_req_width, backend.max_kv_len
        indptrs = (backend.kv_indptr, backend.qo_indptr, backend.mask_indptr, backend.window_kv_indptr["full"])
        arrays = (backend.cuda_graph_kv_indices, backend.cuda_graph_window_kv_indices["full"],
                  backend.cuda_graph_window_kv_offsets["full"])
    except (AttributeError, KeyError, TypeError):
        return None, False
    if (type(width) is not int or type(row) is not int or row <= 0
            or not all(torch.is_tensor(t) and t.ndim == 1 and t.is_contiguous() for t in indptrs + arrays)):
        return None, False
    layout = (width, row, *map(_layout, indptrs + arrays))
    if (type(size) is not int or not 1 <= size <= 8 or not 2 <= width <= 8
            or not getattr(backend, "is_draft_runner", False)
            or getattr(backend, "_verify_mask", True) is not None
            or getattr(backend, "window_write_sub_pools", None) != ()
            # The 2,048-token draft window includes the current token.
            or getattr(backend, "window_lengths", None) != {"full": 2047}):
        return layout, False
    try:
        meta = backend.forward_metadata
        window = meta.windows["full"]
        if (meta.windows.keys() != {"full"} or type(meta.max_extend_len) is not int
                or meta.max_extend_len != width or meta.custom_mask is not None
                or window.aligned_kv_indptr is not None or window.aligned_kv_indices is not None
                or window.out_cache_loc is not None):
            return layout, False
        pointers = (meta.kv_indptr, meta.qo_indptr, meta.mask_indptr, window.kv_indptr)
        views = (meta.kv_indices, window.kv_indices, window.kv_offsets)
    except (AttributeError, KeyError, TypeError):
        return layout, False
    for view, owner in zip(pointers, indptrs, strict=True):
        if (not torch.is_tensor(view) or view.shape != (size + 1,)
                or _layout(view) != _layout(owner[:size + 1])):
            return layout, False
    capacity = (size * width * row, size * width * 2047, size)
    for view, owner, minimum in zip(views, arrays, capacity, strict=True):
        if not torch.is_tensor(view) or owner.numel() < minimum or _layout(view) != _layout(owner):
            return layout, False
    return layout, True


def _graph_hooks(capture_shape, graph_key, full_backend, flashinfer_backend, cuda, *, triton_backend=None):
    # SGLang 0.5.23 accepts stream_idx before variant_label. The Qwen4
    # build and 1.0 removed it. Bind once per capture, never on replay.
    capture_sig = signature(capture_shape)
    if "variant_label" not in capture_sig.parameters or "variant_label" not in signature(graph_key).parameters:
        raise RuntimeError(f"{FEATURE} requires graph capture and keys with variant_label")

    @wraps(capture_shape)
    def capture(runner, size, forward, *args, **kwargs):
        result = capture_shape(runner, size, forward, *args, **kwargs)
        model = runner.model_runner.model
        backend = runner.backend
        if (not runner.model_runner.is_draft_worker or runner.ragged_verify_mode
                or not isinstance(backend, full_backend)
                or runner.attention_graph_variants is not None
                or not runner.capture_forward_mode.is_target_verify()
                or not hasattr(model, "_ax_dflash_vocab_head")):
            return result
        bound = capture_sig.bind(runner, size, forward, *args, **kwargs)
        if bound.arguments.get("variant_label") is not None or bound.arguments.get("attention_variant") is not None:
            return result
        stream = {"stream_idx": bound.arguments["stream_idx"]} if "stream_idx" in bound.arguments else {}
        native = graph_key(runner, size, **stream)
        if hasattr(runner, "_ax_dflash_vocab_keys"):
            runner._ax_dflash_vocab_keys.pop(native, None)
        triton = type(runner.attn_backend) is triton_backend
        if triton:
            buffers, supported = _triton_buffers(runner, size)
            if buffers != getattr(runner, "_ax_dflash_triton_buffers", buffers):
                raise RuntimeError(f"{FEATURE} Triton replay buffers changed between capture sizes")
            if not supported:
                logger.info("%s kept the native draft graph for this Triton layout at size %s", FEATURE, size)
                return result
        elif isinstance(runner.attn_backend, flashinfer_backend):
            wrappers = runner.attn_backend.prefill_cuda_graph_metadata[size]
        else:
            return result
        subset = graph_key(runner, size, variant_label=GRAPH_VARIANT, **stream)
        # Native and subset graphs share attention metadata and sampler
        # buffers but need independent CUDA allocation pools.
        if not hasattr(runner, "_ax_dflash_vocab_pool"):
            runner._ax_dflash_vocab_pool = cuda.graph_pool_handle()
            runner._ax_dflash_vocab_keys = {}
        native_pool = backend._pool
        state = SimpleNamespace(model=model, attention=runner.attn_backend, projected=False)
        token = _capture_subset.set(state)
        try:
            backend._pool = runner._ax_dflash_vocab_pool
            bound.arguments["variant_label"] = GRAPH_VARIANT
            capture_shape(*bound.args, **bound.kwargs)
        finally:
            backend._pool = native_pool
            _capture_subset.reset(token)
        if triton:
            if _triton_buffers(runner, size) != (buffers, True):
                raise RuntimeError(f"{FEATURE} cannot replay graphs with different Triton buffers")
            runner._ax_dflash_triton_buffers = buffers
        elif runner.attn_backend.prefill_cuda_graph_metadata.get(size) is not wrappers:
            raise RuntimeError(f"{FEATURE} cannot replay graphs with different FlashInfer plan buffers")
        if state.projected:
            runner._ax_dflash_vocab_keys[native] = subset
            model._ax_dflash_vocab_captured = True
        return result

    @wraps(graph_key)
    def key(runner, size, *args, **kwargs):
        native = graph_key(runner, size, *args, **kwargs)
        selected = _replay_subset.get()
        if selected is not None and runner.model_runner.is_draft_worker and runner.model_runner.model is selected:
            # Preserve explicit variants and uncaptured sizes on every runner.
            return getattr(runner, "_ax_dflash_vocab_keys", {}).get(native, native)
        return native

    return capture, key


def _topk(dflash):
    topk = getattr(dflash, "radix_topk", None) or getattr(dflash, "_radix_topk", None)
    if topk is None:
        raise RuntimeError(f"{FEATURE} requires a DFlash radix top-k implementation")
    return topk


def install(*, qwen4=False):
    if already_installed(sys.modules[__name__]):
        return
    import sglang
    import torch
    from sglang.srt.layers.attention.flashinfer_backend import FlashInferAttnBackend
    from sglang.srt.layers.quantization.fp4_utils import get_fp4_gemm_runner_backend
    from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4LinearMethod
    from sglang.srt.models import dflash
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner
    from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import FullCudaGraphBackend
    from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2, _SelectorDraftSampler

    day0 = sglang.__version__ == QWEN4_DAY0_SGLANG
    if day0:
        should_apply_lm_head_quant_method = import_module(
            "sglang.srt.models.dflash").should_apply_lm_head_quant_method
        topk = _topk(dflash)
    else:
        from sglang.kernels.ops.sampling.topk import radix_topk as topk
        from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method

    build_sampler = DFlashWorkerV2._maybe_build_draft_sampler
    forward_batch = DFlashWorkerV2.forward_batch_generation
    compute_candidates = dflash.DFlash2DraftModel.compute_candidates
    capture_shape = DecodeCudaGraphRunner.capture_one_shape
    create_prefill_wrappers = FlashInferAttnBackend._create_prefill_wrappers
    graph_key = DecodeCudaGraphRunner._make_graph_key
    execute = DecodeCudaGraphRunner.execute

    @wraps(build_sampler)
    def build(worker):
        sampler = build_sampler(worker)
        if not isinstance(sampler, _SelectorDraftSampler):
            return sampler
        if not day0 and sampler.fused_select is not None:
            logger.info("%s kept the native fused selector, which projects its own head", FEATURE)
            return sampler
        model = sampler.draft_model
        head = model.lm_head
        args = worker.draft_model_runner.server_args
        if args.enable_lora or (day0 and getattr(args, "enable_pdmux", False)) or not _supported_head(head):
            logger.info("%s kept the native draft head for this model or runner", FEATURE)
            return sampler
        if not day0 and args.cuda_graph_persistence == "load":
            raise RuntimeError(f"{FEATURE} requires draft graph capture to verify the subset projection")

        weight = head.weight
        method = getattr(head, "quant_method", None)
        quantized = should_apply_lm_head_quant_method(head, method)
        if qwen4:
            if (quantized or weight.dtype != torch.bfloat16 or weight.shape != (VOCAB_SIZE, 2048)
                    or not weight.is_contiguous()
                    or getattr(head, "tp_size", None) != 1 or torch.cuda.get_device_capability(weight.device) != (11, 0)):
                logger.info("%s kept the native draft head for this Qwen4 layout or device", FEATURE)
                return sampler
            packed = dense_views(weight)
        elif quantized:
            if (type(method) is not ModelOptFp4LinearMethod or method.quant_mode != "w4a4"
                    or method.quant_config.group_size != 16 or method.quant_config.is_awq
                    or not get_fp4_gemm_runner_backend().is_flashinfer_cutlass()
                    or weight.dtype != torch.uint8 or not weight.is_contiguous()):
                logger.info("%s kept the native draft head for this quantized layout", FEATURE)
                return sampler
            scales = head.weight_scale_interleaved
            if (not scales.is_contiguous() or scales.ndim != 2 or scales.shape[0] != weight.shape[0]
                    or scales.dtype != torch.float8_e4m3fn):
                logger.info("%s kept the native draft head for this block-scale layout", FEATURE)
                return sampler
            packed = pack_nvfp4_head(head)
        elif weight.dtype in (torch.bfloat16, torch.float16):
            packed = SimpleNamespace(quant_method=None, weight=pack_weight(weight.detach()))
        else:
            return sampler
        model._ax_dflash_vocab_head = packed
        logger.info("%s selected %d draft vocabulary rows (%s)", FEATURE, SUBSET_SIZE, packed.weight.dtype)
        return sampler

    @wraps(compute_candidates)
    def candidates(model, hidden):
        capture = _capture_subset.get()
        if capture is None or capture.model is not model:
            return compute_candidates(model, hidden)
        ids, values = subset_topk(hidden, model._ax_dflash_vocab_head,
                                  model.candidate_selector.top_k, topk)
        capture.projected = True
        return ids, model._transform_unary_logits(values)

    @wraps(create_prefill_wrappers)
    def prefill_wrappers(attention, bs, use_custom_mask=False):
        capture = _capture_subset.get()
        if capture is not None and capture.attention is attention:
            # Both draft variants use the same attention geometry. Keep the
            # FlashInfer plan buffers referenced by the native graph alive,
            # and refresh those same buffers before replay of either variant.
            return attention.prefill_cuda_graph_metadata[bs]
        return create_prefill_wrappers(attention, bs, use_custom_mask)

    triton_backend = None
    if qwen4 and day0:
        from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
        triton_backend = TritonAttnBackend
    capture, key = _graph_hooks(capture_shape, graph_key, FullCudaGraphBackend, FlashInferAttnBackend,
                                torch.cuda, triton_backend=triton_backend)

    @wraps(forward_batch)
    def forward(worker, batch, *args, **kwargs):
        model = worker.draft_model
        if not getattr(model, "_ax_dflash_vocab_captured", False):
            return forward_batch(worker, batch, *args, **kwargs)
        if qwen4 and _layout(model.lm_head.weight) != model._ax_dflash_vocab_head.layout:
            raise RuntimeError(f"{FEATURE} draft head storage changed, rebuild the target and draft graphs")
        if activity is not None and activity.timing:
            started = time.perf_counter()
            selected = use_subset(batch, day0=day0)
            activity.add_host("draft_vocab_check", time.perf_counter() - started)
        else:
            selected = use_subset(batch, day0=day0)
        if not selected:
            return forward_batch(worker, batch, *args, **kwargs)
        token = _replay_subset.set(model)
        try:
            return forward_batch(worker, batch, *args, **kwargs)
        finally:
            _replay_subset.reset(token)

    @wraps(execute)
    def replay(runner, forward_batch, *args, **kwargs):
        result = execute(runner, forward_batch, *args, **kwargs)
        if runner._replay_graph_key.variant_label == GRAPH_VARIANT:
            activity.paths.add(PATH)
        return result

    with installation():
        patch_attribute(DFlashWorkerV2, "_maybe_build_draft_sampler", build)
        patch_attribute(DFlashWorkerV2, "forward_batch_generation", forward)
        patch_attribute(dflash.DFlash2DraftModel, "compute_candidates", candidates)
        patch_attribute(FlashInferAttnBackend, "_create_prefill_wrappers", prefill_wrappers)
        patch_attribute(DecodeCudaGraphRunner, "capture_one_shape", capture)
        patch_attribute(DecodeCudaGraphRunner, "_make_graph_key", key)
        if activity is not None:
            patch_attribute(DecodeCudaGraphRunner, "execute", replay)
        mark_installed(sys.modules[__name__])
