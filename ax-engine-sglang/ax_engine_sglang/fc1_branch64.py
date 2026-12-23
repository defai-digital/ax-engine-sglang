# SPDX-License-Identifier: Apache-2.0
# See NOTICE for upstream attribution.
"""DForkTree branch verification and state commit."""
from contextlib import contextmanager, nullcontext
from ax_engine_sglang.config import get_config
from ax_engine_sglang.runtime import current_runtime
import torch
from sglang.srt.speculative.eagle_info import EagleVerifyInput
from sglang.srt.speculative.eagle_worker_common import STOCK_SPECULATIVE_RUNTIME_HOOKS, run_eagle_verify
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
from sglang.srt.runtime_context import get_schedule


def _tree_bound(runner, batch, bs, nodes):
    """Return the draft reservation only for a mirrorless Triton verify.

    DFlash reserves KV in the current request order before drafting. Triton
    packs the mask from device lengths and uses the CPU sizes only for capacity.
    Other backends can use host offsets, which must be exact.
    """
    import ax_fast
    if ax_fast.mode(batch) != 'fast':
        return None
    from sglang.kernels.ops.speculative.spec_tree import TreeMaskMode
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
    backend = getattr(runner, 'attn_backend', None)
    full = getattr(backend, 'full_attn_backend', backend)
    if not isinstance(full, TritonAttnBackend) or getattr(backend, 'needs_cpu_seq_lens', True):
        return None
    bound = getattr(batch.spec_info, 'nxt_kv_lens_cpu', None)
    if (not isinstance(bound, torch.Tensor) or bound.device.type != 'cpu'
            or bound.shape != (bs,) or bound.dtype not in (torch.int32, torch.int64)):
        return None
    # The graph copies the whole mask into a fixed full-mask buffer. A last
    # reservation near the context limit can extend past the live prefix.
    mask = full.verify_mask
    if mask is None or not mask.is_read or mask.mode != TreeMaskMode.FULL_MASK or not mask.fits(bs):
        return None
    lengths = bound.tolist()
    entries = nodes * (sum(lengths) + bs * nodes)
    if min(lengths) < 0 or entries > mask.buffer.numel() or entries >= 2 ** 31:
        return None
    return bound


@contextmanager
def _tree_plan(w, batch, prefix, nodes):
    """Plan one uniform KV window. Restore both fields even on a failed verify."""
    import ax_fast
    runner = w.target_worker.model_runner
    bs = prefix.shape[0]
    old_host, old_sum = batch.seq_lens_cpu, batch.seq_lens_sum
    bound = _tree_bound(runner, batch, bs, nodes)
    checked = None
    if bound is None:
        # DFlash seeds the mirror with committed lengths. Overlap resolves
        # them before forward, indexing the GPU by future_indices and the
        # CPU by request slots. Reuse only when the scheduler handed off
        # the same index tensor. Filtering and merging rebuild it separately.
        if (old_host is not None and ax_fast.ENABLED and get_schedule().launches_before_result
                and getattr(batch.spec_info, 'future_indices', None) is batch.req_pool_indices):
            host = old_host
            if ax_fast.CHECK and not torch.equal(host, prefix.detach().cpu()):
                raise RuntimeError("ax_btree: resolved CPU mirror differs from device prefix")
        else:
            host = prefix.detach().to('cpu', torch.int64)
        bound = host
    else:
        # The reservation sizes page tables and the mask only. Publishing it
        # as a CPU mirror would give other consumers incorrect offsets.
        host = None
        if ax_fast.CHECK:
            checked = prefix.detach().cpu()
            if (bound < checked).any():
                raise RuntimeError(f"ax_btree: reservation {bound.tolist()} below prefix {checked.tolist()}")
    try:
        batch.seq_lens_cpu = host
        batch.seq_lens_sum = None if host is None else sum(host.tolist())
        current_runtime().host_kv_len = None
        plan = runner.runner_ids.plan_uniform_extend(
            req_pool_indices=batch.req_pool_indices, seq_lens=prefix, seq_lens_cpu=bound, width=nodes)
        yield plan, bound, checked
    finally:
        current_runtime().host_kv_len = None
        batch.seq_lens_cpu, batch.seq_lens_sum = old_host, old_sum


def _run_tree_verify(w, batch, n, dev, on_publish):
    """Publish committed target lengths before the draft KV append, as in DFlash v2."""
    target = w.target_worker
    result = run_eagle_verify(
        batch, speculative_runtime_hooks=STOCK_SPECULATIVE_RUNTIME_HOOKS, target_worker=target,
        req_to_token_pool=target.model_runner.req_to_token_pool,
        token_to_kv_pool_allocator=target.model_runner.token_to_kv_pool_allocator,
        plan_stream=None, plan_stream_ctx=nullcontext(), topk=2, num_draft_tokens=n, device=str(dev),
        finalize_tree_path=True, sampling_barrier=target.sampling_barrier)
    current_runtime().host_kv_len = None   # the drafter plans with its own lengths
    if on_publish is not None:
        on_publish(result.new_seq_lens)
    return result


def _verify_batched(w, batch, tokens, prefix, positions, n, on_publish):
    """AX_BTREE round: one N-node lattice tree per request, verified in one target forward (the fused batched GDN
    kernels, or SGLang's native GDN tree path with AX_BTREE_NATIVE=1). Node j of request b is flat row b * N + j; the mask is the concatenation of
    the per-request N x (prefix_b + N) blocks. FlashInfer needs exact host lengths; mirrorless Triton
    uses the device lengths and the drafter's reservation."""
    import ax_btree
    import ax_chain
    import ax_fast
    bs = tokens.shape[0]
    dev = tokens.device
    builders = w.__dict__.setdefault('fc1_btree_builders', {})
    key = bs, n
    if key not in builders:
        # The adaptive node policy reads each node's rank from a round of FC1_TREE_N nodes.
        ranked = get_config().btree_nodes_adaptive and n == get_config().tree_nodes
        builders[key] = ax_btree.BatchedLatticeBuilder(w._draft_sampler, bs, n,
                                                       chain_first=__import__('os').environ.get('FC1_CHAIN_FIRST', '0') == '1',
                                                       **({"with_rank": True} if ranked else {}))
    builder = builders[key]
    builder.check_sampler(w._draft_sampler)
    tree, depth, parent, anc, nxt, sib = builder(tokens[:, 0])
    import fc1_fused
    if fc1_fused.KMAX > 1:   # the fused batched kernels read each request's tree from the context
        ctx = fc1_fused.ensure_batched_context(n)
        ctx.anc[:bs].copy_(anc)
        ctx.cidx[:bs].copy_(builder.cidx)
    with _tree_plan(w, batch, prefix, n) as (plan, bound, checked):
        total = sum(bound.tolist())
        entries = n * (total + bs * n)
        mask = ax_btree.tree_mask(ax_btree.mask_buffer(w, entries, dev), prefix, anc, bound)
        if batch.seq_lens_cpu is None:
            stats = current_runtime().stats
            stats["btree_fast"] = stats.get("btree_fast", 0) + 1
            if ax_fast.FORCE_SYNC:
                torch.cuda.synchronize()
            if checked is not None:
                ref = ax_btree.tree_mask_reference(checked, anc)
                if not torch.equal(mask[:ref.numel()], ref):
                    raise RuntimeError("ax_btree: GPU mask differs from exact prefix mask")
        vi = EagleVerifyInput(
            draft_token=tree.flatten().long(), custom_mask=mask, positions=(prefix[:, None] + depth).flatten(),
            retrieve_index=builder.retrieve_index, retrieve_next_token=nxt.long(), retrieve_next_sibling=sib.long(),
            retrieve_cum_len=None, spec_steps=min(w.block_size - 1, n - 1), topk=2, draft_token_num=n,
            capture_hidden_mode=CaptureHiddenMode.FULL, seq_lens_sum=batch.seq_lens_sum,
            seq_lens_cpu=batch.seq_lens_cpu, prepared_out_cache_loc=plan.write_virtual, iteration_ids=plan)
        vi.retrieve_parent_token = parent.long()
        batch.spec_info = vi
        result = _run_tree_verify(w, batch, n, dev, on_publish)
        ax_chain.record_tree(batch, None, tree, result.accept_index, result.accept_lens, worker=w)
        if get_config().btree_nodes_adaptive:
            ax_chain.record_nodes(getattr(builder, "rank", None), result.accept_index, result.new_seq_lens - prefix)
        _append_draft_kv(w, result, plan, positions, bs, n)
    return result


def _append_draft_kv(w, result, plan, positions, bs, n):
    """Write the accepted path's target hidden states into the drafter's KV: finalize_tree_path moved
    each request's accepted nodes to the front of its block, at consecutive depths."""
    bonus = result.next_draft_input.bonus_tokens
    hidden = result.logits_output.hidden_states
    assert hidden is not None
    from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
    loc = w._draft_write_ids(plan)
    swa_loc = w._draft_write_ids(plan, IdSpaceKind.SLIDING_WINDOW)
    width = min(n, w.block_size)
    hidden = hidden.view(bs, n, -1)[:, :width].contiguous()
    loc = loc.view(bs, n)[:, :width].contiguous()
    if swa_loc is not None:
        swa_loc = swa_loc.view(bs, n)[:, :width].contiguous().flatten()
    # The draft block already holds prefix + column for every request.
    # Tree positions use depths and must never be used for the compacted path.
    positions = positions.view(bs, w.block_size)[:, :width].contiguous().flatten()
    w._append_target_hidden_to_draft_kv_by_loc(
        target_hidden=hidden.reshape(bs * width, -1), cache_loc=loc.flatten(), cache_loc_2d=loc,
        swa_cache_loc=swa_loc, positions=positions, commit_lens=result.accept_lens)
    result.logits_output.hidden_states = None
    result.next_draft_input = w._make_next_draft_input_decode(bonus_tokens=bonus, new_seq_lens=result.new_seq_lens)


def verify_branch(w, batch, tokens, prefix, positions, on_publish):
    bs = tokens.shape[0]
    n = current_runtime().tree_nodes or get_config().tree_nodes
    # ax-engine-sglang AX_BTREE: a "btree" round verifies one lattice tree per request (2..K requests)
    batched = current_runtime().kind == 'btree'
    assert bs == 1 or batched, 'one request, or a batched lattice tree round'
    current_runtime().verify_prefix = prefix
    dev = tokens.device
    import os
    import ax_lattice   # ax-engine-sglang: DFlash2 lattice trees, AX_LATTICE=1
    use_lattice = ax_lattice.enabled()
    if batched:
        assert use_lattice and bs <= get_config().btree
        return _verify_batched(w, batch, tokens, prefix, positions, n, on_publish)
    logits = None if use_lattice else w._draft_sampler.fc1_logits.view(bs, w.block_size - 1, -1)[0]
    ours = os.environ.get('FC1_OURS') == '1'
    from fc1_builder import Builder
    if not hasattr(w, 'fc1_builder'):
        w.fc1_builder = (ax_lattice.LatticeBuilder(w._draft_sampler, compile_build=os.environ.get('FC1_COMPILE_BUILD') == '1')
                         if use_lattice else Builder(logits, compile_build=os.environ.get('FC1_COMPILE_BUILD') == '1'))
    import ax_chain   # ax-engine-sglang: token before the anchor, kept per request across tree and chain rounds
    pre1 = None
    if use_lattice:
        w.fc1_builder.check_sampler(w._draft_sampler)
        retrieve_index = w.fc1_builder.retrieve_index
    else:
        retrieve_index = torch.arange(n, device=dev, dtype=torch.long)[None]
        pre1 = ax_chain.pre1_for(batch.reqs[0])
        if pre1 is None:
            pre1 = torch.tensor([batch.reqs[0].origin_input_ids[-1]], device=dev)
    tree, depth, parent, anc, nxt, sib = w.fc1_builder(logits, tokens[:, 0], pre1)
    if os.environ.get('FC1_FUSED') == '1':
        import fc1_fused
        assert fc1_fused.context() is not None
        fc1_fused.context().anc.copy_(anc)
        fc1_fused.context().cidx.copy_(w.fc1_builder.cidx)
    import ax_fast
    with _tree_plan(w, batch, prefix, n) as (plan, bound, _):
        if batch.seq_lens_cpu is None:
            mask = ax_fast.tree_mask(w, prefix, anc, n, bound)
        else:
            plen = batch.seq_lens_sum
            current_runtime().host_kv_len = plen + n
            mask = torch.cat((torch.ones((n, plen), device=dev, dtype=torch.bool), anc.bool()), dim=1).flatten()
        vi = EagleVerifyInput(
            draft_token=tree.flatten(), custom_mask=mask, positions=(prefix[:, None] + depth[None]).flatten(),
            retrieve_index=retrieve_index, retrieve_next_token=nxt[None].long(),
            retrieve_next_sibling=sib[None].long(), retrieve_cum_len=None, spec_steps=min(w.block_size - 1, n - 1),
            topk=2, draft_token_num=n, capture_hidden_mode=CaptureHiddenMode.FULL, seq_lens_sum=batch.seq_lens_sum,
            seq_lens_cpu=batch.seq_lens_cpu, prepared_out_cache_loc=plan.write_virtual, iteration_ids=plan)
        vi.retrieve_parent_token = parent[None].long()
        batch.spec_info = vi
        result = _run_tree_verify(w, batch, n, dev, on_publish)
        if not use_lattice:
            last = result.accept_index.gather(1, (result.accept_lens.long() - 1)[:, None])
            pre1 = tree.gather(1, last.long()).flatten()
        ax_chain.record_tree(batch, pre1, tree, result.accept_index, result.accept_lens, worker=w)
        _append_draft_kv(w, result, plan, positions, bs, n)
    return result

