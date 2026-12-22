"""Skip Qwen4 QSA index scoring when every possible block fits native Top-K.

See results/qwen4_short_context/REPORT.md for the cd1dc284 native index oracle.
"""

from ax_engine_sglang.compat import patch_attribute


def install(indexer_module):
    import sys
    import torch
    from sglang.srt.model_executor.forward_context import get_req_to_token_pool
    from sglang.srt.runtime_context import get_disagg, get_memory, get_parallel

    native = indexer_module.QSAIndexer.forward_cuda
    announced = {"active": False, "native": False}

    def announce_native(reason):
        if not announced["native"]:
            announced["native"] = True
            print(f"ax-engine-sglang: short-context QSA stays on the native path: {reason}",
                  file=sys.stderr, flush=True)

    def forward_cuda(self, hidden_states, positions, forward_batch, indexer_metadata,
                     cp_global_rope_positions=None):
        parallel = get_parallel()
        # The physical table includes draft lookahead and allocation padding. A
        # per-batch length guard would leave missing index keys as requests grow.
        unsupported = (self.block_topk != 512 or self.compress_ratio != 4
                       or getattr(self, "token_topk", None) != 2048
                       or parallel.tp_size != 1 or parallel.dp_size != 1 or parallel.pp_size != 1
                       or not get_memory().disable_radix_cache
                       or get_disagg().disaggregation_mode != "null" or cp_global_rope_positions is not None
                       or indexer_module.is_batch_invariant_mode_enabled()
                       or torch.version.hip is not None)
        capability = None if unsupported else torch.cuda.get_device_capability(hidden_states.device)
        if capability not in ((11, 0), (12, 0)):
            announce_native("forward does not meet the shortcut's runtime requirements")
            return native(self, hidden_states, positions, forward_batch, indexer_metadata,
                          cp_global_rope_positions)
        row_width = getattr(get_req_to_token_pool(), "row_width", 0)
        if not 0 < row_width <= self.token_topk:
            if not announced["native"]:
                announce_native(f"physical request table row_width={row_width}, token_topk={self.token_topk} "
                                "(requires 0 < row_width <= token_topk)")
            return native(self, hidden_states, positions, forward_batch, indexer_metadata,
                          cp_global_rope_positions)
        if not announced["active"]:
            announced["active"] = True
            print(f"ax-engine-sglang: short-context QSA active (row_width={row_width} <= "
                  f"token_topk={self.token_topk})", file=sys.stderr, flush=True)

        metadata = indexer_metadata
        mode = forward_batch.forward_mode
        paged = mode.is_decode() or mode.is_target_verify() or mode.is_draft_extend_v2()
        rows = metadata.get_token_to_batch_idx()
        row_count = rows.numel()
        if min(hidden_states.shape[0], positions.shape[-1]) < row_count:
            raise ValueError("QSA input is shorter than the request mapping")
        if paged:
            _, _, counts, _ = metadata.get_decode_mqa_inputs(self.layer_id)
            query_positions = metadata.decode_logical_positions
            if query_positions is None:
                query_positions = metadata.get_seqlens_expanded() - 1
        else:
            query_positions = getattr(forward_batch, "positions", None)
            if query_positions is None:
                query_positions = positions[0] if positions.ndim == 2 else positions
            query_positions = query_positions.flatten()
            lengths = metadata.get_seqlens_int32().index_select(0, rows.long())
        if query_positions.numel() < row_count:
            raise ValueError("QSA logical positions are shorter than the request mapping")
        query_positions = query_positions[:row_count]
        if paged:
            # The graph's compressed counts include padding. They can differ from
            # (query_positions + 1) // 4 even on a bounded request table.
            if (metadata.defer_block_expansion and capability == (11, 0) and counts.is_cuda
                    and counts.shape == (row_count,) and row_count <= 32
                    and counts.dtype in (torch.int32, torch.int64)):
                from ax_engine_sglang.qsa_prefill import paged_blocks
                return paged_blocks(counts)
            lengths = metadata.get_seqlens_int32()
        else:
            # The graph benchmarks cover up to 256 prefill rows per forward.
            if row_count <= 256 and query_positions.is_cuda and query_positions.device == lengths.device:
                from ax_engine_sglang.qsa_prefill import prefill_indices
                return prefill_indices(query_positions, lengths, self.compress_ratio, self.token_topk)
            counts = torch.minimum(query_positions.to(torch.int32) + 1, lengths) // self.compress_ratio

        # SGLang fast_topk.cuh emits ascending relative IDs for length <= 512.
        ids = torch.arange(self.block_topk, dtype=torch.int32, device=counts.device)
        blocks = torch.where(ids < counts[:, None], ids, -1)
        if paged and metadata.defer_block_expansion:
            return blocks
        return indexer_module.expand_qsa_block_indices(
            blocks, query_positions, lengths,
            compress_ratio=self.compress_ratio, token_topk=self.token_topk)

    patch_attribute(indexer_module.QSAIndexer, "forward_cuda", forward_cuda)
