"""QSA block order, causal boundaries and the physical-capacity fallback."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

try:
    import torch
except ImportError:
    torch = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ax_engine_sglang.qsa_short_context import install
from ax_engine_sglang.ax_qsa import _native_ring_init


class RingSizeTests(unittest.TestCase):
    def test_native_pool_keeps_its_request_count_and_larger_verify_capacity(self):
        native = Mock()
        pool = object()
        init = _native_ring_init(native, 16)
        init(pool, qsa_compress_ratio=4, num_request_slots=32, qsa_max_rows_per_request=8)
        native.assert_called_once_with(pool, qsa_compress_ratio=4, num_request_slots=32,
                                       qsa_max_rows_per_request=13)
        init(pool, qsa_compress_ratio=4, num_request_slots=32, qsa_max_rows_per_request=24)
        self.assertEqual(native.call_args.kwargs["qsa_max_rows_per_request"], 24)


@unittest.skipIf(torch is None, "requires PyTorch")
class ShortContextTests(unittest.TestCase):
    def setUp(self):
        class Indexer:
            block_topk, compress_ratio, token_topk, layer_id = 512, 4, 2048, 0
            forward_cuda = Mock(return_value="native")

        self.pool = SimpleNamespace(row_width=2048)
        self.get_pool = Mock(return_value=self.pool)
        self.native = Indexer.forward_cuda
        self.indexer = Indexer()
        self.expand = Mock(side_effect=lambda blocks, *args, **kw: blocks)
        module = SimpleNamespace(QSAIndexer=Indexer, is_batch_invariant_mode_enabled=lambda: False,
                                 expand_qsa_block_indices=self.expand)
        with patch.dict(sys.modules, {
            "sglang.srt.model_executor.forward_context": SimpleNamespace(get_req_to_token_pool=self.get_pool),
            "sglang.srt.runtime_context": SimpleNamespace(
                get_disagg=lambda: SimpleNamespace(disaggregation_mode="null"),
                get_parallel=lambda: SimpleNamespace(tp_size=1, dp_size=1, pp_size=1),
                get_memory=lambda: SimpleNamespace(disable_radix_cache=True)),
        }):
            install(module)
        self.capability = self.enterContext(
            patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)))

    def test_thor_uses_only_the_measured_budget_and_physical_capacity(self):
        mode = SimpleNamespace(is_decode=lambda: True)
        batch = SimpleNamespace(forward_mode=mode)
        metadata = SimpleNamespace(
            get_token_to_batch_idx=lambda: torch.arange(1), defer_block_expansion=True,
            get_decode_mqa_inputs=lambda layer: (None, None, torch.tensor([512]), 512),
            decode_logical_positions=torch.tensor([2047]), get_seqlens_int32=lambda: torch.tensor([2048]))
        for sm, width, budget, active in [
            ((11, 0), 2048, 2048, True), ((11, 0), 2049, 2048, False),
            ((11, 0), 0, 2048, False), ((11, 0), 2048, 4096, False),
            ((11, 1), 2048, 2048, False), ((10, 0), 2048, 2048, False),
        ]:
            with self.subTest(sm=sm, width=width, budget=budget):
                self.capability.return_value = sm
                self.pool.row_width = width
                self.indexer.token_topk = budget
                out = self.indexer.forward_cuda(torch.empty(1, 1), metadata.decode_logical_positions,
                                                batch, metadata)
                if active:
                    self.assertEqual(out.tolist(), [list(range(512))])
                else:
                    self.assertEqual(out, "native")

    def test_thor_paged_kernel_requires_deferred_expansion_and_a_small_graph(self):
        fused = Mock(return_value="fused")
        mode = SimpleNamespace(is_decode=lambda: False, is_target_verify=lambda: True)
        batch = SimpleNamespace(forward_mode=mode)
        with patch.dict(sys.modules, {"ax_engine_sglang.qsa_prefill": SimpleNamespace(paged_blocks=fused)}), \
                patch.object(torch.Tensor, "is_cuda", True):
            for sm, rows, deferred in [((11, 0), 32, True), ((11, 0), 33, True),
                                       ((11, 0), 32, False), ((12, 0), 32, True)]:
                self.capability.return_value = sm
                counts = torch.arange(rows, dtype=torch.int32)
                positions = torch.full((rows,), 2047)
                metadata = SimpleNamespace(
                    get_token_to_batch_idx=lambda: torch.arange(rows), defer_block_expansion=deferred,
                    get_decode_mqa_inputs=lambda layer: (None, None, counts, 512),
                    decode_logical_positions=positions, get_seqlens_int32=lambda: positions + 1)
                result = self.indexer.forward_cuda(torch.empty(rows, 1), positions, batch, metadata)
                if sm == (11, 0) and rows <= 32 and deferred:
                    self.assertEqual(result, "fused")
                    self.assertIs(fused.call_args.args[0], counts)
                else:
                    self.assertEqual(result.shape, (rows, 512))
        fused.assert_called_once()
        self.expand.assert_called_once()

    def test_packed_prefill_uses_causal_positions_and_request_mapping(self):
        mapping = torch.tensor([1, 1, 0, 0])
        metadata = SimpleNamespace(get_token_to_batch_idx=lambda: mapping,
                                   get_seqlens_int32=lambda: torch.tensor([6, 2048]))
        mode = SimpleNamespace(is_decode=lambda: False, is_target_verify=lambda: False,
                               is_draft_extend_v2=lambda: False)
        batch = SimpleNamespace(forward_mode=mode, positions=torch.tensor([2, 2047, 3, 9, 0]))
        result = self.indexer.forward_cuda(torch.empty(5, 1), batch.positions, batch, metadata)
        self.assertEqual(result.shape, (4, 512))
        self.assertEqual(result[0].tolist(), [-1] * 512)
        self.assertEqual(result[1].tolist(), list(range(512)))
        self.assertEqual(result[2:].tolist(), [[0] + [-1] * 511] * 2)
        self.assertEqual(self.expand.call_args.args[1].tolist(), [2, 2047, 3, 9])
        self.assertEqual(self.expand.call_args.args[2].tolist(), [2048, 2048, 6, 6])

    def test_paged_verification_uses_graph_counts_and_wide_pool_delegates(self):
        counts = torch.tensor([0, 1, 512])
        positions = torch.tensor([3, 7, 2047])
        metadata = SimpleNamespace(
            get_token_to_batch_idx=lambda: torch.arange(3), defer_block_expansion=True,
            get_decode_mqa_inputs=lambda layer: (None, None, counts, 512),
            decode_logical_positions=positions, get_seqlens_int32=lambda: positions + 1)
        batch = SimpleNamespace(forward_mode=SimpleNamespace(is_decode=lambda: False,
                                                             is_target_verify=lambda: True))
        hidden = torch.empty(3, 1)
        result = self.indexer.forward_cuda(hidden, positions, batch, metadata)
        self.assertEqual(result[:, :3].tolist(), [[-1, -1, -1], [0, -1, -1], [0, 1, 2]])
        self.expand.assert_not_called()
        self.assertEqual(result[-1].tolist(), list(range(512)))
        metadata.defer_block_expansion = False
        self.assertTrue(torch.equal(self.indexer.forward_cuda(hidden, positions, batch, metadata), result))
        self.assertEqual(self.expand.call_args.args[2].tolist(), [4, 8, 2048])
        self.pool.row_width = 2049
        self.assertEqual(self.indexer.forward_cuda(hidden, positions, batch, metadata), "native")
        self.native.assert_called_once()
        del self.pool.row_width
        self.assertEqual(self.indexer.forward_cuda(hidden, positions, batch, metadata), "native")

    def test_unsupported_forward_returns_native_without_reading_request_pool(self):
        self.get_pool.side_effect = AssertionError("no forward context")
        self.indexer.block_topk = 16
        self.assertEqual(self.indexer.forward_cuda(None, None, None, None), "native")
        self.get_pool.assert_not_called()
        self.native.assert_called_once()

    def test_prefill_dispatch_respects_padded_row_count(self):
        fused = Mock(return_value="fused")
        module = SimpleNamespace(prefill_indices=fused)
        mode = SimpleNamespace(is_decode=lambda: False, is_target_verify=lambda: False,
                               is_draft_extend_v2=lambda: False)
        with patch.dict(sys.modules, {"ax_engine_sglang.qsa_prefill": module}), \
                patch.object(torch.Tensor, "is_cuda", True):
            for count in (256, 257):
                positions = torch.arange(count)
                batch = SimpleNamespace(forward_mode=mode, positions=positions)
                rows = torch.zeros(count, dtype=torch.long)
                metadata = SimpleNamespace(get_token_to_batch_idx=lambda: rows,
                                           get_seqlens_int32=lambda: torch.tensor([count]))
                result = self.indexer.forward_cuda(torch.empty(count, 1), positions, batch, metadata)
                if count == 256:
                    self.assertEqual(result, "fused")
                else:
                    self.assertEqual(result.shape, (257, 512))
        fused.assert_called_once()
        self.expand.assert_called_once()


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), "requires CUDA")
class CudaPrefillTests(unittest.TestCase):
    def test_deferred_blocks_follow_strided_graph_counts_on_replay(self):
        from ax_engine_sglang.qsa_prefill import paged_blocks

        ids = torch.arange(512, device="cuda", dtype=torch.int32)
        for dtype in (torch.int32, torch.long):
            counts = torch.zeros(64, device="cuda", dtype=dtype)[::2]
            self.assertEqual(paged_blocks(counts[:0]).shape, (0, 512))
            paged_blocks(counts)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = paged_blocks(counts)
            for start in range(-1, 514, 32):
                counts.copy_(torch.arange(start, start + 32, device="cuda", dtype=dtype))
                graph.replay()
                self.assertEqual(output.dtype, torch.int32)
                self.assertTrue(torch.equal(output, torch.where(ids < counts[:, None], ids, -1)))

    def test_expanded_indices_match_sglang_across_graph_replay(self):
        try:
            from sglang.srt.layers.attention.qsa.kernel import expand_qsa_block_indices
        except ModuleNotFoundError as error:
            if error.name.startswith("sglang"):
                self.skipTest("requires SGLang with Qwen4 QSA")
            raise
        from ax_engine_sglang.qsa_prefill import prefill_indices

        device = torch.device("cuda")
        lengths = torch.arange(2049, device=device, dtype=torch.int32)
        storage = torch.zeros(2 * lengths.numel(), device=device, dtype=torch.long)
        positions = storage[::2]
        ids = torch.arange(512, device=device, dtype=torch.int32)

        def reference():
            counts = torch.minimum(positions.int() + 1, lengths) // 4
            return expand_qsa_block_indices(torch.where(ids < counts[:, None], ids, -1),
                                            positions, lengths, 4, 2048)

        self.assertEqual(prefill_indices(positions[:0], lengths[:0], 4, 2048).shape, (0, 2051))
        prefill_indices(positions, lengths, 4, 2048)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = prefill_indices(positions, lengths, 4, 2048)
        for offset in (-5, -1, 0, 1, 2, 3, 5):
            lengths.copy_(lengths.roll(1))
            positions.copy_((lengths + offset).clamp(-1, 2047))
            graph.replay()
            self.assertEqual(output.dtype, torch.int32)
            self.assertTrue(torch.equal(output, reference()), f"position offset {offset}")
