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


@unittest.skipIf(torch is None, "requires PyTorch")
class ShortContextTests(unittest.TestCase):
    def setUp(self):
        class Indexer:
            block_topk, compress_ratio, token_topk, layer_id = 512, 4, 2048, 0
            forward_cuda = Mock(return_value="native")

        self.pool = SimpleNamespace(row_width=2048)
        self.native = Indexer.forward_cuda
        self.indexer = Indexer()
        self.expand = Mock(side_effect=lambda blocks, *args, **kw: blocks)
        module = SimpleNamespace(QSAIndexer=Indexer, is_batch_invariant_mode_enabled=lambda: False,
                                 expand_qsa_block_indices=self.expand)
        with patch.dict(sys.modules, {
            "sglang.srt.model_executor.forward_context": SimpleNamespace(get_req_to_token_pool=lambda: self.pool),
            "sglang.srt.runtime_context": SimpleNamespace(
                get_disagg=lambda: SimpleNamespace(disaggregation_mode="null"),
                get_parallel=lambda: SimpleNamespace(tp_size=1, dp_size=1, pp_size=1),
                get_memory=lambda: SimpleNamespace(disable_radix_cache=True)),
        }):
            install(module)
        self.enterContext(patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)))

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
