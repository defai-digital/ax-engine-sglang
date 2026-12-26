"""The paged decode of a branch may read its prefix and ancestors only."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ax_engine_sglang.ax_verify_attention import branch_pages

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is required for page index tests")
class VerifyPagesTests(unittest.TestCase):
    def test_two_chains_with_different_prefix_lengths(self):
        indices = torch.tensor([10, 11, 12, 20, 21, 22, 23], dtype=torch.int32)
        bounds, pages = branch_pages(indices, [0, 3, 7], 2, None)
        self.assertEqual(bounds.tolist(), [0, 2, 5, 8, 12])
        self.assertEqual(pages.tolist(), [10, 11, 10, 11, 12, 20, 21, 22, 20, 21, 22, 23])

    def test_short_prefix_with_dummy_causal_mask(self):
        indices = torch.tensor([10], dtype=torch.int32)
        bounds, pages = branch_pages(indices, [0, 1], 8, None)
        self.assertEqual(bounds.tolist(), [0, 0, 0, 0, 0, 0, 0, 0, 1])
        self.assertEqual(pages.tolist(), [10])

    def test_sibling_is_excluded_from_masked_history(self):
        indices = torch.tensor([19, 33, 28, 94], dtype=torch.int32)
        mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 0, 1]], dtype=torch.uint8)
        bounds, pages = branch_pages(indices, [0, 4], 3, mask.flatten())
        self.assertEqual(bounds.tolist(), [0, 2, 5, 8])
        self.assertEqual(pages.tolist(), [19, 33, 19, 33, 28, 19, 33, 94])


@unittest.skipIf(torch is None, "PyTorch is required for the verify write test")
class VerifyWriteTests(unittest.TestCase):
    def test_window_write_locations_reach_the_v1_write_api(self):
        from ax_engine_sglang import ax_verify_attention

        class Backend:
            def __init__(self, runner):
                self.runner_ids = runner.runner_ids
                self.page_size = self.num_wrappers = 1
                self.decode_use_tensor_cores = True
                self.prefill_uses_dequant_workspace = self.decode_uses_dequant_workspace = False
                self.token_to_kv_pool = runner.token_to_kv_pool
                self.indices_updater_decode = SimpleNamespace(update=Mock())
                self.forward_metadata = SimpleNamespace(swa_out_cache_loc="swa")
                self.max_kv_len = 16
                self.cuda_graph_kv_indices = [torch.empty(32)]
                self.decode_wrappers = [object()]
                self.decode_backend = "fa2"
                self.workspace_buffer = object()
                self.indices_updater_prefill = SimpleNamespace(
                    num_qo_heads=2, num_kv_heads=1, head_dim=4, q_data_type=torch.bfloat16,
                    data_type=torch.float8_e4m3fn)

            def init_forward_metadata(self, batch):
                pass

            def init_forward_metadata_out_graph(self, batch, in_capture=False):
                pass

            def forward_extend(self, q, k, v, layer, batch, save_kv_cache=True):
                return "native"

            def _kv_write_scales(self, layer):
                return "k-scale", "v-scale"

        write_loc = object()
        kv_write = SimpleNamespace(for_layer=Mock(return_value=write_loc))
        window_write_locs = Mock(return_value="translated-swa")
        decode_wrapper = Mock()
        modules = {
            "sglang": SimpleNamespace(__version__="1.0.1"),
            "flashinfer": SimpleNamespace(BatchDecodeWithPagedKVCacheWrapper=decode_wrapper),
            "sglang.srt.layers.attention.flashinfer_backend": SimpleNamespace(
                FlashInferAttnBackend=Backend, KVWriteLoc=kv_write),
            "sglang.srt.mem_cache.memory_pool": SimpleNamespace(window_write_locs=window_write_locs),
        }
        runner = SimpleNamespace(is_draft_worker=False, runner_ids="ids", token_to_kv_pool=SimpleNamespace(
            set_kv_buffer=Mock(), get_kv_buffer=Mock(return_value="kv")))
        with patch.dict(sys.modules, modules), patch.object(ax_verify_attention, "_installed", False):
            ax_verify_attention.install()
            backend = Backend(runner)
        layer = SimpleNamespace(tp_q_head_num=2, head_dim=4, layer_id=3, scaling=1.0,
                                logit_cap=0.0, k_scale_float=0.5, v_scale_float=0.25)
        # The tree verifies with EagleVerifyInput, which has no ragged_verify_layout field.
        spec = SimpleNamespace(draft_token_num=2,
                               generate_attn_arg_prefill=Mock(return_value=(
                                   torch.tensor([1, 2, 3]), torch.tensor([0, 3]), None, None)))
        batch = SimpleNamespace(forward_mode=SimpleNamespace(is_target_verify=lambda: True), spec_info=spec,
                                req_pool_indices=torch.tensor([1]), seq_lens=torch.tensor([3]),
                                seq_lens_sum=3, iteration_ids=None)
        backend.init_forward_metadata_out_graph(batch, in_capture=True)
        self.assertEqual(decode_wrapper.call_args.kwargs["paged_kv_indices_buffer"].numel(), 36)
        spec.ragged_verify_layout = object()  # DFlashVerifyInput with windows of several lengths
        with self.assertRaisesRegex(ValueError, "uniform draft window"):
            backend.init_forward_metadata_out_graph(batch, in_capture=True)
        spec.ragged_verify_layout = None
        decode_wrapper.return_value.forward.return_value = torch.zeros(2, 2, 4)
        q = torch.zeros(2, 8)
        k, v = torch.ones(2, 4), torch.ones(2, 4)
        output = backend.forward_extend(q, k, v, layer, batch)
        self.assertEqual(tuple(output.shape), (2, 8))
        window_write_locs.assert_called_once_with("ids", "swa")
        kv_write.for_layer.assert_called_once_with(batch, layer, window_locs="translated-swa")
        runner.token_to_kv_pool.set_kv_buffer.assert_called_once_with(
            layer, write_loc, k, v, "k-scale", "v-scale")
