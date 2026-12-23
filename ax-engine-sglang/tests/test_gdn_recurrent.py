"""Check GDN candidate ancestry, scratch writes and the verify parent table without a CUDA runtime."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ax_engine_sglang import ax_gdn_recurrent
from ax_engine_sglang.ax_gdn_recurrent import one_row, replay, verify
from ax_engine_sglang.compat import installation
from ax_engine_sglang.config import PluginConfig, server_args_error


class RecurrentParityTests(unittest.TestCase):
    kernel_name = "fused_sigmoid_gating_delta_rule_update_kernel"

    def setUp(self):
        self.kernel = MagicMock()
        self.select = Mock(return_value=(32, 1))
        self.kernels = SimpleNamespace(_select_recurrent_launch_config=self.select, **{self.kernel_name: self.kernel})
        self.cuda = SimpleNamespace(is_available=lambda: True, get_device_capability=Mock())
        self.configurator = type("KVCacheConfigurator", (), {"_linear_lossless_verify_enabled": lambda self: True})
        modules = {
            "torch": SimpleNamespace(cuda=self.cuda), "sglang": SimpleNamespace(__version__="1.0.1"),
            "sglang.srt.mem_cache.kv_cache_configurator": SimpleNamespace(KVCacheConfigurator=self.configurator),
            "sglang.kernels.ops.attention.linear": SimpleNamespace(fused_sigmoid_gating_recurrent=self.kernels),
        }
        self.enterContext(patch.dict(sys.modules, modules))
        self.enterContext(patch.object(ax_gdn_recurrent, "_parity_installed", False))

    def launch(self, target_verify, *, is_kda=False):
        tile, warps = self.kernels._select_recurrent_launch_config(
            1, 16, 48, 128, 128, is_kda, target_verify, cache_steps=4 if target_verify else 0,
        )
        kernel = getattr(self.kernels, self.kernel_name)
        kernel[(1,)](IS_KDA=is_kda, BV=tile, num_warps=warps,
                     CACHE_INTERMEDIATE_STATES=target_verify, launch_pdl=True)
        return self.kernel.__getitem__.return_value.call_args.kwargs

    def test_sm100_disables_fusion_for_decode_and_verify_only_with_parity(self):
        self.cuda.get_device_capability.return_value = (10, 0)
        self.assertNotIn("enable_fp_fusion", self.launch(False))
        with installation() as patches:
            ax_gdn_recurrent.install_parity()
            for target_verify in (False, True):
                with self.subTest(target_verify=target_verify):
                    launch = self.launch(target_verify)
                    self.assertIs(launch["enable_fp_fusion"], False)
                    self.assertEqual(launch["BV"], 32)
                    self.assertTrue(launch["launch_pdl"])
            # The tuple replay has other last bits: keep the snapshots.
            self.assertIs(self.configurator()._linear_lossless_verify_enabled(), False)
            patches.rollback()
        self.assertIs(self.configurator()._linear_lossless_verify_enabled(), True)

    def test_sm120_keeps_tile_eight_and_native_fusion(self):
        self.cuda.get_device_capability.return_value = (12, 0)
        with installation() as patches:
            ax_gdn_recurrent.install_parity()
            for target_verify in (False, True):
                with self.subTest(target_verify=target_verify):
                    launch = self.launch(target_verify)
                    self.assertNotIn("enable_fp_fusion", launch)
                    self.assertEqual(launch["BV"], 8)
            self.assertEqual(self.launch(False, is_kda=True)["BV"], 32)
            self.assertIs(self.configurator()._linear_lossless_verify_enabled(), False)
            patches.rollback()

    def test_install_rolls_back_and_can_be_retried_once(self):
        with (patch.object(ax_gdn_recurrent, "mark_installed", side_effect=RuntimeError("failed install")),
              self.assertRaisesRegex(RuntimeError, "failed install")):
            ax_gdn_recurrent.install_parity()
        self.assertIs(getattr(self.kernels, self.kernel_name), self.kernel)
        self.assertIs(self.kernels._select_recurrent_launch_config, self.select)
        self.assertFalse(ax_gdn_recurrent._parity_installed)

        with installation() as patches:
            ax_gdn_recurrent.install_parity()
            kernel = getattr(self.kernels, self.kernel_name)
            select = self.kernels._select_recurrent_launch_config
            ax_gdn_recurrent.install_parity()
            self.assertIs(getattr(self.kernels, self.kernel_name), kernel)
            self.assertIs(self.kernels._select_recurrent_launch_config, select)
            patches.rollback()

    def test_missing_launch_point_fails_at_install(self):
        delattr(self.kernels, self.kernel_name)
        with self.assertRaisesRegex(AttributeError, self.kernel_name):
            ax_gdn_recurrent.install_parity()
        self.assertIs(self.kernels._select_recurrent_launch_config, self.select)
        self.assertFalse(ax_gdn_recurrent._parity_installed)


class RecurrentVerifyTests(unittest.TestCase):
    def test_flag_requires_native_tree_commit(self):
        env = {"AX_GDN_RECURRENT_VERIFY": "1"}
        self.assertTrue(PluginConfig.from_env(env).gdn_recurrent_verify)
        with self.assertRaisesRegex(ValueError, "requires FC1_FUSED=0"):
            PluginConfig.from_env({**env, "FC1_FUSED": "1"})

    def test_capped_recurrent_verify_requires_pp1(self):
        config = PluginConfig.from_env({
            "AX_GDN_RECURRENT_VERIFY": "1", "AX_SSM_POSITIONS": "8", "AX_CHAIN_WIDTH": "8",
        })
        args = SimpleNamespace(disable_radix_cache=True, tp_size=1, pp_size=2, dp_size=1,
                               speculative_num_draft_tokens=16)
        self.assertIn("requires PP1", server_args_error(config, args))
        args.pp_size = 1
        self.assertIsNone(server_args_error(config, args))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required for the tensor check")
    def test_replay_uses_parent_snapshots_and_skips_padding(self):
        import torch

        def decode(q, k, v, a, b, *, ssm_states, cache_indices, query_start_loc, **kwargs):
            self.assertEqual(query_start_loc.tolist(), [0, 1, 2, 3])
            incoming = ssm_states[cache_indices.clamp_min(0)]
            updated = incoming + v[0]
            valid = cache_indices >= 0
            ssm_states[cache_indices[valid]] = updated[valid]
            return updated.masked_fill(~valid[:, None, None], 0).unsqueeze(0)

        def scatter(dst, src, dst_rows, steps, src_rows):
            for target, origin, step in zip(dst_rows.tolist(), src_rows.tolist(), steps.tolist()):
                if step >= 0:
                    dst[0, target].copy_(src[0, origin, step])

        committed = torch.tensor([100, 200, 300], dtype=torch.float32).reshape(3, 1, 1)
        inputs = torch.tensor([1, 2, 4, 8, 10, 20, 40, 80, 7, 7, 7, 7], dtype=torch.float32)
        qkv = inputs.reshape(1, 12, 1, 1)
        gates = torch.zeros(12, 1)
        cases = (
            (None, [301, 303, 307, 315], [110, 130, 170, 250]),
            (torch.tensor([[-1, 0, 0, 1], [-1, 0, 1, 0], [-1, 99, 99, 99]]),
             [301, 303, 305, 311], [110, 130, 170, 190]),
        )
        for parents, first, second in cases:
            with self.subTest(tree=parents is not None):
                snapshots = torch.full((3, 5, 1, 1), -10.0)
                actual = replay(
                    decode, scatter, None, None, qkv, qkv, qkv, gates, gates,
                    # A padded row can carry a slot placeholder and share a scratch row.
                    ssm_states=committed, cache_indices=torch.tensor([2, 0, 1]),
                    query_start_loc=torch.tensor([0, 4, 8, 8]), intermediate_states_buffer=snapshots,
                    intermediate_state_indices=torch.tensor([1, 0, 0]),
                    cache_steps=4, retrieve_parent_token=parents,
                )
                self.assertEqual(actual.flatten().tolist(), first + second + [0] * 4)
                self.assertEqual(snapshots[:, :, 0, 0].tolist(),
                                 [second + [-10], first + [-10], [-10] * 5])
                self.assertEqual(committed.flatten().tolist(), [100, 200, 300])


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required for the tensor check")
class VerifyParentTableTests(unittest.TestCase):
    def call(self, batch, width, parents):
        import torch

        seen = {}

        def native(*args, **kwargs):
            seen.update(kwargs)
            return "output"

        q = torch.zeros(1, batch * width, 2, 4)
        offsets = torch.arange(0, (batch + 1) * width, width, dtype=torch.int32)
        result = verify(native, None, None, q, q, q, None, None, query_start_loc=offsets,
                        cache_steps=width, retrieve_parent_token=parents, ssm_states="states",
                        intermediate_states_buffer=torch.zeros(batch + 1, width, 1),
                        intermediate_state_indices=torch.arange(batch, dtype=torch.int32))
        self.assertEqual(result, "output")
        self.assertEqual(seen["ssm_states"], "states")
        return seen["retrieve_parent_token"]

    def test_chain_gets_a_linear_parent_table(self):
        import torch

        table = self.call(batch=2, width=4, parents=None)
        self.assertEqual(table.dtype, torch.int32)
        self.assertEqual(table.tolist(), [[-1, 0, 1, 2]] * 2)

    def test_tree_parents_pass_through(self):
        import torch

        parents = torch.tensor([[-1, 0, 0, 1]], dtype=torch.int32)
        self.assertIs(self.call(batch=1, width=4, parents=parents), parents)

    def test_lossless_tuples_keep_native_chain_verification(self):
        seen = {}
        buffers = {f"{name}_states_buffer": object() for name in ("u", "k", "g")}
        verify(lambda *args, **kwargs: seen.update(kwargs), None, None, None, None, None, None, None,
               query_start_loc=None, cache_steps=8, intermediate_states_buffer=None,
               intermediate_state_indices=None, **buffers)
        self.assertIsNone(seen["retrieve_parent_token"])
        self.assertEqual({name: seen[name] for name in buffers}, buffers)

    def test_ragged_windows_and_wrong_tables_are_refused(self):
        import torch

        with self.assertRaisesRegex(ValueError, "uniform verification window"):
            verify(None, None, None, torch.zeros(1, 7, 2, 4), None, None, None, None,
                   query_start_loc=torch.tensor([0, 4, 7]), cache_steps=4,
                   intermediate_states_buffer=None, intermediate_state_indices=None)
        with self.assertRaisesRegex(ValueError, "one local parent index per candidate"):
            self.call(batch=2, width=4, parents=torch.zeros(1, 4, dtype=torch.int32))

    def test_one_request_uses_a_capped_buffer_as_one_row(self):
        import torch

        seen = {}
        q = torch.zeros(1, 64, 2, 4)
        capped = torch.arange(9 * 8 * 3, dtype=torch.float32).reshape(9, 8, 3)  # 9 rows of 8 positions
        verify(lambda *args, **kwargs: seen.update(kwargs), None, None, q, q, q, None, None,
               query_start_loc=torch.tensor([0, 64]), cache_steps=64, intermediate_states_buffer=capped,
               intermediate_state_indices=torch.tensor([5], dtype=torch.int32))
        row = seen["intermediate_states_buffer"]
        self.assertEqual(tuple(row.shape), (1, 72, 3))
        self.assertEqual(row.data_ptr(), capped.data_ptr())  # a view: the commit reads what verify wrote
        self.assertEqual(seen["intermediate_state_indices"].tolist(), [0])
        self.assertEqual(tuple(one_row(torch.zeros(48, 9, 8, 3), layers=1).shape), (48, 1, 72, 3))

    def test_capped_buffer_refuses_several_requests_and_oversized_trees(self):
        import torch

        for batch, rows in ((2, 9), (1, 7)):  # two requests; 7 rows of 8 hold 56 < 64
            q = torch.zeros(1, batch * 64, 2, 4)
            with self.subTest(batch=batch, rows=rows), self.assertRaisesRegex(ValueError, "needs 64 snapshot positions"):
                verify(None, None, None, q, q, q, None, None,
                       query_start_loc=torch.arange(0, (batch + 1) * 64, 64), cache_steps=64,
                       intermediate_states_buffer=torch.zeros(rows, 8, 3),
                       intermediate_state_indices=torch.zeros(batch, dtype=torch.int32))
