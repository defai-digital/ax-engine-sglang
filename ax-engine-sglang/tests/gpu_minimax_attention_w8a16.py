"""Thor GPU smoke for the MiniMax W8A16 projection path and input replay."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.utils import get_scalar_types

from ax_engine_sglang import ax_minimax_attention_w8a16 as profile
from ax_engine_sglang.ax_minimax_attention_w8a16 import (
    PROJECTION_SHAPES,
    apply_attention_weight,
    pack_attention_weight,
)


class MiniMaxAttentionW8A16GpuTest(unittest.TestCase):
    def test_native_update_guard_sees_the_startup_projection_profile(self):
        from sglang.srt import runtime_context
        from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            _unsupported_derived_weight_cache_error,
        )
        from sglang.srt.models.minimax_m2 import MiniMaxM2Attention

        config = SimpleNamespace(model_type="minimax_m2", hidden_size=3072, num_hidden_layers=62,
                                 num_attention_heads=48, num_key_value_heads=8, num_local_experts=256,
                                 vocab_size=200064)
        parallel = SimpleNamespace(tp_size=1, pp_size=2, attn_tp_size=1, attn_dp_enabled=False, attn_cp_size=1)

        def native_init(layer, *args):
            torch.nn.Module.__init__(layer)
            for name in ("qkv_proj", "o_proj"):
                projection = torch.nn.Module()
                projection.quant_method = UnquantizedLinearMethod()
                setattr(layer, name, projection)

        with (patch.object(MiniMaxM2Attention, "__init__", native_init),
              patch.object(runtime_context, "get_parallel", return_value=parallel),
              patch.object(runtime_context, "get_spec", return_value=SimpleNamespace(speculative_algorithm=None)),
              patch.object(profile, "_installed", False)):
            profile.install()
            quant = ModelOptFp4Config(is_checkpoint_nvfp4_serialized=True)
            eligible = MiniMaxM2Attention(config, quant_config=quant)
            self.assertEqual(_unsupported_derived_weight_cache_error(eligible), profile.ONLINE_UPDATE_ERROR)
            parallel.pp_size = 1
            ineligible = MiniMaxM2Attention(config, quant_config=quant)
            self.assertIsNone(getattr(ineligible, "_derived_weight_cache_error", None))

    def test_marlin_matches_eager_after_changing_a_captured_input(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (11, 0):
            self.skipTest("requires Jetson Thor SM110")
        generator = torch.Generator(device="cuda").manual_seed(2718)
        _, scalar_types = get_scalar_types()
        with torch.inference_mode():
            for n, k in PROJECTION_SHAPES:
                weight = torch.randn((n, k), device="cuda", dtype=torch.bfloat16, generator=generator)
                packed = pack_attention_weight(weight)
                workspace = marlin_make_workspace(weight.device)
                for rows in (1, 2, 4, 8):
                    with self.subTest(rows=rows, n=n, k=k):
                        x = torch.randn((rows, k), device="cuda", dtype=torch.bfloat16, generator=generator)

                        def run():
                            return apply_attention_weight(x, packed, workspace, scalar_types.uint8b128)

                        warm = torch.cuda.Stream()
                        warm.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(warm):
                            eager = run()
                        torch.cuda.current_stream().wait_stream(warm)
                        reference = torch.nn.functional.linear(x, weight)
                        error = (eager.float() - reference.float()).norm() / reference.float().norm()
                        self.assertLess(float(error), 0.015)
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            result = run()
                        graph.replay()
                        self.assertTrue(torch.equal(eager, result))
                        x.neg_()
                        changed = run()
                        graph.replay()
                        self.assertTrue(torch.equal(changed, result))
                        self.assertFalse(torch.equal(eager, result))
                        torch.cuda.synchronize()
                        del graph, result


if __name__ == "__main__":
    unittest.main()
