"""CPU scope checks for the opt-in MiniMax attention precision profile."""

from types import SimpleNamespace
import unittest

from ax_engine_sglang.ax_minimax_attention_w8a16 import _eligible, _fits_input
from ax_engine_sglang.config import PluginConfig


def config(**overrides):
    fields = dict(model_type="minimax_m2", hidden_size=3072, num_hidden_layers=62,
                  num_attention_heads=48, num_key_value_heads=8, num_local_experts=256,
                  vocab_size=200064)
    return SimpleNamespace(**{**fields, **overrides})


def parallel(**overrides):
    fields = dict(tp_size=1, pp_size=2, attn_tp_size=1, attn_dp_enabled=False, attn_cp_size=1)
    return SimpleNamespace(**{**fields, **overrides})


class MiniMaxAttentionProfileTest(unittest.TestCase):
    def test_profile_is_default_off_and_can_be_enabled(self):
        self.assertFalse(PluginConfig.from_env({}).minimax_attention_w8a16)
        self.assertTrue(PluginConfig.from_env({"AX_MINIMAX_ATTN_W8A16": "1"}).minimax_attention_w8a16)

    def test_w8a16_conflicts_with_exact_output_profile(self):
        with self.assertRaisesRegex(ValueError, "changes projection precision"):
            PluginConfig.from_env({"AX_MINIMAX_ATTN_W8A16": "1", "AX_QUALITY_PROFILE": "verified",
                                   "AX_NVFP4_VERIFY_PARITY": "1"})

    def test_w8a16_targets_only_the_qualified_nvfp4_ar_topology(self):
        self.assertTrue(_eligible(config(), parallel(), None, True))
        self.assertTrue(_eligible(config(), parallel(), "NONE", True))
        self.assertFalse(_eligible(config(), parallel(), "EAGLE3", True))
        self.assertFalse(_eligible(config(), parallel(), None, False))
        self.assertFalse(_eligible(config(num_hidden_layers=61), parallel(), None, True))
        self.assertFalse(_eligible(config(), parallel(pp_size=1), None, True))
        self.assertFalse(_eligible(config(), parallel(tp_size=2), None, True))
        self.assertFalse(_eligible(config(), parallel(attn_dp_enabled=True), None, True))
        self.assertFalse(_eligible(config(), parallel(attn_cp_size=2), None, True))

    def test_small_row_gate_preserves_native_fallbacks(self):
        state = (SimpleNamespace(device="cuda:0"), object(), 8192, 3072)
        fields = dict(is_cuda=True, ndim=2, dtype="bf16", device="cuda:0", shape=(1, 3072))

        def inputs(**overrides):
            return SimpleNamespace(**{**fields, **overrides})

        self.assertTrue(_fits_input(inputs(), state, "bf16"))
        self.assertTrue(_fits_input(inputs(shape=(8, 3072)), state, "bf16"))
        for ineligible in (inputs(shape=(0, 3072)), inputs(shape=(9, 3072)), inputs(shape=(2, 3071)),
                           inputs(device="cuda:1"), inputs(ndim=3), inputs(dtype="fp32"), inputs(is_cuda=False)):
            with self.subTest(input=ineligible):
                self.assertFalse(_fits_input(ineligible, state, "bf16"))
        self.assertFalse(_fits_input(inputs(), None, "bf16"))


if __name__ == "__main__":
    unittest.main()
