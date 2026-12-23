"""AX_VERIFY_COMBINE: which chain verify attention launches run on four warps, offline."""
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ax_engine_sglang import ax_verify_combine
from ax_engine_sglang.ax_verify_combine import MEASURED_TOKENS, WARPS, CombineKernel
from ax_engine_sglang.config import PluginConfig


class Kernel:
    fn = "jit"

    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.calls.append((grid, args, kwargs)) or "handle"


class VerifyCombine(unittest.TestCase):
    def test_measured_lengths_run_on_four_warps(self):
        for tokens in MEASURED_TOKENS:
            kernel = Kernel()
            handle = CombineKernel(kernel)[(8, 24)]("x", L_EXT=tokens, num_warps=1, num_stages=1)
            self.assertEqual(handle, "handle")
            self.assertEqual(kernel.calls, [((8, 24), ("x",), {"L_EXT": tokens, "num_warps": WARPS, "num_stages": 1})])

    def test_other_lengths_and_attributes_are_left_alone(self):
        for tokens in (1, 2, 32):
            kernel = Kernel()
            CombineKernel(kernel)[(8, 24)]("x", L_EXT=tokens, num_warps=1)
            self.assertEqual(kernel.calls, [((8, 24), ("x",), {"L_EXT": tokens, "num_warps": 1})])
        self.assertEqual(CombineKernel(Kernel()).fn, "jit")

    def install(self, capability):
        kernel = Kernel()
        module = ModuleType("verify_splitkv")
        module._verify_combine_stage2 = kernel
        attention = ModuleType("attention")
        attention.verify_splitkv = module
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True,
                                                     get_device_capability=lambda: capability))
        with patch.dict(sys.modules, {"torch": torch, "sglang.kernels.ops.attention": attention}), \
                patch.object(ax_verify_combine, "_installed", False):
            ax_verify_combine.install()
        return kernel, module

    def test_install_wraps_the_kernel_on_sm100(self):
        kernel, module = self.install((10, 0))
        self.assertIsInstance(module._verify_combine_stage2, CombineKernel)
        self.assertIs(module._verify_combine_stage2.kernel, kernel)

    def test_install_refuses_gpus_that_were_not_measured(self):
        for capability in ((9, 0), (10, 3), (11, 0), (12, 0)):
            with self.subTest(capability=capability), self.assertRaisesRegex(RuntimeError, "SM100 only"):
                self.install(capability)

    def test_flag(self):
        self.assertFalse(PluginConfig.from_env({}).verify_combine)
        self.assertTrue(PluginConfig.from_env({"AX_VERIFY_COMBINE": "1"}).verify_combine)

    def test_exact_output_profile_refuses_the_flag(self):
        with self.assertRaisesRegex(ValueError, "AX_VERIFY_COMBINE"):
            PluginConfig.from_env({"AX_VERIFY_COMBINE": "1", "AX_NVFP4_VERIFY_PARITY": "1"})


if __name__ == "__main__":
    unittest.main()
