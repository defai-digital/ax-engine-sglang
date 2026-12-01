from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ax_engine_sglang.tendem import enable_tendem_quantization


class TendemDraftTest(unittest.TestCase):
    def test_quantization_is_per_drafter_instance(self):
        class Draft:
            supports_quantization = False

            def __init__(self, config, quant_config=None, prefix=""):
                self.load_args = self.supports_quantization, quant_config, prefix

        enable_tendem_quantization(Draft)
        metadata = {"quant_algo": "NVFP4", "producer": {"name": "ax-tendem nvfp4_drafter.py, axquant.nvfp4 RTN"}}
        config = SimpleNamespace(quantization_config=metadata)
        method = object()
        self.assertEqual(Draft(config, method, "draft").load_args, (True, method, "draft"))
        self.assertEqual(Draft(SimpleNamespace()).load_args, (False, None, ""))
        other = SimpleNamespace(quantization_config={**metadata, "producer": {"name": "other"}})
        self.assertEqual(Draft(other, method).load_args, (False, method, ""))
        with self.assertRaisesRegex(ValueError, "ModelOpt FP4"):
            Draft(config)

    def test_respects_upstream_quantization_support(self):
        class NativeDraft:
            supports_quantization = True

        constructor = NativeDraft.__init__
        enable_tendem_quantization(None)
        enable_tendem_quantization(NativeDraft)
        self.assertIs(NativeDraft.__init__, constructor)
