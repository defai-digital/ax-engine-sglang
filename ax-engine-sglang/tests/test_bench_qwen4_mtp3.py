from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "sglang"))
from bench_qwen4_mtp3 import launch_config
from summarize_qwen4_mtp3 import mtp_signals


class Qwen4MTP3BenchmarkTests(unittest.TestCase):
    def test_stock_and_ax_change_only_plugin_selection(self):
        options = SimpleNamespace(port=30271, target=Path("/model"), sglang_python=Path("/venv/bin/python"))
        stock_command, stock_env = launch_config(options, "sglang")
        ax_command, ax_env = launch_config(options, "ax")
        self.assertEqual(stock_command, ax_command)
        self.assertEqual(stock_env["SGLANG_PLUGINS"], "none")
        self.assertNotIn("AX_QWEN4_MTP3", stock_env)
        self.assertEqual(ax_env["SGLANG_PLUGINS"], "ax-engine")
        self.assertEqual(ax_env["AX_QWEN4_MTP3"], "1")
        self.assertNotIn("AX_ALLOW_UNTESTED_SGLANG", ax_env)

    def test_metrics_require_native_three_steps_and_real_acceptance(self):
        pass_data = {"requests": [{"tokens": 128}],
                     "metrics_before": ['sglang:spec_verify_calls_total{model="qwen"} 60'],
                     "metrics_after": ['sglang:spec_verify_calls_total{model="qwen"} 124',
                                       'sglang:spec_num_steps{model="qwen"} 3',
                                       'sglang:spec_num_draft_tokens{model="qwen"} 4',
                                       'sglang:spec_accept_length{model="qwen"} 2']}
        self.assertEqual(mtp_signals("ax", pass_data)["output_tokens_per_reported_verify_call"], 2)
        pass_data["metrics_after"][1] = 'sglang:spec_num_steps{model="qwen"} 2'
        with self.assertRaisesRegex(ValueError, "steps=3"):
            mtp_signals("ax", pass_data)

    def test_vllm_subtracts_prepass_counters(self):
        def counters(drafts, tokens, accepted):
            return [f'vllm:spec_decode_num_{name}_total{{model="qwen"}} {value}'
                    for name, value in zip(("drafts", "draft_tokens", "accepted_tokens"),
                                           (drafts, tokens, accepted), strict=True)]

        pass_data = {"requests": [{"tokens": 128}], "metrics_before": counters(100, 300, 100),
                     "metrics_after": counters(164, 492, 164)}
        counts = mtp_signals("vllm", pass_data)
        self.assertEqual(counts["drafts"], 64)
        self.assertEqual(counts["output_tokens_per_reported_draft"], 2)
        pass_data["metrics_after"] = pass_data["metrics_before"]
        with self.assertRaisesRegex(ValueError, "implausible vLLM MTP3 counters"):
            mtp_signals("vllm", pass_data)


if __name__ == "__main__":
    unittest.main()
