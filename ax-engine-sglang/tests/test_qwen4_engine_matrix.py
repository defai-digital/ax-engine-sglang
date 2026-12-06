"""Checks for cross-engine receipt aggregation."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "sglang"))
from summarize_qwen4_engine_matrix import PASS_ORDER, ROUTES, WORKLOADS, summarize, summarize_passes


def passes():
    return [{"c": clients, "prompt_sha256": WORKLOADS["screen"], "seed": 42,
             "max_tokens": 128, "wall_s": 10.0, "tok_s": 307.2,
             "requests": [{"index": i, "output_ids": [i] * 128, "ttft_s": 0.01 + i / 1000}
                          for i in range(8, 32)]}
            for clients in PASS_ORDER]


class Qwen4EngineMatrix(unittest.TestCase):
    def test_aggregates_full_receipts_and_rejects_invalid_throughput(self):
        sample = passes()
        summary = summarize_passes(sample)
        self.assertEqual(summary["4"]["median_output_tok_s"], 307.2)
        self.assertEqual(summary["4"]["repeat"]["identical"], 24)
        self.assertAlmostEqual(summary["4"]["pooled_ttft_ms_p95"], 40)
        sample[1]["tok_s"] = 308
        with self.assertRaisesRegex(ValueError, "wall time"):
            summarize_passes(sample)

    def test_failed_lane_cannot_claim_performance(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "server.log").write_text("test receipt")
            (root / "bench.json").write_text(json.dumps(passes()))
            lanes = {name: dict(runtime="test", decoding="AR", status="measured",
                                receipt="bench.json", log="server.log") for name in ROUTES}
            lanes["tensorrt"] = dict(runtime="test", decoding="AR", status="not_measured",
                                    reason="model load rejected", log="server.log")
            m = dict(gpu="B200", target="test", draft="test", routes=lanes)
            result = summarize(m, root)
            self.assertNotIn("by_clients", result["routes"]["tensorrt"])
            self.assertEqual(result["ax_vs_stock_sglang_tokens"][0]["identical"], 24)
            lanes["tensorrt"]["receipt"] = "bench.json"
            with self.assertRaisesRegex(ValueError, "no receipt"):
                summarize(m, root)
