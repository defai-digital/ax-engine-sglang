"""CPU coverage for the frozen HC workload and route summaries."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/sglang"))
from probe_qwen4_hc_repeat import receipt_cases, summarize_runs


class TestHCRepeat(unittest.TestCase):
    def test_keeps_route_counts_and_errors_separate(self):
        result = summarize_runs([
            ("native", dict(unequal=1, max_abs=0.25)),
            ("native", dict(unequal=0, max_abs=0)),
            ("eager", dict(unequal=0, max_abs=0)),
        ])
        self.assertEqual(result["native"], dict(comparisons=2, exact=1, max_abs=0.25, max_unequal=1))
        self.assertEqual(result["eager"], dict(comparisons=1, exact=1, max_abs=0, max_unequal=0))

    def test_loads_the_actual_tokens_for_each_batch(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "rounds.jsonl"
            entries = [{"rows": [{}] * size, "next_logits_reference": {"input_ids": list(range(4 * size))}}
                       for size in (1, 4)]
            path.write_text("\n".join(json.dumps(entry) for entry in entries))
            self.assertEqual(receipt_cases([path]), {f"{Path(temp).name}/batch-{size}": list(range(4 * size))
                                                    for size in (1, 4)})
            with self.assertRaisesRegex(ValueError, "duplicate"):
                receipt_cases([path, path])

    def test_rejects_missing_or_malformed_frozen_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "rounds.jsonl"
            path.write_text("{}\n")
            with self.assertRaisesRegex(ValueError, "no paired"):
                receipt_cases([path])
            path.write_text(json.dumps({"rows": [{}], "next_logits_reference": {"input_ids": [True] * 4}}))
            with self.assertRaisesRegex(ValueError, "four tokens"):
                receipt_cases([path])
