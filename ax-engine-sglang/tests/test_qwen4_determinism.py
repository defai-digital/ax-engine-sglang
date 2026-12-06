"""Check the offline equal-token gate across routes and client counts."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "sglang"))
from check_qwen4_determinism import WORKLOADS, PASS_ORDER, audit


def passes(workload="screen"):
    return [
        {"c": c, "prompt_sha256": WORKLOADS[workload], "seed": 42, "max_tokens": 2,
         "requests": [{"index": idx, "output_ids": [idx, 17]} for idx in range(8, 32)]}
        for c in PASS_ORDER
    ]


class Qwen4DeterminismGate(unittest.TestCase):
    def test_holdout_requires_explicit_selection_and_matching_receipts(self):
        ar, dflash = passes("holdout"), passes("holdout")
        self.assertEqual(audit(ar, dflash, length=2, workload="holdout")["dflash"][0]["identical"], 24)
        with self.assertRaisesRegex(ValueError, "prompt_sha256"):
            audit(ar, dflash, length=2)
        with self.assertRaisesRegex(ValueError, "prompt_sha256"):
            audit(ar, passes(), length=2, workload="holdout")

    def test_compares_cross_concurrency_to_one_ar_reference(self):
        ar, dflash = passes(), passes()
        dflash[2]["requests"][3]["output_ids"][1] = 999
        receipt = audit(ar, dflash, length=2)
        self.assertEqual(receipt["ar"][2]["identical"], 24)
        self.assertEqual(receipt["dflash"][2]["identical"], 23)
        self.assertEqual(receipt["dflash"][2]["differences"][0]["output_position"], 1)
        self.assertNotEqual(receipt["ar"][0]["output_sha256"], receipt["dflash"][2]["output_sha256"])
        self.assertEqual(receipt["ar"][0]["output_sha256"], receipt["dflash"][1]["output_sha256"])

    def test_rejects_incomplete_or_mismatched_receipts(self):
        ar, dflash = passes(), passes()
        with self.assertRaisesRegex(ValueError, "complete pass order"):
            audit(ar, dflash[:-1], length=2)
        dflash[1]["seed"] = 43
        with self.assertRaisesRegex(ValueError, "seed"):
            audit(ar, dflash, length=2)
