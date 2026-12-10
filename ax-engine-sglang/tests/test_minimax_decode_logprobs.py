"""Checks for pairing MiniMax predictions at an identical prefix."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "sglang"))
from probe_minimax_decode_logprobs import compare


class DecodeLogprobTest(unittest.TestCase):
    def test_different_first_tokens_are_not_compared(self):
        reference = [
            {"case": "a", "generated": [1, 4], "second_top10": [(4, -1.0), (5, -2.0)]},
            {"case": "b", "generated": [2, 4], "second_top10": [(4, -2.0)]},
        ]
        candidate = [
            {"case": "b", "generated": [3, 4], "second_top10": [(4, -1.0)]},
            {"case": "a", "generated": [1, 4], "second_top10": [(4, -1.25), (6, -3.0)]},
        ]
        result = compare(reference, candidate)
        self.assertEqual(result, {"cases": 2, "same_prefix": 1, "same_next_top1": 1,
                                  "overlap_top10_median": 1, "abs_logp_diff_median": 0.25,
                                  "abs_logp_diff_max": 0.25})

    def test_empty_or_duplicate_case_sets_are_not_a_comparison(self):
        with self.assertRaisesRegex(ValueError, "distinct prompt cases"):
            compare([], [])
        with self.assertRaisesRegex(ValueError, "distinct prompt cases"):
            compare([{"case": "a"}, {"case": "a"}], [{"case": "a"}])


if __name__ == "__main__":
    unittest.main()
