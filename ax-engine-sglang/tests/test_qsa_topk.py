"""CPU checks for the QSA short-row index order and mixed-row selection."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ax_engine_sglang.qsa_topk import stable_topk


@unittest.skipUnless(torch is not None, "requires PyTorch")
class StableTopkTests(unittest.TestCase):
    def test_short_matrix_ignores_scores_and_pads_relative_to_start(self):
        scores = torch.tensor([[0., 4., 3., 2.], [8., 7., 9., 4.], [2., 5., 3., 9.]])
        starts = torch.tensor([0, 1, 4])
        ends = torch.tensor([4, 4, 4])
        with patch.object(torch, "argsort", side_effect=AssertionError("short matrix sorted")):
            for k in (4, 5):
                actual = stable_topk(scores, starts, ends, k)
                self.assertEqual(actual.dtype, torch.int32)
                self.assertEqual(actual.tolist(), [
                    [0, 1, 2, 3] + [-1] * (k - 4),
                    [0, 1, 2] + [-1] * (k - 3),
                    [-1] * k])

    def test_short_rows_in_wide_matrix_match_standalone_order(self):
        scores = torch.tensor([[10., 1., 3., 1., 20.], [4., 3., 1., 5., 99.],
                               [9., 8., 4., float("-inf"), 1.]])
        starts = torch.tensor([1, 0, 3])
        ends = torch.tensor([3, 4, 5])
        actual = stable_topk(scores, starts, ends, 2)
        self.assertEqual(actual.tolist(), [[0, 1], [0, 3], [0, 1]])
        for row in (0, 2):
            short = scores[row:row + 1, starts[row]:ends[row]]
            self.assertEqual(stable_topk(short, torch.tensor([0]), torch.tensor([2]), 2).tolist()[0],
                             actual[row].tolist())

    def test_long_rows_select_by_score_then_sort_relative_indices(self):
        scores = torch.tensor([[99., -2., 4., 7., 4., 98.]])
        # Index 2 is highest; indices 1 and 3 tie for the last selected slot.
        self.assertEqual(stable_topk(scores, torch.tensor([1]), torch.tensor([5]), 2).tolist(), [[1, 2]])

    def test_ties_and_negative_infinity_prefer_valid_low_indices(self):
        scores = torch.tensor([[42., 1., 1., 1., 42.], [42., -float("inf"), -float("inf"), -float("inf"), 42.]])
        self.assertEqual(stable_topk(scores, torch.tensor([1, 1]), torch.tensor([4, 4]), 2).tolist(),
                         [[0, 1], [0, 1]])
