"""CPU checks for the frozen-operator comparison and input controls."""

from pathlib import Path
import sys
import unittest

try:
    import torch
except ImportError:
    torch = None

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "sglang"))
from replay_qwen4_prefill_ops import difference, replay_shape


@unittest.skipIf(torch is None, "requires torch")
class PrefillOperatorReplay(unittest.TestCase):
    def test_difference_is_bitwise_even_for_signed_zero(self):
        row = difference(torch.tensor([0.0]), torch.tensor([-0.0]))
        self.assertEqual(row["different"], 0)
        self.assertFalse(row["exact"])

    def test_replay_separates_shape_from_companions_and_row_offset(self):
        solo = torch.tensor([[2, 3], [4, 5]], dtype=torch.bfloat16)
        grouped = torch.cat((solo, solo + 7, solo[:1] + 8))

        def shape_sensitive(x):
            return x + len(x), x - len(x)

        result = replay_shape(shape_sensitive, solo, grouped, solo + 2, solo + 5, detail=True)
        self.assertTrue(result["solo"]["vs_live_solo"]["exact"])
        for name in ("real", "clone", "zeros", "duplicate", "tail"):
            row = result[name]
            self.assertTrue(row["vs_live_group"]["exact"])
            self.assertTrue(row["repeat_exact"])
            self.assertEqual(row["vs_replay_solo"]["different"], 4)
            self.assertEqual(row["intermediates_vs_replay_solo"][0]["different"], 4)

        with self.assertRaisesRegex(ValueError, "do not match the singleton"):
            replay_shape(shape_sensitive, solo, grouped + 1, solo, solo, detail=True)
