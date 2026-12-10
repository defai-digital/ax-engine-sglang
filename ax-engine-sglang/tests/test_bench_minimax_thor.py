"""CPU checks for the MiniMax complete-answer benchmark."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "sglang"))
import bench_minimax_thor as bench


class MiniMaxQualityTest(unittest.TestCase):
    def test_extracts_only_the_visible_answer_for_inline_and_split_reasoning(self):
        self.assertEqual(bench.visible_answer("<think>draft</think>\nAnswer"), "Answer")
        self.assertEqual(bench.visible_answer(" Answer "), "Answer")
        self.assertEqual(bench.visible_answer("<think>unfinished"), "")
        self.assertEqual(bench.final_choice("<think>draft</think> A."), "A")
        self.assertIsNone(bench.final_choice("A because the subtraction gives 16"))

    def test_correct_letter_requires_a_completed_response(self):
        case = (0, bench.QUALITY_CASES[0])
        with patch.object(bench, "chat_answer", return_value=("A", "length")):
            self.assertFalse(bench.quality_request("url", "m27", case)["correct"])
        with patch.object(bench, "chat_answer", return_value=("A", "stop")):
            self.assertTrue(bench.quality_request("url", "m27", case)["correct"])

    def test_open_answers_keep_incomplete_results_without_inline_thoughts(self):
        results = {"q1": ("<think>draft</think> 好", "stop"),
                   "q2": ("<think>unfinished", "length"),
                   "q3": ("Partial answer", "length")}
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(bench, "OPEN_QUALITY_CASES", [("x", "q1"), ("y", "q2"), ("z", "q3")]),
              patch.object(bench, "chat_answer", side_effect=lambda _, __, prompt, ___: results[prompt])):
            out = Path(tmp) / "open"
            bench.run_open_quality(SimpleNamespace(out=out, url="url", model="m27", clients=4, max_tokens=2048))
            receipt = json.loads((out / "open-quality.json").read_text())

        self.assertEqual((receipt["clients"], receipt["max_tokens"], receipt["complete"]), (4, 2048, 1))
        self.assertEqual([row["answer"] for row in receipt["rows"]], ["好", "", ""])
        self.assertEqual([row["finish_reason"] for row in receipt["rows"]], ["stop", "length", "length"])
