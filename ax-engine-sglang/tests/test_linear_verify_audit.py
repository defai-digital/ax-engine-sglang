"""Fixed-token receipts separate worker row commits from scheduler output."""

import json
from pathlib import Path
import sys
import unittest

BENCH = Path(__file__).resolve().parents[2] / "benchmarks/sglang"
sys.path.insert(0, str(BENCH))
from audit_linear_verify import audit


def fixture():
    return json.loads((BENCH / "fixtures/linear_verify_greedy_v1.json").read_text())


class LinearVerifyAuditTests(unittest.TestCase):
    def test_valid_receipt_has_request_continuity_after_batch_reordering(self):
        self.assertEqual(audit(fixture()), dict(batches=2, request_rounds=4, finished_requests=3, open_requests=0))

    def test_independent_observations_detect_commit_and_clipping_errors(self):
        for field, wrong in (
            ("worker_tokens", [6, 9, 8]), ("commit_len", 3), ("post_len", 103),
            ("gdn_step", 0), ("draft_kv_positions", [100, 102]), ("draft_kv_input_ids", [6, 9]),
            ("visible_tokens", [6]), ("finished", 0),
        ):
            with self.subTest(field=field):
                receipt = fixture()
                receipt["batches"][0][0][field] = wrong
                with self.assertRaisesRegex(ValueError, field):
                    audit(receipt)
        receipt = fixture()
        receipt["batches"][0][1]["visible_tokens"] = [21, 22, 23, 24]
        with self.assertRaisesRegex(ValueError, "visible_tokens"):
            audit(receipt)

    def test_rejects_stale_inputs_and_resumed_terminal_requests(self):
        for field, wrong in (("anchor", 6), ("pre_len", 101), ("budget", 2), ("eos", [12])):
            with self.subTest(field=field):
                receipt = fixture()
                receipt["batches"][1][1][field] = wrong
                with self.assertRaisesRegex(ValueError, "next round"):
                    audit(receipt)
        receipt = fixture()
        receipt["batches"].append([receipt["batches"][0][1]])
        with self.assertRaisesRegex(ValueError, "already finished"):
            audit(receipt)

    def test_eos_and_length_limit_cut_at_the_earliest_visible_boundary(self):
        for budget, visible in ((3, [21, 22]), (1, [21])):
            with self.subTest(budget=budget):
                receipt = fixture()
                row = receipt["batches"][0][1]
                row["budget"] = budget
                row["visible_tokens"] = visible
                self.assertEqual(audit(receipt)["finished_requests"], 3)

    def test_partial_capture_reports_open_requests_and_zero_budget_is_not_a_round(self):
        receipt = fixture()
        receipt["batches"] = receipt["batches"][:1]
        self.assertEqual(audit(receipt)["open_requests"], 1)
        receipt["batches"][0][0]["budget"] = 0
        with self.assertRaisesRegex(ValueError, "budget"):
            audit(receipt)
        receipt = fixture()
        receipt["batches"][0][0]["predicted"].pop()
        with self.assertRaisesRegex(ValueError, "prediction_count"):
            audit(receipt)

    def test_rejects_mixed_verify_widths_in_a_static_batch(self):
        receipt = fixture()
        row = receipt["batches"][1][1]
        row["draft"] = [11]
        row["predicted"] = [11, 12]
        with self.assertRaisesRegex(ValueError, "fixed verify width"):
            audit(receipt)
