"""CPU checks for failure detection in the live Qwen4 commit receipt reader."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/sglang"))
from qwen4_commit_probe import live_gdn_slots, summarize


def fixture():
    match = {"elements": 4, "finite": True, "equal": True}
    first = {
        "round": 0, "published_lengths": [11], "replayed_graph": True,
        "rows": [{"request": "a", "anchor": 3, "pre_len": 10, "budget": 2, "commit_len": 1, "output_before": 1,
                  "draft": [8, 9, 10], "predicted": [4, 11, 12, 13],
                  "worker_tokens": [4], "expected_tokens": [4], "expected_commit_len": 1,
                  "ignore_eos": True, "visible": [4], "finished": False}],
        "gdn": [{"steps": [0], "slot_mapping_checked": True, "source_mapping_checked": True,
                 "temporal": match, "conv": [match.copy()]}],
        "draft_kv": [{"layer": 0, "width": 4, "committed": [1], "rejected_rows": 3, "rejected_unchanged": True,
                      "location_mapping_checked": True, "written": [match.copy(), match.copy()]}],
    }
    second = deepcopy(first)
    second.update(round=1, published_lengths=[12])
    second["rows"][0].update(anchor=4, pre_len=11, budget=1, output_before=2, predicted=[5, 11, 12, 13],
                             worker_tokens=[5], expected_tokens=[5], visible=[5], finished=True)
    return [first, second]


class Qwen4LiveCommitReceiptTests(unittest.TestCase):
    def test_live_slots_use_the_same_translation_as_commit(self):
        class Slots(tuple):
            def long(self):
                return self

        pool = SimpleNamespace(get_mamba_indices=Mock(return_value=Slots((18, 7))),
                               translate_mamba_indices=Mock(return_value=Slots((4, 1))))
        requests = Slots((9, 3))
        self.assertEqual(live_gdn_slots(pool, requests), (4, 1))
        pool.get_mamba_indices.assert_called_once_with(requests)
        pool.translate_mamba_indices.assert_called_once_with((18, 7))

    def test_recomputes_commit_from_frozen_draft_and_predictions(self):
        records = fixture()
        records[0]["rows"][0]["predicted"][0] = 99
        with self.assertRaisesRegex(ValueError, "greedy commit"):
            summarize(records, draft_layers=1)

    def test_rejects_self_consistent_rows_with_a_shortened_verify_width(self):
        records = fixture()
        records[0]["rows"][0].update(draft=[], predicted=[4])
        with self.assertRaisesRegex(ValueError, "verification width"):
            summarize(records, draft_layers=1)

    def test_rejects_string_valued_boolean_evidence(self):
        paths = [("replayed_graph",), ("gdn", 0, "slot_mapping_checked"),
                 ("gdn", 0, "temporal", "finite"), ("draft_kv", 0, "rejected_unchanged"),
                 ("rows", 0, "ignore_eos"), ("rows", 0, "finished")]
        for path in paths:
            with self.subTest(path=path):
                records = fixture()
                value = records[0]
                for key in path[:-1]:
                    value = value[key]
                value[path[-1]] = "false"
                with self.assertRaises(ValueError):
                    summarize(records, draft_layers=1)

    def test_counts_only_live_validated_rounds(self):
        result = summarize(fixture(), draft_layers=1)
        self.assertEqual(result["rounds"], 2)
        self.assertEqual(result["layer_rejected_rows"], 6)
        self.assertEqual(result["commit_lengths"], {1: 2})
        self.assertEqual(result["batch_sizes"], {1: 2})
        self.assertEqual(result["finished_requests"], 1)

    def test_rejects_missing_layer_and_unexercised_rollback(self):
        records = fixture()
        with self.assertRaisesRegex(ValueError, "missing or duplicate"):
            summarize(records)
        shifted = fixture()
        for record in shifted:
            record["draft_kv"][0]["layer"] = 1
        with self.assertRaisesRegex(ValueError, "missing or duplicate"):
            summarize(shifted, draft_layers=1)
        records[0]["draft_kv"][0]["rejected_rows"] = 0
        with self.assertRaisesRegex(ValueError, "rollback mismatch"):
            summarize(records, draft_layers=1)
        with self.assertRaisesRegex(ValueError, "no live"):
            summarize([], draft_layers=1)

    def test_requires_actual_batch_coverage(self):
        with self.assertRaisesRegex(ValueError, "batch of size 4"):
            summarize(fixture(), draft_layers=1, require_batch_size=4)
        records = fixture()
        full = deepcopy(records[0])
        row = full["rows"][0]
        row.update(request="b", expected_commit_len=4, commit_len=4, budget=1,
                   draft=[4, 5, 6], predicted=[4, 5, 6, 7],
                   worker_tokens=[4, 5, 6, 7], expected_tokens=[4, 5, 6, 7], finished=True)
        full.update(round=2, rows=[row, dict(row, request="c")], published_lengths=[14, 14])
        full["gdn"][0]["steps"] = [3, 3]
        full["draft_kv"][0].update(committed=[4, 4], rejected_rows=0)
        with self.assertRaisesRegex(ValueError, "no rejected rows.*size 2"):
            summarize([*records, full], draft_layers=1, require_batch_size=2)

    def test_requires_full_client_workload_and_first_decode_round(self):
        self.assertEqual(summarize(fixture(), draft_layers=1, expected_requests={"a": 3})["requests"], 1)
        with self.assertRaisesRegex(ValueError, "client workload"):
            summarize(fixture(), draft_layers=1, expected_requests={"a": 3, "missing": 2})
        last = fixture()[-1]
        last["round"] = 0
        with self.assertRaisesRegex(ValueError, "did not follow prefill"):
            summarize([last], draft_layers=1)

    def test_rejects_stale_anchor_and_tensor_corruption(self):
        records = fixture()
        records[1]["rows"][0]["anchor"] = 8
        with self.assertRaisesRegex(ValueError, "continuity"):
            summarize(records, draft_layers=1)
        records = fixture()
        records[1]["gdn"][0]["temporal"]["finite"] = False
        with self.assertRaisesRegex(ValueError, "tensor mismatch"):
            summarize(records, draft_layers=1)
        records = fixture()
        records[0]["draft_kv"][0]["rejected_unchanged"] = False
        with self.assertRaisesRegex(ValueError, "rollback mismatch"):
            summarize(records, draft_layers=1)

    def test_rejects_missing_terminal_round_or_required_graph(self):
        with self.assertRaisesRegex(ValueError, "before every"):
            summarize(fixture()[:1], draft_layers=1)
        records = fixture()
        records[0]["replayed_graph"] = False
        with self.assertRaisesRegex(ValueError, "CUDA graph"):
            summarize(records, draft_layers=1, require_graph=True)

    def test_rejects_unchecked_gdn_source_and_draft_address(self):
        records = fixture()
        records[0]["gdn"][0]["source_mapping_checked"] = False
        with self.assertRaisesRegex(ValueError, "GDN commit"):
            summarize(records, draft_layers=1)
        records = fixture()
        records[0]["draft_kv"][0]["location_mapping_checked"] = False
        with self.assertRaisesRegex(ValueError, "rollback mismatch"):
            summarize(records, draft_layers=1)
