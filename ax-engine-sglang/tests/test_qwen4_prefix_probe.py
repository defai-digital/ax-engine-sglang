"""CPU coverage for same-prefix decoding and prefill diagnostics."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/sglang"))
import qwen4_prefix_probe as probe


def sample(ids):
    return dict(ids=ids, candidates=[[[-1.2, token], [-1.2, 55], [-2.0, 56], [-2.2, 57]] for token in ids])


class PrefixProbeTests(unittest.TestCase):
    def setUp(self):
        self.ids = [1, 2, 3] + [4] * 13
        self.decode = [sample(self.ids.copy()) for _ in range(6)]
        self.decode[0] = sample([1, 2, 8] + [4] * 13)
        self.replay = [sample([9]) for _ in range(6)]

    def test_legacy_shorter_prefix_and_tied_scores(self):
        rows = [dict(index=8, width=1, prefix=[1], samples=self.replay),
                dict(index=8, width=16, prefix=[], samples=self.decode)]
        for trial in self.replay:
            trial["candidates"][0].reverse()
        summary, = probe.summarize(rows)
        self.assertEqual((summary["compared_token"], summary["first_divergent_token"]), (2, 3))
        self.assertEqual(summary["decode"]["token_counts"], {2: 6})
        self.assertEqual(summary["replay"]["token_counts"], {9: 6})
        self.assertEqual(summary["replay"]["top_score_ties"], 6)
        self.assertEqual(summary["replay"]["chosen_below_reported_max"], 0)
        self.assertFalse(summary["input_ids_verified"])

    def test_collect_replays_first_divergence_and_records_input(self):
        with patch.object(probe, "generate", side_effect=self.decode + self.replay) as call:
            rows = probe.collect("url", [[40]], [0])
        self.assertEqual([c.args for c in call.call_args_list],
                         [("url", [40], 16)] * 6 + [("url", [40, 1, 2], 1)] * 6)
        summary, = probe.summarize(rows)
        self.assertEqual((summary["compared_token"], summary["first_divergent_token"]), (3, 3))
        self.assertTrue(summary["input_ids_verified"])
        rows[1]["input_ids"][0] = 41
        with self.assertRaisesRegex(ValueError, "input IDs"):
            probe.summarize(rows)

    def test_first_token_and_no_divergence(self):
        stable = [sample(self.ids.copy()) for _ in range(6)]
        for decode, prefix, diff in [(stable, [1], None), ([sample([7] + self.ids[1:])] + stable[1:], [], 1)]:
            with patch.object(probe, "generate", side_effect=decode + self.replay):
                rows = probe.collect("url", [[40]], [0])
            summary, = probe.summarize(rows)
            self.assertEqual((summary["prefix"], summary["first_divergent_token"]), (prefix, diff))

    def test_rejects_unshared_context_and_invalid_trials(self):
        decode = dict(index=8, width=16, prefix=[], samples=self.decode)
        replay = dict(index=8, width=1, prefix=[1, 2], samples=self.replay)
        for rows in ([decode], [decode, replay, replay], [decode, {**replay, "samples": self.replay[:-1]}],
                     [decode, {**replay, "prefix": [1, 2, 8]}]):
            with self.assertRaises(ValueError):
                probe.summarize(rows)
        for entry in ([float("nan"), 9], [-0.5, False], [-0.2, 55]):
            bad = deepcopy(replay)
            bad["samples"][0]["candidates"][0][0] = entry
            with self.assertRaises(ValueError):
                probe.summarize([decode, bad])

    def test_impossible_tie_and_missing_chosen_token(self):
        with self.assertRaisesRegex(ValueError, "probability mass"):
            probe.scores([[0, 1], [0, 2], [-3, 3], [-4, 4]])
        self.replay[0]["ids"][0] = 56
        self.replay[1]["ids"][0] = 333
        result = probe.choices_at(self.replay, 0, [9, 56, 333])
        self.assertEqual(result["chosen_below_reported_max"], 1)
        self.assertEqual(result["chosen_outside_top_four"], 1)
        self.assertEqual(result["candidate_scores"][333], dict(in_top_four=0, gap_to_top_nats=None))
        self.assertEqual(result["candidate_scores"][9], dict(in_top_four=6, gap_to_top_nats=[0, 0]))
        self.assertAlmostEqual(result["candidate_scores"][56]["gap_to_top_nats"][0], 0.8)

    def test_native_generation_checks_fresh_prefill_and_finish(self):
        meta = dict(output_top_logprobs=self.replay[0]["candidates"], prompt_tokens=2,
                    completion_tokens=1, cached_tokens=0, finish_reason={"type": "length"})
        with patch.object(probe, "post", return_value=dict(output_ids=[9], meta_info=meta)) as call:
            self.assertEqual(probe.generate("url", [40, 1], 1), self.replay[0])
            self.assertEqual(call.call_args.args[2]["input_ids"], [40, 1])
        for change in [dict(cached_tokens=1), dict(completion_tokens=0), dict(prompt_tokens=True),
                       dict(finish_reason="abort")]:
            with patch.object(probe, "post", return_value=dict(output_ids=[9], meta_info={**meta, **change})):
                with self.assertRaises(ValueError):
                    probe.generate("url", [40, 1], 1)


if __name__ == "__main__":
    unittest.main()
