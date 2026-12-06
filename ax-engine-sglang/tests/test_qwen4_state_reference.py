"""CPU checks for Qwen4 accepted-prefix reference math and evidence coverage."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/sglang"))
from qwen4_state_reference import StateReference, replay_prefix, summarize_reference

try:
    import torch
except ImportError:
    torch = None


def receipt():
    same = dict(elements=8, unequal=0, max_abs=0.0, sum_abs=0.0, dtype="torch.float32")
    changed = dict(same, unequal=1, max_abs=0.125, sum_abs=0.125)
    return [{
        "round": 0, "replayed_graph": False,
        "rows": [{"anchor": 3, "pre_len": 5, "draft": [4], "expected_commit_len": 2}],
        "state_reference": [{"layer": 0, "temporal": changed, "conv": same}],
        "kv_reference": [{"layer": 0, "k": same, "v": same}],
        "next_logits_reference": dict(input_ids=[3, 4], positions=[5, 6], temporal_swap=changed, conv_swap=same,
                                      native_repeat=dict(same, rows=2, top1_diff=0),
                                      native_serving=dict(same, rows=2, top1_diff=0),
                                      gdn_intervention=dict(changed, rows=2, top1_diff=1)),
    }]


class TestStateReceipt(unittest.TestCase):
    def summarize(self, data, **kw):
        return summarize_reference(data, **dict(dict(gdn_layers=1, draft_layers=1, pair_sizes=[1]), **kw))

    def test_reports_difference_without_using_a_tolerance(self):
        data = self.summarize(receipt())
        self.assertEqual(data["committed_payloads"]["temporal"]["max_abs"], 0.125)
        self.assertEqual(data["committed_payloads"]["conv"]["exact_tensors"], 1)
        pair = data["next_logits_by_batch"][1]
        self.assertTrue(pair["native_controls_exact"])
        self.assertEqual(pair["gdn_intervention"]["top1_diff"], 1)

    def test_native_nondeterminism_disqualifies_pair(self):
        data = receipt()
        pair = data[0]["next_logits_reference"]
        pair["native_repeat"] = dict(pair["gdn_intervention"])
        self.assertFalse(self.summarize(data)["next_logits_by_batch"][1]["native_controls_exact"])

    def test_reports_real_hc_bypass_counts(self):
        data = receipt()
        pair = data[0]["next_logits_reference"]
        pair["atomic_hc_bypasses"] = 4
        self.assertEqual(self.summarize(data)["next_logits_by_batch"][1]["atomic_hc_bypasses"], 4)
        pair["atomic_hc_bypasses"] = True
        with self.assertRaisesRegex(ValueError, "invalid atomic HC bypass"):
            self.summarize(data)

    def test_paired_hc_requires_both_routes_to_dispatch(self):
        data = receipt()
        pair = data[0]["next_logits_reference"]
        with self.assertRaisesRegex(ValueError, "missing same-prestate"):
            self.summarize(data, require_hc_pair=True)
        dispatch = dict(a1=[81, 0], a2=[81, 0], serving=[81, 0], fallback1=[0, 81], fallback2=[0, 81])
        pair["same_prestate_hc"] = dict(dispatch=dispatch, fallback_repeat=pair["native_repeat"],
                                        fallback_first_divergence=None)
        self.assertEqual(self.summarize(data, require_hc_pair=True)["next_logits_by_batch"][1]
                         ["same_prestate_hc"]["dispatch"], dispatch)
        dispatch["fallback2"] = [0, 0]
        with self.assertRaisesRegex(ValueError, "intended dispatch"):
            self.summarize(data, require_hc_pair=True)

    def test_rejects_missing_or_mixed_coverage(self):
        for key, value, kind in (
            ("replayed_graph", True, "eager-only"),
            ("state_reference", [], "incomplete"),
            ("next_logits_reference", None, "missing planned"),
        ):
            with self.subTest(key=key):
                data = receipt()
                data[0][key] = value
                with self.assertRaisesRegex(ValueError, kind):
                    self.summarize(data)

    def test_rejects_non_boolean_eager_evidence(self):
        for value in (0, None, "", "false"):
            with self.subTest(value=value):
                data = receipt()
                data[0]["replayed_graph"] = value
                with self.assertRaisesRegex(ValueError, "eager-only"):
                    self.summarize(data)

    def test_rejects_nonzero_error_sum_for_an_exact_tensor(self):
        data = receipt()
        data[0]["state_reference"][0]["conv"]["sum_abs"] = 1.0
        with self.assertRaisesRegex(ValueError, "invalid tensor metrics"):
            self.summarize(data)

    def test_rejects_changed_frozen_tokens(self):
        data = deepcopy(receipt())
        data[0]["next_logits_reference"]["input_ids"][1] = 99
        with self.assertRaisesRegex(ValueError, "different or duplicate frozen inputs"):
            self.summarize(data)


@unittest.skipIf(torch is None, "needs PyTorch for GDN replay")
class TestGDNReplay(unittest.TestCase):
    def test_trace_requires_all_layers_and_locates_first_difference(self):
        stages = ("residual_input", "attention_input", "ffn_input", "ffn_output")
        native = [(i, name, torch.tensor([1.0])) for i in range(40) for name in stages]
        changed = list(native)
        changed[6] = (1, "ffn_input", torch.tensor([1.5]))
        delta = StateReference.first_trace_difference(native, changed)
        self.assertEqual((delta["layer"], delta["stage"], delta["metrics"]["max_abs"]),
                         (1, "ffn_input", 0.5))
        with self.assertRaisesRegex(RuntimeError, "all 40"):
            StateReference.first_trace_difference(native, changed[:-1])

    def test_preserves_private_convolution_history_and_ignores_suffix(self):
        # Scalar Q/K, two V heads and a length-two convolution with a nonzero history tap.
        state = torch.tensor([[[[0.25]], [[0.5]]], [[[1.0]], [[2.0]]]])
        conv = torch.tensor([[[1.], [2.], [3.], [4.]], [[2.], [3.], [4.], [5.]]])
        x = torch.tensor([[[1., 1., 1., 1.], [20., 30., 40., 50.]],
                          [[1., 1., 1., 1.], [2., 3., 4., 5.]]])
        gates = torch.zeros((2, 2, 2))
        weights = torch.tensor([[0.5, 1.] for _ in range(4)])
        params = torch.zeros(2)
        expected = state.clone()
        incoming = conv.squeeze(-1).clone()
        for row, count in enumerate([1, 2]):
            for i in range(count):
                filtered = 0.5 * incoming[row] + x[row, i]
                activated = filtered * filtered.sigmoid()
                k = activated[1] / (activated[1].square() + 1e-6).sqrt()
                prior = 0.5 * expected[row, :, 0, 0]
                expected[row, :, 0, 0] = prior + 0.5 * (activated[2:] - prior * k) * k
                incoming[row] = x[row, i]
        actual, window = replay_prefix(state, conv, x, gates, gates, weights, None, params, params,
                                       (1, 1, 2, 1, 1), [1, 2], round_beta=False, round_state=False)
        torch.testing.assert_close(actual, expected)
        self.assertTrue(torch.equal(window.squeeze(-1), incoming))
        self.assertEqual(state[0, 0, 0, 0].item(), 0.25)
        self.assertEqual(conv[0, 1, 0].item(), 2)
