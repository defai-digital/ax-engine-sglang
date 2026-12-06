"""CPU checks for accepting or rejecting a prefill intervention receipt."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "sglang"))
from probe_qwen4_prefill_boundary import GDN_INPUT_STAGES, GROUP, PLAN, PLAN_COMPARE, PLAN_WITH_PROJECTION, SOLO, audit


def receipts(dual=False, compare=False):
    trace, http = [], []
    prefix = ("0.layer_input", "0.hc_residual", "0.hc_norm", "0.hc_raw")
    inputs = GDN_INPUT_STAGES if dual else GDN_INPUT_STAGES[:3]
    output = ("0.gdn_project_raw", "0.gdn_project_used", "0.gdn_output",
              "0.ffn_norm", "0.ffn_input") if dual else ("0.gdn_output",)
    keys = (*prefix, *inputs, *output, "39.layer_output", "logits")
    plan = PLAN_COMPARE if compare else PLAN_WITH_PROJECTION if dual else PLAN
    for step, lane in enumerate(plan):
        solo = lane == "solo"
        keys_different = {
            "solo": set(), "group": set(keys[3:]), "replace": {"0.hc_raw", *output, *keys[-2:]},
            "replace_project": {"0.hc_raw", "0.gdn_project_raw", "0.ffn_input", *keys[-2:]},
        }[lane]
        stages = {
            key: {"different": int(key in keys_different), "elements": 2,
                  "sha256": "different" if key in keys_different else "ref",
                  "max_abs": 0.25 if key in keys_different else 0.0}
            for key in keys
        }
        indices = SOLO if solo else GROUP
        token = 301 if solo else 5
        trace.append(dict(step=step, lane=lane, indices=indices, greedy_id=token, stages=stages,
                          lengths=[128] if solo else [128, 160, 208, 256]))
        if dual:
            trace[-1]["projection_implementation"] = {"dtype": "torch.bfloat16"}
        http.append(dict(lane=lane, indices=indices, token_ids=[token] * len(indices), top_five_canary=[token]))
    return trace, http


class PrefillBoundaryAudit(unittest.TestCase):
    def test_compare_only_has_no_interventions(self):
        result = audit(*receipts(compare=True), required_plan=PLAN_COMPARE)
        self.assertEqual(set(result["tokens"]), {"solo", "group"})
        self.assertEqual(result["first_difference_baseline"], "0.hc_raw")
        self.assertIsNone(result["first_difference_after_replacement"])

    def test_ignores_shadow_raw_hc_after_replacement(self):
        result = audit(*receipts())
        self.assertEqual(result["first_difference_baseline"], "0.hc_raw")
        self.assertEqual(result["first_difference_after_replacement"], "0.gdn_output")
        self.assertEqual(result["tokens"]["group"], result["tokens"]["replace"])

    def test_rejects_changed_repeats_and_incomplete_trace(self):
        trace, http = receipts()
        incomplete = trace[:-1]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            audit(incomplete, http)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            audit(trace, http, required_plan=PLAN_WITH_PROJECTION)
        drifted = deepcopy(trace)
        drifted[4]["stages"]["0.gdn_output"]["sha256"] = "different_again"
        with self.assertRaisesRegex(ValueError, "controls drifted"):
            audit(drifted, http)
        http[4]["token_ids"][1] = 123
        with self.assertRaisesRegex(ValueError, "controls drifted"):
            audit(trace, http)

    def test_rejects_misalignment_and_failed_substitution(self):
        trace, http = receipts()
        wrong = deepcopy(trace)
        wrong[1]["indices"] = (12, 11, 13, 14)
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            audit(wrong, http)
        for i in (2, 3):
            trace[i]["stages"]["0.gdn_input"]["sha256"] = "not_restored"
        with self.assertRaisesRegex(ValueError, "did not restore"):
            audit(trace, http)

    def test_dual_substitution_requires_stable_projection_inputs_and_implementation(self):
        trace, http = receipts(dual=True)
        result = audit(trace, http)
        self.assertEqual(result["first_difference_after_replacement"], "0.gdn_project_raw")
        self.assertEqual(result["first_difference_after_both"], "0.ffn_input")

        wrong = deepcopy(trace)
        wrong[3]["projection_implementation"]["dtype"] = "torch.float"
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            audit(wrong, http)
        for i in (3, 4):
            trace[i]["stages"]["0.gdn_normalized"]["sha256"] = "not_restored"
        with self.assertRaisesRegex(ValueError, "did not preserve its inputs"):
            audit(trace, http)
