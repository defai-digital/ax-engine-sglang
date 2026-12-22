"""AX_EAGLE_JOINT_SAMPLING patches the sequential filter and leaves SGLang's own joint filter alone."""
from pathlib import Path
import sys
from textwrap import indent
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ax_engine_sglang.ax_eagle_sampling import _STOCK_FILTER, _patched_source


def sample(body):
    return ("def eagle_sample(verify_input, sampling_info):\n    if greedy:\n        pass\n    else:\n"
            + indent(body.strip("\n"), "        ") + "\n        return target_probs\n")


class EagleSamplingSourceTests(unittest.TestCase):
    def test_the_sequential_filter_is_replaced(self):
        patched = _patched_source(sample(_STOCK_FILTER))
        compile(patched, "eagle", "exec")
        self.assertIn("_ax_joint_probs", patched)

    def test_a_joint_filter_in_sglang_needs_no_patch(self):
        self.assertIsNone(_patched_source(sample(
            "target_probs = _apply_joint_top_k_top_p(target_probs, sampling_info, 4, top_k, top_p)")))

    def test_an_unknown_filter_is_refused(self):
        with self.assertRaisesRegex(RuntimeError, "filter changed"):
            _patched_source(sample("target_probs = other(target_probs)"))


if __name__ == "__main__":
    unittest.main()
