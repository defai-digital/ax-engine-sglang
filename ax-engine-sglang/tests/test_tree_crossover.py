"""CPU checks for the tree and chain comparison by context length."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[2] / "benchmarks/sglang"
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    import bench_tree_crossover as bench


def row(mode, index, seconds, rounds, length=0, family="code"):
    """A request of 101 tokens whose first event carried one token and one verification."""
    return {"mode": mode, "length": length, "index": index, "family": family, "tokens": 101, "first_tokens": 1,
            "decode": seconds, "verifications": rounds + 1, "first_verifications": 1}


class SummaryTests(unittest.TestCase):
    def test_gain_is_the_token_ratio_over_the_cost_ratio(self):
        tree, chain = [row("sampled-tree", 0, 3.0, 20)], [row("sampled-chain", 0, 2.5, 25)]
        self.assertEqual((bench.cost(tree), bench.cost(chain)), ((150.0, 5.0), (100.0, 4.0)))
        self.assertAlmostEqual(bench.gain(tree, chain), 100 * (2.5 / 3.0 - 1))      # the same tokens in more time
        self.assertGreater(bench.gain(chain, tree), 0)

    def test_compare_pairs_the_prompts_and_splits_the_families(self):
        rows = [row(mode, index, seconds * (index + 1), 20, 4096, family)
                for index, family in enumerate(("code", "math", "chat")) for mode, seconds in
                (("sampled-tree", 1.0), ("sampled-chain", 1.5), ("greedy-tree", 2.0), ("greedy-chain", 1.0))]
        rows.append(row("sampled-tree", 9, 50.0, 20, 4096))                          # no chain partner: left out
        rows.append(row("sampled-native", 0, 1.0, 20, 4096))
        sampled, greedy = bench.compare(rows)
        self.assertEqual((sampled["sampling"], sampled["length"], sampled["prompts"]), ("sampled", 4096, 3))
        self.assertAlmostEqual(sampled["gain"], 50.0)
        self.assertAlmostEqual(greedy["gain"], -50.0)
        for value in (*sampled["interval"], *sampled["families"].values()):
            self.assertAlmostEqual(value, 50.0)
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()) as shown:
            bench.show(json.loads(json.dumps(rows)))
        self.assertIn("sampled   4096: tree", shown.getvalue())
        self.assertIn("native    4096: chain 50.0 ms x 5.00", shown.getvalue())


class ScheduleTests(unittest.TestCase):
    def test_routes_alternate_and_each_prompt_runs_on_every_route(self):
        families = ["code"] * 5 + ["math"] * 5 + ["chat"] * 5
        chosen = bench.choose(families, 2, seed=1)
        self.assertEqual(sorted(families[index] for index in chosen), ["chat"] * 2 + ["code"] * 2 + ["math"] * 2)
        self.assertEqual(chosen, bench.choose(families, 2, seed=1))
        order = bench.schedule(chosen, bench.PAIRS, seed=0)
        self.assertEqual(len(set(order)), 6 * 4)
        first = [order[turn * 4][1] for turn in range(6)]
        self.assertEqual(first, ["sampled-chain", "sampled-tree"] * 3)
        with self.assertRaises(SystemExit):
            bench.choose(families, 6, seed=0)

    def test_the_chain_modes_use_what_the_round_policy_refuses(self):
        self.assertGreater(bench.MODES["sampled-chain"][0]["min_p"], 0)
        self.assertEqual(bench.MODES["greedy-chain"], ({"temperature": 0}, {"return_logprob": True}))
        for mode in ("sampled-tree", "sampled-native", "greedy-tree"):
            self.assertNotIn("min_p", bench.MODES[mode][0])
            self.assertEqual(bench.MODES[mode][1], {})


    def test_the_server_settings_do_not_depend_on_the_launch_defaults(self):
        common = ["run", "--out", "o", "--prompts", "p", "--families", "f"]
        for flags, expected in (([], {"AX_TREE_SAMPLING": "1", "AX_TREE_MAX_CONTEXT": "0"}), (["--defaults"], {}),
                                (["--native"], {"AX_TREE_SAMPLING": "0", "AX_TREE_MAX_CONTEXT": "0"})):
            with self.subTest(flags=flags):
                self.assertEqual(bench.server_env(bench.parse_args(common + flags)), expected)


class RequestTests(unittest.TestCase):
    def events(self, *metas):
        lines = [b"data: " + json.dumps({"meta_info": meta}).encode() + b"\n" for meta in metas] + [b"data: [DONE]\n"]
        return patch.object(bench.urllib.request, "urlopen", return_value=contextlib.nullcontext(lines))

    def test_the_first_event_is_kept_apart(self):
        with self.events({"completion_tokens": 0}, {"completion_tokens": 3, "spec_verify_ct": 1, "cached_tokens": 5},
                         {"completion_tokens": 64, "spec_verify_ct": 12, "cached_tokens": 5}):
            result = bench.ask("http://server", [1] * 8, "greedy-tree", 64, "r")
        self.assertEqual([result[key] for key in ("prompt", "cached", "first_tokens", "verifications", "first_verifications")],
                         [8, 5, 3, 12, 1])

    def test_a_short_answer_or_a_cache_miss_stops_the_run(self):
        with self.events({"completion_tokens": 10, "spec_verify_ct": 2}), self.assertRaisesRegex(RuntimeError, "got 10"):
            bench.ask("http://server", [1], "greedy-tree", 64, "r")
        missed = {"cached": 10, "prompt": 110}
        with patch.object(bench.agent, "flush"), patch.object(bench.agent, "generate"), \
                patch.object(bench, "ask", return_value=missed), self.assertRaisesRegex(RuntimeError, "came from the cache"):
            bench.run_length("http://server", lambda text: [0], [1] * 100, [[2]], ["code"], [(0, "greedy-tree")], 64)


if __name__ == "__main__":
    unittest.main()
