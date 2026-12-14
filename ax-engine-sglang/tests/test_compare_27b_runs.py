import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[2] / "benchmarks/sglang/compare_27b_runs.py"
spec = importlib.util.spec_from_file_location("compare_27b_runs", SCRIPT)
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)
with patch.object(sys, "path", [str(SCRIPT.parent), *sys.path]):
    import compare_27b_restarts as restarts


class PairedRuns(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.base, self.new = root / "base", root / "new"
        self.base.mkdir()
        self.new.mkdir()

    def save(self, folder, *, fixed=False, legacy=False, times=(4, 6), **overrides):
        launch = dict(prompt_sha256="a" * 64, command=["serve"], flags={"AX_FAST": "1"})
        launch.update(overrides)
        if not legacy:
            launch["fixed_groups"] = fixed
        (folder / "launch.json").write_text(json.dumps(launch))
        passes = []
        for wall in times:
            rows = [dict(wall_s=wall - (1 if fixed else i), spec_verify_ct=1, output_ids=[i, 2])
                    for i in range(2)]
            result = dict(concurrency=2, wall_s=wall, output_tokens=4, rows=rows)
            result["median_batch_s" if fixed else "median_request_s"] = wall - (1 if fixed else .5)
            if not legacy:
                result["fixed_groups"] = fixed
            passes.append(result)
        (folder / "passes.json").write_text(json.dumps(passes))
        return passes

    def test_pooled_rate_and_latency_unit(self):
        for fixed in (True, False):
            self.save(self.base, fixed=fixed, legacy=True)
            self.save(self.new, fixed=fixed, times=(4, 4))
            summary = compare.compare_runs(self.base, self.new)
            self.assertEqual(summary["latency_unit"], "batch" if fixed else "request")
            point = summary["by_clients"][2]
            self.assertAlmostEqual(point["throughput_change_pct"], 25)
            self.assertEqual(point["reference"]["output_tok_s"], .8)
            self.assertEqual(point["reference"]["request_verifications_s"], .4)
            self.assertEqual(point["reference"]["p95_s"], 5 if fixed else 6)
            self.assertEqual(point["candidate"]["tokens_per_verify"], 2)
            self.assertEqual(point["exact"], 4)
            self.assertEqual(point["changed_verify_counts"], 0)

    def test_verifications_and_tokens_per_verification_can_offset(self):
        self.save(self.base)
        passes = self.save(self.new)
        for trial in passes:
            for row in trial["rows"]:
                row["spec_verify_ct"] = 2
        (self.new / "passes.json").write_text(json.dumps(passes))
        point = restarts.compare([("host", self.base, self.new)])["groups"]["C2"]
        changes = point["changes"]
        self.assertEqual(point["changed_verify_counts"], 4)
        self.assertAlmostEqual(changes["request_verifications_s"]["geomean_pct"], 100)
        self.assertAlmostEqual(changes["tokens_per_verify"]["geomean_pct"], -50)
        self.assertEqual(changes["output_tok_s"]["geomean_pct"], 0)

    def test_bootstrap_resamples_pairs_within_each_host(self):
        pairs = []
        for i in range(4):
            a, b = [self.base.parent / f"{i}{side}" for side in ("a", "b")]
            a.mkdir()
            b.mkdir()
            self.save(a, times=(8, 8))
            passes = self.save(b, times=(4, 4) if i < 2 else (16, 16))
            if i == 0:
                passes[0]["rows"][0]["output_ids"][0] = 3
                (b / "passes.json").write_text(json.dumps(passes))
            pairs.append((str(i // 2), a, b))
        result = restarts.compare(pairs)
        self.assertEqual(result["pairs_by_host"], {"0": 2, "1": 2})
        point = result["groups"]["C2"]
        rate = point["changes"]["output_tok_s"]
        # Each draw has two doublings on one host and two halvings on the other.
        self.assertEqual(rate["bootstrap_95_pct"], [0, 0])
        self.assertEqual(rate["geomean_pct"], 0)
        self.assertAlmostEqual(point["candidate"]["output_tok_s"], .4)
        self.assertEqual(point["exact"], 15)
        self.assertEqual(point["candidate"]["within_build"], dict(exact=7, requests=8))
        self.assertEqual(point["reference"]["within_build"], dict(exact=8, requests=8))

    def test_restart_checks_are_applied_across_pairs(self):
        self.save(self.base)
        self.save(self.new)
        pair = ("host", self.base, self.new)
        with self.assertRaisesRegex(ValueError, "reused launch"):
            restarts.compare([pair, pair])
        paths = [self.base.parent / side for side in ("a", "b")]
        for p in paths:
            p.mkdir()
            self.save(p, times=(4,))
        with self.assertRaisesRegex(ValueError, "across pairs"):
            restarts.compare([pair, ("host", *paths)])
        self.save(paths[0], fixed=True)
        with self.assertRaisesRegex(ValueError, "within a pair"):
            restarts.compare([("host", *paths)])

    def test_restart_comparison_keeps_stream_request_latencies_separate(self):
        for root in (self.base, self.new):
            self.streams(root, [[2, 8, 1], [2, 128, 2]])
        data = restarts.compare([("host", self.base, self.new)], mode="stream")
        self.assertEqual(data["resamples"], 0)
        self.assertEqual(data["groups"]["C2"]["latency_unit"], "batch")
        point = data["groups"]["stream_C2_tokens128_requests4"]
        self.assertEqual(point["latency_unit"], "request")
        self.assertEqual(point["exact"], 4)
        self.assertEqual(point["changes"]["median_ttft_s"]["geomean_pct"], 0)
        self.assertIsNone(point["candidate"]["request_verifications_s"])
        self.assertNotIn("request_verifications_s", point["changes"])
        self.assertNotIn("bootstrap_95_pct", point["changes"]["output_tok_s"])

    def test_report_first_difference_and_optional_gate(self):
        self.save(self.base)
        passes = self.save(self.new)
        passes[1]["rows"][0].update(output_ids=[0, 3], spec_verify_ct=2)
        (self.new / "passes.json").write_text(json.dumps(passes))
        output = io.StringIO()
        with patch.object(sys, "argv", ["compare", str(self.base), str(self.new), "--require-exact"]), \
                contextlib.redirect_stdout(output), self.assertRaisesRegex(SystemExit, "output token"):
            compare.main()
        point = json.loads(output.getvalue())["by_clients"]["2"]
        self.assertEqual(point["exact"], 3)
        self.assertEqual(point["differences"], [{"pass": 1, "row": 0, "first_token": 1}])
        self.assertEqual(point["changed_verify_counts"], 1)
        self.assertEqual(point["reference"]["repeat_vs_first"], [{"requests": 2, "exact": 2}])
        self.assertEqual(point["candidate"]["repeat_vs_first"], [{"requests": 2, "exact": 1}])

    def streams(self, folder, schedule):
        self.save(folder, fixed=True, stream_probes=schedule)
        probes = []
        for c, length, repeat in schedule:
            rows = [dict(index=i, tokens=length, output_ids=[i] * length, ttft_s=.1 + .2 * i, seconds=.5)
                    for i in [0, 1] * repeat]
            probes.append(dict(c=c, max_tokens=length, prompt_sha256="a" * 64, seed=None, requests=rows, wall_s=2))
        (folder / "stream-probes.json").write_text(json.dumps(probes))
        return probes

    def test_streams_separate_lengths_repeats_and_group_latency(self):
        plan = [[2, 8, 1], [2, 128, 1], [2, 8, 2], [2, 8, 1]]
        self.streams(self.base, plan)
        passes = self.streams(self.new, plan)
        passes[-1]["requests"][1]["output_ids"][7] = 5
        (self.new / "stream-probes.json").write_text(json.dumps(passes))
        output = io.StringIO()
        argv = ["compare", str(self.base), str(self.new), "--require-exact", "--stream"]
        with patch.object(sys, "argv", argv), contextlib.redirect_stdout(output), \
                self.assertRaisesRegex(SystemExit, "output token"):
            compare.main()
        data = json.loads(output.getvalue())
        self.assertEqual(data["latency_unit"], "batch")
        short, long, repeated = data["stream"]
        self.assertEqual(short["differences"], [{"pass": 3, "row": 1, "first_token": 7}])
        self.assertEqual(short["candidate"]["repeat_vs_first"], [{"requests": 2, "exact": 1}])
        self.assertAlmostEqual(short["candidate"]["median_ttft_s"], .2)
        self.assertAlmostEqual(short["candidate"]["p95_ttft_s"], .3)
        self.assertEqual(short["candidate"]["output_tok_s"], 8)
        self.assertEqual(long["exact"], 2)
        self.assertEqual(repeated["exact"], 4)

    def test_streams_reject_incomplete_or_reordered_results(self):
        plan = [[1, 2, 1], [2, 3, 1]]
        self.streams(self.base, plan)
        for change in (lambda p: p.pop(), lambda p: p.reverse(), lambda p: p[0].update(seed=42),
                       lambda p: p[0].update(prompt_sha256="b" * 64), lambda p: p[0]["requests"].reverse(),
                       lambda p: p[0]["requests"][0].update(output_ids=[False, 1]),
                       lambda p: p[0]["requests"][0].update(ttft_s=.7)):
            passes = self.streams(self.new, plan)
            change(passes)
            (self.new / "stream-probes.json").write_text(json.dumps(passes))
            with self.assertRaises(ValueError):
                compare.compare_runs(self.base, self.new, stream=True)
        self.streams(self.new, plan[::-1])
        with self.assertRaisesRegex(ValueError, "mismatched streaming"):
            compare.compare_runs(self.base, self.new, stream=True)

    def test_different_workloads_are_not_pooled(self):
        self.save(self.base)
        for change in ({"fixed": True}, {"prompt_sha256": "b" * 64}, {"command": ["other"]},
                       {"flags": {}}, {"times": (4,)}):
            self.save(self.new, **change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare.compare_runs(self.base, self.new)

    def test_invalid_pass_or_inconsistent_fixed_batch(self):
        self.save(self.base, fixed=True)
        for field, value in (("output_ids", [0]), ("spec_verify_ct", 0), ("wall_s", 1), ("wall_s", -1)):
            passes = self.save(self.new, fixed=True)
            passes[0]["rows"][0][field] = value
            (self.new / "passes.json").write_text(json.dumps(passes))
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                compare.compare_runs(self.base, self.new)


if __name__ == "__main__":
    unittest.main()
