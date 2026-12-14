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
            self.assertEqual(point["reference"]["p95_s"], 5 if fixed else 6)
            self.assertEqual(point["candidate"]["tokens_per_verify"], 2)
            self.assertEqual(point["exact"], 4)
            self.assertEqual(point["changed_verify_counts"], 0)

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
