"""Aggregation guardrails for public Thor results."""
import json
from pathlib import Path
import sys
import tempfile
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "sglang"))
from summarize_thor_refresh import paired_lanes, portable_interface_bytes, VERSIONS


class ThorSummaryTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def write_run(self, label, times, *, status="complete", prompt="digest"):
        run = self.root / label
        route = run / "stock-bf16"
        route.mkdir(parents=True)
        receipt = {
            "host": label, "versions": VERSIONS,
            "statuses": [{"lane": "stock-bf16", "status": status, "stage": status}],
        }
        (run / "run.json").write_text(json.dumps(receipt))
        (route / "workload.json").write_text(json.dumps({"prompt_sha256": prompt}))
        launch = {"argv": ["python", "-m", "sglang.launch_server"], "environment": {},
                  "expected_server_info": {"version": "1.0.0"}, "planned_passes": [1, 4, 4, 1]}
        (route / "launch.json").write_text(json.dumps(launch))
        (route / "server_info.json").write_text(json.dumps({"version": "1.0.0"}))
        (route / "passes.json").write_text(json.dumps([
            {"c": c, "wall_s": time, "requests": [{"tokens": 128}] * 24}
            for c, time in zip(launch["planned_passes"], times)
        ]))
        return run

    def test_averages_host_rates_instead_of_pooling_hosts(self):
        a = self.write_run("first", [50, 11, 9, 50])
        b = self.write_run("second", [90, 20, 20, 110])
        _, routes = paired_lanes([[a], [b]])
        rates = routes["stock-bf16"]["mean_output_tok_s_per_host"]
        self.assertAlmostEqual(rates["1"], (6144 / 100 + 6144 / 200) / 2)
        self.assertAlmostEqual(rates["4"], (6144 / 20 + 6144 / 40) / 2)

    def test_failed_lane_with_timing_has_no_mean(self):
        a = self.write_run("first", [50, 10, 10, 50])
        b = self.write_run("second", [50, 10, 10, 50], status="failed")
        _, routes = paired_lanes([[a], [b]])
        self.assertIsNone(routes["stock-bf16"]["mean_output_tok_s_per_host"])

    def test_unmatched_workload_is_rejected(self):
        a = self.write_run("first", [50, 10, 10, 50])
        b = self.write_run("second", [50, 10, 10, 50], prompt="different")
        with self.assertRaisesRegex(ValueError, "unmatched workload"):
            paired_lanes([[a], [b]])

    def test_discontinuous_tx_counter_not_published_as_traffic(self):
        raw = {"interface": "mgbe0_0", "interface_bytes": [
            {"mgbe0_0": {"rx": 3_700_000, "tx": 22_896_592_930_380}},
            {"mgbe0_0": {"rx": 125_833_365, "tx": 4_300_000}},
        ]}
        a, b = portable_interface_bytes(raw)
        self.assertIsNone(a["mgbe0_0"]["tx"])
        self.assertEqual(a["mgbe0_0"]["rx"], 3_700_000)
        self.assertEqual(b["mgbe0_0"]["tx"], 4_300_000)
        self.assertEqual(raw["interface_bytes"][0]["mgbe0_0"]["tx"], 22_896_592_930_380)


if __name__ == "__main__":
    unittest.main()
