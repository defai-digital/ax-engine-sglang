"""CPU checks for the two sustained Thor workloads."""
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[2] / "benchmarks/sglang"
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    import bench_tree_core as core
    import bench_thor_sustained as bench


class SustainedTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.qwen4 = self.folder / "holdout.json"
        self.out = self.folder / "out.json"
        prompts = [[i] for i in range(32)]
        self.qwen4.write_text(json.dumps(prompts))
        self.enterContext(patch.dict(bench.WORKLOADS, holdout=sha256(self.qwen4.read_bytes()).hexdigest()))
        self.enterContext(patch("sys.stdout", io.StringIO()))
        self.enterContext(patch("sys.stderr", io.StringIO()))
        self.info = dict(max_running_requests=4, random_seed=42, disable_radix_cache=True,
                         speculative_algorithm="DFLASH", admin_api_key="private")
        self.enterContext(patch.object(bench, "urlopen", side_effect=lambda *a, **kw:
                                       io.BytesIO(json.dumps(self.info).encode())))
        self.args = ["--qwen4", str(self.qwen4), "--passes", "2", str(self.out)]

    def test_record_resolved_prefill_sizes_only(self):
        info = dict(cuda_graph_bs_prefill=[32, 64], cuda_graph_config={
            "prefill": {"bs": [2, 4, 8, 16, 32, 64], "path": "private"}, "decode": {"bs": [1, 8]}})
        settings = bench.server_settings(info)
        self.assertEqual(settings["prefill_graph_sizes"], [2, 4, 8, 16, 32, 64])
        self.assertNotIn("private", json.dumps(settings))
        info["cuda_graph_config"]["prefill"]["bs"] = []
        self.assertEqual(bench.server_settings(info)["prefill_graph_sizes"], [])
        del info["cuda_graph_config"]
        self.assertEqual(bench.server_settings(info)["prefill_graph_sizes"], [32, 64])

    def test_fixed_workloads(self):
        self.assertEqual(bench.inputs(self.qwen4, None), [[i] for i in range(8, 32)])
        self.qwen4.write_text("[[999]]")
        with self.assertRaises(ValueError):
            bench.inputs(self.qwen4, None)
        labels = [name for name in ("code", "math", "chat") for _ in range(60)]
        (self.folder / "release-prompts.ids.json").write_text(json.dumps([[i] for i in range(180)]))
        (self.folder / "release-prompts.meta.json").write_text(json.dumps(dict(families=labels)))
        ids = bench.inputs(None, self.folder)
        self.assertEqual(len(ids), 72)
        self.assertEqual(ids[:3], [[32], [92], [152]])
        self.assertEqual(ids[-3:], [[55], [115], [175]])

    def test_live_changes_and_sentinels(self):
        for changed, strict, expected in [(None, True, True), ("live", False, True),
                                          ("live", True, False), ("counts", True, True), ("after", False, False)]:
            calls = []

            def stream(base, prompt, length, cached, *, speculative, group_start):
                self.assertTrue(speculative)
                self.assertEqual(cached, 0)
                value = prompt[0]
                calls.append((length, value))
                if value == 18 and ((changed == "live" and length == 128)
                                    or (changed == "after" and length == 64)):
                    value += calls.count((length, value)) - 1
                count = length // 4
                if changed == "counts" and length == 128 and calls.count((length, value)) == 2:
                    count += {18: -1, 30: 1}.get(value, 0)
                return dict(output_ids=[value] * length, start_s=.001, first_chunk_tokens=1,
                            wall_s=.03, ttft_s=.01, spec_verify_ct=count)

            with self.subTest(changed=changed, strict=strict), patch.object(core, "stream", side_effect=stream):
                args = self.args + (["--require-exact"] if strict else [])
                if expected:
                    bench.main(args)
                else:
                    with self.assertRaises(SystemExit) as error:
                        bench.main(args)
                    self.assertEqual(error.exception.code, 1)
                result = json.loads(self.out.read_text())
                self.assertEqual(result["passed"], expected)
                self.assertNotIn("private", self.out.read_text())
                self.assertEqual(len(calls), 4 + 12 + 2 * 24 + 12)
                self.assertEqual(result["sentinel_matches"], 11 if changed == "after" else 12)
                self.assertEqual(result["passes"][1]["changed_indices"], [10] if changed == "live" else [])
                self.assertEqual(result["passes"][0]["ttft_p95_ms"], 10)
                self.assertEqual(result["passes"][0]["tokens"], 24 * 128)
                first, second = result["passes"]
                self.assertEqual(first["verification_counts"], [32] * 24)
                self.assertEqual(first["verifications"], second["verifications"])
                counts = [32] * 24
                if changed == "counts":
                    counts[10], counts[22] = 31, 33
                self.assertEqual(second["verification_counts"], counts)
                self.out.unlink()

    def test_per_request_times_remain_in_prompt_order(self):
        refilled = Event()
        completed = []

        def stream(base, prompt, length, cached, *, speculative, group_start):
            index = prompt[0] - 8
            self.assertIsNotNone(group_start)
            if length == 128:
                # Hold the first of four clients until a later request has
                # used a freed slot. Do not depend on scheduler timing.
                if index == 0:
                    self.assertTrue(refilled.wait(timeout=5))
                completed.append(index)
                if index == 4:
                    refilled.set()
            return dict(output_ids=[index] * length, spec_verify_ct=index + 1,
                        start_s=(index % 3) / 100, first_chunk_tokens=index % 2 + 1,
                        ttft_s=(24 - index) / 1000, wall_s=(25 + index % 5) / 1000)

        with patch.object(core, "stream", side_effect=stream):
            bench.main(self.args)
        self.assertLess(completed.index(4), completed.index(0))
        runs = json.loads(self.out.read_text())["passes"]
        self.assertEqual(len(runs), 2)
        for run in runs:
            self.assertEqual(run["verification_counts"], list(range(1, 25)))
            self.assertEqual(run["request_start_s"], [(i % 3) / 100 for i in range(24)])
            self.assertEqual(run["first_chunk_tokens"], [i % 2 + 1 for i in range(24)])
            self.assertEqual(run["request_ttft_s"], [(24 - i) / 1000 for i in range(24)])
            self.assertEqual(run["request_wall_s"], [(25 + i % 5) / 1000 for i in range(24)])
            self.assertEqual(run["ttft_p50_ms"], 12)
            self.assertEqual(run["ttft_p95_ms"], 23)
            self.assertEqual(run["latency_p95_ms"], 29)

    def test_server_validation_and_partial_progress(self):
        for key, bad in (("speculative_algorithm", None), ("max_running_requests", 2),
                         ("random_seed", 13), ("disable_radix_cache", False)):
            with patch.dict(self.info, {key: bad}), self.assertRaises(SystemExit):
                bench.main(self.args)
        self.assertFalse(self.out.exists())
        row = dict(output_ids=[1] * 128, start_s=.0, first_chunk_tokens=1, wall_s=.04, ttft_s=.01, spec_verify_ct=12)
        answer = dict(requests=[row] * 24, wall_s=1., tok_s=3072., output_tokens=3072)
        serial = dict(requests=[row] * 12)
        with patch.object(bench, "measure_ids", side_effect=[{}, serial, answer, TimeoutError()]):
            with self.assertRaises(TimeoutError):
                bench.main(self.args)
        partial = json.loads(self.out.read_text())
        self.assertNotIn("passed", partial)
        self.assertEqual(len(partial["passes"]), 1)
        with self.assertRaises(SystemExit):
            bench.main(self.args)
        self.assertEqual(partial, json.loads(self.out.read_text()))
