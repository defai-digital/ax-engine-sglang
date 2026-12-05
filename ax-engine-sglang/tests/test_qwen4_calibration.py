"""CPU checks for cross-run A/A receipt validation and reporting."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/sglang"))
from summarize_qwen4_calibration import summarize
from test_qwen4_optuna import receipt, server_info
from tune_qwen4_optuna import BASELINE, SEED, prompt_hash, resolve_server


def write(path, value):
    path.write_text(json.dumps(value))


def make_pair(root, second_rate, manifest_change=None, route="ax-defaults"):
    root.mkdir()
    prompts = [[i] for i in range(32)]
    digest = prompt_hash(prompts)
    write(root / "screen-prompts.json", prompts)
    manifest = dict(arguments={"calibrate": True, "profile": "rtx5090"},
                    config_sha256={"target": "a", "draft": "b"},
                    gpu={"uuid": "GPU-test", "name": "NVIDIA GeForce RTX 5090"},
                    python="test", repo_revision="test", sampling_seed=SEED,
                    screen_prompt_sha256=digest, worktree_dirty=False)
    write(root / "manifest.json", dict(manifest, **(manifest_change or {})))
    schedule = [1, 4, 4, 1]
    for name, rate, launch_route in (("reference", 600, "ax-defaults"), ("candidate", second_rate, route)):
        lane = root / "calibration" / name
        lane.mkdir(parents=True)
        write(lane / "launch.json", dict(argv=["launcher", launch_route], concurrency=schedule,
              environment=dict(AX_QSA_SHORT_CONTEXT="0", QWEN4_BENCH_PROFILE="rtx5090",
                               TARGET="/target", DRAFT="/draft", CUDA_VISIBLE_DEVICES="GPU-test")))
        write(lane / "resolved.json", resolve_server(server_info(BASELINE, 4, 1792), BASELINE,
                                                     4, 1792, Path("/target"), Path("/draft")))
        requests = receipt(schedule, rate)
        for row in requests:
            row["prompt_sha256"] = digest
        write(lane / "passes.json", requests)
        write(lane / "accept-length.json", [2.5])
        (lane / "server.log").write_text("Prefill batch, #new-token: 200, x, cuda graph: True\n")


class Qwen4CalibrationTests(unittest.TestCase):
    def test_aggregates_matching_calibrations_without_a_win_flag(self):
        with tempfile.TemporaryDirectory() as temp:
            a, b = (Path(temp) / name for name in ("a", "b"))
            make_pair(a, 660)
            make_pair(b, 570)
            report = summarize([a, b])
            self.assertEqual(report["runs"], 4)
            self.assertEqual(report["observed_by_clients"]["4"]["launch_rate_range"], [570, 660])
            self.assertEqual(report["observed_by_clients"]["1"]["paired_exact"], 96)
            self.assertEqual(report["observed_by_clients"]["4"]["within_launch_exact"], 96)
            self.assertNotIn("qualified", report)
            pair = report["pairs"][0]
            self.assertNotIn("qualified", pair)
            self.assertNotIn("ttft_ok", pair["by_clients"]["4"])
            self.assertEqual(pair["launches"]["reference"]["prefill_batches"]["129-256"]["graph"], 1)

    def test_rejects_wrong_provenance_and_non_default_route(self):
        with tempfile.TemporaryDirectory() as temp:
            a, b, c = (Path(temp) / name for name in ("a", "b", "c"))
            make_pair(a, 600)
            make_pair(b, 600, manifest_change={"gpu": {"uuid": "GPU-other"}})
            make_pair(c, 600, route="ax-tune")
            with self.assertRaisesRegex(ValueError, "provenance differs"):
                summarize([a, b])
            with self.assertRaisesRegex(ValueError, "serving route"):
                summarize([c])
            with self.assertRaisesRegex(ValueError, "distinct"):
                summarize([a, a])

    def test_rejects_changed_resolved_settings(self):
        with tempfile.TemporaryDirectory() as temp:
            a = Path(temp) / "a"
            make_pair(a, 600)
            path = a / "calibration" / "candidate" / "resolved.json"
            expected = json.loads(path.read_text())
            for field, value in (("moe_runner_backend", "marlin"), ("version", "other")):
                changed = deepcopy(expected)
                changed[field] = value
                write(path, changed)
                with self.assertRaisesRegex(ValueError, "settings differ"):
                    summarize([a])

    def test_rejects_mislabeled_gpu_or_seed_in_one_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            a, b = (Path(temp) / name for name in ("a", "b"))
            make_pair(a, 600, manifest_change={"sampling_seed": 123})
            make_pair(b, 600, manifest_change={"gpu": {"uuid": "GPU-other", "name": "RTX 4090"}})
            with self.assertRaisesRegex(ValueError, "sampling seed differs"):
                summarize([a])
            with self.assertRaisesRegex(ValueError, "GPU name does not match"):
                summarize([b])

    def test_rejects_launch_gpu_that_does_not_match_the_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            pair = Path(temp) / "pair"
            make_pair(pair, 600)
            file = pair / "calibration" / "candidate" / "launch.json"
            original = json.loads(file.read_text())
            for gpu in ("GPU-other", None):
                with self.subTest(gpu=gpu):
                    launch = deepcopy(original)
                    launch["environment"]["CUDA_VISIBLE_DEVICES"] = gpu
                    write(file, launch)
                    with self.assertRaisesRegex(ValueError, "launch GPU UUID does not match"):
                        summarize([pair])
