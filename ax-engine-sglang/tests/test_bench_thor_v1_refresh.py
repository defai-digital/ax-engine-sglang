"""CPU checks for the single-host Thor release rerun."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "sglang"))
import bench_thor_v1_refresh as bench


class ThorRefreshTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.args = SimpleNamespace(
            tendem_target=self.root / "27b", tendem_bf=self.root / "bf", tendem_nv=self.root / "nv",
            qwen4_target=self.root / "qwen4", qwen4_draft=self.root / "draft",
            port=31579, passes=1, out=self.root,
        )

    def test_lanes_pin_same_release_and_matched_settings(self):
        stock, stock_env, stock_expected = bench.launch_config(self.args, "stock-bf16")
        ax, ax_env, ax_expected = bench.launch_config(self.args, "ax-bf16")
        nv, _, _ = bench.launch_config(self.args, "ax-nvfp4")
        for flag in ("--attention-backend", "--fp4-gemm-backend", "--speculative-num-draft-tokens"):
            self.assertEqual(stock[stock.index(flag) + 1], ax[ax.index(flag) + 1])
        self.assertEqual(nv[nv.index("--speculative-draft-model-path") + 1], str(self.args.tendem_nv.resolve()))
        self.assertEqual(stock_env, {"SGLANG_PLUGINS": "none"})
        self.assertEqual(ax_env["SGLANG_PLUGINS"], "ax-engine")
        self.assertEqual(ax_env["AX_LATTICE"], "1")
        self.assertEqual(ax_env["AX_BTREE"], "4")
        self.assertEqual(ax_env["FC1_DRAFT_BLOCK"], "16")
        self.assertEqual(ax_expected["speculative_num_draft_tokens"], 32)
        self.assertEqual(stock_expected["fp4_gemm_runner_backend"], "flashinfer_cutlass")
        self.assertEqual(stock_expected["version"], ax_expected["version"])
        self.assertEqual((stock_expected["speculative_algorithm"], ax_expected["speculative_algorithm"]),
                         ("DFLASH", "FC1_DFLASH_TREE"))
        native, native_env, native_expected = bench.launch_config(self.args, "qwen4-native")
        nonatomic, nonatomic_env, nonatomic_expected = bench.launch_config(self.args, "qwen4-nonatomic")
        self.assertEqual(native, nonatomic)
        self.assertEqual(native_expected, nonatomic_expected)
        self.assertEqual(native_env, {**nonatomic_env, "AX_QWEN4_STABLE_HC": "0"})
        self.assertEqual(nonatomic_env["AX_QWEN4_STABLE_HC"], "1")

    def test_server_rejects_wrong_release_or_graph_plan(self):
        _, _, expected = bench.launch_config(self.args, "qwen4-stock")
        info = dict(expected, cuda_graph_config={
            "prefill": {"backend": "breakable", "bs": [32, 64, 128, 256]},
            "decode": {"backend": "full", "bs": [1, 2, 3, 4]},
        })
        bench.validate_server(info, expected, qwen4=True)
        with self.assertRaisesRegex(RuntimeError, "version"):
            bench.validate_server(dict(info, version="0.5.23"), expected, qwen4=True)
        info["cuda_graph_config"]["prefill"]["bs"].append(512)
        with self.assertRaisesRegex(RuntimeError, "cuda_graph_config.prefill"):
            bench.validate_server(info, expected, qwen4=True)

    def test_partial_pass_receipt_survives_client_failure(self):
        return_value = {"c": 1, "wall_s": 1.0, "tok_s": 128.0,
                        "requests": [{"tokens": 128, "text_sha256": "hash"}]}
        workload = {"warm_indices": [0], "timed_indices": [1], "prompt_sha256": "hash"}
        with patch.object(bench, "measure", side_effect=[None, None, return_value, RuntimeError("failed")]), \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "failed"):
            bench.measure_lane(self.root, self.args, False, [[1], [2]], workload)
        receipt = json.loads((self.root / "passes.json").read_text())
        self.assertEqual([(row["pass_number"], row["c"], row["max_tokens"]) for row in receipt], [(1, 1, 128)])

    def test_run_attempts_lanes_in_requested_order_and_records_errors(self):
        out = self.root / "run"
        argv = ["--out", str(out), "--lanes", "stock-nvfp4", "ax-bf16",
                "--tendem-nv", "nv", "--tendem-bf", "bf", "--tendem-target", "target",
                "--tendem-receipts", "receipts"]
        with patch.object(bench, "installed_versions", return_value=bench.VERSIONS), \
                patch.object(bench, "load_workload", side_effect=ValueError("mock incompatible checkpoint")), \
                patch.object(bench, "install_opener"), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(bench.main(argv), 1)
        run = json.loads((out / "run.json").read_text())
        self.assertEqual(run["status"], "lane_failures")
        self.assertEqual([status["lane"] for status in run["statuses"]], ["stock-nvfp4", "ax-bf16"])
        self.assertTrue(all(status["error"].endswith("mock incompatible checkpoint") for status in run["statuses"]))
        for lane in run["lanes"]:
            self.assertTrue((out / lane / "launch.json").is_file())
            self.assertTrue((out / lane / "status.json").is_file())


if __name__ == "__main__":
    unittest.main()
