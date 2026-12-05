"""CPU tests for routed expert receipts and the benchmark-only MoE route."""

from pathlib import Path
import os
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/sglang"))
from probe_qwen4_moe_backend import MoEBench, TrialError, routing_layer, summarize_routing, validate_comparison


class Qwen4MoEProbeTests(unittest.TestCase):
    def test_expert_histogram_keeps_assignments_and_expert_load_distinct(self):
        tokens = [list(range(i, i+8)) for i in (0, 4, 8, 12)]
        self.assertEqual(routing_layer(tokens), dict(assignments=32, experts=20, max_rows_per_expert=2,
                                                    singleton_experts=8, slots_if_each_expert_padded_to_8=160))
        data = summarize_routing([dict(forward_mode=2), dict(forward_mode=5, input_ids=[1]*4,
                                 topk_ids_of_layer=[tokens]*40)], 5)
        self.assertEqual(list(data), ["4"])
        self.assertEqual(data["4"]["layer_windows"], 40)
        self.assertEqual(data["4"]["hypothetical_padding_ratio"], 5)

    def test_rejects_missing_taps_or_wrong_backend(self):
        with self.assertRaisesRegex(ValueError, "expert IDs"):
            routing_layer([[-1]*8])
        with self.assertRaisesRegex(ValueError, "no target-verify"):
            summarize_routing([], 5)
        a = dict(moe_runner_backend="auto", speculative_dflash_block_size=4)
        b = dict(a, moe_runner_backend="flashinfer_cutlass")
        validate_comparison(a, b)
        with self.assertRaisesRegex(ValueError, "expected MoE backend"):
            validate_comparison(a, a)
        with self.assertRaisesRegex(ValueError, "beyond the MoE"):
            validate_comparison(a, dict(b, speculative_dflash_block_size=8))

    def test_recorder_admin_key_is_server_only(self):
        args = SimpleNamespace(profile="rtx5090", port=12345)
        bench = MoEBench(args, {}, "auto", record=True)
        self.assertEqual(MoEBench(args, {}, "auto").private_server_env(), {})
        key = bench.private_server_env()["QWEN4_MOE_ADMIN_KEY"]
        with patch("probe_qwen4_moe_backend.LOOPBACK.open") as opener:
            bench.endpoint("start")
        request = opener.call_args.args[0]
        self.assertEqual(request.get_header("Authorization"), f"Bearer {key}")
        self.assertEqual(request.full_url, "http://127.0.0.1:12345/start_expert_distribution_record")
        with self.assertRaisesRegex(TrialError, "MoE runner flag"):
            bench.verify_resolved({"moe_runner_backend": "flashinfer_cutlass"})

    def test_backend_and_recorder_are_benchmark_opt_in(self):
        route = Path(__file__).resolve().parents[2] / "benchmarks/sglang/run_qwen4_5090.sh"
        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / "python"
            stub.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
            stub.chmod(0o755)
            env = dict(os.environ, PYTHON=str(stub), TARGET="/target", DRAFT="/draft", QWEN4_BENCH_PROFILE="rtx5090",
                       QWEN4_MOE_BACKEND="flashinfer_cutlass", QWEN4_MOE_RECORD_DIR="/probe",
                       QWEN4_MOE_ADMIN_KEY="test-only")
            def launch(name):
                return subprocess.run(["bash", str(route), name], check=True, capture_output=True,
                                      text=True, env=env).stdout.splitlines()

            self.assertNotIn("--moe-runner-backend", launch("ax-defaults"))
            probe = launch("ax-moe")
            self.assertEqual(probe[probe.index("--moe-runner-backend")+1], "flashinfer_cutlass")
            self.assertEqual(probe[probe.index("--expert-distribution-recorder-mode")+1], "per_token")
            self.assertIn("--admin-api-key", probe)
            self.assertEqual(probe[probe.index("--host")+1], "127.0.0.1")
            self.assertNotIn("--speculative-dflash-block-size", probe)
            del env["QWEN4_MOE_ADMIN_KEY"]
            with self.assertRaises(subprocess.CalledProcessError):
                launch("ax-moe")
