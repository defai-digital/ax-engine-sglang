"""CPU checks for the fixed-output NVFP4 benchmark and its comparison tools."""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("bench_27b_nvfp4", ROOT / "benchmarks/sglang/bench_27b_nvfp4.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
mixed_spec = importlib.util.spec_from_file_location("ab_adaptive_width", ROOT / "benchmarks/sglang/ab_adaptive_width.py")
mixed = importlib.util.module_from_spec(mixed_spec)
mixed_spec.loader.exec_module(mixed)
vocab_spec = importlib.util.spec_from_file_location(
    "ab_dflash_draft_vocab", ROOT / "benchmarks/sglang/ab_dflash_draft_vocab.py",
)
vocab = importlib.util.module_from_spec(vocab_spec)
vocab_spec.loader.exec_module(vocab)

# Lengths of the published parity prompts.
PROMPTS = [[0] * length for length in (2266, 44, 35, 27, 27, 26, 26, 24, 24, 23)]


class ArgumentTests(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.prompts = directory / "ids.json"
        self.prompts.write_text(json.dumps(PROMPTS))
        self.enterContext(patch.object(bench, "PROMPT_SHA256", hashlib.sha256(self.prompts.read_bytes()).hexdigest()))
        self.lanes = []
        self.enterContext(patch.object(bench, "run_lane", self.run_lane))
        self.base = ["bench", "--target", "t", "--draft", "d", "--input-ids", str(self.prompts),
                     "--out", str(directory / "out"), "--lanes", "ar"]

    def run_lane(self, args, lane, prompts):
        self.lanes.append(args)
        return [{"concurrency": 1, "rows": [{"output_ids": [1]} for _ in prompts]}]

    def run_main(self, *extra):
        error = io.StringIO()
        with patch.object(sys, "argv", [*self.base, *extra]), contextlib.redirect_stderr(error), \
                contextlib.redirect_stdout(io.StringIO()):
            try:
                bench.main()
            except SystemExit as stopped:
                return stopped.code, error.getvalue()
        return 0, error.getvalue()

    def test_defaults_keep_the_published_passes(self):
        self.assertEqual(self.run_main()[0], 0)
        args = self.lanes[0]
        self.assertEqual((args.concurrent_passes, args.output_tokens, args.kv_tokens), ([(2, 4), (2, 4)], 128, 4096))
        self.assertFalse(args.fixed_groups)
        self.assertEqual(args.stream_probe, [])

    def test_auto_leaves_attention_to_the_tree_launch_defaults(self):
        self.base[-1] = "tree32"
        self.assertEqual(self.run_main("--attention-backend", "auto")[0], 0)
        command, _, _ = bench.launch_config(self.lanes[0], "tree32")
        self.assertNotIn("--attention-backend", command)

    def test_prefill_size_reaches_all_throughput_lanes(self):
        for expected, options in (("512", ()), ("2048", ("--chunked-prefill-size", "2048")),
                                  ("-1", ("--chunked-prefill-size", "-1"))):
            self.assertEqual(self.run_main(*options)[0], 0)
            for lane in ("ar", "stock8", "replay8", "tree32"):
                command, _, _ = bench.launch_config(self.lanes[-1], lane)
                self.assertEqual(command.count("--chunked-prefill-size"), 1)
                self.assertEqual(command[command.index("--chunked-prefill-size") + 1], expected)

    def test_invalid_chunk_and_parity_overrides_are_rejected_before_launch(self):
        for option in (("0",), ("-2",), ("512", "--verify-parity"), ("512", "--ax-draft-parity"),
                       ("512", "--verified-profile")):
            code, message = self.run_main("--chunked-prefill-size", *option)
            self.assertEqual(code, 2)
            self.assertIn("error: --chunked-prefill-size", message)
        self.assertFalse(self.lanes)

    def test_stream_probe_counts_and_capacity(self):
        for clients, tokens, repeat in ((0, 8, 1), (3, 8, 1), (1, 0, 1), (1, 8, 0), (1, 2048, 1), (2, 1024, 1)):
            with self.subTest(clients=clients, tokens=tokens, repeat=repeat):
                code, message = self.run_main("--stream-probe", str(clients), str(tokens), str(repeat))
                self.assertEqual(code, 2)
                self.assertIn("--stream-probe", message)
        self.assertFalse(self.lanes)
        self.assertEqual(self.run_main("--stream-probe", "1", "8", "2", "--stream-probe", "2", "128", "4")[0], 0)
        self.assertEqual(self.lanes[0].stream_probe, [[1, 8, 2], [2, 128, 4]])

    def test_fixed_groups_preserve_tree_speed_settings_and_require_full_batches(self):
        self.base[-1] = "tree32"
        common = ("--slots", "8", "--kv-tokens", "8192", "--concurrency", "2", "4", "8")
        self.assertEqual(self.run_main(*common)[0], 0)
        expected = bench.launch_config(self.lanes[-1], "tree32")
        self.assertEqual(self.run_main(*common, "--fixed-groups")[0], 0)
        self.assertTrue(self.lanes[-1].fixed_groups)
        self.assertEqual(bench.launch_config(self.lanes[-1], "tree32"), expected)
        self.assertIn("full fixed-size groups", self.run_main(*common, "--fixed-groups", "--repeat", "2")[1])
        self.assertIn("--repeat must be positive", self.run_main(*common, "--repeat", "0")[1])

    def test_backend_and_kv_dtype_options_reach_every_speed_lane(self):
        self.base[-1:] = ["ar", "stock8", "replay8", "tree32"]
        self.assertEqual(self.run_main(
            "--attention-backend", "fa3", "--fp4-gemm-backend", "marlin",
            "--kv-cache-dtype", "fp8_e4m3",
        )[0], 0)
        for args in self.lanes:
            for lane in ("ar", "stock8", "replay8", "tree32"):
                command, _, _ = bench.launch_config(args, lane)
                self.assertEqual(command[command.index("--attention-backend") + 1], "fa3")
                self.assertEqual(command[command.index("--fp4-gemm-backend") + 1], "marlin")
                self.assertEqual(command[command.index("--kv-cache-dtype") + 1], "fp8_e4m3")

    def test_stock4_uses_the_four_token_draft_block(self):
        self.base[-1:] = ["stock4"]
        self.assertEqual(self.run_main()[0], 0)
        command, flags, algorithm = bench.launch_config(self.lanes[0], "stock4")
        self.assertEqual(command[command.index("--speculative-num-draft-tokens") + 1], "4")
        self.assertEqual(algorithm, "DFLASH")
        self.assertEqual(flags["SGLANG_PLUGINS"], "none")

    def test_single_slot_is_supported(self):
        self.assertEqual(self.run_main("--slots", "1")[0], 0)
        self.assertEqual(self.lanes[0].concurrent_passes, [(1, 4), (1, 4)])

    def test_the_gate_run_needs_a_pool_for_every_concurrent_request(self):
        gate = ("--slots", "8", "--concurrency", "2", "8", "--repeat", "49", "--output-tokens", "1024")
        code, message = self.run_main(*gate)
        self.assertEqual(code, 2)
        self.assertIn("--kv-tokens must be at least 10667", message)   # 2,475 prompt tokens + 8 x 1,024
        self.assertEqual(self.run_main(*gate, "--kv-tokens", "10667")[0], 0)
        self.assertEqual(self.lanes[0].concurrent_passes, [(2, 49), (8, 49)])

    def test_the_context_covers_the_longest_prompt_and_its_output(self):
        code, message = self.run_main("--output-tokens", "2048", "--kv-tokens", "65536")
        self.assertEqual(code, 2)
        self.assertIn("--context-length must cover", message)
        self.assertEqual(self.run_main("--output-tokens", "2048", "--kv-tokens", "65536",
                                       "--context-length", "4314")[0], 0)

    def test_the_verified_profile_lanes_leave_the_settings_to_the_launcher(self):
        self.base[-1:] = ["ar", "tree16"]
        self.assertIn("refuses the tree route", self.run_main("--verified-profile")[1])
        self.base[-1:] = ["ar", "chain8"]
        self.assertEqual(self.run_main("--verified-profile")[0], 0)
        args = self.lanes[0]
        for lane, block, tree in (("ar", None, None), ("chain8", "8", "0")):
            command, flags, algorithm = bench.launch_config(args, lane)
            self.assertEqual({name: value for name, value in flags.items() if name.startswith(("AX_", "FC1_"))},
                             {"AX_QUALITY_PROFILE": "verified", **({"AX_TREE": tree} if tree else {})})
            self.assertFalse({"--chunked-prefill-size", "--disable-radix-cache", "--attention-backend"} & set(command))
            self.assertEqual(algorithm, None if lane == "ar" else "FC1_DFLASH_TREE")
            if block:
                self.assertEqual(command[command.index("--speculative-num-draft-tokens") + 1], block)
        self.assertIn("separate runs", self.run_main("--verified-profile", "--verify-parity")[1])

    def test_verified_profile_requires_serialized_ar_before_launch(self):
        self.base[-1:] = ["chain8"]
        code, error = self.run_main("--verified-profile")
        self.assertEqual(code, 2)
        self.assertIn("requires the ar lane as the serialized reference", error)
        self.assertEqual(self.lanes, [])

    def test_concurrency_stays_within_the_slots(self):
        self.assertIn("between 1 and --slots", self.run_main("--concurrency", "4")[1])

    def test_kv_graph_lane_changes_only_the_append_flag(self):
        self.base[-1:] = ["replay8", "replay8-kv-graph", "replay8-kv-direct", "replay8-plan-reuse"]
        self.assertEqual(self.run_main()[0], 0)
        args = self.lanes[0]
        control_cmd, control_env, control_algo = bench.launch_config(args, "replay8")
        self.assertEqual(control_env["AX_DFLASH_BENCH_ACTIVITY"], "1")
        for lane, flag in (("replay8-kv-graph", "AX_DFLASH_KV_GRAPH"),
                           ("replay8-kv-direct", "AX_DFLASH_KV_DIRECT"),
                           ("replay8-plan-reuse", "AX_DFLASH_PLAN_REUSE")):
            command, env, algo = bench.launch_config(args, lane)
            self.assertEqual((command, algo), (control_cmd, control_algo))
            self.assertEqual(env, {**control_env, flag: "1"})

    def test_other_prompt_files_are_refused(self):
        with patch.object(bench, "PROMPT_SHA256", "0" * 64):
            self.assertIn("published parity-expanded-ids.json", self.run_main()[1])

    def test_ax_draft_parity_runs_all_three_lanes_on_the_same_settings(self):
        self.base[-1:] = list(bench.AX_DRAFT_PARITY_LANES)
        with patch.object(bench, "PROMPT_SHA256", "0" * 64):
            self.assertEqual(self.run_main("--ax-draft-parity", "--ax-draft", "ax", "--eager-decode")[0], 0)
        for lane in bench.AX_DRAFT_PARITY_LANES:
            command, _, _ = bench.launch_config(self.lanes[0], lane)
            self.assertIn("--disable-overlap-schedule", command)
            self.assertIn("--disable-cuda-graph", command)
            self.assertEqual(command[command.index("--mamba-ssm-dtype") + 1], "float32")
            self.assertEqual(command[command.index("--kv-cache-dtype") + 1], "fp8_e4m3")
        self.assertEqual(self.run_main("--ax-draft-parity", "--ax-draft", "ax", "--ax-draft-rows", "2")[0], 0)
        for lane, width in (("replay8", "8"), ("axdraft8", "2")):
            command, _, _ = bench.launch_config(self.lanes[-1], lane)
            self.assertEqual(command[command.index("--speculative-num-draft-tokens") + 1], width)
        code, message = self.run_main("--ax-draft-parity", "--ax-draft", "ax", "--slots", "8",
                                      "--repeat", "1", "--kv-tokens", "8192")
        self.assertEqual(code, 2)
        self.assertIn("full fixed-size groups", message)


class HotpathPassTests(unittest.TestCase):
    def test_prefill_mismatch_stops_server_before_measurement(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(out=Path(directory), target=Path("target"), port=1234,
                                   chunked_prefill_size=2048)
            with patch.object(bench, "launch_config", return_value=([], {}, None)), \
                    patch.object(bench.subprocess, "Popen") as start, patch.object(bench, "stop_server") as stop, \
                    patch.object(bench, "wait_for_server", return_value={"chunked_prefill_size": 512}), \
                    patch.object(bench, "run_pass") as measure:
                with self.assertRaisesRegex(RuntimeError, "requested prefill chunk 2048"):
                    bench.run_lane(args, "ar", [[1]])
            stop.assert_called_once_with(start.return_value)
            measure.assert_not_called()

    def test_probes_preserve_order_and_exclude_warmup(self):
        def record(prompts, indices, clients, url, model, *, length, seed):
            self.assertEqual(url, "http://mock/v1/completions")
            self.assertIsNone(seed)
            return dict(c=clients, indices=indices)

        stream = Mock(side_effect=record)
        with tempfile.TemporaryDirectory() as directory, patch.dict(
                sys.modules, {"bench_qwen4_dflash2": SimpleNamespace(stream_pass=stream)}):
            args = SimpleNamespace(target=Path("target"), prompt_sha256="abc",
                                   stream_probe=[(2, 8, 2), (1, 128, 1)])
            bench.stream_probes(args, [[1], [2]], "http://mock", Path(directory))
            results = json.loads((Path(directory) / "stream-probes.json").read_text())
        self.assertEqual(stream.call_count, 3)
        self.assertEqual([(r["c"], r["max_tokens"], r["indices"]) for r in results],
                         [(2, 8, [0, 1, 0, 1]), (1, 128, [0, 1])])
        self.assertEqual([r["prompt_sha256"] for r in results], ["abc", "abc"])

    def test_fixed_groups_use_the_batch_client_for_the_tree(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(out=Path(directory), target=Path("target"), port=1234, slots=2,
                                   concurrent_passes=[(2, 2)], output_tokens=64, fixed_groups=True)
            with patch.object(bench, "launch_config", return_value=([], {}, "FC1_DFLASH_TREE")), \
                    patch.object(bench.subprocess, "Popen"), patch.object(bench, "stop_server"), \
                    patch.object(bench, "wait_for_server", return_value={}), \
                    patch.object(bench, "run_fixed_pass", return_value={"output_tokens": 2, "wall_s": 1}) as measure:
                passes = bench.run_lane(args, "tree32", [[1], [2]])
            self.assertEqual(measure.call_args_list[3].args[1:4], ([[1], [2]] * 2, 2, 64))
            self.assertTrue(json.loads((args.out / "tree32/launch.json").read_text())["fixed_groups"])
            self.assertTrue(all(result["fixed_groups"] for result in passes))

    def test_popen_finds_jit_tools_beside_the_interpreter_without_activation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary = root / "bin"
            binary.mkdir()
            ninja = binary / "ninja"
            ninja.write_text("#!/bin/sh\nexit 0\n")
            ninja.chmod(0o755)
            args = SimpleNamespace(out=root / "out", target=Path("target"), port=1234,
                                   slots=1, concurrent_passes=[], output_tokens=64,
                                   ax_draft_parity=True)
            with patch.dict(os.environ, {}, clear=True), \
                    patch.object(sys, "executable", str(binary / "python")), \
                    patch.object(bench, "launch_config", return_value=([], {}, None)), \
                    patch.object(bench.subprocess, "Popen") as process, \
                    patch.object(bench, "stop_server"), \
                    patch.object(bench, "wait_for_server", return_value={}), \
                    patch.object(bench, "run_fixed_pass", return_value={"output_tokens": 2, "wall_s": 1}):
                bench.run_lane(args, "ar", [[1]])
            path = process.call_args.kwargs["env"]["PATH"]
            self.assertEqual(path, str(binary) + os.pathsep + os.defpath)
            with patch.dict(os.environ, {"PATH": path}):
                self.assertEqual(shutil.which("ninja"), str(ninja))

    def test_tree_allows_replay_selected_by_launch_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(out=Path(directory), target=Path("target"), port=1234,
                                   slots=1, concurrent_passes=[], output_tokens=64,
                                   ax_draft_parity=False)
            with patch.object(bench, "launch_config", return_value=([], {}, "FC1_DFLASH_TREE")), \
                    patch.object(bench.subprocess, "Popen"), patch.object(bench, "stop_server"), \
                    patch.object(bench, "wait_for_server", return_value={"enable_linear_replayssm_spec": True}), \
                    patch.object(bench, "run_pass", return_value={"output_tokens": 2, "wall_s": 1}) as measure:
                bench.run_lane(args, "tree32", [[1]])
            self.assertTrue(measure.call_count)

    def test_lane_warms_full_width_when_the_corpus_is_smaller_than_the_batch(self):
        prompts = [[1], [2]]
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(out=Path(directory), target=Path("target"), port=1234,
                                   slots=4, concurrent_passes=[], output_tokens=64,
                                   ax_draft_parity=True)
            with patch.object(bench, "launch_config", return_value=([], {}, None)), \
                    patch.object(bench.subprocess, "Popen"), patch.object(bench, "stop_server"), \
                    patch.object(bench, "wait_for_server", return_value={}), \
                    patch.object(bench, "run_fixed_pass",
                                 return_value={"output_tokens": 2, "wall_s": 1}) as measure:
                bench.run_lane(args, "ar", prompts)
            self.assertEqual(measure.call_args_list[1].args[1:4], (prompts * 2, 4, 32))

    def test_fixed_pass_submits_ordered_groups(self):
        prompts = [[1], [2], [3], [4]]
        def reply(_url, batch, _length):
            return [{"output_ids": tokens, "meta_info": {"finish_reason": {"type": "length"}}}
                    for tokens in batch], 0.1
        with patch.object(bench, "request_generation", side_effect=reply) as send:
            result = bench.run_fixed_pass("http://mock", prompts, 2, 1, False)
        self.assertEqual([call.args[1] for call in send.call_args_list], [prompts[:2], prompts[2:]])
        self.assertEqual([row["output_ids"] for row in result["rows"]], prompts)

    def test_parity_report_identifies_the_earliest_divergent_token(self):
        reference = [[1, 2], [3, 4], [5, 6]]
        rows = [{"output_ids": [1, 9]}, {"output_ids": [8, 4]}, {"output_ids": [5, 6]}]
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(bench.report_matches("replay against stock", reference, rows), 1)
        self.assertIn("1/3 exact, earliest difference at output token 1 of request 2 (3 vs 8)", output.getvalue())

    def test_warmup_activity_does_not_count_in_the_timed_pass(self):
        before = {"rounds": {"8": 10}, "optimized": {"kv_direct": {"8": 10}}, "capture_attempts": 0}
        after = {**before, "rounds": {"8": 14}}
        with patch.object(bench, "hotpath_snapshot", side_effect=[before, after]), \
                self.assertRaisesRegex(RuntimeError, "no optimized rounds at live batch size 8"):
            bench.hotpath_pass("", "kv_direct", 8, dict)

    def test_first_capture_pass_is_discarded_and_smaller_batch_fallbacks_are_counted(self):
        initial = {"rounds": {}, "optimized": {}, "capture_attempts": 0}
        captured = {"rounds": {"8": 4}, "optimized": {"kv_graph": {"8": 4}}, "capture_attempts": 1}
        after = {"rounds": {"8": 10, "2": 2}, "optimized": {"kv_graph": {"8": 10, "2": 1}},
                 "capture_attempts": 1}
        measure = Mock(side_effect=[{"wall_s": 10}, {"wall_s": 1}])
        with patch.object(bench, "hotpath_snapshot", side_effect=[initial, captured, captured, after]):
            result = bench.hotpath_pass("", "kv_graph", 8, measure)
        self.assertEqual(measure.call_count, 2)
        self.assertEqual(result["wall_s"], 1)
        self.assertEqual(result["hotpath"]["rounds_by_live_batch"], {
            "2": {"optimized": 1, "fallback": 1}, "8": {"optimized": 6, "fallback": 0},
        })

    def test_a_timed_pass_with_requested_batch_fallbacks_is_rejected(self):
        before = {"rounds": {}, "optimized": {}, "capture_attempts": 0}
        after = {"rounds": {"8": 100}, "optimized": {"kv_graph": {"8": 1}}, "capture_attempts": 0}
        with patch.object(bench, "hotpath_snapshot", side_effect=[before, after]), \
                self.assertRaisesRegex(RuntimeError, "fell back at live batch size 8.*'fallback': 99"):
            bench.hotpath_pass("", "kv_graph", 8, dict)


class MixedWidthPassTests(unittest.TestCase):
    def test_cli_uses_the_same_frozen_schedule_for_all_width_lanes(self):
        with tempfile.TemporaryDirectory() as directory:
            inputs = Path(directory) / "inputs.json"
            payload = json.dumps(PROMPTS).encode()
            inputs.write_bytes(payload)
            out = Path(directory) / "out"
            out.mkdir()
            argv = ["ab_adaptive_width", "--target", "t", "--draft", "d", "--input-ids", str(inputs),
                    "--out", str(out), "--lanes", "w16", "w8", "table", "--repeat", "1",
                    "--mixed-concurrency", "1", "2", "4"]
            with patch.object(sys, "argv", argv), patch.object(mixed, "run_lane", return_value=[]) as run:
                mixed.main()
            self.assertEqual([call.args[1] for call in run.call_args_list], ["w16", "w8", "table"])
            for call in run.call_args_list:
                settings, _, prompts = call.args
                self.assertEqual(settings.prompt_sha256, hashlib.sha256(payload).hexdigest())
                self.assertEqual(settings.mixed_concurrency, [1, 2, 4])
                self.assertEqual(prompts, PROMPTS)
            self.assertEqual(json.loads((out / "summary.json").read_text()), {"w16": [], "w8": [], "table": []})

    def test_wave_schedule_repeats_and_finishes_with_a_partial_wave(self):
        def generate(_url, prompt, length, speculative):
            self.assertEqual(length, 8)
            self.assertTrue(speculative)
            return {"output_ids": prompt, "wall_s": prompt[0] + 1, "spec_verify_ct": 2}

        prompts = [[number] for number in range(13)]
        with patch.object(mixed.bench, "generate", side_effect=generate):
            result = mixed.run_mixed_pass("", prompts, [1, 2, 4], 8)
        self.assertEqual(result["wave_sizes"], [1, 2, 4, 1, 2, 3])
        self.assertEqual(result["concurrency"], 4)
        self.assertEqual([row["output_ids"] for row in result["rows"]], prompts)
        self.assertEqual(result["output_tokens"], 104)
        self.assertEqual(result["tokens_per_verify"], 4)
        self.assertEqual(result["p95_request_s"], 13)


class DraftVocabularyPassTests(unittest.TestCase):
    def arguments(self, *extra):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        prompts = root / "ids.json"
        prompts.write_text(json.dumps([[1, 2, 3]] * 8))
        with patch.object(vocab, "compare") as compare:
            vocab.main(["--target", "t", "--draft", "d", "--input-ids", str(prompts),
                        "--out", str(root / "comparison"), *extra])
        return compare.call_args.args[0]

    def test_legacy_replay_launch_has_backend_arguments(self):
        args = self.arguments()
        command, flags, algorithm = vocab.launch_config(args)
        self.assertEqual(algorithm, "DFLASH")
        self.assertEqual(command[command.index("--attention-backend") + 1], "flashinfer")
        self.assertEqual(command[command.index("--fp4-gemm-backend") + 1], "flashinfer_cutlass")
        self.assertNotIn("--kv-cache-dtype", command)
        self.assertEqual(flags["AX_GDN_CHAIN_REPLAY"], "1")
        self.assertEqual((args.context_length, args.mem_fraction_static), (4096, 0.82))
        vocab.check_server(args, {"enable_linear_replayssm_spec": True})
        with self.assertRaisesRegex(RuntimeError, "accepted-prefix"):
            vocab.check_server(args, {"enable_linear_replayssm_spec": False})

    def test_thor_qwen4_runs_the_width_launcher_without_replay(self):
        args = self.arguments("--thor-qwen4-width", "6", "--concurrency", "1", "4")
        command, flags, algorithm = vocab.launch_config(args)
        self.assertEqual((algorithm, command[-1]), ("DFLASH", "ax-tune"))
        self.assertTrue(Path(command[1]).is_file())
        self.assertEqual(flags["QWEN4_TUNE_WIDTH"], "6")
        self.assertEqual(flags["QWEN4_TUNE_SLOTS"], "4")
        self.assertEqual(flags["QWEN4_TUNE_DRAFT_ATTENTION"], "auto")
        self.assertEqual(flags["QWEN4_BENCH_PROFILE"], "thor")
        self.assertEqual(flags["AX_QWEN4_STABLE_HC"], "1")
        self.assertNotIn("AX_GDN_CHAIN_REPLAY", flags)
        self.assertNotIn(vocab.FEATURE, flags)
        self.assertEqual((args.context_length, args.mem_fraction_static), (1792, 0.60))
        info = dict(speculative_num_draft_tokens=6, speculative_draft_model_path=flags["DRAFT"],
                    speculative_dflash_block_size=6, attention_backend="flashinfer", kv_cache_dtype="bf16",
                    cuda_graph_config={"decode": {"backend": "full", "bs": [1, 2, 3, 4]},
                                       "prefill": {"backend": "breakable", "bs": [32, 64, 128, 256]}},
                    enable_linear_replayssm_spec=False, speculative_draft_attention_backend="flashinfer",
                    speculative_draft_kv_cache_dtype="bf16", moe_runner_backend="flashinfer_cutlass",
                    max_running_requests=4, max_total_tokens=8192, context_length=1792, disable_radix_cache=True)
        vocab.check_server(args, info)
        with self.assertRaisesRegex(RuntimeError, "speculative_num_draft_tokens"):
            vocab.check_server(args, dict(info, speculative_num_draft_tokens=8))
        args = self.arguments("--thor-qwen4-width", "6", "--thor-draft-attention", "triton")
        _, flags, _ = vocab.launch_config(args)
        self.assertEqual(flags["QWEN4_TUNE_DRAFT_ATTENTION"], "triton")
        with self.assertRaisesRegex(RuntimeError, "speculative_draft_attention_backend"):
            vocab.check_server(args, info)
        vocab.check_server(args, dict(info, speculative_draft_attention_backend="triton"))
        args = self.arguments("--thor-qwen4-width", "6", "--thor-qwen4-slots", "8", "--concurrency", "8")
        _, flags, _ = vocab.launch_config(args)
        self.assertEqual(flags["QWEN4_TUNE_SLOTS"], "8")
        self.assertEqual(args.kv_tokens, 16384)
        large = dict(info, max_running_requests=8, max_total_tokens=16384, min_free_slots_delay=1)
        with self.assertRaisesRegex(RuntimeError, "cuda_graph_config.decode"):
            vocab.check_server(args, large)
        large["cuda_graph_config"] = dict(info["cuda_graph_config"],
                                           decode={"backend": "full", "bs": list(range(1, 9))})
        vocab.check_server(args, large)
        for field in ("min_free_slots_delay", "max_total_tokens", "context_length",
                      "speculative_dflash_block_size", "attention_backend", "kv_cache_dtype"):
            with self.assertRaisesRegex(RuntimeError, field):
                vocab.check_server(args, dict(large, **{field: None}))

    def test_thor_profile_rejects_ignored_overrides_and_duplicate_results(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.arguments("--thor-draft-attention", "triton")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.arguments("--thor-qwen4-slots", "8")
        for extra in (("--context-length", "4096"), ("--kv-tokens", "4096"),
                      ("--concurrency", "8"), ("--concurrency", "2", "2")):
            with self.subTest(extra=extra), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.arguments("--thor-qwen4-width", "4", *extra)

    def test_sampling_checks_the_live_mixed_pair_and_allows_a_greedy_tail(self):
        item = {"output_ids": [2] * 32, "meta_info": {"finish_reason": {"type": "length"}, "spec_verify_ct": 8}}

        def generate(request, timeout):
            payload = json.loads(request.data)
            self.assertEqual(payload["input_ids"], [[3], [4]])
            self.assertEqual([s["temperature"] for s in payload["sampling_params"]], [0.8, 0])
            return io.StringIO(json.dumps([item, item]))

        before = dict(rounds={}, optimized={})
        later = dict(rounds={"2": 8, "1": 1}, optimized={"draft_vocab": {"1": 1}})
        with patch.object(vocab.urllib.request, "urlopen", side_effect=generate), \
                patch.object(vocab.bench, "hotpath_snapshot", side_effect=[before, later, before, later]):
            result = vocab.sampled_fallback("http://localhost", [3], [4])
            self.assertEqual(result["1"]["subset"], 1)
            later["optimized"]["draft_vocab"]["2"] = 1
            with self.assertRaisesRegex(RuntimeError, "full-head sampling round"):
                vocab.sampled_fallback("http://localhost", [3], [4])

    def test_batched_pass_submits_each_wave_in_one_request(self):
        def generate(request, timeout):
            payload = json.loads(request.data)
            wave = payload["input_ids"]
            self.assertTrue(payload["sampling_params"]["ignore_eos"])
            waves.append(wave)
            return io.StringIO(json.dumps([
                {"output_ids": prompt, "meta_info": {"finish_reason": {"type": "length"}, "spec_verify_ct": 1}}
                for prompt in wave
            ]))

        prompts = [[i, i] for i in range(5)]
        waves = []
        with patch.object(vocab.urllib.request, "urlopen", side_effect=generate):
            result = vocab.run_batched_pass("http://localhost", prompts, 2, 2, True)
        self.assertEqual(waves, [prompts[:2], prompts[2:4], prompts[4:]])
        self.assertEqual([row["output_ids"] for row in result["rows"]], prompts)
        self.assertEqual(result["tokens_per_verify"], 2)

    def test_decode_profile_distinguishes_actual_batch_width_from_clients(self):
        graphs = {"8": {"total": 2, "subset": 1}, "4": {"total": 2, "subset": 0}}
        self.assertEqual(vocab.decode_profile(graphs, 8),
                         {"rounds": 4, "mean_live_requests": 6.0, "full_batch_rounds": 2, "subset_rounds": 1})


if __name__ == "__main__":
    unittest.main()
