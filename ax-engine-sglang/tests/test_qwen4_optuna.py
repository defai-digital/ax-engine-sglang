"""CPU checks for the benchmark-only Qwen4 Optuna pilot."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/sglang"))
import tune_qwen4_optuna as tuner
from qwen4_optuna_prompts import LENGTHS, make_workloads

try:
    import optuna
except ModuleNotFoundError:
    optuna = None


def receipt(seq, output_rate=500, ttft=0.050, token=1):
    length = tuner.OUTPUT_LEN
    wall = 24 * length / output_rate
    return [dict(c=c, wall_s=wall, pass_number=i, prompt_sha256="ab"*32, max_tokens=length,
                 seed=tuner.SEED, requests=[
                     dict(index=j, tokens=length, seconds=wall / 2, ttft_s=ttft, first_chunk_tokens=1,
                          output_ids=[token] * length) for j in range(8, 32)])
            for i, c in enumerate(seq, 1)]


def server_info(cfg, slots, context):
    return dict(model_path="/target", speculative_draft_model_path="/draft",
                speculative_algorithm="DFLASH", speculative_dflash_block_size=cfg.width,
                speculative_num_draft_tokens=cfg.width, speculative_draft_kv_cache_dtype="bf16",
                kv_cache_dtype="bf16", max_running_requests=slots, context_length=context,
                disable_radix_cache=True, version="test",
                cuda_graph_config={
                    "decode": {"backend": "full", "bs": list(range(1, slots + 1))},
                    "prefill": {"backend": "breakable", "bs": tuner.PREFILL[cfg.prefill]},
                })


class Qwen4OptunaTests(unittest.TestCase):
    def test_thor_throughput_pins_the_measured_tuning_options(self):
        launcher = tuner.HERE / "run_qwen4_5090.sh"
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "python"
            fake.write_text('#!/bin/sh\nprintf "%s\\n" "$AX_QWEN4_STABLE_HC" "$AX_QSA_SHORT_CONTEXT" '
                            '"$AX_QSA_STABLE_TOPK" "$AX_DFLASH_DRAFT_VOCAB" "$@"\n')
            fake.chmod(0o755)
            env = dict(PATH=os.environ["PATH"], PYTHON=str(fake), TARGET="/model files/target", DRAFT="/draft")

            def invoke(*args, **settings):
                return subprocess.run(["bash", str(launcher), *args], env=dict(env, **settings),
                                      text=True, capture_output=True)

            for slots, width in (("4", "6"), ("8", "4")):
                explicit = invoke("ax-tune", QWEN4_BENCH_PROFILE="thor", QWEN4_TUNE_WIDTH=width,
                                  QWEN4_TUNE_SLOTS=slots, QWEN4_TUNE_PREFILL="bounded",
                                  QWEN4_TUNE_DRAFT_ATTENTION="triton", AX_QWEN4_STABLE_HC="1",
                                  AX_QSA_SHORT_CONTEXT="1", AX_QSA_STABLE_TOPK="0", AX_DFLASH_DRAFT_VOCAB="1")
                self.assertEqual(explicit.returncode, 0, explicit.stderr)
                dirty = dict(QWEN4_TUNE_SLOTS="4" if slots == "8" else "8", QWEN4_TUNE_WIDTH="8",
                             QWEN4_TUNE_DRAFT_ATTENTION="flashinfer", QWEN4_TUNE_PREFILL="2048",
                             AX_QWEN4_STABLE_HC="0", AX_QSA_SHORT_CONTEXT="0", AX_QSA_STABLE_TOPK="1",
                             AX_DFLASH_DRAFT_VOCAB="0")
                for inherited in ({}, dirty):
                    run = invoke("thor-throughput", slots, **inherited)
                    self.assertEqual(run.returncode, 0, run.stderr)
                    self.assertEqual(run.stdout, explicit.stdout)
                    args = run.stdout.splitlines()
                    self.assertEqual(args[:4], ["1", "1", "0", "1"])
                    self.assertNotIn("--enable-deterministic-inference", args)
                    self.assertNotIn("--skip-server-warmup", args)
                    self.assertEqual(args[args.index("--speculative-dflash-block-size") + 1], width)
                    self.assertEqual(args[args.index("--speculative-draft-attention-backend") + 1], "triton")
                    self.assertEqual("--min-free-slots-delay" in args, slots == "8")
                if slots == "4":
                    self.assertEqual(invoke("thor-throughput", **dirty).stdout, explicit.stdout)
                for selection in range(2, 9):
                    tuned = invoke("thor-throughput", slots, "--width", str(selection), **dirty)
                    self.assertEqual(tuned.returncode, 0, tuned.stderr)
                    expected = explicit.stdout.splitlines()
                    expected[expected.index("--speculative-dflash-block-size") + 1] = str(selection)
                    self.assertEqual(tuned.stdout.splitlines(), expected)
            for args in (("",), ("6",), ("04",), ("8", "4"), ("auto",), ("--width", "4"),
                         ("8", "--width"), ("4", "--width", ""), ("8", "--width", "1"),
                         ("8", "--width", "9"), ("8", "--width", "04"), ("4", "--width", "1+2"),
                         ("8", "--unknown", "6"), ("8", "--width", "8", "extra")):
                self.assertEqual(invoke("thor-throughput", *args).returncode, 2)
            for conflict in (dict(AX_AUTO_DEFAULTS="0"), dict(QWEN4_BENCH_PROFILE="rtx5090"),
                             dict(AX_DFLASH_MIXED_GREEDY="1"), dict(AX_NVFP4_VERIFY_PARITY="1"),
                             dict(AX_QUALITY_PROFILE="verified"), dict(AX_GDN_CHAIN_REPLAY="1")):
                self.assertEqual(invoke("thor-throughput", **conflict).returncode, 2)

    def test_thor_deterministic_launch_keeps_matched_tuning_flags(self):
        launcher = tuner.HERE / "run_qwen4_5090.sh"
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "python"
            fake.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\"\n")
            fake.chmod(0o755)
            env = dict(PATH=os.environ["PATH"], PYTHON=str(fake), TARGET="/target", DRAFT="/draft")

            def invoke(route, *args, **settings):
                return subprocess.run(["bash", str(launcher), route, *args], env=dict(env, **settings),
                                      text=True, capture_output=True)

            for width in ("4", "6", "8"):
                control = invoke("ax-tune", QWEN4_BENCH_PROFILE="thor", QWEN4_TUNE_WIDTH=width,
                                 QWEN4_TUNE_PREFILL="bounded", QWEN4_TUNE_DRAFT_ATTENTION="triton")
                override = {} if width == "8" else {"QWEN4_TUNE_WIDTH": width}
                launch = invoke("thor-deterministic", **override)
                self.assertEqual(launch.returncode, 0, launch.stderr)
                flags = launch.stdout.splitlines()
                flags.remove("--enable-deterministic-inference")
                self.assertEqual(flags, control.stdout.splitlines())
                self.assertNotIn("--skip-server-warmup", flags)
                self.assertNotIn("--attention-backend", flags)
                self.assertNotIn("--moe-runner-backend", flags)
            self.assertEqual(invoke("thor-deterministic", QWEN4_BENCH_PROFILE="rtx5090").returncode, 2)
            self.assertEqual(invoke("thor-deterministic", QWEN4_TUNE_WIDTH="0").returncode, 2)
            configured = invoke("thor-deterministic", QWEN4_TUNE_WIDTH="2")
            self.assertEqual(configured.returncode, 0, configured.stderr)
            self.assertIn("width=2 ", configured.stderr)
            self.assertIn("width=8 ", invoke("thor-deterministic").stderr)
            for key, value in dict(AX_DFLASH_DRAFT_VOCAB="1", AX_AUTO_DEFAULTS="0", AX_NVFP4_VERIFY_PARITY="1",
                                   AX_QUALITY_PROFILE="verified", AX_GDN_CHAIN_REPLAY="1").items():
                with self.subTest(key=key):
                    result = invoke("thor-deterministic", **{key: value})
                    self.assertEqual(result.returncode, 2)
                    self.assertIn(key, result.stderr)
            for width in ("4", "6", "8"):
                mixed = invoke("thor-deterministic", "triton", "8", AX_DFLASH_MIXED_GREEDY="1",
                               QWEN4_TUNE_WIDTH=width)
                self.assertEqual(mixed.returncode, 2 if width == "6" else 0, mixed.stderr)
                if mixed.returncode == 0:
                    self.assertIn("AX_DFLASH_MIXED_GREEDY=1", mixed.stderr)
            self.assertEqual(invoke("thor-deterministic", AX_DFLASH_MIXED_GREEDY="yes").returncode, 2)
            for backend, width, expected in (("triton", "4", 0), ("triton", "8", 0), ("triton", "6", 2),
                                             ("auto", "4", 2), ("flashinfer", "8", 2)):
                proc = invoke("thor-deterministic", backend, "8", AX_THOR_BF16_TILES="1",
                              QWEN4_TUNE_WIDTH=width)
                self.assertEqual(proc.returncode, expected, proc.stderr)
            self.assertEqual(invoke("thor-deterministic", AX_THOR_BF16_TILES="true").returncode, 2)
            self.assertEqual(invoke("thor-throughput", AX_THOR_BF16_TILES="1").returncode, 2)
            self.assertEqual(invoke("thor-deterministic", AX_TENDEM_BF16_TILES="1").returncode, 2)
            self.assertEqual(invoke("thor-deterministic", AX_THOR_BF16_TILES="1",
                                    SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT="1").returncode, 2)
            for value in ("0", "false", "Off", "N", "no", "1", "True", "yes", "ON", "bad"):
                with self.subTest(value=value):
                    proc = invoke("thor-deterministic", SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=value)
                    self.assertEqual(proc.returncode, 0 if value in ("0", "false", "Off", "N", "no") else 2)
            dirty = dict(AX_QWEN4_STABLE_HC="1", AX_QSA_SHORT_CONTEXT="1", AX_QSA_STABLE_TOPK="1",
                         QWEN4_TUNE_DRAFT_ATTENTION="flashinfer", QWEN4_TUNE_PREFILL="small", QWEN4_TUNE_SLOTS="8")
            inherited = invoke("thor-deterministic", **dirty)
            self.assertEqual(inherited.returncode, 0, inherited.stderr)
            self.assertIn("AX_DFLASH_MIXED_GREEDY=0", inherited.stderr)
            self.assertEqual(inherited.stdout, invoke("thor-deterministic").stdout)
            self.assertEqual(inherited.stdout, invoke("thor-deterministic", "triton").stdout)
            auto = invoke("thor-deterministic", "auto", "8", QWEN4_TUNE_WIDTH="6", **dirty)
            self.assertEqual(auto.returncode, 0, auto.stderr)
            flags = auto.stdout.splitlines()
            self.assertNotIn("--speculative-draft-attention-backend", flags)
            self.assertEqual(flags[flags.index("--max-running-requests") + 1], "8")
            self.assertEqual(flags[flags.index("--speculative-dflash-block-size") + 1], "6")
            for backend in ("triton", "flashinfer"):
                explicit = invoke("thor-deterministic", backend, **dirty)
                self.assertEqual(explicit.returncode, 0, explicit.stderr)
                flags = explicit.stdout.splitlines()
                flag = flags.index("--speculative-draft-attention-backend")
                self.assertEqual(flags[flag + 1], backend)
                del flags[flag:flag + 2]
                self.assertEqual(flags, invoke("thor-deterministic", "auto", **dirty).stdout.splitlines())
                self.assertEqual(invoke("thor-deterministic", backend, "4", **dirty).stdout, explicit.stdout)
                large = invoke("thor-deterministic", backend, "8", **dirty)
                self.assertEqual(large.returncode, 0, large.stderr)
                flags = large.stdout.splitlines()
                self.assertIn("--enable-deterministic-inference", flags)
                for option, value in (("--max-running-requests", "8"), ("--max-total-tokens", "16384"),
                                      ("--min-free-slots-delay", "1"), ("--cuda-graph-max-bs-decode", "8")):
                    self.assertEqual(flags[flags.index(option) + 1], value)
            self.assertEqual(invoke("thor-deterministic", "bad").returncode, 2)
            self.assertEqual(invoke("thor-deterministic", "triton", "extra").returncode, 2)
            self.assertEqual(invoke("thor-deterministic", "triton", "8", "extra").returncode, 2)
            fake.write_text('#!/bin/sh\necho "$AX_QWEN4_STABLE_HC $AX_QSA_SHORT_CONTEXT $AX_QSA_STABLE_TOPK"\n')
            self.assertEqual(invoke("thor-deterministic", **dirty).stdout.strip(), "0 0 0")
            self.assertEqual(invoke("ax-tune", QWEN4_BENCH_PROFILE="thor", QWEN4_TUNE_WIDTH="4",
                                    **dirty).stdout.strip(), "1 1 1")

    def test_launch_flags_dont_change_the_control(self):
        launcher = tuner.HERE / "run_qwen4_5090.sh"
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "python"
            fake.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\"\n")
            fake.chmod(0o755)
            env = dict(PATH=os.environ["PATH"], PYTHON=str(fake), TARGET="/target", DRAFT="/draft",
                       QWEN4_TUNE_WIDTH="8", QWEN4_TUNE_PREFILL="small", QWEN4_BENCH_PROFILE="rtx5090")
            def args(route, **updates):
                return subprocess.run(["bash", str(launcher), route], env=dict(env, **updates),
                                      text=True, capture_output=True)
            default_result, tune_result = args("ax-defaults"), args("ax-tune")
            self.assertEqual((default_result.returncode, tune_result.returncode), (0, 0))
            control = default_result.stdout.splitlines()
            candidate = tune_result.stdout.splitlines()
            self.assertIn("--skip-server-warmup", control)
            self.assertIn("--skip-server-warmup", candidate)
            thor_control = args("ax-defaults", QWEN4_BENCH_PROFILE="thor")
            self.assertIn("--skip-server-warmup", thor_control.stdout.splitlines())
            self.assertIn("--speculative-algorithm", control)
            for flag in ("--min-free-slots-delay", "--cuda-graph-backend-prefill",
                         "--speculative-dflash-block-size", "--cuda-graph-bs-prefill"):
                self.assertNotIn(flag, control)
            self.assertNotIn("--min-free-slots-delay", candidate)
            self.assertEqual(candidate[candidate.index("--speculative-dflash-block-size") + 1], "8")
            i = candidate.index("--cuda-graph-bs-prefill")
            self.assertEqual(candidate[i+1:i+4], ["32", "64", "128"])
            self.assertEqual(args("ax-tune", QWEN4_TUNE_WIDTH="999").returncode, 2)
            self.assertEqual(args("ax-tune", QWEN4_TUNE_WIDTH="6").returncode, 2)
            for width in range(1, 10):
                result = args("ax-tune", QWEN4_BENCH_PROFILE="thor", QWEN4_TUNE_WIDTH=str(width))
                if width in (1, 9):
                    self.assertEqual(result.returncode, 2)
                    continue
                self.assertEqual(result.returncode, 0)
                flags = result.stdout.splitlines()
                self.assertEqual(flags[flags.index("--speculative-dflash-block-size") + 1], str(width))
                self.assertEqual(flags[flags.index("--cuda-graph-backend-prefill") + 1], "breakable")
                self.assertNotIn("--moe-runner-backend", flags)
            self.assertEqual(args("ax-tune", QWEN4_TUNE_PREFILL="unknown").returncode, 2)
            for limit in ("1024", "2048"):
                self.assertEqual(args("ax-tune", QWEN4_TUNE_PREFILL=limit).returncode, 2)
                launch = args("ax-tune", QWEN4_BENCH_PROFILE="thor", QWEN4_TUNE_PREFILL=limit,
                              QWEN4_TUNE_SLOTS="8")
                self.assertEqual(launch.returncode, 0, launch.stderr)
                flags = launch.stdout.splitlines()
                start = flags.index("--cuda-graph-bs-prefill") + 1
                sizes = ["32", "64", "128", "256", "512", "1024"]
                if limit == "2048":
                    sizes.append(limit)
                self.assertEqual(flags[start:start + len(sizes)], sizes)
                self.assertTrue(flags[start + len(sizes)].startswith("--"))
                det = args("thor-deterministic", QWEN4_BENCH_PROFILE="thor", QWEN4_TUNE_PREFILL=limit)
                self.assertEqual(det.returncode, 0, det.stderr)
                self.assertNotIn(limit, det.stdout.splitlines())
            draft_flag = "--speculative-draft-attention-backend"
            self.assertNotIn(draft_flag, candidate)
            self.assertEqual(args("ax-tune", QWEN4_TUNE_DRAFT_ATTENTION="triton").returncode, 2)
            for backend in ("auto", "flashinfer", "triton", "bad"):
                result = args("ax-tune", QWEN4_BENCH_PROFILE="thor", QWEN4_TUNE_DRAFT_ATTENTION=backend)
                self.assertEqual(result.returncode, 2 if backend == "bad" else 0)
                flags = result.stdout.splitlines()
                self.assertNotIn("--attention-backend", flags)
                if backend in ("triton", "flashinfer"):
                    self.assertEqual(flags[flags.index(draft_flag) + 1], backend)
                else:
                    self.assertNotIn(draft_flag, flags)
            pro = args("ax-tune", QWEN4_BENCH_PROFILE="rtx-pro-6000").stdout.splitlines()
            self.assertEqual(pro[pro.index("--max-running-requests") + 1], "8")

    def test_thor_eight_slots_match_the_client_sweep(self):
        launcher = tuner.HERE / "run_qwen4_5090.sh"
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "python"
            fake.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\"\n")
            fake.chmod(0o755)
            env = dict(PATH=os.environ["PATH"], PYTHON=str(fake), TARGET="/target", DRAFT="/draft",
                       QWEN4_TUNE_WIDTH="4", QWEN4_TUNE_PREFILL="bounded", QWEN4_BENCH_PROFILE="thor",
                       QWEN4_TUNE_SLOTS="8")

            def run(*args, **extra):
                return subprocess.run(["bash", str(launcher), *args], env=dict(env, **extra),
                                      text=True, capture_output=True)

            for route, slots in (("ax-tune", 8), ("ax-defaults", 4), ("thor-deterministic", 4)):
                result = run(route)
                self.assertEqual(result.returncode, 0, result.stderr)
                flags = result.stdout.splitlines()
                for opt in ("--max-running-requests", "--cuda-graph-max-bs-decode"):
                    self.assertEqual(flags[flags.index(opt) + 1], str(slots))
                self.assertEqual(flags[flags.index("--max-total-tokens") + 1], str(2048 * slots))
                self.assertEqual(flags.count("--min-free-slots-delay"), int(slots == 8))
                if slots == 8:
                    self.assertEqual(flags[flags.index("--min-free-slots-delay") + 1], "1")
            for route, order in (("bench", "12488421"), ("bench-restart", "84211248")):
                result = run(route, "prompts.json", str(Path(tmp) / "new.json"))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.splitlines()[-8:], list(order))
            self.assertEqual(run("ax-tune", QWEN4_TUNE_SLOTS="5").returncode, 2)
            self.assertEqual(run("ax-tune", QWEN4_BENCH_PROFILE="rtx5090").returncode, 2)

    def test_prompt_shape_and_disjointness(self):
        screen = [[j]*150 for j in range(32)]
        hold = [[j]*180 for j in range(32, 64)]
        tuner.validate_workloads(screen, hold)
        with self.assertRaisesRegex(ValueError, "overlap"):
            tuner.validate_workloads(screen, [*hold[:31], screen[8]])
        with self.assertRaisesRegex(ValueError, "129"):
            tuner.validate_workloads(screen, [[j] for j in range(32, 64)])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prompts.json"
            path.write_text(json.dumps(screen))
            self.assertEqual(tuner.load_prompts(path, 1792), screen)
            path.write_text(json.dumps(screen + [screen[0]]))
            with self.assertRaisesRegex(ValueError, "32 nonempty"):
                tuner.load_prompts(path, 1792)
            path.write_text(json.dumps(screen[:-1] + [screen[0]]))
            with self.assertRaisesRegex(ValueError, "repeated"):
                tuner.load_prompts(path, 1792)

    def test_sample_workloads_cover_the_planned_lengths(self):
        vocab = {}
        def encode(text):
            return [vocab.setdefault(word, len(vocab)) for word in text.split()]
        screen, hold = make_workloads(encode)
        self.assertEqual([len(p) for p in screen], list(LENGTHS[0]) * 4)
        self.assertEqual([len(p) for p in hold], list(LENGTHS[1]) * 4)
        tuner.validate_workloads(screen, hold)

    def test_resolved_and_actual_graph_capture(self):
        cfg = tuner.GRID["w8-small"]
        for slots, context in tuner.PROFILES.values():
            info = server_info(cfg, slots, context)
            tuner.resolve_server(info, cfg, slots, context, Path("/target"), Path("/draft"))
            wrong = deepcopy(info)
            wrong["cuda_graph_config"]["prefill"]["bs"] += [256]
            with self.assertRaisesRegex(tuner.TrialError, "prefill"):
                tuner.resolve_server(wrong, cfg, slots, context, Path("/target"), Path("/draft"))
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "server.log"
            log.write_text("[time] Capture target prefill CUDA graph begin. backend=breakable, num_tokens=[32, 64, 128]\n")
            tuner.validate_capture(log, cfg)
            with self.assertRaisesRegex(tuner.TrialError, "actual target prefill"):
                tuner.validate_capture(log, tuner.BASELINE)
            log.write_text(
                "Prefill batch, #new-seq: 1, #new-token: 128, #cached-token: 0, cuda graph: True\n"
                "Prefill batch, #new-seq: 1, #new-token: 208, #cached-token: 0, cuda graph: False\n"
                "Prefill batch, #new-seq: 1, #new-token: 512, #cached-token: 0, cuda graph: False\n"
            )
            self.assertEqual(tuner.prefill_replays(log), {
                "1-128": {"graph": 1, "eager": 0}, "129-256": {"graph": 0, "eager": 1},
                "257+": {"graph": 0, "eager": 1},
            })

    def test_cannot_measure_a_foreign_listener(self):
        with tempfile.TemporaryDirectory() as tmp:
            procfs = Path(tmp)
            (procfs / "net").mkdir()
            (procfs / "net/tcp").write_text(
                "header\n 0: 0100007F:7C91 00000000:0000 0A 00000000:00000000 00:00000000 00000000 0 0 101 1\n")
            (procfs / "12/fd").mkdir(parents=True)
            (procfs / "12/fd/3").symlink_to("socket:[100]")
            self.assertFalse(tuner.owns_listener(12, 0x7C91, procfs))
            (procfs / "12/fd/4").symlink_to("socket:[101]")
            self.assertTrue(tuner.owns_listener(12, 0x7C91, procfs))

    def test_gpu_vram_guard_catches_invisible_workers(self):
        with patch.object(tuner, "nvidia_smi", side_effect=["", "2000"] * 10), patch.object(tuner.time, "sleep"):
            with self.assertRaisesRegex(RuntimeError, "not idle"):
                tuner.require_idle("GPU-test", 512)
        with patch.object(tuner, "nvidia_smi", side_effect=["", "2"]):
            tuner.require_idle("GPU-test", 512)

    def test_cleanup_targets_the_group_even_when_parent_exits(self):
        process = Mock(pid=123)
        with patch.object(tuner.os, "killpg") as kill:
            tuner.stop_server(process)
        self.assertEqual(kill.call_args_list, [call(123, signal.SIGTERM), call(123, signal.SIGKILL)])
        self.assertEqual(process.wait.call_args_list, [call(timeout=15), call(timeout=5)])

    def test_receipt_validation_and_pair_gates(self):
        seq = [1, 4, 4, 1]
        reference = receipt(seq)
        candidate = receipt(seq, 525, token=2)
        tuner.quality_checked(reference, seq, "ab"*32)
        pair = tuner.compare_pair(reference, candidate, 4, 1.1, 0.03)
        self.assertTrue(pair["qualified"])
        self.assertFalse(pair["exact_observed"])
        self.assertEqual(pair["ratio"], 1.05)
        self.assertEqual(pair["by_clients"]["4"]["same_output"], 0)
        self.assertEqual(pair["by_clients"]["4"]["median_common_prefix_tokens"], 0)
        candidate[-1]["requests"][0].pop("ttft_s")
        with self.assertRaisesRegex(ValueError, "TTFT"):
            tuner.quality_checked(candidate, seq, "ab"*32)
        self.assertFalse(tuner.compare_pair(reference, receipt(seq, 550, ttft=0.06), 4, 1.1, 0.03)["qualified"])
        self.assertFalse(tuner.compare_pair(reference, receipt(seq, 510), 4, 1.1, 0.03)["qualified"])

    def test_reference_failure_aborts_but_candidate_failure_is_infeasible(self):
        args = SimpleNamespace(p95_ratio=1.10, min_gain=0.03)
        cfg = tuner.GRID["w8-small"]
        def failed(_cfg, *_rest):
            raise tuner.TrialError("OOM")
        with self.assertRaisesRegex(RuntimeError, "reference failed"):
            tuner.run_pair(failed, cfg, Path("/tmp/pair"), None, [4,4], False, 4, args)
        with self.assertRaisesRegex(tuner.TrialError, "OOM"):
            tuner.run_pair(failed, cfg, Path("/tmp/pair"), None, [4,4], True, 4, args)

    def test_calibration_runs_only_the_default_without_qualification(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(out=Path(tmp), profile="rtx5090", p95_ratio=1.10, min_gain=0.03)
            def runner(cfg, _lane, _prompts, seq):
                self.assertEqual(cfg, tuner.BASELINE)
                self.assertEqual(seq, [1, 4, 4, 1])
                return receipt(seq)
            calibration = tuner.calibrate(args, runner)
            self.assertEqual(calibration["ratio"], 1.0)
            self.assertNotIn("qualified", calibration)
            self.assertTrue((args.out / "calibration.json").exists())

    @unittest.skipUnless(optuna, "optional Optuna dependency")
    def test_study_grid_failure_tail_gate_and_holdout_abba(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(out=Path(tmp), profile="rtx5090", seed=42, trials=3,
                                   screen_only=False, p95_ratio=1.10, min_gain=0.03,
                                   require_exact_output=False)
            calls = []
            def runner(cfg, lane, prompts, seq):
                calls.append((cfg.name, str(lane), prompts.name, seq))
                if cfg.name == "w8-small":
                    raise tuner.TrialError("synthetic OOM")
                if cfg.name == "w8-bounded":
                    return receipt(seq, output_rate=590, ttft=0.09)
                if cfg.name == "w4-small":
                    rate = 508 if "pair-2" in str(lane) else 540
                    return receipt(seq, output_rate=rate)
                return receipt(seq)
            summary = tuner.study_run(optuna, args, runner)
            self.assertEqual({t["configuration"]: t["state"] for t in summary["screened"]},
                             {"w8-small": "FAIL", "w8-bounded": "PRUNED", "w4-small": "COMPLETE"})
            self.assertEqual(len(summary["holdout"]), 1)
            candidate = summary["holdout"][0]
            self.assertFalse(candidate["performance_qualified"])
            self.assertEqual([p["qualified"] for p in candidate["pairs"]], [True, False])
            hold = [(c[0], c[3]) for c in calls if c[2] == "holdout-prompts.json"]
            self.assertEqual(hold, [("w4-bounded", [1,4,4,1]), ("w4-small", [1,4,4,1]),
                                    ("w4-small", [4,1,1,4]), ("w4-bounded", [4,1,1,4])])
            self.assertTrue((args.out / "study.sqlite3").exists())
            self.assertTrue((args.out / "summary.json").exists())
            self.assertFalse(summary["production_default_changed"])

    @unittest.skipUnless(optuna, "optional Optuna dependency")
    def test_exact_mode_excludes_a_fast_but_mismatched_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(out=Path(tmp), profile="rtx5090", seed=42, trials=1,
                                   screen_only=True, p95_ratio=1.10, min_gain=0.03,
                                   require_exact_output=True)
            def runner(cfg, _lane, _prompts, seq):
                if cfg == tuner.BASELINE:
                    return receipt(seq)
                return receipt(seq, output_rate=750, token=2)
            summary = tuner.study_run(optuna, args, runner)
            trial, = summary["screened"]
            self.assertEqual(trial["state"], "PRUNED")
            self.assertIn("token-ID mismatch", trial["reason"])
