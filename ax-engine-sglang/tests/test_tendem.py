from itertools import product
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ax_engine_sglang import doctor
from ax_engine_sglang.config import startup_config
from ax_engine_sglang.defaults import LaunchConfigError, plan
from ax_engine_sglang.tendem import PAIRING_REASON, enable_tendem_quantization, pairing_block_size

QWEN38_27B_NVFP4 = {"architectures": ["Qwen3_5ForConditionalGeneration"],
                    "text_config": {"model_type": "qwen3_5_text", "linear_num_value_heads": 48,
                                    "layer_types": ["linear_attention"] * 48 + ["full_attention"] * 16},
                    "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"}}
DFLASH2 = {"architectures": ["DFlash2DraftModel"], "dflash_config": {"block_size": 8}}
TENDEM = {**DFLASH2, "quantization_config": {
    "quant_algo": "NVFP4", "producer": {"name": "ax-tendem nvfp4_drafter.py, axquant.nvfp4 RTN"}}}
TREE = "FC1_DFLASH_TREE"
RTX = (12, 0)
PAIRING = {"schema": "tendem-pairing-v1",
           "target": {"repo": "RadixArk/Qwen3.8-27B-NVFP4", "revision": "319f"},
           "serve": {"speculative_num_draft_tokens": 16}, "requires": []}


def args(algorithm=TREE, **values):
    base = dict(speculative_algorithm=algorithm, speculative_num_draft_tokens=None,
                moe_runner_backend="auto", speculative_moe_runner_backend=None,
                max_running_requests=None, cuda_graph_max_bs_decode=None)
    base.update(values)
    return SimpleNamespace(**base)


class ThorLauncherTests(unittest.TestCase):
    def launch(self, *argv, **extra):
        launcher = Path(__file__).resolve().parents[2] / "benchmarks/sglang/run_tendem_thor.sh"
        with tempfile.TemporaryDirectory() as tmp:
            python = Path(tmp) / "python"
            python.write_text("#!/bin/sh\nenv | grep -E '^(AX_|FC1_|SGLANG_BATCH_)'\nprintf '%s\\n' \"$@\"\n")
            python.chmod(0o755)
            env = dict(PATH=os.environ["PATH"], TARGET="/models/a target", DRAFT="/draft", PYTHON=str(python))
            return subprocess.run(["bash", str(launcher), *argv], env=dict(env, **extra), text=True,
                                  capture_output=True)

    def test_tendem_bf16_tiles_only_for_deterministic_trees(self):
        for profile in ("deterministic", "deterministic-unchunked", "mixed", "throughput"):
            for value in ("0", "1", "yes"):
                with self.subTest(profile=profile, value=value):
                    run = self.launch("serve", "8", profile, AX_TENDEM_BF16_TILES=value)
                    allowed = value == "0" or (profile == "deterministic" and value == "1")
                    self.assertEqual(run.returncode, 0 if allowed else 2, run.stderr)
                    if allowed:
                        self.assertIn(f"AX_TENDEM_BF16_TILES={value}\n", run.stdout)
                        if value == "1":
                            self.assertIn("SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT=0\n", run.stdout)
        self.assertEqual(self.launch("doctor", "4", "deterministic", AX_THOR_BF16_TILES="1").returncode, 2)
        self.assertEqual(self.launch("doctor", "4", "deterministic", AX_TENDEM_BF16_TILES="1",
                                     SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT="1").returncode, 2)

    def test_profile_enables_the_existing_replay_and_batched_tree_defaults(self):
        for slots in (4, 8):
            with self.subTest(slots=slots):
                run = self.launch("serve", str(slots))
                self.assertEqual(run.returncode, 0, run.stderr)
                prefix, argv = run.stdout.split("-m\nax_engine_sglang.cli\nserve\n")
                env = dict(line.split("=", 1) for line in prefix.splitlines())
                self.assertEqual(env, dict(AX_TREE="1", AX_LATTICE="1", AX_CHAIN_WIDTH="8", AX_CHAIN_GRAPH_WIDTHS="8",
                                           AX_CHAIN_DRAFT_WIDTHS="8", AX_SSM_POSITIONS="8"))
                flags = argv.splitlines()
                self.assertEqual(flags[flags.index("--context-length") + 1], "4096")
                self.assertEqual(flags[flags.index("--max-total-tokens") + 1], str(4160 * slots))
                self.assertEqual(flags[flags.index("--page-size") + 1], "1")
                self.assertNotIn("--skip-server-warmup", flags)
                self.assertNotIn("--cuda-graph-bs-prefill", flags)
                self.assertNotIn("--max-prefill-tokens", flags)
                opts = doctor.parse(flags)
                self.assertEqual((opts.model_path, opts.max_running_requests), ("/models/a target", slots))
                self.assertEqual(opts.chunked_prefill_size, 512)
                self.assertFalse(opts.enable_deterministic_inference)
                result = plan(opts, env, QWEN38_27B_NVFP4, DFLASH2, capability=(11, 0), pairing=PAIRING)
                self.assertEqual(result.env["FC1_DRAFT_BLOCK"][0], "16")
                self.assertEqual(result.env["AX_GDN_CHAIN_REPLAY"][0], "1")
                self.assertEqual(result.env["AX_BTREE"][0], str(slots))
                self.assertEqual(result.args["attention_backend"][0], "triton")
                if slots == 8:
                    self.assertEqual(result.env["AX_BTREE_NODES_BY_BATCH"][0], "2:32,5:16")
                else:
                    self.assertNotIn("AX_BTREE_NODES_BY_BATCH", result.env)

    def test_explicit_settings_and_invalid_inputs(self):
        run = self.launch("doctor", "4", AX_BTREE_NODES_BY_BATCH="2:16", AX_BTREE_FUSED_BUILD="1")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("doctor\n", run.stdout)
        self.assertIn("AX_BTREE_NODES_BY_BATCH=2:16\n", run.stdout)
        self.assertIn("AX_BTREE_FUSED_BUILD=1\n", run.stdout)
        self.assertEqual(self.launch("serve", "6").returncode, 2)
        self.assertEqual(self.launch("serve", "4", AX_CHAIN_WIDTH="16").returncode, 2)
        self.assertEqual(self.launch("serve", "4", AX_TREE="0").returncode, 2)
        self.assertEqual(self.launch("serve", "4", AX_LATTICE="0").returncode, 2)

    def test_throughput_reserves_space_for_the_maximum_verification_width(self):
        for nodes, reserve in (("16", 64), ("32", 64), ("64", 128)):
            with self.subTest(nodes=nodes):
                run = self.launch("doctor", "8", "throughput", FC1_TREE_N=nodes)
                self.assertEqual(run.returncode, 0, run.stderr)
                flags = run.stdout.splitlines()
                self.assertEqual(flags[flags.index("--context-length") + 1], "4096")
                self.assertEqual(flags[flags.index("--max-total-tokens") + 1], str((4096 + reserve) * 8))

    def test_throughput_profile_needs_model_defaults_and_matching_slots(self):
        for key, value in dict(AX_AUTO_DEFAULTS="0", AX_GDN_CHAIN_REPLAY="0", FC1_FUSED="0", AX_BTREE="4").items():
            with self.subTest(key=key):
                run = self.launch("serve", "8", **{key: value})
                self.assertEqual(run.returncode, 2)
                self.assertIn(key, run.stderr)

    def test_profiles_refuse_settings_that_disable_replay_or_batched_trees(self):
        conflicts = dict(AX_TREE_SAMPLING="1", AX_CHAIN_ATTN="triton", AX_BTREE_NATIVE="1",
                         FC1_BRANCH_PILOT="0", FC1_TREE64="0", AX_CHAIN_SCHEDULE="8",
                         AX_CHAIN_WIDTH_BY_BATCH="2:8", AX_POLICY_MODE="adaptive",
                         AX_GDN_RECURRENT_VERIFY="1", AX_GDN_UNPACKED_DECODE="1", AX_NVFP4_VERIFY_PARITY="1")
        for profile in ("throughput", "deterministic", "deterministic-unchunked"):
            for key, value in conflicts.items():
                with self.subTest(key=key, profile=profile):
                    run = self.launch("doctor", "8", profile, **{key: value})
                    self.assertEqual(run.returncode, 2)
                    self.assertIn(key, run.stderr)

    def test_lattice_controls_validate_before_model_defaults(self):
        for action in ("doctor", "serve"):
            run = self.launch(action, "8", AX_TREE_TEMP="1.225")
            self.assertEqual(run.returncode, 0, run.stderr)
            env = dict(line.split("=", 1) for line in run.stdout.splitlines() if line.startswith("AX_"))
            config, _ = startup_config(env, hooks_available=True)
            self.assertTrue(config.lattice)
            self.assertEqual(config.tree_temp, 1.225)

    def test_deterministic_server_and_doctor_use_the_same_static_tree(self):
        profiles = {"deterministic": (64, 4608, 1024, 16384),
                    "deterministic-unchunked": (1, 4160, -1, 1024)}
        for action, slots, profile in product(("doctor", "serve"), (4, 8), profiles):
            with self.subTest(action=action, slots=slots, profile=profile):
                page, pool, chunk, budget = profiles[profile]
                run = self.launch(action, str(slots), profile)
                self.assertEqual(run.returncode, 0, run.stderr)
                prefix, argv = run.stdout.split(f"-m\nax_engine_sglang.cli\n{action}\n")
                env = dict(line.split("=", 1) for line in prefix.splitlines())
                config, _ = startup_config(env, hooks_available=True)
                self.assertEqual(config.tree_nodes, 32)
                self.assertEqual(config.tree_temp, 1.55)
                self.assertEqual(env["AX_BTREE_NODES_BY_BATCH"], "0")
                self.assertEqual(env["SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM"], "0")
                flags = argv.splitlines()
                self.assertEqual(flags.count("--chunked-prefill-size"), 1)
                opts = doctor.parse(flags)
                self.assertTrue(opts.enable_deterministic_inference)
                self.assertEqual(opts.attention_backend, "triton")
                self.assertEqual(opts.page_size, page)
                self.assertEqual(flags[flags.index("--max-total-tokens") + 1], str(pool * slots))
                self.assertEqual(opts.chunked_prefill_size, chunk)
                self.assertEqual(opts.max_prefill_tokens, budget)
                tails = [2, 4, 8, 16] if profile == "deterministic" else []
                self.assertEqual(opts.cuda_graph_bs_prefill,
                                 tails + [32, 64, 128, 192, 256, 320, 384, 448, 512, 640, 768, 896, 1024])
                self.assertEqual(flags[flags.index("--context-length") + 1], "4096")
                result = plan(opts, env, QWEN38_27B_NVFP4, DFLASH2, capability=(11, 0), pairing=PAIRING)
                self.assertEqual(result.env["AX_GDN_CHAIN_REPLAY"][0], "1")
                self.assertEqual(result.env["AX_BTREE"][0], str(slots))
                self.assertNotIn("AX_BTREE_NODES_BY_BATCH", result.env)

    def test_mixed_uses_native_width_eight_in_both_commands(self):
        for action, slots in product(("doctor", "serve"), (4, 8)):
            with self.subTest(action=action, slots=slots):
                proc = self.launch(action, str(slots), "mixed")
                self.assertEqual(proc.returncode, 0, proc.stderr)
                lines = proc.stdout.splitlines()
                flags = lines[lines.index(action) + 1:]
                env = dict(line.split("=", 1) for line in lines if line.startswith(("AX_", "SGLANG_")))
                config, _ = startup_config(env, hooks_available=True)
                self.assertFalse(config.tree_requested)
                self.assertTrue(config.gdn_chain_replay and config.dflash_mixed_greedy)
                self.assertEqual(env["SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM"], "0")
                self.assertNotIn("--speculative-use-block-verification", flags)
                self.assertEqual(flags[flags.index("--speculative-algorithm") + 1], "DFLASH")
                self.assertEqual(flags[flags.index("--speculative-num-draft-tokens") + 1], "8")
                self.assertEqual(flags[flags.index("--max-total-tokens") + 1], str(4608 * slots))
                files = {("/models/a target", "config.json"): QWEN38_27B_NVFP4, ("/draft", "config.json"): TENDEM,
                         ("/draft", "tendem.json"): PAIRING}
                report = doctor.diagnose(doctor.parse(flags), env, capability=(11, 0), sglang="1.0.0",
                                         load=lambda p, n, revision=None: files.get((p, n)))
                self.assertEqual(report["status"], "experimental", report["errors"])
                self.assertIn("AX_DFLASH_MIXED_GREEDY=1", report["experimental_features"])

    def test_mixed_does_not_inherit_a_tree_or_disable_replay(self):
        for key, value in dict(AX_LATTICE=1, AX_CHAIN_WIDTH=8, AX_BTREE=8, AX_SSM_POSITIONS=8, FC1_FUSED=1,
                               AX_GDN_CHAIN_REPLAY=0, AX_DFLASH_MIXED_GREEDY=0, AX_DRAFT_MODEL="/other",
                               SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=1).items():
            with self.subTest(key=key):
                run = self.launch("serve", "8", "mixed", **{key: str(value)})
                self.assertEqual(run.returncode, 2)
                self.assertIn(key, run.stderr)
        for profile in ("throughput", "deterministic", "deterministic-unchunked"):
            run = self.launch("serve", "8", profile, AX_DFLASH_MIXED_GREEDY="1")
            self.assertEqual(run.returncode, 2)

    def test_mixed_guard_uses_explicit_width_before_pairing_defaults(self):
        env = dict(AX_GDN_CHAIN_REPLAY="1", AX_DFLASH_MIXED_GREEDY="1")
        settings = dict(algorithm="DFLASH", enable_deterministic_inference=True, disable_radix_cache=True,
                        attention_backend="triton", speculative_num_draft_tokens=8, max_running_requests=8)
        def check(target=QWEN38_27B_NVFP4, draft=TENDEM, sm=(11, 0), **overrides):
            return plan(args(**{**settings, **overrides}), env, target, draft, capability=sm, pairing=PAIRING)

        self.assertTrue(check().args["enable_linear_replayssm_spec"][0])
        for values in (dict(draft=DFLASH2), dict(draft=None), dict(target=None), dict(sm=RTX),
                       dict(target={**QWEN38_27B_NVFP4, "quantization_config": {}}),
                       dict(disable_radix_cache=False), dict(attention_backend="flashinfer"),
                       dict(speculative_draft_attention_backend="flashinfer"), dict(prefill_attention_backend="fa3"),
                       dict(enable_deterministic_inference=False), dict(speculative_use_block_verification=True),
                       dict(speculative_num_draft_tokens=None), dict(speculative_num_draft_tokens=16),
                       dict(algorithm=TREE), dict(rl_on_policy_target="fsdp"), dict(tp_size=2)):
            with self.subTest(values=values), self.assertRaisesRegex(LaunchConfigError, "AX_DFLASH_MIXED_GREEDY"):
                check(**values)

    def test_deterministic_profile_refuses_conflicting_inherited_settings(self):
        for key, value in dict(FC1_TREE_N="16", AX_BTREE_NODES_BY_BATCH="2:16", AX_TREE_TEMP="1.225",
                               AX_TREE_TAIL="0", AX_TREE_LMAX="8", AX_TREE_BRANCH_PENALTY="0.1", FC1_CHAIN_FIRST="1",
                               AX_AUTO_DEFAULTS="0", AX_GDN_CHAIN_REPLAY="0", FC1_FUSED="0", AX_BTREE="4",
                               SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM="1").items():
            for profile in ("deterministic", "deterministic-unchunked"):
                with self.subTest(key=key, profile=profile):
                    run = self.launch("serve", "8", profile, **{key: value})
                    self.assertEqual(run.returncode, 2)
                    self.assertIn(key, run.stderr)
        self.assertEqual(self.launch("serve", "8", "deterministic", AX_BTREE_NODES_BY_BATCH="0").returncode, 0)
        self.assertEqual(self.launch("serve", "8", "throughput").returncode, 0)
        self.assertEqual(self.launch("serve", "8", "unknown").returncode, 2)
        self.assertEqual(self.launch("serve", "8", "deterministic", "more").returncode, 2)


class TendemDraftTest(unittest.TestCase):
    def test_quantization_is_per_drafter_instance(self):
        class Draft:
            supports_quantization = False

            def __init__(self, config, quant_config=None, prefix=""):
                self.load_args = self.supports_quantization, quant_config, prefix

        enable_tendem_quantization(Draft)
        installed = Draft.__init__
        enable_tendem_quantization(Draft)
        self.assertIs(Draft.__init__, installed)
        metadata = {"quant_algo": "NVFP4", "producer": {"name": "ax-tendem nvfp4_drafter.py, axquant.nvfp4 RTN"}}
        config = SimpleNamespace(quantization_config=metadata)
        method = object()
        self.assertEqual(Draft(config, method, "draft").load_args, (True, method, "draft"))
        self.assertEqual(Draft(SimpleNamespace()).load_args, (False, None, ""))
        other = SimpleNamespace(quantization_config={**metadata, "producer": {"name": "other"}})
        self.assertEqual(Draft(other, method).load_args, (False, method, ""))
        with self.assertRaisesRegex(ValueError, "ModelOpt FP4"):
            Draft(config)

    def test_respects_upstream_quantization_support(self):
        class NativeDraft:
            supports_quantization = True

        constructor = NativeDraft.__init__
        enable_tendem_quantization(None)
        enable_tendem_quantization(NativeDraft)
        self.assertIs(NativeDraft.__init__, constructor)


class PairingRecordTest(unittest.TestCase):
    def test_the_record_supplies_the_trained_block_without_a_flag(self):
        result = plan(args(), {}, QWEN38_27B_NVFP4, DFLASH2, capability=RTX, pairing=PAIRING)
        self.assertEqual(result.args["speculative_num_draft_tokens"][0], 16)
        self.assertEqual(result.env["FC1_DRAFT_BLOCK"], ("16", PAIRING_REASON))
        self.assertTrue(any("block_size 8" in note and "pairing record" in note for note in result.notes),
                        result.notes)

    def test_an_explicit_flag_still_wins(self):
        for block in (8, 16):
            with self.subTest(block=block):
                result = plan(args(speculative_num_draft_tokens=block), {}, QWEN38_27B_NVFP4, DFLASH2,
                              capability=RTX, pairing=PAIRING)
                self.assertNotIn("speculative_num_draft_tokens", result.args)
                self.assertEqual(result.env["FC1_DRAFT_BLOCK"][0], str(block))

    def test_a_contradictory_draft_block_environment_is_refused(self):
        with self.assertRaisesRegex(LaunchConfigError, "FC1_DRAFT_BLOCK=8.*they must match"):
            plan(args(), {"FC1_DRAFT_BLOCK": "8"}, QWEN38_27B_NVFP4, DFLASH2, capability=RTX, pairing=PAIRING)

    def test_an_unknown_schema_is_ignored_with_a_note(self):
        result = plan(args(), {}, QWEN38_27B_NVFP4, DFLASH2, capability=RTX, pairing={"schema": "other-v9"})
        self.assertTrue(any("unknown schema" in note for note in result.notes))
        self.assertNotIn("speculative_num_draft_tokens", result.args)
        self.assertEqual(result.env["FC1_DRAFT_BLOCK"][0], "8")   # today's behaviour

    def test_parity_and_verified_keep_their_measured_block(self):
        parity = plan(args(), {"AX_NVFP4_VERIFY_PARITY": "1"}, QWEN38_27B_NVFP4, DFLASH2,
                      capability=RTX, pairing=PAIRING)
        self.assertNotIn("speculative_num_draft_tokens", parity.args)
        self.assertEqual(parity.env["FC1_DRAFT_BLOCK"][0], "8")
        verified = plan(args(speculative_num_draft_tokens=8), {"AX_QUALITY_PROFILE": "verified", "AX_TREE": "0"},
                        QWEN38_27B_NVFP4, DFLASH2, capability=RTX, pairing=PAIRING, runtime="0.5.23")
        self.assertNotIn("speculative_num_draft_tokens", verified.args)
        self.assertEqual(verified.env["FC1_DRAFT_BLOCK"][0], "8")

    def test_target_and_requirement_notes(self):
        record = {**PAIRING, "requires": ["a DFlash2 class that accepts NVFP4"]}
        result = plan(args(model_path="other/model"), {}, QWEN38_27B_NVFP4, DFLASH2,
                      capability=RTX, pairing=record)
        self.assertTrue(any("not other/model" in note for note in result.notes))
        self.assertTrue(any("accepts NVFP4" in note for note in result.notes))
        pinned = plan(args(model_path="RadixArk/Qwen3.8-27B-NVFP4", revision="abc"), {},
                      QWEN38_27B_NVFP4, DFLASH2, capability=RTX, pairing=PAIRING)
        self.assertTrue(any("pins target revision 319f" in note for note in pinned.notes))
        matched = plan(args(model_path="RadixArk/Qwen3.8-27B-NVFP4", revision="319f"), {},
                       QWEN38_27B_NVFP4, DFLASH2, capability=RTX, pairing=PAIRING)
        self.assertFalse(any("target" in note and "pairing record" in note for note in matched.notes),
                         matched.notes)

    def test_invalid_record_values_fall_back_to_the_drafter_config(self):
        for serve in ({}, {"speculative_num_draft_tokens": "x"}, {"speculative_num_draft_tokens": 0},
                      {"speculative_num_draft_tokens": -4}, "invalid"):
            with self.subTest(serve=serve):
                self.assertIsNone(pairing_block_size({"serve": serve}))
        result = plan(args(), {}, QWEN38_27B_NVFP4, DFLASH2, capability=RTX,
                      pairing={**PAIRING, "serve": {"speculative_num_draft_tokens": "x"}})
        self.assertNotIn("speculative_num_draft_tokens", result.args)
        self.assertEqual(result.env["FC1_DRAFT_BLOCK"][0], "8")

    def test_doctor_reads_the_record(self):
        argv = ["target", "--speculative-algorithm", TREE, "--speculative-draft-model-path", "draft"]
        files = {("target", "config.json"): QWEN38_27B_NVFP4, ("draft", "config.json"): DFLASH2,
                 ("draft", "tendem.json"): PAIRING}
        report = doctor.diagnose(doctor.parse(argv), {},
                                 load=lambda path, name, revision=None: files.get((path, name)),
                                 capability=RTX, sglang="1.0.0")
        self.assertEqual(report["errors"], [], report)
        self.assertEqual(report["drafter"]["pairing"], "tendem-pairing-v1")
        self.assertEqual(report["derived"]["args"]["speculative_num_draft_tokens"]["value"], 16)
        self.assertEqual(report["derived"]["env"]["FC1_DRAFT_BLOCK"]["value"], "16")
        self.assertTrue(any("not target" in note for note in report["derived"]["notes"]), report["derived"]["notes"])


    def test_the_alias_flag_also_wins_over_the_record(self):
        result = plan(args(speculative_dflash_block_size=8), {}, QWEN38_27B_NVFP4, DFLASH2,
                      capability=RTX, pairing=PAIRING)
        self.assertNotIn("speculative_num_draft_tokens", result.args)
        self.assertEqual(result.env["FC1_DRAFT_BLOCK"][0], "8")   # not the record's 16
        with_env = plan(args(speculative_dflash_block_size=8), {"FC1_DRAFT_BLOCK": "8"},
                        QWEN38_27B_NVFP4, DFLASH2, capability=RTX, pairing=PAIRING)
        self.assertNotIn("speculative_num_draft_tokens", with_env.args)   # no error, the user's 8 stands

    def test_the_record_launch_matches_the_flag_launch_on_every_route(self):
        tree_env = {"AX_SSM_POSITIONS": "8", "AX_CHAIN_WIDTH": "8", "AX_CHAIN_GRAPH_WIDTHS": "8"}
        launch = dict(max_running_requests=8, disable_radix_cache=True)
        for capability in ((12, 0), (11, 0), (10, 0)):
            for extra in ({}, {"AX_GDN_CHAIN_REPLAY": "1"}):
                with self.subTest(capability=capability, extra=extra):
                    environ = {**tree_env, **extra}
                    record = plan(args(**launch), environ, QWEN38_27B_NVFP4, DFLASH2,
                                  capability=capability, pairing=PAIRING)
                    flag = plan(args(**launch, speculative_num_draft_tokens=16), environ,
                                QWEN38_27B_NVFP4, DFLASH2, capability=capability)
                    self.assertEqual({name: value for name, (value, _) in record.args.items()
                                      if name != "speculative_num_draft_tokens"},
                                     {name: value for name, (value, _) in flag.args.items()})
                    # Only the record launch declares the flag; the flag launch already carries it.
                    self.assertEqual(record.args["speculative_num_draft_tokens"][0], 16)
                    # Not vacuous equality: replay really is planned on this multi-slot launch.
                    self.assertIn("enable_linear_replayssm_spec", record.args)
                    self.assertEqual({name: value for name, (value, _) in record.env.items()},
                                     {name: value for name, (value, _) in flag.env.items()})

    def test_auto_defaults_off_ignores_the_record_even_with_replay(self):
        result = plan(args(), {"AX_AUTO_DEFAULTS": "0"}, QWEN38_27B_NVFP4, DFLASH2,
                      capability=RTX, pairing=PAIRING)
        self.assertEqual(result.args, {})
        with self.assertRaisesRegex(LaunchConfigError, "--speculative-num-draft-tokens"):
            plan(args(), {"AX_AUTO_DEFAULTS": "0", "AX_GDN_CHAIN_REPLAY": "1"},
                 QWEN38_27B_NVFP4, DFLASH2, capability=RTX, pairing=PAIRING)

    def test_native_dflash_declares_the_block_with_the_same_note(self):
        result = plan(args("DFLASH", disable_radix_cache=True), {}, QWEN38_27B_NVFP4, DFLASH2,
                      capability=RTX, pairing=PAIRING)
        self.assertEqual(result.args["speculative_num_draft_tokens"][0], 16)
        self.assertNotIn("FC1_DRAFT_BLOCK", result.env)   # tree-only
        self.assertTrue(any("block_size 8" in note and "pairing record" in note for note in result.notes))

    def test_native_qwen4_uses_pairing_before_applying_width_default(self):
        target = {"architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe",
                  "text_config": {"num_experts": 256},
                  "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"}}
        record = {**PAIRING, "serve": {"speculative_num_draft_tokens": 8}}
        for slots in (4, 8):
            with self.subTest(slots=slots):
                launch = args("DFLASH", max_running_requests=slots)
                ordinary = plan(launch, {}, target, DFLASH2, capability=RTX)
                self.assertEqual(ordinary.args["speculative_dflash_block_size"][0], 4)
                paired = plan(launch, {}, target, DFLASH2, capability=RTX, pairing=record)
                self.assertEqual(paired.args["speculative_num_draft_tokens"][0], 8)
                self.assertNotIn("speculative_dflash_block_size", paired.args)
                self.assertEqual(paired.args["cuda_graph_bs_prefill"][0], [32, 64, 128, 256])
                self.assertEqual("min_free_slots_delay" in paired.args, slots == 8)
                launch.speculative_dflash_block_size = 4
                explicit = plan(launch, {}, target, DFLASH2, capability=RTX, pairing=record)
                self.assertNotIn("speculative_num_draft_tokens", explicit.args)

    def test_verified_without_a_flag_is_refused_as_before(self):
        with self.assertRaisesRegex(LaunchConfigError, "draft-tokens 8, got None"):
            plan(args(), {"AX_QUALITY_PROFILE": "verified", "AX_TREE": "0"}, QWEN38_27B_NVFP4, DFLASH2,
                 capability=RTX, pairing=PAIRING, runtime="0.5.23")

    def test_malformed_records_never_crash_the_launch(self):
        for record in (["not", "a", "dict"], "text", 7,
                       {"schema": "tendem-pairing-v1", "target": "repo/x"},
                       {"schema": "tendem-pairing-v1", "requires": "abc"},
                       {"schema": "tendem-pairing-v1", "requires": 5}):
            with self.subTest(record=record):
                result = plan(args(), {}, QWEN38_27B_NVFP4, DFLASH2, capability=RTX, pairing=record)
                self.assertEqual(result.env["FC1_DRAFT_BLOCK"][0], "8")   # the drafter config fallback
        self.assertFalse(any(len(note) < 30 for note in result.notes))   # no per-character requires notes

    def test_boolean_and_fractional_blocks_are_not_a_width(self):
        for value in (True, False, 16.7):
            with self.subTest(value=value):
                self.assertIsNone(pairing_block_size({"serve": {"speculative_num_draft_tokens": value}}))
        self.assertEqual(pairing_block_size({"serve": {"speculative_num_draft_tokens": 16.0}}), 16)

    def test_an_unpinned_revision_is_noted_not_called_a_mismatch(self):
        result = plan(args(model_path="RadixArk/Qwen3.8-27B-NVFP4"), {}, QWEN38_27B_NVFP4, DFLASH2,
                      capability=RTX, pairing=PAIRING)
        self.assertTrue(any("names no revision" in note for note in result.notes), result.notes)

    def test_doctor_reports_only_a_record_it_actually_uses(self):
        argv = ["target", "--speculative-algorithm", TREE, "--speculative-draft-model-path", "draft"]
        files = {("target", "config.json"): QWEN38_27B_NVFP4, ("draft", "config.json"): DFLASH2,
                 ("draft", "tendem.json"): {"schema": "other-v9"}}
        report = doctor.diagnose(doctor.parse(argv), {},
                                 load=lambda path, name, revision=None: files.get((path, name)),
                                 capability=RTX, sglang="1.0.0")
        self.assertIsNone(report["drafter"]["pairing"])
        self.assertTrue(any("unknown schema" in note for note in report["derived"]["notes"]))

    def test_sm110_early_and_late_hooks_agree_on_the_record_launch(self):
        import os
        from unittest.mock import patch
        from types import ModuleType
        from ax_engine_sglang import defaults

        events, hooks = [], {}
        fake = {name: ModuleType(name) for name in (
            "sglang", "sglang.srt", "sglang.srt.arg_groups", "sglang.srt.arg_groups.overrides",
            "sglang.srt.arg_groups.resolution_hooks", "sglang.srt.model_executor",
            "sglang.srt.model_executor.cuda_graph_config")}
        fake["sglang.srt.arg_groups.overrides"].declare_resolution = (
            lambda server_args, source, **fields: events.append(fields))
        fake["sglang.srt.arg_groups.overrides"].resolving_view = (
            lambda server_args: SimpleNamespace(cuda_graph_config={}))
        fake["sglang.srt.arg_groups.resolution_hooks"].register_resolution_hook = (
            lambda name: lambda hook: hooks.setdefault(name, hook))
        graph = fake["sglang.srt.model_executor.cuda_graph_config"]
        graph.Backend, graph.Phase = SimpleNamespace(DISABLED="disabled"), SimpleNamespace(PREFILL="prefill",
                                                                                         DECODE="decode")
        graph.with_phase = lambda config, phase, **changes: {**config, phase: changes}
        files = {("target", "config.json"): QWEN38_27B_NVFP4, ("draft", "config.json"): DFLASH2,
                 ("draft", "tendem.json"): PAIRING}
        launch = args(model_path="target", speculative_draft_model_path="draft")
        with patch.dict(sys.modules, fake), patch.dict(os.environ, {"FC1_DRAFT_BLOCK": "16"}, clear=True), \
                patch.object(defaults, "read_json", side_effect=lambda p, f, r=None: files.get((p, f))), \
                patch.dict(defaults.resolve.__kwdefaults__,
                           {"load": lambda p, f, r=None: files.get((p, f))}), \
                patch.object(defaults, "device_capability", return_value=(11, 0)), \
                patch.object(defaults, "describe", return_value=""):
            self.assertTrue(defaults.install())
            hooks["handle_attention_backend_compatibility"](launch, lambda server_args: None)
            hooks["handle_moe_kernel_config"](launch, lambda server_args: None)
        # The early hook planned with the record's 16, exactly as with the flag: Triton is declared
        # early and survives the late resolve(). Without resolve_attention() reading the record, the
        # early plan would see config 8 against FC1_DRAFT_BLOCK=16, refuse it and drop the choice.
        self.assertEqual(events[0], {"attention_backend": "triton"})
        self.assertEqual(events[-1].get("attention_backend"), "triton", events)


    def test_doctor_replay_eligibility_matches_the_flag_launch(self):
        for algorithm in (TREE, "DFLASH"):
            with self.subTest(algorithm=algorithm):
                argv = ["target", "--speculative-algorithm", algorithm,
                        "--speculative-draft-model-path", "draft", "--disable-radix-cache"]
                files = {("target", "config.json"): QWEN38_27B_NVFP4, ("draft", "config.json"): DFLASH2,
                         ("draft", "tendem.json"): PAIRING}
                load = lambda path, name, revision=None: files.get((path, name))
                record = doctor.diagnose(doctor.parse(argv), {}, load=load, capability=RTX, sglang="1.0.0")
                flag = doctor.diagnose(doctor.parse(argv + ["--speculative-num-draft-tokens", "16"]), {},
                                       load=load, capability=RTX, sglang="1.0.0")
                self.assertTrue(record["gdn_chain_replay"]["eligible"], record["gdn_chain_replay"])
                self.assertEqual(record["gdn_chain_replay"]["eligible"], flag["gdn_chain_replay"]["eligible"])
                self.assertEqual(record["errors"], flag["errors"])


if __name__ == "__main__":
    unittest.main()
