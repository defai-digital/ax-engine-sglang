from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ax_engine_sglang import doctor
from ax_engine_sglang.defaults import LaunchConfigError, plan
from ax_engine_sglang.tendem import PAIRING_REASON, enable_tendem_quantization, pairing_block_size

QWEN38_27B_NVFP4 = {"architectures": ["Qwen3_5ForConditionalGeneration"],
                    "text_config": {"model_type": "qwen3_5_text", "linear_num_value_heads": 48,
                                    "layer_types": ["linear_attention"] * 48 + ["full_attention"] * 16},
                    "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"}}
DFLASH2 = {"architectures": ["DFlash2DraftModel"], "dflash_config": {"block_size": 8}}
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


class TendemDraftTest(unittest.TestCase):
    def test_quantization_is_per_drafter_instance(self):
        class Draft:
            supports_quantization = False

            def __init__(self, config, quant_config=None, prefix=""):
                self.load_args = self.supports_quantization, quant_config, prefix

        enable_tendem_quantization(Draft)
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
