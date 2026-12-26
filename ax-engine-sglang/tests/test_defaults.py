"""Launch defaults derived from the checkpoint and GPU (ax_engine_sglang/defaults.py), offline."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ax_engine_sglang.defaults import LaunchConfigError, plan, resolve, resolve_attention, tree_attention_sm110

# Excerpts of the published config.json files.
QWEN35_9B = {"architectures": ["Qwen3_5ForConditionalGeneration"],
             "text_config": {"model_type": "qwen3_5_text", "linear_num_value_heads": 32,
                             "layer_types": ["linear_attention"] * 24 + ["full_attention"] * 8}}
QWEN38_27B = {"architectures": ["Qwen3_5ForConditionalGeneration"],
              "text_config": {"model_type": "qwen3_5_text", "linear_num_value_heads": 48,
                              "linear_key_head_dim": 128, "linear_value_head_dim": 128,
                              "layer_types": ["linear_attention"] * 48 + ["full_attention"] * 16}}
QWEN38_27B_NVFP4 = {**QWEN38_27B, "quantization_config": {"quant_method": "modelopt",
                                                          "quant_algo": "MIXED_PRECISION"}}
FLASH_NEXT = {"architectures": ["Qwen4ExpForConditionalGeneration"],
              "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"},
              "text_config": {"model_type": "qwen4_exp_text", "num_experts": 512,
                              "linear_num_value_heads": 48,
                              "layer_types": ["linear_attention"] * 36 + ["full_attention"] * 12}}
DFLASH = {"architectures": ["DFlashDraftModel"], "dflash_config": {"block_size": 16}}
DFLASH2 = {"architectures": ["DFlash2DraftModel"], "dflash_config": {"block_size": 8}}
QWEN4_35B = {"architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe",
             "text_config": {"model_type": "qwen4_moe_text", "num_experts": 256,
                             "linear_num_value_heads": 32, "linear_key_head_dim": 128,
                             "linear_value_head_dim": 128,
                             "layer_types": ["linear_attention"] * 30 + ["full_attention"] * 10},
             "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"}}


def args(algorithm="FC1_DFLASH_TREE", **values):
    base = dict(speculative_algorithm=algorithm, speculative_num_draft_tokens=16,
                moe_runner_backend="auto", speculative_moe_runner_backend=None,
                max_running_requests=None, cuda_graph_max_bs_decode=None)
    base.update(values)
    return SimpleNamespace(**base)


def env_of(result):
    return {name: value for name, (value, _) in result.env.items()}


class Qwen4MTP3Tests(unittest.TestCase):
    env = {"AX_QWEN4_MTP3": "1"}

    def test_qwen4_mtp3_leaves_native_settings_intact(self):
        launch = args("NEXTN", speculative_num_steps=3, speculative_eagle_topk=1,
                      speculative_num_draft_tokens=4)
        result = plan(launch, self.env, QWEN4_35B, None, capability=(10, 0))
        self.assertEqual(result.args, {})
        self.assertEqual(result.env, {})
        self.assertIn("SGLang's MTP worker", result.notes[0])

    def test_qwen4_mtp3_refuses_mismatched_route(self):
        with self.assertRaisesRegex(LaunchConfigError, "native NEXTN/MTP"):
            plan(args("DFLASH"), self.env, QWEN4_35B, DFLASH2)
        with self.assertRaisesRegex(LaunchConfigError, "speculative-num-steps 3"):
            plan(args("NEXTN", speculative_num_steps=2), self.env, QWEN4_35B, None)
        with self.assertRaisesRegex(LaunchConfigError, "not an external drafter"):
            plan(args("NEXTN", speculative_draft_model_path="external"), self.env, QWEN4_35B, None)
        with self.assertRaisesRegex(LaunchConfigError, "AX_QWEN4_STABLE_HC"):
            plan(args("NEXTN", speculative_num_steps=3, speculative_eagle_topk=1,
                      speculative_num_draft_tokens=4),
                 {**self.env, "AX_QWEN4_STABLE_HC": "1"}, QWEN4_35B, None, capability=(12, 0))


class TreeDefaultsTests(unittest.TestCase):
    def test_27b_dflash2_gets_measured_tree_and_target_shape(self):
        result = plan(args(), {}, QWEN38_27B, DFLASH2)
        env = env_of(result)
        self.assertEqual((env["AX_GDN_LAYERS"], env["AX_GDN_HEADS"]), ("48", "48"))
        self.assertEqual(env["FC1_DRAFT_BLOCK"], "16")   # the launch flag, not the drafter's 8
        self.assertEqual(env["AX_LATTICE"], "1")
        for name, value in dict(FC1_TREE64="1", FC1_BRANCH_PILOT="1", FC1_OURS="1", FC1_FUSED="1",
                                AX_FAST="1", FC1_TREE_N="32", FC1_COMPILE_BUILD="1").items():
            self.assertEqual(env[name], value)
        self.assertEqual(result.args["max_running_requests"][0], 1)
        self.assertEqual(result.args["cuda_graph_max_bs_decode"][0], 1)
        self.assertNotIn("moe_runner_backend", result.args)   # dense target

    def test_invalid_nested_target_configs_fail_planning_and_resolution(self):
        cases = ({**QWEN38_27B, "text_config": "x"},
                 {**QWEN38_27B, "text_config": {**QWEN38_27B["text_config"],
                                                "linear_num_value_heads": "nope"}})
        for target in cases:
            with self.subTest(target=target):
                with self.assertRaisesRegex(LaunchConfigError, "invalid target config.json.*text_config"):
                    plan(args(), {}, target, DFLASH2)
                launch = args(model_path="target", speculative_draft_model_path="draft")
                load = lambda path, name, revision=None: target if path == "target" else DFLASH2
                with self.assertRaisesRegex(LaunchConfigError, "invalid target config.json.*text_config"):
                    resolve(launch, environ={}, load=load, capability=(12, 0))

    def test_single_request_default_preserves_explicit_decode_graph_settings(self):
        for values in ({"cuda_graph_bs_decode": [1, 4]},
                       {"cuda_graph_config": {"decode": {"max_bs": 4}}},
                       {"cuda_graph_backend_decode": "disabled"}):
            with self.subTest(values=values):
                result = plan(args(**values), {}, QWEN38_27B, DFLASH2)
                self.assertEqual(result.args["max_running_requests"][0], 1)
                self.assertNotIn("cuda_graph_max_bs_decode", result.args)

    def test_lattice_tree_gets_the_measured_tree_temperature(self):
        result = plan(args(), {}, QWEN38_27B, DFLASH2)
        env = env_of(result)
        self.assertEqual(env["AX_TREE_TEMP"], "1.55")
        from ax_engine_sglang.config import PluginConfig
        self.assertEqual(PluginConfig.from_env(env).tree_temp, 1.55)   # the defaults pass validation
        for capability in ((9, 0), (10, 0), (12, 0)):   # a drafter property: the same on every GPU
            self.assertEqual(env_of(plan(args(), {}, QWEN38_27B, DFLASH2, capability=capability))["AX_TREE_TEMP"],
                             "1.55")
        self.assertNotIn("AX_TREE_TEMP", env_of(plan(args(), {"AX_TREE_TEMP": "1"}, QWEN38_27B, DFLASH2)))
        self.assertNotIn("AX_TREE_TEMP", env_of(plan(args(algorithm="DFLASH"), {}, QWEN38_27B, DFLASH2)))
        self.assertNotIn("AX_TREE_TEMP", env_of(plan(args(), {"AX_TREE": "0"}, QWEN38_27B, DFLASH2)))  # chain only
        with tempfile.NamedTemporaryFile(suffix=".npz") as table:   # DFlash (v1): n-gram trees, no lattice
            env = env_of(plan(args(), {"FC1_NGRAM_PATH": table.name}, QWEN35_9B, DFLASH))
        self.assertNotIn("AX_TREE_TEMP", env)

    def test_parity_tree_keeps_the_unshaped_lattice(self):
        environ = {"AX_NVFP4_VERIFY_PARITY": "1"}
        result = plan(args(attention_backend=None, fp4_gemm_runner_backend="auto", linear_attn_verify_backend=None),
                      environ, QWEN38_27B_NVFP4, DFLASH2)
        self.assertNotIn("AX_TREE_TEMP", env_of(result))

    def test_dense_nvfp4_on_sm12_gets_the_cutedsl_fp4_gemms(self):
        for algorithm in ("FC1_DFLASH_TREE", "DFLASH", None):
            with self.subTest(algorithm=algorithm):
                result = plan(args(algorithm), {"AX_TREE": "0"} if algorithm else {}, QWEN38_27B_NVFP4, DFLASH2,
                              capability=(12, 0))
                self.assertEqual(result.args["fp4_gemm_runner_backend"][0], "flashinfer_cutedsl")
        self.assertEqual(plan(args(fp4_gemm_runner_backend="auto"), {}, QWEN38_27B_NVFP4, DFLASH2,
                              capability=(12, 0)).args["fp4_gemm_runner_backend"][0], "flashinfer_cutedsl")
        unchanged = (
            (args(fp4_gemm_runner_backend="flashinfer_cutlass"), {}, QWEN38_27B_NVFP4, (12, 0)),   # explicit
            (args(), {}, QWEN38_27B_NVFP4, (10, 0)),     # SM100: auto already picks cute-dsl
            (args(), {}, QWEN38_27B_NVFP4, (9, 0)),      # SM90: Marlin
            (args(), {}, QWEN38_27B_NVFP4, (11, 0)),     # Jetson Thor: FlashInfer has no cute-dsl mm_fp4 for SM110
            (args(), {}, QWEN38_27B, (12, 0)),           # BF16 target
            (args("EAGLE", speculative_num_draft_tokens=None), {}, FLASH_NEXT, (12, 0)),   # MoE: not measured
        )
        for launch, environ, target, capability in unchanged:
            with self.subTest(capability=capability, target=target is FLASH_NEXT):
                drafter = None if target is FLASH_NEXT else DFLASH2
                result = plan(launch, environ, target, drafter, capability=capability)
                self.assertNotIn("fp4_gemm_runner_backend", result.args)

    def test_parity_keeps_cutlass_on_sm12(self):
        result = plan(args(attention_backend=None, fp4_gemm_runner_backend="auto", linear_attn_verify_backend=None),
                      {"AX_NVFP4_VERIFY_PARITY": "1"}, QWEN38_27B_NVFP4, DFLASH2, capability=(12, 0))
        self.assertEqual(result.args["fp4_gemm_runner_backend"][0], "flashinfer_cutlass")

    def test_explicit_settings_win_and_are_not_reported_as_auto(self):
        environ = {"FC1_TREE_N": "64", "AX_FAST": "0", "AX_GDN_LAYERS": "48"}
        result = plan(args(max_running_requests=16), environ, QWEN38_27B, DFLASH2)
        env = env_of(result)
        self.assertNotIn("FC1_TREE_N", env)
        self.assertNotIn("AX_FAST", env)
        self.assertNotIn("AX_GDN_LAYERS", env)
        self.assertNotIn("max_running_requests", result.args)

    def test_contradicting_gdn_shape_or_block_stops_launch(self):
        with self.assertRaisesRegex(LaunchConfigError, "AX_GDN_LAYERS=24 but the target has 48"):
            plan(args(), {"AX_GDN_LAYERS": "24"}, QWEN38_27B, DFLASH2)
        with self.assertRaisesRegex(LaunchConfigError, "FC1_DRAFT_BLOCK=24 but the draft block is 16"):
            plan(args(), {"FC1_DRAFT_BLOCK": "24"}, QWEN38_27B, DFLASH2)

    def test_block_falls_back_to_the_drafter_config(self):
        result = plan(args(speculative_num_draft_tokens=None), {}, QWEN38_27B, DFLASH2)
        self.assertEqual(env_of(result)["FC1_DRAFT_BLOCK"], "8")

    def test_dflash_v1_needs_the_ngram_table(self):
        with self.assertRaisesRegex(LaunchConfigError, "ngram_counts.npz"):
            plan(args(), {"FC1_NGRAM_PATH": "/nonexistent/ngram.npz"}, QWEN35_9B, DFLASH)
        with self.assertRaisesRegex(LaunchConfigError, "needs a DFlash2 drafter"):
            plan(args(), {"AX_LATTICE": "1"}, QWEN35_9B, DFLASH)
        with tempfile.NamedTemporaryFile(suffix=".npz") as table:
            env = env_of(plan(args(), {"FC1_NGRAM_PATH": table.name}, QWEN35_9B, DFLASH))
        self.assertEqual((env["AX_GDN_LAYERS"], env["AX_GDN_HEADS"]), ("24", "32"))
        self.assertNotIn("AX_LATTICE", env)

    def test_tree_refuses_qwen4_exp(self):
        with self.assertRaisesRegex(LaunchConfigError, "does not support Qwen4-Exp"):
            plan(args(), {}, FLASH_NEXT, DFLASH2)

    def test_qwen4_sm120_deterministic_qsa_defaults_to_working_selector(self):
        for algorithm in (None, "DFLASH"):
            with self.subTest(algorithm=algorithm):
                launch = args(algorithm, enable_deterministic_inference=True)
                result = plan(launch, {}, QWEN4_35B, DFLASH2, capability=(12, 0))
                self.assertEqual(env_of(result)["AX_QSA_STABLE_TOPK"], "1")
                self.assertNotIn("AX_QWEN4_STABLE_HC", result.env)
                for env in ({"AX_QSA_STABLE_TOPK": "0"}, {"AX_QSA_STABLE_TOPK": "1"},
                            {"AX_AUTO_DEFAULTS": "0"}):
                    self.assertNotIn("AX_QSA_STABLE_TOPK", plan(
                        launch, env, QWEN4_35B, DFLASH2, capability=(12, 0)).env)
                self.assertNotIn("AX_QSA_STABLE_TOPK", plan(
                    launch, {}, QWEN4_35B, DFLASH2, capability=(11, 0)).env)
                self.assertNotIn("AX_QSA_STABLE_TOPK", plan(
                    launch, {}, QWEN38_27B_NVFP4, DFLASH2, capability=(12, 0)).env)
                self.assertNotIn("AX_QSA_STABLE_TOPK", plan(
                    launch, {}, {**QWEN4_35B, "quantization_config": {}}, DFLASH2, capability=(12, 0)).env)
        self.assertNotIn("AX_QSA_STABLE_TOPK", plan(args(None), {}, QWEN4_35B, None, capability=(12, 0)).env)
        for outside in ({"tp_size": 2}, {"pp_size": 2}, {"dp_size": 2}, {"device": "cpu"}):
            with self.subTest(outside=outside):
                self.assertNotIn("AX_QSA_STABLE_TOPK", plan(
                    args(None, enable_deterministic_inference=True, **outside), {},
                    QWEN4_35B, None, capability=(12, 0)).env)

    def test_thor_deterministic_dflash_avoids_fa3_and_deepgemm(self):
        name = "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM"

        def select(target=QWEN4_35B, sm=(11, 0), env=None, algorithm="DFLASH", **kw):
            kw.setdefault("enable_deterministic_inference", True)
            return plan(args(algorithm, **kw), env or {}, target, DFLASH2, capability=sm)

        result = select()
        self.assertEqual(result.args["attention_backend"][0], "flashinfer")
        self.assertEqual(result.args["moe_runner_backend"][0], "flashinfer_cutlass")
        self.assertEqual(env_of(result), {name: "0"})
        implied = select(enable_deterministic_inference=False, rl_on_policy_target="fsdp")
        self.assertEqual(implied.args, result.args)
        self.assertEqual(env_of(implied), {name: "0"})
        for settings in ({"attention_backend": "triton"},
                         {"prefill_attention_backend": "triton", "decode_attention_backend": "flashinfer"}):
            custom = select(**settings)
            self.assertNotIn("attention_backend", custom.args)
            self.assertEqual(env_of(custom), {name: "0"})
        for flag in ("prefill_attention_backend", "decode_attention_backend"):
            custom = select(**{flag: "triton"})
            self.assertNotIn(flag, custom.args)
            self.assertEqual(custom.args["attention_backend"][0], "flashinfer")
        for value in ("0", "1"):
            explicit = select(env={name: value})
            self.assertNotIn(name, explicit.env)
            self.assertEqual(any(name in note for note in explicit.notes), value == "1")
        for changes in ({"enable_deterministic_inference": False}, {"device": "cpu"}, {"sm": (12, 0)},
                        {"sm": (11, 1)}, {"sm": None}, {"tp_size": 2}, {"dp_size": 2}, {"pp_size": 2},
                        {"algorithm": None}, {"env": {"AX_AUTO_DEFAULTS": "0"}},
                        {"target": QWEN38_27B_NVFP4}, {"target": {**QWEN4_35B, "quantization_config": {}}}):
            with self.subTest(changes=changes):
                other = select(**changes)
                self.assertNotIn(name, other.env)
                self.assertNotIn("attention_backend", other.args)

    def test_thor_deterministic_prefill_fits_one_flashinfer_split(self):
        name = "SGLANG_FLASHINFER_PREFILL_SPLIT_TILE_SIZE"

        def select(split=None, chunk=1024, sm=(11, 0), **kw):
            kw.setdefault("enable_deterministic_inference", True)
            env = {name: split} if split is not None else {}
            return plan(args("DFLASH", chunked_prefill_size=chunk, **kw), env,
                        QWEN4_35B, DFLASH2, capability=sm)

        for options in ({}, {"chunk": 2048}, {"split": " "}, {"split": "invalid"}, {"split": "8192"},
                        {"split": "0"}, {"split": "-1", "chunk": None},
                        {"decode_attention_backend": "triton"},
                        {"attention_backend": "flashinfer", "decode_attention_backend": "triton"},
                        {"attention_backend": "triton", "prefill_attention_backend": "flashinfer"}):
            with self.subTest(options=options), self.assertRaisesRegex(LaunchConfigError, name):
                select(**options)
        for options in ({"chunk": None}, {"chunk": -1}, {"chunk": 0}, {"chunk": 4096}, {"chunk": 6144},
                        {"split": "1024"}, {"split": " 512 "}, {"enable_deterministic_inference": False},
                        {"disaggregation_mode": "decode"}, {"tp_size": 2}, {"sm": (12, 0)},
                        {"attention_backend": "flashinfer", "prefill_attention_backend": "triton"},
                        {"prefill_attention_backend": "triton"}):
            with self.subTest(options=options):
                self.assertNotIn("chunked_prefill_size", select(**options).args)

    def test_qwen4_dflash_defaults_draft_kv_without_legacy_tuning(self):
        for capability in ((10, 0), (12, 0)):
            result = plan(args("DFLASH", max_running_requests=8, chunked_prefill_size=4096), {},
                          QWEN4_35B, DFLASH2, capability=capability)
            expected = {"speculative_draft_kv_cache_dtype": "bf16"}
            if capability == (12, 0):   # the bucket bound applies even to an unmeasured explicit width
                expected.update(cuda_graph_bs_prefill=[32, 64, 128, 256])
            self.assertEqual({name: value for name, (value, _) in result.args.items()}, expected)
            self.assertEqual(result.env, {})
        self.assertEqual(plan(args("DFLASH"), {"AX_AUTO_DEFAULTS": "0"}, QWEN4_35B, DFLASH2).args, {})

    def test_thor_qwen4_draft_vocabulary_keeps_native_verification(self):
        env = {"AX_QWEN4_STABLE_HC": "1", "AX_DFLASH_DRAFT_VOCAB": "1"}
        result = plan(args("DFLASH"), env, QWEN4_35B, DFLASH2, capability=(11, 0))
        self.assertEqual(result.args["moe_runner_backend"][0], "flashinfer_cutlass")
        self.assertNotIn("AX_GDN_CHAIN_REPLAY", result.env)
        self.assertNotIn("speculative_num_draft_tokens", result.args)
        for launch, draft, capability in (
            (args("FC1_DFLASH_TREE"), DFLASH2, (11, 0)),
            (args("DFLASH", enable_deterministic_inference=True), DFLASH2, (11, 0)),
            (args("DFLASH", rl_on_policy_target="fsdp"), DFLASH2, (11, 0)),
            (args("DFLASH"), DFLASH, (11, 0)), (args("DFLASH"), DFLASH2, (12, 0)),
        ):
            with self.subTest(launch=launch, draft=draft, sm=capability):
                with self.assertRaisesRegex(LaunchConfigError, "AX_DFLASH_DRAFT_VOCAB"):
                    plan(launch, env, QWEN4_35B, draft, capability=capability)

    def test_explicit_draft_subset_is_validated_even_with_defaults_disabled(self):
        env = {"AX_QWEN4_STABLE_HC": "1", "AX_DFLASH_DRAFT_VOCAB": "1", "AX_AUTO_DEFAULTS": "0"}
        configs = {("target", "config.json"): QWEN4_35B, ("draft", "config.json"): DFLASH2}

        def select(**flags):
            launch = args("DFLASH", model_path="target", speculative_draft_model_path="draft", **flags)
            return resolve(launch, environ=env, capability=(11, 0),
                           load=lambda path, name, revision: configs.get((path, name)))

        result = select()
        self.assertEqual(result.args, {})
        self.assertEqual(result.env, {})
        with self.assertRaisesRegex(LaunchConfigError, "AX_DFLASH_DRAFT_VOCAB"):
            select(enable_deterministic_inference=True)

    def test_explicit_stable_hc_is_validated_even_with_defaults_disabled(self):
        env = {"AX_QWEN4_STABLE_HC": "1", "AX_AUTO_DEFAULTS": "0"}
        configs = {("target", "config.json"): QWEN4_35B, ("draft", "config.json"): DFLASH2}
        launch = args("DFLASH", model_path="target", speculative_draft_model_path="draft")
        with self.assertRaisesRegex(LaunchConfigError, "SM110 or SM120"):
            resolve(launch, environ=env, capability=(10, 0),
                    load=lambda path, name, revision=None: configs.get((path, name)))

    def test_thor_qwen4_dflash2_selects_cutlass_for_the_target_only(self):
        launch = args("DFLASH", speculative_num_draft_tokens=4)
        for backend in (None, "auto"):
            launch.moe_runner_backend = backend
            result = plan(launch, {}, QWEN4_35B, DFLASH2, capability=(11, 0))
            self.assertEqual(result.args["moe_runner_backend"][0], "flashinfer_cutlass")
            self.assertNotIn("speculative_moe_runner_backend", result.args)
            self.assertEqual(result.args["speculative_draft_kv_cache_dtype"][0], "bf16")
            self.assertEqual(result.env, {})
        for override in ({"moe_runner_backend": "flashinfer_trtllm"}, {"tp_size": 2},
                         {"pp_size": 2}, {"dp_size": 2}, {"device": "cpu"}):
            with self.subTest(override=override):
                result = plan(args("DFLASH", **override), {}, QWEN4_35B, DFLASH2, capability=(11, 0))
                self.assertNotIn("moe_runner_backend", result.args)
        for draft in (None, DFLASH):
            result = plan(launch, {}, QWEN4_35B, draft, capability=(11, 0))
            self.assertEqual(result.args["moe_runner_backend"][0], "flashinfer_cutlass")
            self.assertNotIn("speculative_moe_runner_backend", result.args)
        for env, target, draft, sm in (
            ({"AX_AUTO_DEFAULTS": "0"}, QWEN4_35B, DFLASH2, (11, 0)),
            ({}, {**QWEN4_35B, "quantization_config": {}}, DFLASH2, (11, 0)),
            ({}, QWEN4_35B, DFLASH2, (11, 1)),
            ({}, QWEN4_35B, DFLASH2, (12, 0)),
        ):
            self.assertNotIn("moe_runner_backend", plan(launch, env, target, draft, capability=sm).args)

    def test_qwen4_dflash_admits_each_prefill_for_the_measured_route(self):
        launch = dict(max_running_requests=8, speculative_num_draft_tokens=None)
        for flags in ({}, {"speculative_num_draft_tokens": 8}, {"speculative_dflash_block_size": 8},
                      {"speculative_dflash_block_size": 4}, {"speculative_num_draft_tokens": 4}):
            result = plan(args("DFLASH", **{**launch, **flags}), {}, QWEN4_35B, DFLASH2, capability=(12, 0))
            self.assertEqual(result.args["min_free_slots_delay"][0], 1)
        disabled = plan(args("DFLASH", **launch), {"AX_AUTO_DEFAULTS": "0"}, QWEN4_35B, DFLASH2, capability=(12, 0))
        self.assertNotIn("min_free_slots_delay", disabled.args)
        for checkpoint in (
            {"dflash_config": {"block_size": 8.0}},
            {"block_size": 8, "dflash_config": {"block_size": 4}},
            {"dflash_config": None, "block_size": "8"},
            {"dflash_config": "invalid", "block_size": 8},
        ):
            with self.subTest(checkpoint=checkpoint):
                result = plan(args("DFLASH", **launch), {}, QWEN4_35B, {**DFLASH2, **checkpoint}, capability=(12, 0))
                self.assertEqual(result.args["min_free_slots_delay"][0], 1)
        for override, target, draft, sm in (
            ({"min_free_slots_delay": 2}, QWEN4_35B, DFLASH2, (12, 0)),
            ({"max_running_requests": 16}, QWEN4_35B, DFLASH2, (12, 0)),
            ({"tp_size": 2}, QWEN4_35B, DFLASH2, (12, 0)),
            ({"dp_size": 2}, QWEN4_35B, DFLASH2, (12, 0)),
            ({"speculative_dflash_block_size": 6}, QWEN4_35B, DFLASH2, (12, 0)),
            ({}, QWEN4_35B, {**DFLASH2, "dflash_config": {"block_size": "invalid"}}, (12, 0)),
            ({}, QWEN4_35B, DFLASH2, (12, 1)),
            ({}, QWEN4_35B, DFLASH, (12, 0)),
            ({}, {**QWEN4_35B, "quantization_config": {}}, DFLASH2, (12, 0)),
        ):
            result = plan(args("DFLASH", **{**launch, **override}), {}, target, draft, capability=sm)
            self.assertNotIn("min_free_slots_delay", result.args)

    def test_qwen4_dflash_sm120_defaults_the_measured_width_and_prefill_graphs(self):
        launch = dict(max_running_requests=8, speculative_num_draft_tokens=None)
        result = plan(args("DFLASH", **launch), {}, QWEN4_35B, DFLASH2, capability=(12, 0))
        self.assertEqual(result.args["speculative_dflash_block_size"][0], 4)
        self.assertIn("--speculative-dflash-block-size 8", result.args["speculative_dflash_block_size"][1])
        self.assertNotIn("cuda_graph_backend_prefill", result.args)
        self.assertEqual(result.args["cuda_graph_bs_prefill"][0], [32, 64, 128, 256])
        self.assertEqual(result.args["min_free_slots_delay"][0], 1)
        four_slots = plan(args("DFLASH", **{**launch, "max_running_requests": 4}), {},
                          QWEN4_35B, DFLASH2, capability=(12, 0))
        self.assertEqual(four_slots.args["speculative_dflash_block_size"][0], 4)   # the 5090 launch shape
        self.assertNotIn("min_free_slots_delay", four_slots.args)   # the admission A/B ran at eight slots
        eager = plan(args("DFLASH", **launch, disable_prefill_cuda_graph=True), {},
                     QWEN4_35B, DFLASH2, capability=(12, 0))
        self.assertEqual(eager.args["speculative_dflash_block_size"][0], 4)
        self.assertNotIn("cuda_graph_backend_prefill", eager.args)   # the explicit eager prefill is kept
        for override in ({"speculative_dflash_block_size": 8}, {"speculative_num_draft_tokens": 8},
                         {"speculative_dflash_block_size": 4}, {"max_running_requests": 16},
                         {"max_running_requests": None}, {"tp_size": 2}):
            with self.subTest(override=override):
                result = plan(args("DFLASH", **{**launch, **override}), {}, QWEN4_35B, DFLASH2,
                              capability=(12, 0))
                self.assertNotIn("speculative_dflash_block_size", result.args)
        for override in ({"disable_cuda_graph": True}, {"cuda_graph_backend_prefill": "full"},
                         {"cuda_graph_bs_prefill": [64]}, {"cuda_graph_max_bs_prefill": 64},
                         {"cuda_graph_config": {"prefill": {"backend": "disabled"}}},
                         {"cuda_graph_config": '{"prefill":{"bs":[64]}}'}):
            with self.subTest(override=override):
                result = plan(args("DFLASH", **{**launch, **override}), {}, QWEN4_35B, DFLASH2,
                              capability=(12, 0))
                self.assertEqual(result.args["speculative_dflash_block_size"][0], 4)
                self.assertNotIn("cuda_graph_backend_prefill", result.args)
                self.assertNotIn("cuda_graph_bs_prefill", result.args)
        decode_only = plan(args("DFLASH", **launch, cuda_graph_config={"decode": {"backend": "disabled"}}), {},
                           QWEN4_35B, DFLASH2, capability=(12, 0))
        self.assertEqual(decode_only.args["cuda_graph_bs_prefill"][0], [32, 64, 128, 256])
        record = SimpleNamespace(to_dict=lambda: {"decode": {"bs": [1, 2, 3, 4]}, "prefill": {}})
        decode_only = plan(args("DFLASH", **launch, cuda_graph_config=record), {},
                           QWEN4_35B, DFLASH2, capability=(12, 0))
        self.assertEqual(decode_only.args["cuda_graph_bs_prefill"][0], [32, 64, 128, 256])
        for sm in ((12, 1), (10, 0), (9, 0), None):
            with self.subTest(sm=sm):
                result = plan(args("DFLASH", **launch), {}, QWEN4_35B, DFLASH2, capability=sm)
                self.assertNotIn("speculative_dflash_block_size", result.args)
                self.assertNotIn("cuda_graph_backend_prefill", result.args)
        by_hand = plan(args("DFLASH", **launch), {"AX_AUTO_DEFAULTS": "0"}, QWEN4_35B, DFLASH2,
                       capability=(12, 0))
        self.assertEqual(by_hand.args, {})

    def test_qwen4_dflash_prefill_buckets_survive_an_explicit_width(self):
        # The bucket bound guards the 32 GB 5090 against the 4,096-token capture OOM; it is not
        # tied to the width-four default (round-two QA: an explicit width used to drop it).
        launch = dict(max_running_requests=8, speculative_num_draft_tokens=None)
        for override in ({"speculative_dflash_block_size": 8}, {"speculative_num_draft_tokens": 4},
                         {"max_running_requests": 16}, {"max_running_requests": None},
                         {"speculative_dflash_block_size": 8, "disaggregation_mode": "decode"}):
            with self.subTest(override=override):
                result = plan(args("DFLASH", **{**launch, **override}), {}, QWEN4_35B, DFLASH2,
                              capability=(12, 0))
                self.assertNotIn("speculative_dflash_block_size", result.args)
                self.assertNotIn("cuda_graph_backend_prefill", result.args)
                self.assertEqual(result.args["cuda_graph_bs_prefill"][0], [32, 64, 128, 256])
        explicit = plan(args("DFLASH", **launch, speculative_dflash_block_size=8,
                             cuda_graph_bs_prefill=[64]), {}, QWEN4_35B, DFLASH2, capability=(12, 0))
        self.assertNotIn("cuda_graph_bs_prefill", explicit.args)   # the user's own buckets win

    def test_qwen4_width_four_drafter_gets_same_admission_as_width_flag(self):
        for block, defaulted in ((4, True), ("4", True), (4.0, True), (6, False)):
            with self.subTest(block=block):
                launch = args("DFLASH", max_running_requests=8, speculative_num_draft_tokens=None)
                draft = {**DFLASH2, "dflash_config": {"block_size": block}}
                result = plan(launch, {}, QWEN4_35B, draft, capability=(12, 0))
                self.assertNotIn("speculative_dflash_block_size", result.args)
                self.assertEqual("min_free_slots_delay" in result.args, defaulted)
                if defaulted:
                    self.assertEqual(result.args["min_free_slots_delay"][0], 1)
                launch.min_free_slots_delay = 2
                self.assertNotIn("min_free_slots_delay",
                                 plan(launch, {}, QWEN4_35B, draft, capability=(12, 0)).args)

    def test_qwen4_dflash_preserves_explicit_bf16_and_rejects_fp4_target(self):
        for dtype in ("bf16", "bfloat16"):
            result = plan(args("DFLASH", speculative_draft_kv_cache_dtype=dtype), {}, QWEN4_35B, DFLASH2)
            self.assertEqual(result.args, {})
        with self.assertRaisesRegex(LaunchConfigError, "--speculative-draft-kv-cache-dtype bf16"):
            plan(args("DFLASH", speculative_draft_kv_cache_dtype="fp8_e4m3"), {}, QWEN4_35B, DFLASH2)
        with self.assertRaisesRegex(LaunchConfigError, "--kv-cache-dtype fp4_e4m3_block16"):
            plan(args("DFLASH", kv_cache_dtype="fp4_e4m3_block16"), {}, QWEN4_35B, DFLASH2)
        with self.assertRaisesRegex(LaunchConfigError, "uses --speculative-algorithm DFLASH"):
            plan(args(), {}, QWEN4_35B, DFLASH2)

    def test_unreadable_target_needs_an_explicit_gdn_shape(self):
        with self.assertRaisesRegex(LaunchConfigError, "set AX_GDN_LAYERS and AX_GDN_HEADS"):
            plan(args(), {}, None, DFLASH2)
        with self.assertRaisesRegex(LaunchConfigError, "set AX_GDN_LAYERS and AX_GDN_HEADS"):
            plan(args(), {"AX_GDN_LAYERS": "48"}, None, DFLASH2)
        result = plan(args(), {"AX_GDN_LAYERS": "48", "AX_GDN_HEADS": "48"}, None, DFLASH2)
        self.assertNotIn("AX_GDN_LAYERS", env_of(result))   # the explicit shape is kept
        self.assertEqual(env_of(result)["AX_LATTICE"], "1")

    def test_unreadable_drafter_needs_an_explicit_lattice_choice(self):
        with self.assertRaisesRegex(LaunchConfigError, "could not tell the drafter kind"):
            plan(args(), {}, QWEN38_27B, None)
        self.assertNotIn("AX_LATTICE", env_of(plan(args(), {"AX_LATTICE": "1"}, QWEN38_27B, None)))

    def test_flag_block_differing_from_the_drafter_is_noted(self):
        result = plan(args(), {}, QWEN38_27B, DFLASH2)
        self.assertTrue(any("drafter config lists block_size 8" in n for n in result.notes))

    def test_tree_uses_top_level_draft_block_and_prefers_nested_block(self):
        for overrides, expected in (({}, "8"), ({"dflash_config": {"block_size": 16}}, "16"),
                                    ({"dflash_config": {}}, "8")):
            with self.subTest(overrides=overrides):
                draft = {"architectures": ["DFlash2DraftModel"], "block_size": 8, **overrides}
                launch = args(speculative_num_draft_tokens=None)
                self.assertEqual(env_of(plan(launch, {}, QWEN38_27B, draft))["FC1_DRAFT_BLOCK"], expected)

    def test_missing_draft_block_stops_launch(self):
        bare = {"architectures": ["DFlash2DraftModel"]}   # no dflash_config.block_size
        with self.assertRaisesRegex(LaunchConfigError, "no draft block length"):
            plan(args(speculative_num_draft_tokens=None), {}, QWEN38_27B, bare)
        explicit = plan(args(speculative_num_draft_tokens=None), {"FC1_DRAFT_BLOCK": "16"}, QWEN38_27B, bare)
        self.assertNotIn("FC1_DRAFT_BLOCK", env_of(explicit))

    def test_invalid_drafter_block_does_not_crash_tree_planning(self):
        draft = {**DFLASH2, "dflash_config": {"block_size": "invalid"}}
        with self.assertRaisesRegex(LaunchConfigError, "no draft block length"):
            plan(args(speculative_num_draft_tokens=None), {}, QWEN38_27B, draft)
        result = plan(args(speculative_dflash_block_size=8, speculative_num_draft_tokens=None), {}, QWEN38_27B, draft)
        self.assertEqual(env_of(result)["FC1_DRAFT_BLOCK"], "8")


class StockRouteDefaultsTests(unittest.TestCase):
    def test_replay_accepts_both_dflash_width_flags(self):
        for algorithm, env in (("DFLASH", {"AX_GDN_CHAIN_REPLAY": "1"}),
                               ("FC1_DFLASH_TREE", {"AX_SSM_POSITIONS": "8", "AX_CHAIN_WIDTH": "8",
                                                    "AX_CHAIN_GRAPH_WIDTHS": "8"})):
            with self.subTest(algorithm=algorithm):
                launch = dict(max_running_requests=8, disable_radix_cache=True)
                canonical = plan(args(algorithm, speculative_num_draft_tokens=8, **launch),
                                 env, QWEN38_27B_NVFP4, DFLASH2, capability=(12, 0))
                aliased = plan(args(algorithm, speculative_num_draft_tokens=None,
                                    speculative_dflash_block_size=8, **launch),
                               env, QWEN38_27B_NVFP4, DFLASH2, capability=(12, 0))
                self.assertTrue(aliased.args["enable_linear_replayssm_spec"][0])
                self.assertEqual(env_of(aliased), env_of(canonical))

    def test_gdn_chain_replay_resolves_with_auto_defaults_disabled(self):
        launch = args("DFLASH", speculative_num_draft_tokens=8, disable_radix_cache=True,
                      model_path="target", speculative_draft_model_path="draft")
        env = {"AX_GDN_CHAIN_REPLAY": "1", "AX_AUTO_DEFAULTS": "0"}
        configs = {("target", "config.json"): QWEN38_27B, ("draft", "config.json"): DFLASH2}
        declare = Mock()
        result = resolve(launch, environ=env, capability=(12, 0), declare=declare,
                         load=lambda path, name, revision: configs.get((path, name)))
        self.assertEqual(result.env, {})
        self.assertEqual(plan(launch, {"AX_GDN_CHAIN_REPLAY": "1"}, QWEN38_27B, DFLASH2,
                              capability=(12, 0)).args, result.args)
        declare.assert_called_once_with(
            launch, "ax-engine-sglang defaults", enable_linear_replayssm_spec=True,
            mamba_ssm_dtype="float32", linear_attn_verify_backend="triton",
        )
        self.assertEqual(plan(launch, {}, QWEN38_27B, DFLASH2, capability=(12, 0)).args, {})

    def test_gdn_chain_replay_accepts_the_experimental_width_sixteen(self):
        launch = args("DFLASH", speculative_num_draft_tokens=16, disable_radix_cache=True)
        result = plan(launch, {"AX_GDN_CHAIN_REPLAY": "1"}, QWEN38_27B, DFLASH2, capability=(12, 0))
        self.assertEqual(result.args["enable_linear_replayssm_spec"][0], True)

    def test_dflash_at_eight_slots_admits_each_prefill(self):
        why = "DFlash at 8 slots"
        for route, environ in ((args("DFLASH", speculative_num_draft_tokens=8, max_running_requests=8), {}),
                               (args(max_running_requests=8), {}),
                               (args("DFLASH", speculative_num_draft_tokens=8, max_running_requests=8,
                                     disable_radix_cache=True), {"AX_GDN_CHAIN_REPLAY": "1"})):
            value, reason = plan(route, environ, QWEN38_27B, DFLASH2, capability=(9, 0)).args["min_free_slots_delay"]
            self.assertEqual(value, 1)
            self.assertIn(why, reason)
        untouched = (
            (args("DFLASH", max_running_requests=16), {}),
            (args("DFLASH", max_running_requests=8, min_free_slots_delay=3), {}),
            (args("EAGLE", max_running_requests=8), {}),
            (args("DFLASH", max_running_requests=8), {"AX_AUTO_DEFAULTS": "0"}),
            (args("DFLASH", max_running_requests=8), {"AX_NVFP4_VERIFY_PARITY": "1"}),
        )
        for route, environ in untouched:
            with self.subTest(route=vars(route), environ=environ):
                try:
                    result = plan(route, environ, QWEN38_27B, DFLASH2, capability=(9, 0))
                except LaunchConfigError:
                    continue
                self.assertNotIn("min_free_slots_delay", result.args)

    def test_sm100_gdn_prefill_runs_flashinfer(self):
        from unittest.mock import patch
        launch = dict(speculative_num_draft_tokens=8, chunked_prefill_size=8192)
        with patch("ax_engine_sglang.defaults.torch_cuda_major", return_value=13):
            for route, environ in ((args("DFLASH", **launch), {}), (args(chunked_prefill_size=8192), {}),
                                   (args("DFLASH", disable_radix_cache=True, **launch),
                                    {"AX_GDN_CHAIN_REPLAY": "1"})):
                result = plan(route, environ, QWEN38_27B, DFLASH2, capability=(10, 0))
                value, reason = result.args["linear_attn_prefill_backend"]
                self.assertEqual(value, "flashinfer")
                self.assertIn("SM100", reason)
                self.assertNotIn("linear_attn_verify_backend", {k for k, (v, _) in result.args.items()
                                                                if v == "flashinfer"})
            untouched = (
                (args("DFLASH", **launch), {}, (9, 0)),
                (args("DFLASH", **launch), {}, (12, 0)),
                (args("DFLASH", speculative_num_draft_tokens=8), {}, (10, 0)),
                (args("DFLASH", speculative_num_draft_tokens=8, chunked_prefill_size=16384), {}, (10, 0)),
                (args("DFLASH", linear_attn_prefill_backend="triton", **launch), {}, (10, 0)),
                (args("DFLASH", enable_deterministic_inference=True, **launch), {}, (10, 0)),
                (args("DFLASH", rl_on_policy_target="fsdp", **launch), {}, (10, 0)),
                (args("DFLASH", enable_mis=True, **launch), {}, (10, 0)),
                (args("DFLASH", **launch), {"AX_AUTO_DEFAULTS": "0"}, (10, 0)),
                (args("DFLASH", **launch), {"AX_NVFP4_VERIFY_PARITY": "1"}, (10, 0)),
            )
            for route, environ, capability in untouched:
                with self.subTest(route=vars(route), environ=environ, capability=capability):
                    try:
                        result = plan(route, environ, QWEN38_27B, DFLASH2, capability=capability)
                    except LaunchConfigError:
                        continue
                    self.assertNotIn("linear_attn_prefill_backend", result.args)
            narrow = {**QWEN38_27B, "text_config": {**QWEN38_27B["text_config"], "linear_value_head_dim": 256}}
            self.assertNotIn("linear_attn_prefill_backend",
                             plan(args("DFLASH", **launch), {}, narrow, DFLASH2, capability=(10, 0)).args)
        with patch("ax_engine_sglang.defaults.torch_cuda_major", return_value=12):
            self.assertNotIn("linear_attn_prefill_backend",
                             plan(args("DFLASH", **launch), {}, QWEN38_27B, DFLASH2, capability=(10, 0)).args)

    def test_sm100_gdn_prefill_pool_defaults_on_and_ax_graph_is_opt_in(self):
        launch = dict(speculative_num_draft_tokens=8, chunked_prefill_size=8192)
        for environ in ({}, {"AX_GDN_CHAIN_REPLAY": "1"}):
            result = plan(args("DFLASH", disable_radix_cache=True, **launch), environ, QWEN38_27B, DFLASH2,
                          capability=(10, 0))
            value, reason = result.env["AX_GDN_PREFILL_POOL"]
            self.assertEqual(value, "1")
            self.assertIn("SM100", reason)
            self.assertNotIn("AX_GDN_PREFILL_GRAPH", result.env)
            self.assertNotIn("disable_prefill_cuda_graph", result.args)
        eager = plan(args("DFLASH", disable_prefill_cuda_graph=True, **launch), {}, QWEN38_27B, DFLASH2,
                     capability=(10, 0))
        self.assertEqual(eager.env["AX_GDN_PREFILL_POOL"][0], "1")
        self.assertNotIn("AX_GDN_PREFILL_GRAPH", eager.env)
        self.assertNotIn("AX_GDN_PREFILL_GRAPH",
                         plan(args("DFLASH", **launch), {"AX_GDN_PREFILL_GRAPH": "0"}, QWEN38_27B, DFLASH2,
                              capability=(10, 0)).env)
        tree = plan(args(chunked_prefill_size=8192), {}, QWEN38_27B, DFLASH2, capability=(10, 0))   # the tree server
        self.assertEqual(tree.env["AX_GDN_PREFILL_POOL"][0], "1")
        self.assertNotIn("AX_GDN_PREFILL_GRAPH", tree.env)
        for route, environ, capability in ((args("DFLASH", **launch), {}, (9, 0)),
                                           (args("DFLASH", **launch), {}, (12, 0)),
                                           (args(chunked_prefill_size=8192), {}, (12, 0)),
                                           (args("EAGLE", chunked_prefill_size=8192), {}, (10, 0)),
                                           (args("DFLASH", **launch), {"AX_AUTO_DEFAULTS": "0"}, (10, 0)),
                                           (args("DFLASH", **launch), {"AX_NVFP4_VERIFY_PARITY": "1"}, (10, 0))):
            with self.subTest(route=route, environ=environ, capability=capability):
                try:
                    result = plan(route, environ, QWEN38_27B, DFLASH2, capability=capability)
                except LaunchConfigError:
                    continue
                self.assertNotIn("AX_GDN_PREFILL_POOL", result.env)
                self.assertNotIn("AX_GDN_PREFILL_GRAPH", result.env)

    def test_sm100_prefill_graph_scales_exact_launch_capacity_with_running_slots(self):
        launch = dict(speculative_num_draft_tokens=8, chunked_prefill_size=8192, max_running_requests=16,
                      disable_radix_cache=True)
        enabled = {"AX_GDN_PREFILL_GRAPH": "1"}
        result = plan(args("DFLASH", **launch), enabled, QWEN38_27B, DFLASH2, capability=(10, 0))
        self.assertEqual(result.env["AX_GDN_PREFILL_GRAPH_SEQS"][0], "16")
        for overrides, environ in (
                ({"max_running_requests": None}, enabled),
                ({"max_running_requests": 8}, enabled),
                ({"max_running_requests": 16}, {}),
                ({"disable_prefill_cuda_graph": True}, enabled),
                ({"max_running_requests": 16}, {**enabled, "AX_GDN_PREFILL_GRAPH_SEQS": "12"}),
                ({"max_running_requests": 16}, {**enabled, "AX_GDN_PREFILL_GRAPH_KERNEL": "graph"}),
                ({"max_running_requests": 16}, {"AX_GDN_PREFILL_GRAPH": "0"})):
            with self.subTest(overrides=overrides, environ=environ):
                options = {**launch, **overrides}
                result = plan(args("DFLASH", **options), environ, QWEN38_27B, DFLASH2, capability=(10, 0))
                self.assertNotIn("AX_GDN_PREFILL_GRAPH_SEQS", result.env)

    def test_sm100_gdn_verify_tiles_and_views(self):
        launch = dict(speculative_num_draft_tokens=8, chunked_prefill_size=8192)
        for route, environ in ((args("DFLASH", **launch), {}), (args(chunked_prefill_size=8192), {}),
                               (args("DFLASH", disable_radix_cache=True, **launch), {"AX_GDN_CHAIN_REPLAY": "1"})):
            result = plan(route, environ, QWEN38_27B, DFLASH2, capability=(10, 0))
            tree = route.speculative_algorithm == "FC1_DFLASH_TREE"
            for name in ("AX_GDN_VERIFY_TILES", "AX_VERIFY_COMBINE") + (
                    () if tree else ("AX_GDN_VERIFY_VIEWS", "AX_GDN_VERIFY_CONV")):
                value, reason = result.env[name]
                self.assertEqual(value, "1")
                self.assertIn("SM100", reason)
            if tree:
                self.assertNotIn("AX_GDN_VERIFY_VIEWS", result.env)
                self.assertNotIn("AX_GDN_VERIFY_CONV", result.env)
        self.assertNotIn("AX_GDN_VERIFY_CONV",
                         plan(args("DFLASH", **launch), {"AX_GDN_VERIFY_CONV": "0"}, QWEN38_27B, DFLASH2,
                              capability=(10, 0)).env)
        self.assertNotIn("AX_GDN_VERIFY_TILES",
                         plan(args("DFLASH", **launch), {"AX_GDN_VERIFY_TILES": "0"}, QWEN38_27B, DFLASH2,
                              capability=(10, 0)).env)
        self.assertNotIn("AX_VERIFY_COMBINE",
                         plan(args("DFLASH", **launch), {"AX_VERIFY_COMBINE": "0"}, QWEN38_27B, DFLASH2,
                              capability=(10, 0)).env)
        gb300 = plan(args("DFLASH", **launch), {}, QWEN38_27B, DFLASH2, capability=(10, 3)).env
        self.assertIn("AX_GDN_VERIFY_TILES", gb300)
        self.assertNotIn("AX_VERIFY_COMBINE", gb300)   # its install accepts SM100 only
        self.assertNotIn("AX_VERIFY_COMBINE",   # those chain rounds do not run SGLang's Triton verify
                         plan(args(chunked_prefill_size=8192), {"AX_CHAIN_ATTN": "trtllm_mha", "AX_CHAIN_WIDTH": "8",
                                                                "AX_CHAIN_GRAPH_WIDTHS": "8"}, QWEN38_27B, DFLASH2,
                              capability=(10, 0)).env)
        for route, environ, capability in ((args("DFLASH", **launch), {}, (9, 0)),
                                           (args("DFLASH", **launch), {}, (12, 0)),
                                           (args("DFLASH", **launch), {"AX_AUTO_DEFAULTS": "0"}, (10, 0)),
                                           (args("DFLASH", **launch), {"AX_NVFP4_VERIFY_PARITY": "1"}, (10, 0))):
            with self.subTest(environ=environ, capability=capability):
                try:
                    result = plan(route, environ, QWEN38_27B, DFLASH2, capability=capability)
                except LaunchConfigError:
                    continue
                self.assertNotIn("AX_GDN_VERIFY_TILES", result.env)
                self.assertNotIn("AX_GDN_VERIFY_VIEWS", result.env)
                self.assertNotIn("AX_GDN_VERIFY_CONV", result.env)
                self.assertNotIn("AX_VERIFY_COMBINE", result.env)

    def test_b12x_down128_is_scoped_to_the_measured_replay_launch(self):
        launch = args("DFLASH", speculative_num_draft_tokens=8, disable_radix_cache=True)
        environ = {"AX_GDN_CHAIN_REPLAY": "1", "AX_NVFP4_B12X_DOWN128": "1"}
        result = plan(launch, environ, QWEN38_27B_NVFP4, DFLASH2, capability=(12, 0))
        self.assertEqual(result.args["fp4_gemm_runner_backend"][0], "flashinfer_cutedsl")
        cases = (
            (launch, environ, QWEN38_27B_NVFP4, (10, 0), "SM12x"),
            (launch, environ, QWEN38_27B, (12, 0), "dense ModelOpt NVFP4"),
            (args("DFLASH", speculative_num_draft_tokens=8, disable_radix_cache=True,
                  fp4_gemm_runner_backend="flashinfer_cutlass"), environ, QWEN38_27B_NVFP4, (12, 0),
             "flashinfer_cutedsl"),
            (launch, {**environ, "AX_NVFP4_VERIFY_PARITY": "1"}, QWEN38_27B_NVFP4, (12, 0),
             "parity or verified"),
        )
        for replay, options, target, capability, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(LaunchConfigError, message):
                plan(replay, options, target, DFLASH2, capability=capability)

    def test_ax_draft_uses_its_own_checkpoint_with_chain_replay(self):
        env = {"AX_GDN_CHAIN_REPLAY": "1", "AX_DRAFT_MODEL": "ax-draft"}
        drafter = {"model_type": "ax_draft", "version": 1, "depth": 7}
        for width in (2, 4, 8):
            launch = args("DFLASH", speculative_num_draft_tokens=width, disable_radix_cache=True,
                          speculative_draft_model_path="ax-draft")
            result = plan(launch, env, QWEN38_27B, drafter, capability=(10, 0))
            self.assertIs(result.args["enable_linear_replayssm_spec"][0], True)
        launch.speculative_num_draft_tokens = 3
        with self.assertRaisesRegex(LaunchConfigError, "width 2, 4 or 8"):
            plan(launch, env, QWEN38_27B, drafter, capability=(10, 0))
        with self.assertRaisesRegex(LaunchConfigError, "its own version 1"):
            plan(launch, env, QWEN38_27B, DFLASH2, capability=(10, 0))

    def test_gdn_chain_replay_rejects_unqualified_launches(self):
        cases = (
            ({"speculative_algorithm": "EAGLE"}, "algorithm DFLASH or FC1_DFLASH_TREE"),
            ({"speculative_num_draft_tokens": 12}, "tokens 8"),
            ({"pp_size": 2}, "TP1, PP1 and DP1"),
            ({"mamba_ssm_dtype": "bfloat16"}, "mamba-ssm-dtype float32"),
            ({"linear_attn_verify_backend": "flashinfer"}, "linear-attn-verify-backend triton"),
            ({"enable_unified_memory": True}, "does not support unified memory"),
            ({"enable_linear_replayssm": True}, "cannot be combined with --enable-linear-replayssm"),
        )
        for overrides, message in cases:
            with self.subTest(overrides=overrides), self.assertRaisesRegex(LaunchConfigError, message):
                values = {"speculative_num_draft_tokens": 8, "disable_radix_cache": True, **overrides}
                algorithm = values.pop("speculative_algorithm", "DFLASH")
                plan(args(algorithm, **values), {"AX_GDN_CHAIN_REPLAY": "1"},
                     QWEN38_27B, DFLASH2, capability=(12, 0))

    def test_gdn_chain_replay_serves_the_radix_cache(self):
        # The fold writes the cache's state checkpoints (ax_gdn_chain_replay.track_steps).
        result = plan(args("DFLASH", speculative_num_draft_tokens=8, disable_radix_cache=False),
                      {"AX_GDN_CHAIN_REPLAY": "1"}, QWEN38_27B, DFLASH2, capability=(12, 0))
        self.assertIs(result.args["enable_linear_replayssm_spec"][0], True)
        self.assertNotIn("disable_radix_cache", result.args)

    def test_sm120_tree_server_with_replay_defaults_to_batched_trees(self):
        launch = dict(max_running_requests=8, disable_radix_cache=True)
        tree_env = {"AX_SSM_POSITIONS": "8", "AX_CHAIN_WIDTH": "8", "AX_CHAIN_GRAPH_WIDTHS": "8"}

        def btree(options, environ, capability=(12, 0)):
            result = plan(args(**options), dict(environ), QWEN38_27B, DFLASH2, capability=capability)
            return result.env.get("AX_BTREE", (None,))[0]

        self.assertEqual(btree(launch, tree_env), "8")
        self.assertEqual(btree({**launch, "max_running_requests": 16}, tree_env), "8")     # AX_BTREE serves 2..8
        self.assertEqual(btree({**launch, "max_running_requests": 2}, tree_env), "2")      # two slots (RTX 5090)
        self.assertEqual(btree(launch, {**tree_env, "FC1_TREE_N": "16"}), "8")
        self.assertEqual(btree(launch, {**tree_env, "AX_GDN_CHAIN_REPLAY": "1"}), "8")     # replay asked for
        self.assertEqual(btree({**launch, "disable_radix_cache": False}, tree_env), "8")
        for options, environ, capability in (
                (launch, {**tree_env, "AX_BTREE": "0"}, (12, 0)),                          # opt-out
                (launch, {**tree_env, "AX_BTREE": "2"}, (12, 0)),                          # the user's value
                (launch, {**tree_env, "AX_GDN_CHAIN_REPLAY": "0"}, (12, 0)),               # follows replay
                (launch, {**tree_env, "AX_AUTO_DEFAULTS": "0"}, (12, 0)),
                (launch, {**tree_env, "FC1_TREE_N": "64"}, (12, 0)),                       # not measured
                (launch, {**tree_env, "AX_TREE_SAMPLING": "1"}, (12, 0)),
                (launch, {**tree_env, "AX_TREE": "0"}, (12, 0)),
                (launch, {**tree_env, "FC1_TREE64": "0"}, (12, 0)),                        # the batched kernels'
                (launch, {**tree_env, "FC1_BRANCH_PILOT": "0"}, (12, 0)),                  # ... own requirements
                (launch, {**tree_env, "AX_BTREE_NATIVE": "1"}, (12, 0)),
                (launch, {**tree_env, "AX_GDN_CHAIN_REPLAY": "1"}, (10, 0)),               # slower on chat on a B200
                (launch, tree_env, (9, 0)),
                ({**launch, "max_running_requests": 1}, tree_env, (12, 0))):
            with self.subTest(options=options, environ=environ, capability=capability):
                result = plan(args(**options), dict(environ), QWEN38_27B, DFLASH2, capability=capability)
                self.assertNotIn("AX_BTREE", result.env)

    def test_sm120_tree_server_chain_rounds_default_to_replay(self):
        launch = dict(max_running_requests=8, disable_radix_cache=True)
        tree_env = {"AX_SSM_POSITIONS": "8", "AX_CHAIN_WIDTH": "8", "AX_CHAIN_GRAPH_WIDTHS": "8"}
        result = plan(args(**launch), dict(tree_env), QWEN38_27B, DFLASH2, capability=(12, 0))
        env = env_of(result)
        self.assertEqual(env["AX_GDN_CHAIN_REPLAY"], "1")
        self.assertIn("SM120", result.env["AX_GDN_CHAIN_REPLAY"][1])
        self.assertIs(result.args["enable_linear_replayssm_spec"][0], True)
        self.assertEqual(result.args["mamba_ssm_dtype"][0], "float32")
        self.assertEqual(result.args["linear_attn_verify_backend"][0], "triton")
        for name in ("AX_GDN_VERIFY_TILES", "AX_GDN_VERIFY_VIEWS", "AX_GDN_VERIFY_CONV"):
            self.assertEqual(env[name], "1")
            self.assertIn("SM120", result.env[name][1])
        self.assertEqual((env["FC1_TREE_N"], env["AX_TREE_TEMP"], env["FC1_FUSED"]), ("32", "1.55", "1"))  # the tree defaults still apply
        cases = (
            (launch, tree_env, (9, 0)),                                          # measured on SM100, SM110, SM120
            (launch, {**tree_env, "AX_GDN_CHAIN_REPLAY": "0"}, (12, 0)),         # opt-out
            (launch, {**tree_env, "AX_AUTO_DEFAULTS": "0"}, (12, 0)),
            (launch, {"AX_CHAIN_WIDTH": "8"}, (12, 0)),                          # tree rounds need AX_SSM_POSITIONS
            (launch, {**tree_env, "AX_CHAIN_WIDTH": "16", "AX_SSM_POSITIONS": "16"}, (12, 0)),
            (launch, {**tree_env, "AX_BTREE": "4", "AX_BTREE_NATIVE": "1"}, (12, 0)),
            (launch, {**tree_env, "AX_CHAIN_ATTN": "fa3"}, (12, 0)),
            (launch, {**tree_env, "AX_CHAIN_GRAPH_WIDTHS": "8 16", "AX_SSM_POSITIONS": "16"}, (12, 0)),   # a width-16 graph
            (launch, {**tree_env, "AX_CHAIN_DRAFT_WIDTHS": "4"}, (12, 0)),
            (launch, {**tree_env, "AX_CHAIN_SCHEDULE": "8x31,8x1"}, (12, 0)),
            (launch, {**tree_env, "AX_TREE": "0"}, (12, 0)),
            (launch, {**tree_env, "FC1_FUSED": "0"}, (12, 0)),
            ({**launch, "max_running_requests": 1}, tree_env, (12, 0)),          # no chain rounds
            ({**launch, "max_running_requests": None}, tree_env, (12, 0)),
            ({**launch, "mamba_ssm_dtype": "bfloat16"}, tree_env, (12, 0)),
            ({**launch, "speculative_num_draft_tokens": 24}, tree_env, (12, 0)),
        )
        for options, environ, capability in cases:
            with self.subTest(options=options, environ=environ, capability=capability):
                result = plan(args(**options), dict(environ), QWEN38_27B, DFLASH2, capability=capability)
                self.assertNotIn("AX_GDN_CHAIN_REPLAY", result.env)
                self.assertNotIn("enable_linear_replayssm_spec", result.args)
                if capability[0] != 10:
                    self.assertNotIn("AX_GDN_VERIFY_VIEWS", result.env)
        for options, environ in ((launch, {**tree_env, "AX_BTREE": "4"}),            # batched trees commit directly too
                                 ({**launch, "disable_radix_cache": False}, tree_env)):  # checkpoints are written
            with self.subTest(options=options, environ=environ):
                result = plan(args(**options), dict(environ), QWEN38_27B, DFLASH2, capability=(12, 0))
                self.assertEqual(env_of(result)["AX_GDN_CHAIN_REPLAY"], "1")
        with self.assertRaises(LaunchConfigError):   # an explicit request is still checked, not skipped
            plan(args(**{**launch, "mamba_ssm_dtype": "bfloat16"}), {**tree_env, "AX_GDN_CHAIN_REPLAY": "1"},
                 QWEN38_27B, DFLASH2, capability=(12, 0))
        explicit = plan(args(**launch), {**tree_env, "AX_GDN_CHAIN_REPLAY": "1"}, QWEN38_27B, DFLASH2,
                        capability=(9, 0))   # opt-in elsewhere: replay args and the tree defaults
        self.assertIs(explicit.args["enable_linear_replayssm_spec"][0], True)
        self.assertEqual(env_of(explicit)["FC1_TREE_N"], "32")

    def test_thor_tree_finish_is_independent_of_replay_tiles(self):
        launch = dict(max_running_requests=8, disable_radix_cache=True)
        tree = {"AX_SSM_POSITIONS": "8", "AX_CHAIN_WIDTH": "8", "AX_CHAIN_GRAPH_WIDTHS": "8"}
        for nodes in ("16", "32"):
            env = {**tree, "FC1_TREE_N": nodes, "AX_GDN_VERIFY_TILES": "0"}
            result = plan(args(**launch), env, QWEN38_27B_NVFP4, DFLASH2, capability=(11, 0))
            self.assertEqual(env_of(result)["AX_GDN_TREE_CONV"], "1")
            self.assertEqual(env_of(result)["AX_GDN_TREE_FINISH"], "1")
            self.assertEqual(env_of(result)["AX_GDN_TREE_SNAPSHOT"], "1")
            self.assertNotIn("AX_GDN_VERIFY_TILES", result.env)
        off = plan(args(**launch), {**tree, "AX_GDN_TREE_FINISH": "0"}, QWEN38_27B, DFLASH2, capability=(11, 0))
        self.assertNotIn("AX_GDN_TREE_FINISH", off.env)
        self.assertEqual(env_of(off)["AX_GDN_TREE_CONV"], "1")
        self.assertEqual(env_of(off)["AX_GDN_TREE_SNAPSHOT"], "1")
        self.assertEqual(env_of(off)["AX_GDN_VERIFY_TILES"], "1")
        off = plan(args(**launch), {**tree, "AX_GDN_TREE_CONV": "0"}, QWEN38_27B, DFLASH2, capability=(11, 0))
        self.assertNotIn("AX_GDN_TREE_CONV", off.env)
        self.assertEqual(env_of(off)["AX_GDN_TREE_FINISH"], "1")
        self.assertEqual(env_of(off)["AX_GDN_VERIFY_CONV"], "1")
        for disable in ({"AX_GDN_TREE_SNAPSHOT": "0"}, {"AX_SSM_POSITIONS": "0"}):
            result = plan(args(**launch), {**tree, **disable}, QWEN38_27B, DFLASH2, capability=(11, 0))
            self.assertNotIn("AX_GDN_TREE_SNAPSHOT", result.env)
            self.assertEqual(env_of(result)["AX_GDN_TREE_FINISH"], "1")
        for sm, flags in (((10, 0), {}), ((12, 0), {}), ((11, 0), {"FC1_FUSED": "0"}),
                          ((11, 0), {"FC1_TREE_N": "64"}), ((11, 0), {"AX_TREE": "0"}),
                          ((11, 0), {"AX_AUTO_DEFAULTS": "0"}), ((11, 0), {"AX_NVFP4_VERIFY_PARITY": "1"})):
            with self.subTest(sm=sm, flags=flags):
                result = plan(args(**launch), {**tree, **flags}, QWEN38_27B, DFLASH2, capability=sm)
                self.assertNotIn("AX_GDN_TREE_CONV", result.env)
                self.assertNotIn("AX_GDN_TREE_FINISH", result.env)
                self.assertNotIn("AX_GDN_TREE_SNAPSHOT", result.env)

    def test_sm110_tree_server_defaults_to_replay_and_batched_trees(self):
        # Jetson Thor: the SM120 tree defaults (replay chain rounds, batched trees, ring verify kernels).
        launch = dict(max_running_requests=4, disable_radix_cache=True)
        tree_env = {"AX_SSM_POSITIONS": "8", "AX_CHAIN_WIDTH": "8", "AX_CHAIN_GRAPH_WIDTHS": "8"}
        result = plan(args(**launch), dict(tree_env), QWEN38_27B, DFLASH2, capability=(11, 0))
        env = env_of(result)
        self.assertEqual((env["AX_GDN_CHAIN_REPLAY"], env["AX_BTREE"]), ("1", "4"))
        self.assertIn("SM110", result.env["AX_GDN_CHAIN_REPLAY"][1])
        self.assertIn("SM110", result.env["AX_BTREE"][1])
        self.assertIs(result.args["enable_linear_replayssm_spec"][0], True)
        self.assertEqual((env["FC1_TREE_N"], env["AX_TREE_TEMP"], env["FC1_FUSED"]), ("32", "1.55", "1"))
        for name in ("AX_GDN_VERIFY_TILES", "AX_GDN_VERIFY_VIEWS", "AX_GDN_VERIFY_CONV"):
            self.assertEqual(env[name], "1")
            self.assertIn("SM110", result.env[name][1])
        self.assertNotIn("AX_GDN_PREFILL_POOL", env)                 # SM100 only
        self.assertNotIn("fp4_gemm_runner_backend", result.args)     # no cute-dsl mm_fp4 on SM110
        nvfp4 = plan(args(**launch), dict(tree_env), QWEN38_27B_NVFP4, DFLASH2, capability=(11, 0))
        self.assertEqual((env_of(nvfp4)["AX_GDN_CHAIN_REPLAY"], env_of(nvfp4)["AX_BTREE"]), ("1", "4"))
        self.assertNotIn("fp4_gemm_runner_backend", nvfp4.args)      # the NVFP4 replay tree keeps CUTLASS
        self.assertIn("2 to 4", result.env["AX_BTREE"][1])
        replay = plan(args("DFLASH", speculative_num_draft_tokens=8, disable_radix_cache=True),
                      {"AX_GDN_CHAIN_REPLAY": "1"}, QWEN38_27B, DFLASH2, capability=(11, 0))
        self.assertEqual(env_of(replay)["AX_GDN_VERIFY_VIEWS"], "1")  # the standalone replay route too
        self.assertNotIn("AX_BTREE", replay.env)
        eight = plan(args(**{**launch, "max_running_requests": 8}), dict(tree_env), QWEN38_27B, DFLASH2,
                     capability=(11, 0))
        self.assertEqual(env_of(eight)["AX_BTREE"], "8")
        kept = plan(args(**launch), {**tree_env, "AX_BTREE": "0"}, QWEN38_27B, DFLASH2, capability=(11, 0))
        self.assertEqual(env_of(kept)["AX_GDN_CHAIN_REPLAY"], "1")       # AX_BTREE=0 keeps replay chain rounds
        self.assertNotIn("AX_BTREE", kept.env)
        for options, environ in ((launch, {**tree_env, "AX_GDN_CHAIN_REPLAY": "0"}),
                                 (launch, {**tree_env, "AX_AUTO_DEFAULTS": "0"}),
                                 (launch, {**tree_env, "AX_CHAIN_ATTN": "fa3"}),          # SM100 only
                                 (launch, {**tree_env, "AX_TREE": "0"}),
                                 (launch, {"AX_CHAIN_WIDTH": "8"}),                       # no state cap
                                 ({**launch, "max_running_requests": 1}, tree_env),       # the one-request launch
                                 ({**launch, "max_running_requests": None}, tree_env)):
            with self.subTest(options=options, environ=environ):
                result = plan(args(**options), dict(environ), QWEN38_27B, DFLASH2, capability=(11, 0))
                self.assertNotIn("AX_GDN_CHAIN_REPLAY", result.env)
                self.assertNotIn("AX_BTREE", result.env)
        sixty_four = plan(args(**launch), {**tree_env, "FC1_TREE_N": "64"}, QWEN38_27B, DFLASH2, capability=(11, 0))
        self.assertEqual(env_of(sixty_four)["AX_GDN_CHAIN_REPLAY"], "1")    # replay yes, batched 64-node trees no
        self.assertNotIn("AX_BTREE", sixty_four.env)

    def test_thor_tendem_reports_the_batched_tree_recipe_without_changing_the_launch(self):
        def choose(sm=(11, 0), env=None, **overrides):
            return plan(args(**{"max_running_requests": 4, **overrides}), env or {},
                        QWEN38_27B_NVFP4, DFLASH2, capability=sm)

        for slots in (4, 8):
            result = choose(max_running_requests=slots)
            note = next(item for item in result.notes if "Thor Tendem" in item)
            for name in ("AX_CHAIN_WIDTH", "AX_CHAIN_GRAPH_WIDTHS", "AX_CHAIN_DRAFT_WIDTHS", "AX_SSM_POSITIONS"):
                self.assertIn(name + "=8", note)
                self.assertNotIn(name, result.env)
            self.assertNotIn("attention_backend", result.args)
            self.assertNotIn("AX_BTREE", result.env)
        for custom in ({"sm": (12, 0)}, {"max_running_requests": 1}, {"tp_size": 2},
                       {"speculative_num_draft_tokens": 8}, {"attention_backend": "flashinfer"},
                       {"env": {"AX_CHAIN_WIDTH": "8"}}, {"env": {"AX_GDN_CHAIN_REPLAY": "0"}},
                       {"env": {"AX_BTREE": "0"}}, {"env": {"AX_AUTO_DEFAULTS": "0"}}):
            with self.subTest(custom=custom):
                self.assertFalse(any("Thor Tendem" in item for item in choose(**custom).notes))

    def test_thor_tree_deterministic_matmul_is_independent_of_attention(self):
        name = "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM"

        def select(target=QWEN38_27B_NVFP4, sm=(11, 0), env=None, algorithm="FC1_DFLASH_TREE", **kw):
            kw.setdefault("enable_deterministic_inference", True)
            return plan(args(algorithm, **kw), env or {}, target, DFLASH2, capability=sm)

        for backend in (None, "triton", "flashinfer"):
            with self.subTest(backend=backend):
                self.assertEqual(env_of(select(attention_backend=backend))[name], "0")
        self.assertEqual(env_of(select(enable_deterministic_inference=False, rl_on_policy_target="fsdp"))[name], "0")
        for changes in ({"enable_deterministic_inference": False}, {"device": "cpu"}, {"sm": (12, 0)},
                        {"sm": (11, 1)}, {"sm": None}, {"tp_size": 2}, {"dp_size": 2}, {"pp_size": 2},
                        {"algorithm": "DFLASH"}, {"env": {"AX_AUTO_DEFAULTS": "0"}}, {"env": {"AX_TREE": "0"}},
                        {"env": {name: "0"}}, {"env": {name: "1"}}, {"target": QWEN38_27B},
                        {"target": {**QWEN38_27B_NVFP4, "architectures": ["Other"]}}):
            with self.subTest(changes=changes):
                self.assertNotIn(name, select(**changes).env)

    def test_sm110_nvfp4_tree_server_keeps_flashinfer_attention(self):
        # Jetson Thor: SGLang picks FlashInfer attention when the plan names none. Batched trees stay on.
        tree_env = {"AX_SSM_POSITIONS": "8", "AX_CHAIN_WIDTH": "8", "AX_CHAIN_GRAPH_WIDTHS": "8"}
        for slots in (None, 1, 4, 8, 16):
            for flags in ({}, {"attention_backend": "flashinfer"}, {"attention_backend": "triton"}):
                with self.subTest(slots=slots, flags=flags):
                    result = plan(args(max_running_requests=slots, disable_radix_cache=True, **flags),
                                  dict(tree_env), QWEN38_27B_NVFP4, DFLASH2, capability=(11, 0))
                    self.assertNotIn("attention_backend", result.args)
                    self.assertEqual("AX_BTREE" in result.env, (slots or 1) > 1)

    def test_sm110_nvfp4_tree_server_defaults_to_16_nodes_from_five_requests(self):
        # Jetson Thor, batched trees for five or more requests, measured with FlashInfer and Triton attention.
        from ax_engine_sglang.config import PluginConfig
        from ax_engine_sglang.policy import round_nodes
        tree_env = {"AX_SSM_POSITIONS": "8", "AX_CHAIN_WIDTH": "8", "AX_CHAIN_GRAPH_WIDTHS": "8"}
        name, launch = "AX_BTREE_NODES_BY_BATCH", dict(max_running_requests=8)

        def select(options=launch, environ=tree_env, target=QWEN38_27B_NVFP4, drafter=DFLASH2, capability=(11, 0)):
            keep = dict(attention_backend=None, fp4_gemm_runner_backend="auto", linear_attn_verify_backend=None)
            return plan(args(**{**keep, **options}), dict(environ), target, drafter, capability=capability)

        for slots in (5, 6, 8, 16):
            for backend in (None, "flashinfer", "triton"):
                with self.subTest(slots=slots, backend=backend):
                    result = select(dict(max_running_requests=slots, attention_backend=backend))
                    self.assertEqual(result.env[name][0], "2:32,5:16")
                    self.assertIn("SM110", result.env[name][1])
                    self.assertIn(name + "=0", result.env[name][1])
                    self.assertNotIn("attention_backend", result.args)
                    # The settings as resolved are a launch the plugin accepts, with the table in force.
                    config = PluginConfig.from_env({**tree_env, "AX_TREE": "1", **env_of(result)})
                    self.assertEqual(config.btree_nodes_table, ((2, 32), (5, 16)))
                    self.assertEqual([round_nodes(config, requests) for requests in (1, 2, 4, 5, config.btree)],
                                     [32, 32, 32, 16, 16])
        self.assertEqual(select(environ={**tree_env, name: ""}).env[name][0], "2:32,5:16")   # empty is not a choice
        by_hand = {**tree_env, "AX_GDN_CHAIN_REPLAY": "1"}
        for expected, cases in (
                (True, ({"environ": {**by_hand, "AX_BTREE": "8"}}, {"environ": {**by_hand, "AX_BTREE": " 5 "}},
                        {"options": {**launch, "cuda_graph_bs_decode": [1, 2, 4, 8]}},
                        {"options": {**launch, "cuda_graph_max_bs_decode": 5}})),
                (False, (
                    *({"options": dict(max_running_requests=slots)} for slots in (None, 1, 2, 4)),
                    *({"environ": {**tree_env, name: value}} for value in ("0", "2:32,3:16", "adaptive")),
                    # Read at the size of the graph a round replays: without size 4, four requests would get 16 nodes.
                    {"options": {**launch, "cuda_graph_bs_decode": [1, 2, 3, 8]}},
                    {"options": {**launch, "cuda_graph_max_bs_decode": 4}},
                    {"options": {**launch, "enable_deterministic_inference": True}},   # keeps one tree size
                    {"options": {**launch, "attention_backend": "triton", "enable_deterministic_inference": True}},
                    {"options": {**launch, "rl_on_policy_target": "fsdp"}},
                    {"options": {**launch, "attention_backend": "fa3"}},               # not measured
                    {"options": {**launch, "decode_attention_backend": "fa3"}},
                    {"options": {**launch, "enable_mis": True}},
                    *({"environ": {**tree_env, key: value}} for key, value in (
                        ("AX_BTREE", "4"), ("AX_BTREE", "0"), ("AX_GDN_CHAIN_REPLAY", "0"), ("AX_TREE", "0"),
                        ("FC1_TREE_N", "16"), ("FC1_TREE_N", "64"), ("AX_CHAIN_ATTN", "fa3"),
                        ("AX_AUTO_DEFAULTS", "0"), ("AX_NVFP4_VERIFY_PARITY", "1"))),
                    {"environ": {**by_hand, "AX_BTREE": "8", "AX_BTREE_NATIVE": "1"}},
                    {"environ": {**by_hand, "AX_BTREE": "8", "FC1_FUSED": "0"}},
                    {"environ": {}},                                                   # chain rounds
                    {"target": QWEN38_27B},
                    {"capability": (10, 0)}, {"capability": None}))):
            for case in cases:
                with self.subTest(expected=expected, case={k: v for k, v in case.items() if k in ("options", "environ")}):
                    self.assertEqual(name in select(**case).env, expected)

    def test_sm110_nvfp4_tree_server_samples_with_trees_up_to_a_context_length(self):
        from ax_engine_sglang.config import PluginConfig
        from ax_engine_sglang.defaults import TREE_MAX_CONTEXT_SM110
        tree_env = {"AX_SSM_POSITIONS": "8", "AX_CHAIN_WIDTH": "8", "AX_CHAIN_GRAPH_WIDTHS": "8"}
        names = ("AX_TREE_SAMPLING", "AX_TREE_MAX_CONTEXT")

        def select(options=(), environ=(), target=QWEN38_27B_NVFP4, capability=(11, 0)):
            keep = dict(attention_backend=None, fp4_gemm_runner_backend="auto", linear_attn_verify_backend=None,
                        max_running_requests=8)
            return plan(args(**{**keep, **dict(options)}), {**tree_env, **dict(environ)}, target, DFLASH2,
                        capability=capability)

        for options in ({}, {"max_running_requests": 2}, {"attention_backend": "flashinfer"}):
            with self.subTest(options=options):
                result = select(options)
                self.assertEqual([result.env[name][0] for name in names], ["1", str(TREE_MAX_CONTEXT_SM110)])
                for name in names:
                    self.assertIn(name + "=0", result.env[name][1])
                config = PluginConfig.from_env({**tree_env, "AX_TREE": "1", **env_of(result)})
                self.assertTrue(config.tree_sampling and config.btree >= 2)      # batched trees stay on
        for name, other in (names, names[::-1]):
            result = select(environ={name: "0"})                                 # each has its own opt-out
            self.assertNotIn(name, result.env)
            self.assertIn(other, result.env)
        self.assertEqual(select(environ={"AX_TREE_SAMPLING": "1"}).env["AX_BTREE"][0], "8")
        for case in ({"options": {"max_running_requests": 1}}, {"options": {"attention_backend": "triton"}},
                     {"options": {"enable_deterministic_inference": True}}, {"target": QWEN38_27B},
                     {"capability": (12, 0)}, {"capability": (10, 0)}, {"capability": None},
                     *({"environ": {name: value}} for name, value in (
                         ("AX_TREE", "0"), ("AX_BTREE", "0"), ("AX_GDN_CHAIN_REPLAY", "0"), ("AX_AUTO_DEFAULTS", "0"),
                         ("AX_NVFP4_VERIFY_PARITY", "1"), ("FC1_TREE_N", "16")))):
            with self.subTest(case={key: value for key, value in case.items() if key != "target"}):
                self.assertFalse(set(names) & set(select(**case).env))

    def test_sm110_deterministic_tree_server_defaults_to_triton_attention(self):
        # SGLang would pick FA3 there, and turns the radix cache off with FlashInfer. The measured launch only.
        tree_env = {"AX_SSM_POSITIONS": "8", "AX_CHAIN_WIDTH": "8", "AX_CHAIN_GRAPH_WIDTHS": "8"}
        for slots in (None, 1, 4, 8):
            with self.subTest(slots=slots):
                result = plan(args(max_running_requests=slots, disable_radix_cache=True,
                                   enable_deterministic_inference=True), dict(tree_env),
                              QWEN38_27B_NVFP4, DFLASH2, capability=(11, 0))
                self.assertEqual(result.args["attention_backend"][0], "triton")
                self.assertIn("SM110", result.args["attention_backend"][1])
                self.assertNotIn("AX_BTREE_NODES_BY_BATCH", result.env)
        policy = plan(args(max_running_requests=8, rl_on_policy_target="fsdp"), dict(tree_env),
                      QWEN38_27B_NVFP4, DFLASH2, capability=(11, 0))
        self.assertEqual(policy.args["attention_backend"][0], "triton")            # turns the mode on as well
        launch = dict(max_running_requests=8, disable_radix_cache=True, enable_deterministic_inference=True)
        for options, environ, target, drafter, capability in (
                (launch, tree_env, QWEN38_27B, DFLASH2, (11, 0)),                         # BF16: not measured
                (launch, tree_env, QWEN38_27B_NVFP4, DFLASH2, (12, 0)),
                (launch, tree_env, QWEN38_27B_NVFP4, DFLASH2, (10, 0)),
                (launch, tree_env, QWEN38_27B_NVFP4, DFLASH2, None),
                ({**launch, "attention_backend": "flashinfer"}, tree_env, QWEN38_27B_NVFP4, DFLASH2, (11, 0)),
                ({**launch, "decode_attention_backend": "fa3"}, tree_env, QWEN38_27B_NVFP4, DFLASH2, (11, 0)),
                ({**launch, "prefill_attention_backend": "fa3"}, tree_env, QWEN38_27B_NVFP4, DFLASH2, (11, 0)),
                (launch, {**tree_env, "AX_AUTO_DEFAULTS": "0"}, QWEN38_27B_NVFP4, DFLASH2, (11, 0)),
                (launch, {**tree_env, "AX_CHAIN_ATTN": "fa3"}, QWEN38_27B_NVFP4, DFLASH2, (11, 0)),
                (launch, {**tree_env, "AX_TREE": "0"}, QWEN38_27B_NVFP4, DFLASH2, (11, 0)),
                (launch, {**tree_env, "FC1_TREE_N": "64"}, QWEN38_27B_NVFP4, DFLASH2, (11, 0)),
                (launch, {**tree_env, "FC1_TREE_N": "16"}, QWEN38_27B_NVFP4, DFLASH2, (11, 0)),
                (launch, {**tree_env, "AX_GDN_CHAIN_REPLAY": "0"}, QWEN38_27B_NVFP4, DFLASH2, (11, 0)),   # 0.6.3 launch
                (launch, {**tree_env, "AX_BTREE": "0"}, QWEN38_27B_NVFP4, DFLASH2, (11, 0)),
                (launch, {**tree_env, "AX_BTREE": "00"}, QWEN38_27B_NVFP4, DFLASH2, (11, 0)),
                (launch, {}, QWEN38_27B_NVFP4, DFLASH2, (11, 0)),               # no replay default: chain rounds
                ({**launch, "enable_mis": True}, tree_env, QWEN38_27B_NVFP4, DFLASH2, (11, 0))):  # needs FlashInfer
            with self.subTest(options=options, environ=environ, capability=capability):
                result = plan(args(**options), dict(environ), target, drafter, capability=capability)
                self.assertNotIn("attention_backend", result.args)
        self.assertIsNone(tree_attention_sm110(args(**launch), tree_env, QWEN38_27B_NVFP4, None, DFLASH, (11, 0)))
        self.assertIsNone(tree_attention_sm110(args(**launch), tree_env, FLASH_NEXT, None, DFLASH2, (11, 0)))
        for architectures in (["Qwen3_5ForCausalLM"], None):                       # the same GDN shape
            other = {**QWEN38_27B_NVFP4, "architectures": architectures}
            self.assertIsNone(tree_attention_sm110(args(**launch), tree_env, other, None, DFLASH2, (11, 0)))
        padded = tree_attention_sm110(args(**launch), {**tree_env, "FC1_TREE_N": "032"}, QWEN38_27B_NVFP4, None,
                                      DFLASH2, (11, 0))
        self.assertEqual(padded[0], "triton")                                      # PluginConfig reads it as 32
        self.assertIsNone(tree_attention_sm110(args(**launch), {**tree_env, "FC1_TREE_N": "many"},
                                               QWEN38_27B_NVFP4, None, DFLASH2, (11, 0)))
        by_hand = plan(args(**launch), {**tree_env, "AX_GDN_CHAIN_REPLAY": "1", "AX_BTREE": "4"},
                       QWEN38_27B_NVFP4, DFLASH2, capability=(11, 0))
        self.assertEqual(by_hand.args["attention_backend"][0], "triton")           # replay and trees set by the user
        chain = plan(args("DFLASH", speculative_num_draft_tokens=8, **launch), {"AX_GDN_CHAIN_REPLAY": "1"},
                     QWEN38_27B_NVFP4, DFLASH2, capability=(11, 0))
        self.assertNotIn("attention_backend", chain.args)                              # the tree server only
        launch["enable_deterministic_inference"] = False
        parity = plan(args(attention_backend=None, fp4_gemm_runner_backend="auto", linear_attn_verify_backend=None,
                           **launch), {**tree_env, "AX_NVFP4_VERIFY_PARITY": "1"}, QWEN38_27B_NVFP4, DFLASH2,
                      capability=(11, 0))
        self.assertEqual(parity.args["attention_backend"][0], "flashinfer")           # the parity backend

    def test_sm120_tree_server_defaults_to_16_nodes_from_four_requests(self):
        # RTX PRO 6000 / RTX 5090, the replay launch of _plan_btree, with batched trees from four requests.
        from ax_engine_sglang.config import PluginConfig
        from ax_engine_sglang.policy import round_nodes
        tree_env = {"AX_SSM_POSITIONS": "8", "AX_CHAIN_WIDTH": "8", "AX_CHAIN_GRAPH_WIDTHS": "8"}
        launch = dict(max_running_requests=8, disable_radix_cache=True)
        for slots in (4, 5, 8, 16):
            with self.subTest(slots=slots):
                result = plan(args(**{**launch, "max_running_requests": slots}), dict(tree_env),
                              QWEN38_27B_NVFP4, DFLASH2, capability=(12, 0))
                self.assertEqual(result.env["AX_BTREE_NODES_BY_BATCH"][0], "2:32,4:16")
                self.assertIn("SM120", result.env["AX_BTREE_NODES_BY_BATCH"][1])
                self.assertIn("AX_BTREE_NODES_BY_BATCH=0", result.env["AX_BTREE_NODES_BY_BATCH"][1])
                config = PluginConfig.from_env({**tree_env, "AX_TREE": "1", **env_of(result)})
                self.assertEqual(config.btree_nodes_table, ((2, 32), (4, 16)))
                self.assertEqual([round_nodes(config, requests) for requests in (1, 2, 3, 4, config.btree)],
                                 [32, 32, 32, 16, 16])
        for slots in (None, 1, 2, 3):          # no batch of four: nothing for the table to change
            with self.subTest(slots=slots):
                result = plan(args(**{**launch, "max_running_requests": slots}), dict(tree_env),
                              QWEN38_27B_NVFP4, DFLASH2, capability=(12, 0))
                self.assertNotIn("AX_BTREE_NODES_BY_BATCH", result.env)
        for value in ("0", "2:32,5:16", "adaptive"):               # set by the user either way
            with self.subTest(value=value):
                result = plan(args(**launch), {**tree_env, "AX_BTREE_NODES_BY_BATCH": value},
                              QWEN38_27B_NVFP4, DFLASH2, capability=(12, 0))
                self.assertNotIn("AX_BTREE_NODES_BY_BATCH", result.env)
        # The table is read at the size of the graph a round replays: a decode graph list without size 3
        # would give three requests 16 nodes.
        for sizes, expected in ((None, True), ([1, 2, 3, 4, 8], True), ([1, 2, 4, 8], False),
                                ([1, 2, 8], False), (["1", "x"], False)):
            with self.subTest(sizes=sizes):
                result = plan(args(**{**launch, "cuda_graph_bs_decode": sizes}), dict(tree_env),
                              QWEN38_27B_NVFP4, DFLASH2, capability=(12, 0))
                self.assertEqual("AX_BTREE_NODES_BY_BATCH" in result.env, expected)
        for largest, expected in ((None, True), (8, True), (4, True), (3, False), (1, False)):
            with self.subTest(largest=largest):       # no decode graph for a batch of four
                result = plan(args(**{**launch, "cuda_graph_max_bs_decode": largest}), dict(tree_env),
                              QWEN38_27B_NVFP4, DFLASH2, capability=(12, 0))
                self.assertEqual("AX_BTREE_NODES_BY_BATCH" in result.env, expected)
        for environ, expected in (({**tree_env, "AX_BTREE": "8"}, True), ({**tree_env, "AX_BTREE": "4"}, True),
                                  ({**tree_env, "AX_BTREE": "3"}, False),     # the user's smaller batch
                                  ({**tree_env, "AX_BTREE": "0"}, False),
                                  ({**tree_env, "AX_BTREE": "8", "AX_BTREE_NATIVE": "1"}, False),
                                  ({**tree_env, "AX_BTREE": "8", "FC1_FUSED": "0"}, False),
                                  ({**tree_env, "FC1_TREE_N": "16"}, False),  # the table's large tree is 32
                                  ({**tree_env, "AX_GDN_CHAIN_REPLAY": "0"}, False),
                                  ({**tree_env, "AX_TREE": "0"}, False),
                                  ({**tree_env, "AX_NVFP4_VERIFY_PARITY": "1"}, False),
                                  ({**tree_env, "AX_AUTO_DEFAULTS": "0"}, False)):
            with self.subTest(environ=environ):
                result = plan(args(**launch), dict(environ), QWEN38_27B_NVFP4, DFLASH2, capability=(12, 0))
                self.assertEqual("AX_BTREE_NODES_BY_BATCH" in result.env, expected)
        for config, expected in (({"decode": {"bs": [1, 2, 3, 4, 8]}}, True),
                                 ({"decode": {"bs": [1, 2, 4, 8]}}, False),
                                 ({"decode": {"max_bs": 4}}, True),
                                 ({"decode": {"max_bs": 3}}, False),
                                 ({"prefill": {"bs": [1, 2]}}, True)):
            with self.subTest(config=config):   # the structured spelling guards like the flat flags
                result = plan(args(**{**launch, "cuda_graph_config": config}), dict(tree_env),
                              QWEN38_27B_NVFP4, DFLASH2, capability=(12, 0))
                self.assertEqual("AX_BTREE_NODES_BY_BATCH" in result.env, expected)
        for settings, expected in (
            ({"cuda_graph_bs_decode": [1, 2, 3, 4, 8],
              "cuda_graph_config": '{"decode":{"bs":[1,2,8]}}'}, False),
            ({"cuda_graph_config": SimpleNamespace(decode=SimpleNamespace(bs=[1, 2, 8], max_bs=8))}, False),
            ({"cuda_graph_config": {"decode": {"bs": [1, 2, 3, 4], "max_bs": 3}}}, True),
            ({"cuda_graph_config": {"decode": {"bs": [1, 2, 3], "max_bs": 8}}}, False),
        ):
            with self.subTest(settings=settings):
                result = plan(args(**{**launch, **settings}), dict(tree_env),
                              QWEN38_27B_NVFP4, DFLASH2, capability=(12, 0))
                self.assertEqual("AX_BTREE_NODES_BY_BATCH" in result.env, expected)
        for capability in ((10, 0), (9, 0), None):                # SM110 has a table of its own
            with self.subTest(capability=capability):
                result = plan(args(**launch), dict(tree_env), QWEN38_27B_NVFP4, DFLASH2, capability=capability)
                self.assertNotIn("AX_BTREE_NODES_BY_BATCH", result.env)

    def test_sm100_tree_server_chain_rounds_default_to_replay(self):
        launch = dict(max_running_requests=8, chunked_prefill_size=8192)
        tree_env = {"AX_SSM_POSITIONS": "8", "AX_CHAIN_WIDTH": "8", "AX_CHAIN_GRAPH_WIDTHS": "8",
                    "AX_CHAIN_DRAFT_WIDTHS": "8"}
        for environ in (tree_env, {**tree_env, "AX_CHAIN_ATTN": "trtllm_mha"}):   # the measured B200 launch
            with self.subTest(environ=environ):
                result = plan(args(**launch), dict(environ), QWEN38_27B, DFLASH2, capability=(10, 0))
                env = env_of(result)
                self.assertEqual(env["AX_GDN_CHAIN_REPLAY"], "1")
                self.assertIn("SM100", result.env["AX_GDN_CHAIN_REPLAY"][1])
                self.assertIs(result.args["enable_linear_replayssm_spec"][0], True)
                for name in ("AX_GDN_VERIFY_TILES", "AX_GDN_VERIFY_VIEWS", "AX_GDN_VERIFY_CONV",
                             "AX_GDN_PREFILL_POOL"):
                    self.assertEqual(env[name], "1")
                self.assertNotIn("AX_GDN_PREFILL_GRAPH", env)
                self.assertNotIn("AX_BTREE", env)    # batched trees were slower on chat on a B200
        for options, environ in ((launch, {**tree_env, "AX_GDN_CHAIN_REPLAY": "0"}),
                                 (launch, {**tree_env, "AX_CHAIN_SCHEDULE": "8x31,8x1"}),
                                 ({**launch, "max_running_requests": 1}, tree_env)):
            with self.subTest(options=options, environ=environ):
                result = plan(args(**options), dict(environ), QWEN38_27B, DFLASH2, capability=(10, 0))
                self.assertNotIn("AX_GDN_CHAIN_REPLAY", result.env)
                self.assertNotIn("AX_GDN_VERIFY_VIEWS", result.env)   # no ring verify without replay
                self.assertEqual(result.env["AX_GDN_VERIFY_TILES"][0], "1")
        for environ in ({**tree_env, "FC1_FUSED": "0"}, {**tree_env, "AX_TREE": "0"},
                        {**tree_env, "AX_POLICY_MODE": "adaptive"}, {**tree_env, "AX_NVFP4_VERIFY_PARITY": "1"},
                        {"AX_CHAIN_WIDTH": "8", "AX_CHAIN_GRAPH_WIDTHS": "8"}):          # no state cap
            with self.subTest(environ=environ):
                result = plan(args(**launch), dict(environ), QWEN38_27B, DFLASH2, capability=(10, 0))
                self.assertNotIn("AX_GDN_CHAIN_REPLAY", result.env)

    def test_sm120_replay_route_gets_the_verify_kernels(self):
        launch = dict(speculative_num_draft_tokens=8, disable_radix_cache=True)
        result = plan(args("DFLASH", **launch), {"AX_GDN_CHAIN_REPLAY": "1"}, QWEN38_27B, DFLASH2, capability=(12, 0))
        for name in ("AX_GDN_VERIFY_TILES", "AX_GDN_VERIFY_VIEWS", "AX_GDN_VERIFY_CONV"):
            self.assertEqual(result.env[name][0], "1")
        for environ in ({}, {"AX_GDN_CHAIN_REPLAY": "1", "AX_AUTO_DEFAULTS": "0"}):   # stock DFlash2: no ring verify
            result = plan(args("DFLASH", **launch), environ, QWEN38_27B, DFLASH2, capability=(12, 0))
            self.assertNotIn("AX_GDN_VERIFY_TILES", result.env)
        opted_out = plan(args("DFLASH", **launch), {"AX_GDN_CHAIN_REPLAY": "1", "AX_GDN_VERIFY_TILES": "0"},
                         QWEN38_27B, DFLASH2, capability=(12, 0))
        self.assertNotIn("AX_GDN_VERIFY_TILES", opted_out.env)
        self.assertEqual(opted_out.env["AX_GDN_VERIFY_CONV"][0], "1")

    def test_parity_tree_gets_the_measured_parity_settings(self):
        result = plan(args(attention_backend=None, fp4_gemm_runner_backend="auto", linear_attn_verify_backend=None),
                      {"AX_NVFP4_VERIFY_PARITY": "1"}, QWEN38_27B_NVFP4, DFLASH2)
        env = env_of(result)
        for name, value in (("FC1_FUSED", "0"), ("FC1_TREE_N", "16"), ("AX_GDN_UNPACKED_DECODE", "1"),
                            ("AX_GDN_RECURRENT_VERIFY", "1"), ("AX_DFLASH_JOINT_SAMPLING", "1"),
                            ("FC1_TREE64", "1")):
            self.assertEqual(env[name], value, name)
        self.assertEqual(result.args["attention_backend"][0], "flashinfer")
        self.assertEqual(result.args["fp4_gemm_runner_backend"][0], "flashinfer_cutlass")
        self.assertEqual(result.args["linear_attn_verify_backend"][0], "triton")
        for name in ("disable_radix_cache", "disable_flashinfer_autotune"):
            self.assertIs(result.args[name][0], True, name)
        self.assertNotIn("disable_prefill_cuda_graph", result.args)  # measured with matched outputs
        from ax_engine_sglang.config import PluginConfig
        PluginConfig.from_env({"AX_NVFP4_VERIFY_PARITY": "1", **env})  # the defaults pass validation

    def test_parity_ar_needs_no_tree_settings(self):
        result = plan(args(algorithm=None, attention_backend="flashinfer", fp4_gemm_runner_backend="flashinfer_cutlass"),
                      {"AX_NVFP4_VERIFY_PARITY": "1"}, QWEN38_27B_NVFP4, None)
        self.assertEqual(env_of(result), {"AX_GDN_UNPACKED_DECODE": "1"})
        self.assertEqual(sorted(result.args), ["disable_flashinfer_autotune", "disable_radix_cache"])
        explicit = plan(args(algorithm=None, attention_backend="flashinfer", fp4_gemm_runner_backend="flashinfer_cutlass",
                             disable_radix_cache=True, disable_flashinfer_autotune=True),
                        {"AX_NVFP4_VERIFY_PARITY": "1"}, QWEN38_27B_NVFP4, None)
        self.assertEqual(explicit.args, {})
        self.assertNotIn("linear_attn_verify_backend", result.args)

    def test_parity_refuses_stock_algorithms_and_other_backends(self):
        environ = {"AX_NVFP4_VERIFY_PARITY": "1"}
        with self.assertRaisesRegex(LaunchConfigError, "supports AR and --speculative-algorithm"):
            plan(args(algorithm="DFLASH"), environ, QWEN38_27B_NVFP4, DFLASH2)
        with self.assertRaisesRegex(LaunchConfigError, "needs --attention-backend flashinfer, got triton"):
            plan(args(attention_backend="triton"), environ, QWEN38_27B_NVFP4, DFLASH2)
        with self.assertRaisesRegex(LaunchConfigError, "needs --fp4-gemm-backend flashinfer_cutlass, got marlin"):
            plan(args(fp4_gemm_runner_backend="marlin"), environ, QWEN38_27B_NVFP4, DFLASH2)
        with self.assertRaisesRegex(LaunchConfigError, "needs --linear-attn-verify-backend triton"):
            plan(args(linear_attn_verify_backend="nv_cutedsl"), environ, QWEN38_27B_NVFP4, DFLASH2)
        plan(args(algorithm="DFLASH"), {}, QWEN38_27B_NVFP4, DFLASH2)  # without parity, stock is fine

    def test_explicit_parity_tree_settings_win(self):
        environ = {"AX_NVFP4_VERIFY_PARITY": "1", "FC1_TREE_N": "32"}
        self.assertNotIn("FC1_TREE_N", env_of(plan(args(), environ, QWEN38_27B_NVFP4, DFLASH2)))

    def test_flash_next_mtp_gets_the_qsa_ring(self):
        result = plan(args("EAGLE", speculative_num_draft_tokens=None), {}, FLASH_NEXT, None)
        self.assertEqual(env_of(result)["AX_QSA_RING"], "16")
        self.assertEqual(result.args, {})   # no GPU capability given: MoE backend untouched
        self.assertNotIn("AX_QSA_RING", env_of(plan(args("EAGLE"), {"AX_QSA_RING": "0"},
                                                    FLASH_NEXT, None)))
        self.assertNotIn("AX_QSA_RING", env_of(plan(args(None), {}, FLASH_NEXT, None)))

    def test_eager_prefill_on_speculation_is_flagged(self):
        def notes(launch, environ=None, target=FLASH_NEXT, drafter=None):
            return [n for n in plan(launch, environ or {}, target, drafter, capability=(12, 0)).notes
                    if "prefill-cuda-graph" in n]
        mtp = dict(speculative_num_draft_tokens=None)
        eager = dict(disable_prefill_cuda_graph=True)
        self.assertEqual(len(notes(args("EAGLE", **eager, **mtp))), 1)
        self.assertEqual(notes(args("EAGLE", **mtp)), [])
        self.assertEqual(notes(args(None, **eager)), [])                                    # no speculation
        self.assertEqual(len(notes(args("DFLASH", **eager), target=QWEN38_27B_NVFP4, drafter=DFLASH2)), 1)
        replay = args("DFLASH", speculative_num_draft_tokens=8, disable_radix_cache=True, **eager)
        self.assertEqual(len(notes(replay, {"AX_GDN_CHAIN_REPLAY": "1"},   # replay returns before the other defaults
                                   target=QWEN38_27B_NVFP4, drafter=DFLASH2)), 1)
        self.assertEqual(notes(args(**eager), {"AX_NVFP4_VERIFY_PARITY": "1"},              # parity path needs it
                               target=QWEN38_27B_NVFP4, drafter=DFLASH2), [])

    def test_nvfp4_moe_uses_cutlass_on_sm110_and_sm120_only(self):
        for capability in ((11, 0), (12, 0)):
            result = plan(args("EAGLE"), {}, FLASH_NEXT, None, capability=capability)
            self.assertEqual(result.args["moe_runner_backend"][0], "flashinfer_cutlass")
            self.assertEqual(result.args["speculative_moe_runner_backend"][0], "flashinfer_cutlass")
        ar = plan(args(None), {}, FLASH_NEXT, None, capability=(11, 0))
        self.assertNotIn("speculative_moe_runner_backend", ar.args)
        self.assertEqual(plan(args("EAGLE"), {}, FLASH_NEXT, None, capability=(10, 0)).args, {})
        explicit = plan(args("EAGLE", moe_runner_backend="flashinfer_trtllm"), {}, FLASH_NEXT, None,
                        capability=(11, 0))
        self.assertNotIn("moe_runner_backend", explicit.args)
        dense = plan(args(None), {}, QWEN38_27B_NVFP4, None, capability=(11, 0))
        self.assertEqual(dense.args, {})
        # ModelOpt's hf_quant_config.json (no quant_method) next to a config.json that has one
        modelopt = {"producer": {"name": "modelopt"}, "quantization": {"quant_algo": "NVFP4"}}
        both = plan(args(None), {}, FLASH_NEXT, None, modelopt, capability=(11, 0))
        self.assertEqual(both.args["moe_runner_backend"][0], "flashinfer_cutlass")
        bare = {**FLASH_NEXT, "quantization_config": None}
        only_file = plan(args(None), {}, bare, None, modelopt, capability=(12, 0))
        self.assertEqual(only_file.args["moe_runner_backend"][0], "flashinfer_cutlass")

    def test_unreadable_target_is_noted_for_stock_speculation(self):
        result = plan(args("EAGLE"), {}, None, None, capability=(11, 0))
        self.assertEqual((result.env, result.args), ({}, {}))
        self.assertTrue(any("could not read the target's config.json" in n for n in result.notes))
        self.assertEqual(plan(args(None), {}, None, None, capability=(11, 0)).notes, [])

    def test_opt_out(self):
        self.assertEqual(env_of(plan(args(), {"AX_AUTO_DEFAULTS": "0"}, QWEN38_27B, DFLASH2)), {})


class ResolveTests(unittest.TestCase):
    def test_resolve_uses_the_selected_cuda_device_for_moe_defaults(self):
        cutlass = {"moe_runner_backend": "flashinfer_cutlass",
                   "speculative_moe_runner_backend": "flashinfer_cutlass"}
        for device, gpu_id, capabilities, expected in (
            ("cuda", 1, [(10, 0), (12, 0)], cutlass),
            ("cuda", 1, [(12, 0), (10, 0)], {}),
            (None, None, [(11, 0)], cutlass),
        ):
            with self.subTest(gpu_id=gpu_id, capabilities=capabilities):
                probe = Mock(side_effect=lambda gpu_id=0: capabilities[gpu_id])
                cuda = SimpleNamespace(is_available=lambda: True, get_device_capability=probe)
                declared = {}
                server_args = args("EAGLE", device=device, base_gpu_id=gpu_id, model_path="target")
                with patch.dict(sys.modules, {"torch": SimpleNamespace(cuda=cuda)}):
                    resolve(server_args, environ={},
                            load=lambda path, name, revision: FLASH_NEXT if name == "config.json" else None,
                            declare=lambda a, source, **flags: declared.update(flags))
                self.assertEqual(declared, expected)
                probe.assert_called_once_with(0 if gpu_id is None else gpu_id)

    def test_resolve_skips_cuda_on_an_explicit_cpu_launch(self):
        cuda_available = Mock(return_value=True)
        probe = Mock(return_value=(12, 0))
        cuda = SimpleNamespace(is_available=cuda_available, get_device_capability=probe)
        with patch.dict(sys.modules, {"torch": SimpleNamespace(cuda=cuda)}):
            result = resolve(args("EAGLE", device="cpu", model_path="target"), environ={},
                             load=lambda path, name, revision: FLASH_NEXT if name == "config.json" else None)
        self.assertEqual(result.args, {})
        cuda_available.assert_not_called()
        probe.assert_not_called()

    def test_resolve_attention_declares_triton_before_the_attention_step(self):
        configs = {("target", "config.json"): QWEN38_27B_NVFP4, ("draft", "config.json"): DFLASH2}
        load = lambda p, f, r=None: configs.get((p, f))   # noqa: E731
        declared = []
        tree_env = {"AX_SSM_POSITIONS": "8", "AX_CHAIN_WIDTH": "8"}
        launched = dict(model_path="target", speculative_draft_model_path="draft", enable_deterministic_inference=True)
        server_args = args(max_running_requests=8, **launched)
        for _ in range(2):
            resolve_attention(server_args, environ=dict(tree_env), load=load, capability=(11, 0),
                              declare=lambda a, source, **f: declared.append(f))
        self.assertEqual(declared, [{"attention_backend": "triton"}])
        later, written = [], dict(tree_env)   # resolve() lists the same choice with its other defaults
        result = resolve(server_args, environ=written, load=load,
                         capability=(11, 0), declare=lambda a, source, **f: later.append(f))
        self.assertEqual(result.args["attention_backend"][0], "triton")
        self.assertEqual(later[0]["attention_backend"], "triton")
        self.assertNotIn("AX_BTREE_NODES_BY_BATCH", written)
        probe = Mock(return_value=(11, 0))
        reads = Mock(side_effect=load)
        cuda = SimpleNamespace(is_available=lambda: True, get_device_capability=probe)
        with patch.dict(sys.modules, {"torch": SimpleNamespace(cuda=cuda)}):
            for launch, environ in ((dict(attention_backend="flashinfer"), {}), ({}, {"AX_AUTO_DEFAULTS": "0"}),
                                    (dict(algorithm="DFLASH"), {}),
                                    (dict(enable_deterministic_inference=False), {}), ({}, {"AX_NVFP4_VERIFY_PARITY": "1"}),
                                    ({}, {"AX_QUALITY_PROFILE": "verified"}), ({}, {"AX_TREE": "0"})):
                with self.subTest(launch=launch, environ=environ):
                    choice = resolve_attention(args(**{**launched, **launch}), environ=environ, load=reads,
                                               declare=lambda a, source, **f: declared.append(f))
                    self.assertIsNone(choice)
            probe.assert_not_called()   # decided before the CUDA probe
            reads.assert_not_called()   # and before the config reads
            choice = resolve_attention(args(**launched), environ={}, load=load,
                                       declare=lambda a, source, **f: declared.append(f))
        self.assertEqual(choice[0], "triton")
        self.assertEqual(len(declared), 2)
        other = resolve_attention(args(**launched), environ={}, load=reads,
                                  capability=(12, 0), declare=lambda a, source, **f: declared.append(f))
        self.assertIsNone(other)
        reads.assert_not_called()   # another GPU family: no config reads
        self.assertEqual(len(declared), 2)
        # Two or more slots: only with replay chain rounds and batched trees, as plan() decides them.
        eight = dict(launched, max_running_requests=8)
        for environ in ({}, {**tree_env, "AX_GDN_CHAIN_REPLAY": "0"}, {**tree_env, "AX_BTREE": "0"},
                        {**tree_env, "AX_BTREE": "00"}, {**tree_env, "AX_CHAIN_SCHEDULE": "8x31,8x1"}):
            with self.subTest(environ=environ):
                self.assertIsNone(resolve_attention(args(**eight), environ=environ, load=load, capability=(11, 0),
                                                    declare=lambda a, source, **f: declared.append(f)))
        # A launch plan() refuses, or a config it cannot use, raises at resolve(), never in this hook.
        broken = lambda p, f, r=None: {"text_config": "x"} if p == "target" else configs.get((p, f))   # noqa: E731
        self.assertIsNone(resolve_attention(args(**eight), environ=dict(tree_env), load=broken, capability=(11, 0)))
        self.assertIsNone(resolve_attention(args(**eight), environ={**tree_env, "AX_SSM_POSITIONS": "many"},
                                            load=load, capability=(11, 0)))
        for nodes in ("\u00b2", "0" * 5000 + "32x", "+32"):
            self.assertIsNone(resolve_attention(args(**eight), environ={**tree_env, "FC1_TREE_N": nodes},
                                                load=load, capability=(11, 0)))
        self.assertIsNone(resolve_attention(args(**eight), environ=dict(tree_env), capability=(11, 0),
                                            load=Mock(side_effect=OSError("hub"))))
        self.assertEqual(len(declared), 2)

    def test_resolve_plans_the_launch_as_given_when_the_early_choice_is_on_the_record(self):
        # A resolver that writes a declared value onto the record at once: the second hook then sees
        # --attention-backend triton, which a user could also have passed. The early hook declared it
        # only for a launch without an attention flag, so the plan is unchanged.
        configs = {("target", "config.json"): QWEN38_27B_NVFP4, ("draft", "config.json"): DFLASH2}
        load = lambda p, f, r=None: configs.get((p, f))   # noqa: E731
        tree_env = {"AX_SSM_POSITIONS": "8", "AX_CHAIN_WIDTH": "8"}

        def declare(record, source, **fields):
            vars(record).update(fields)

        server_args = args(model_path="target", speculative_draft_model_path="draft", max_running_requests=8,
                           enable_deterministic_inference=True)
        self.assertEqual(resolve_attention(server_args, environ=dict(tree_env), load=load, capability=(11, 0),
                                           declare=declare)[0], "triton")
        self.assertEqual(server_args.attention_backend, "triton")
        written = dict(tree_env)
        result = resolve(server_args, environ=written, load=load, capability=(11, 0), declare=declare)
        self.assertEqual(result.args["attention_backend"][0], "triton")
        self.assertEqual(written["AX_BTREE"], "8")
        self.assertEqual(server_args.attention_backend, "triton")
        # The user's own --attention-backend triton is not that launch: no early or late choice.
        by_hand = args(model_path="target", speculative_draft_model_path="draft", max_running_requests=8,
                       attention_backend="triton", enable_deterministic_inference=True)
        self.assertIsNone(resolve_attention(by_hand, environ=dict(tree_env), load=load, capability=(11, 0),
                                            declare=declare))
        result = resolve(by_hand, environ=dict(tree_env), load=load, capability=(11, 0), declare=declare)
        self.assertNotIn("attention_backend", result.args)

    def test_resolve_keeps_the_attention_decision_of_the_early_hook(self):
        # A config file that reads differently at the second hook must not move the backend after
        # SGLang's attention step has run.
        configs = {("target", "config.json"): QWEN38_27B_NVFP4, ("draft", "config.json"): DFLASH2}
        load = lambda p, f, r=None: configs.get((p, f))   # noqa: E731
        tree_env = {"AX_SSM_POSITIONS": "8", "AX_CHAIN_WIDTH": "8"}
        missed = args(model_path="target", speculative_draft_model_path="draft", max_running_requests=8,
                           enable_deterministic_inference=True)
        self.assertIsNone(resolve_attention(missed, environ={}, load=lambda *a: None, capability=(11, 0)))
        declared, written = {}, dict(tree_env)
        result = resolve(missed, environ=written, load=load, capability=(11, 0),
                         declare=lambda a, source, **f: declared.update(f))
        self.assertNotIn("attention_backend", result.args)
        self.assertNotIn("attention_backend", declared)
        self.assertEqual(written["AX_BTREE"], "8")
        found = args(model_path="target", speculative_draft_model_path="draft", max_running_requests=8,
                           enable_deterministic_inference=True)
        self.assertEqual(resolve_attention(found, environ=dict(tree_env), load=load, capability=(11, 0))[0],
                         "triton")
        result = resolve(found, environ=dict(tree_env), capability=(11, 0),     # reads without the quantization
                         load=lambda p, f, r=None: QWEN38_27B if p == "target" else configs.get((p, f)))
        self.assertEqual(result.args["attention_backend"][0], "triton")     # still listed in the launch settings

    def test_resolve_writes_env_declares_args_once(self):
        configs = {("target", "config.json"): QWEN38_27B, ("draft", "config.json"): DFLASH2}
        declared, cleared, environ = [], [], {}
        server_args = args(model_path="target", speculative_draft_model_path="draft")
        for _ in range(2):   # both resolution hooks call resolve()
            resolve(server_args, environ=environ, load=lambda p, f, r=None: configs.get((p, f)),
                    capability=(11, 0), declare=lambda a, source, **f: declared.append(f),
                    on_env_change=lambda: cleared.append(1))
        self.assertEqual(environ["AX_GDN_LAYERS"], "48")
        self.assertEqual(declared, [{"max_running_requests": 1, "cuda_graph_max_bs_decode": 1}])
        self.assertEqual(cleared, [1])


if __name__ == "__main__":
    unittest.main()
