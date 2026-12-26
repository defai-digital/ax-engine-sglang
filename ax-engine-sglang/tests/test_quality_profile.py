"""AX_QUALITY_PROFILE, the qualification rows and `ax-engine-sglang doctor`, offline."""
import contextlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ax_engine_sglang import cli, doctor
from ax_engine_sglang.compat import QWEN4_DAY0_SGLANG, SGLANG_RELEASE
from ax_engine_sglang.config import PluginConfig, startup_config
from ax_engine_sglang.defaults import ATTENTION_FLAGS, LaunchConfigError, plan as upstream_plan
from ax_engine_sglang.qualification import EXACT_MEASURED, EXPERIMENTAL, UNSUPPORTED, lookup, target_key

QWEN38_27B = {"architectures": ["Qwen3_5ForConditionalGeneration"],
              "text_config": {"model_type": "qwen3_5_text", "linear_num_value_heads": 48,
                              "layer_types": ["linear_attention"] * 48 + ["full_attention"] * 16}}
QWEN38_27B_NVFP4 = {**QWEN38_27B, "quantization_config": {"quant_method": "modelopt",
                                                          "quant_algo": "MIXED_PRECISION"}}
DFLASH2 = {"architectures": ["DFlash2DraftModel"], "dflash_config": {"block_size": 8}}
TREE = "FC1_DFLASH_TREE"
VERIFIED = {"AX_QUALITY_PROFILE": "verified"}
CHAIN = {**VERIFIED, "AX_TREE": "0"}      # the speculative route the verified profile admits
RTX, B200 = (12, 0), (10, 0)


def chain_args(**values):
    return args(**{"speculative_num_draft_tokens": 8, **values})


def args(algorithm=TREE, **values):
    base = dict(speculative_algorithm=algorithm, speculative_num_draft_tokens=16,
                moe_runner_backend="auto", speculative_moe_runner_backend=None,
                max_running_requests=None, cuda_graph_max_bs_decode=None)
    base.update(values)
    return SimpleNamespace(**base)


def plan(*args, **kwargs):
    return upstream_plan(*args, runtime="0.5.23", **kwargs)


class QualificationTests(unittest.TestCase):
    def test_only_the_nvfp4_27b_has_rows(self):
        self.assertEqual(target_key(QWEN38_27B_NVFP4), "qwen3.8-27b-nvfp4")
        self.assertEqual(target_key(QWEN38_27B, {"quantization": {"quant_algo": "NVFP4"}}), "qwen3.8-27b-nvfp4")
        self.assertIsNone(target_key(QWEN38_27B))
        self.assertIsNone(target_key(None))
        self.assertIsNone(target_key({**QWEN38_27B_NVFP4,
                                       "architectures": "Qwen3_5ForConditionalGeneration"}))

    def test_rows_are_measured_not_gate_verified(self):
        for route in ("ar", "tree", "chain"):
            row = lookup(RTX, "qwen3.8-27b-nvfp4", route, "0.5.23")
            # Tree rounds differed from AR in 1,024-token outputs (RTX PRO 6000, 2026-11-21).
            self.assertEqual(row.status, EXPERIMENTAL if route == "tree" else EXACT_MEASURED)
            self.assertEqual(row.admits_verified, route != "tree")
            self.assertTrue(all((Path(__file__).resolve().parents[2] / path.split("#")[0]).is_file()
                                for path in row.evidence))

    def test_v1_does_not_inherit_the_v0_qualification(self):
        for route in ("ar", "tree", "chain"):
            row = lookup(RTX, "qwen3.8-27b-nvfp4", route, "1.0.1")
            self.assertEqual(row.status, UNSUPPORTED)
            self.assertIn("SGLang 1.0.1", row.reason)
        with self.assertRaisesRegex(LaunchConfigError, "SGLang 1.0.1"):
            upstream_plan(chain_args(), CHAIN, QWEN38_27B_NVFP4, DFLASH2, capability=RTX)

    def test_unmeasured_combinations_are_unsupported(self):
        for capability, target in ((B200, "qwen3.8-27b-nvfp4"), ((11, 0), "qwen3.8-27b-nvfp4"),
                                   (RTX, None), (None, "qwen3.8-27b-nvfp4")):
            row = lookup(capability, target, "tree")
            self.assertEqual(row.status, UNSUPPORTED)
            self.assertFalse(row.admits_verified)


class VerifiedProfileTests(unittest.TestCase):
    def test_verified_accepts_the_explicit_dflash_width_alias(self):
        result = plan(chain_args(speculative_num_draft_tokens=None, speculative_dflash_block_size=8),
                      CHAIN, QWEN38_27B_NVFP4, DFLASH2, capability=RTX)
        self.assertEqual(result.env["FC1_DRAFT_BLOCK"][0], "8")
        self.assertEqual(result.env["AX_NVFP4_VERIFY_PARITY"][0], "1")

    def test_verified_turns_on_the_parity_path_on_a_measured_gpu(self):
        result = plan(chain_args(), CHAIN, QWEN38_27B_NVFP4, DFLASH2, capability=RTX)
        self.assertEqual(result.env["AX_NVFP4_VERIFY_PARITY"], ("1", "AX_QUALITY_PROFILE=verified"))
        self.assertEqual(result.env["AX_GDN_RECURRENT_VERIFY"][0], "1")
        self.assertEqual(result.args["attention_backend"][0], "flashinfer")
        self.assertTrue(any("exact_measured" in note for note in result.notes))
        self.assertTrue(any("prefill chunk" in note for note in result.notes))

    def test_verified_covers_autoregressive_serving(self):
        result = plan(args(None), VERIFIED, QWEN38_27B_NVFP4, None, capability=RTX)
        self.assertEqual(result.env["AX_NVFP4_VERIFY_PARITY"][0], "1")
        self.assertFalse(any(name.startswith(("AX_CHAIN", "FC1_", "AX_SSM")) for name in result.env))

    def test_verified_refuses_unmeasured_launches(self):
        cases = (
            (dict(capability=B200), QWEN38_27B_NVFP4, {}, "SM100"),
            (dict(capability=None), QWEN38_27B_NVFP4, {}, "no CUDA GPU"),
            (dict(capability=RTX), QWEN38_27B, {}, "not a measured checkpoint"),
            (dict(capability=RTX), None, {}, "not a measured checkpoint"),
            (dict(capability=RTX), QWEN38_27B_NVFP4, {"AX_NVFP4_VERIFY_PARITY": "0"}, "contradicts"),
            (dict(capability=RTX), QWEN38_27B_NVFP4, {"AX_AUTO_DEFAULTS": "0"}, "AX_AUTO_DEFAULTS"),
            (dict(capability=RTX), QWEN38_27B_NVFP4, {"AX_GDN_CHAIN_REPLAY": "1"}, "AX_GDN_CHAIN_REPLAY"),
            (dict(capability=RTX), QWEN38_27B_NVFP4, {"AX_TREE": "1"}, "tree rounds .* Use the chain route: AX_TREE=0"),
        )
        for keywords, target, extra, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(LaunchConfigError, message):
                plan(chain_args(), {**CHAIN, **extra}, target, DFLASH2, **keywords)
        with self.assertRaisesRegex(LaunchConfigError, "Use the chain route"):     # the tree is the default route
            plan(args(), VERIFIED, QWEN38_27B_NVFP4, DFLASH2, capability=RTX)

    def test_verified_keeps_the_measured_chain_sizes(self):
        chain = plan(chain_args(), CHAIN, QWEN38_27B_NVFP4, DFLASH2, capability=RTX)
        self.assertEqual({name: chain.env[name][0] for name in ("AX_CHAIN_WIDTH", "FC1_TREE_N", "FC1_DRAFT_BLOCK")},
                         {"AX_CHAIN_WIDTH": "8", "FC1_TREE_N": "8", "FC1_DRAFT_BLOCK": "8"})
        self.assertNotIn("AX_CHAIN_GRAPH_WIDTHS", chain.env)
        # The settings the launcher derives make a valid final configuration.
        config = PluginConfig.from_env({**CHAIN, **{name: value for name, (value, _) in chain.env.items()}})
        self.assertEqual((config.chain_width, config.tree_nodes, config.tree), (8, 8, False))
        for block in (16, None):
            with self.subTest(block=block), self.assertRaisesRegex(LaunchConfigError, f"draft-tokens 8, got {block}"):
                plan(args(speculative_num_draft_tokens=block), CHAIN, QWEN38_27B_NVFP4, DFLASH2, capability=RTX)
        for extra, message in (({"AX_CHAIN_WIDTH": "4"}, "AX_CHAIN_WIDTH=8"),
                               ({"FC1_TREE_N": "16"}, "FC1_TREE_N=8"),
                               ({"AX_CHAIN_GRAPH_WIDTHS": "8"}, "own graph"),
                               ({"AX_CHAIN_SCHEDULE": "8x2,4x2"}, "AX_CHAIN_SCHEDULE"),
                               ({"AX_CHAIN_WIDTH_BY_BATCH": "1:16,5:8"}, "unset AX_CHAIN_WIDTH_BY_BATCH"),
                               ({"AX_TREE_SAMPLING": "1"}, "greedy")):
            with self.subTest(extra=extra), self.assertRaisesRegex(LaunchConfigError, message):
                plan(chain_args(), {**CHAIN, **extra}, QWEN38_27B_NVFP4, DFLASH2, capability=RTX)
        explicit = plan(chain_args(), {**CHAIN, "FC1_TREE_N": "8", "AX_CHAIN_WIDTH": "8"},
                        QWEN38_27B_NVFP4, DFLASH2, capability=RTX)
        self.assertNotIn("AX_CHAIN_WIDTH", explicit.env)

    def test_verified_prefills_each_prompt_in_one_pass_without_graphs(self):
        result = plan(chain_args(), CHAIN, QWEN38_27B_NVFP4, DFLASH2, capability=RTX)
        self.assertEqual(result.args["chunked_prefill_size"][0], 4096)
        self.assertTrue(result.args["disable_prefill_cuda_graph"][0])
        given = plan(chain_args(chunked_prefill_size=8192, disable_prefill_cuda_graph=True), CHAIN,
                     QWEN38_27B_NVFP4, DFLASH2, capability=RTX)
        self.assertFalse({"chunked_prefill_size", "disable_prefill_cuda_graph"} & set(given.args))
        self.assertNotIn("chunked_prefill_size", plan(chain_args(chunked_prefill_size=-1), CHAIN, QWEN38_27B_NVFP4,
                                                      DFLASH2, capability=RTX).args)
        with self.assertRaisesRegex(LaunchConfigError, "--chunked-prefill-size 4096 or more, got 512"):
            plan(chain_args(chunked_prefill_size=512), CHAIN, QWEN38_27B_NVFP4, DFLASH2, capability=RTX)
        parity = plan(args(), {"AX_NVFP4_VERIFY_PARITY": "1"}, QWEN38_27B_NVFP4, DFLASH2, capability=RTX)
        self.assertFalse({"chunked_prefill_size", "disable_prefill_cuda_graph"} & set(parity.args))

    def test_measured_settings_given_explicitly_pass_the_first_validation(self):
        # The plugin validates before plan() runs; the verified lane's other settings are filled in.
        for environ, width in (({"FC1_TREE_N": "8", "AX_CHAIN_WIDTH": "8"}, 8), ({}, None)):
            with self.subTest(environ=environ):
                config, provisional = startup_config({**CHAIN, **environ}, hooks_available=True)
                self.assertTrue(provisional)
                self.assertEqual(config.chain_width, width)

    def test_graph_settings_reach_the_record_sglang_already_built(self):
        # SGLang builds cuda_graph_config before the plugin's hook runs; a late flag alone is ignored.
        import sys
        from types import ModuleType
        from unittest.mock import patch
        from ax_engine_sglang import defaults

        declared, hooks = {}, {}
        built = {"prefill": {"backend": "breakable"}, "decode": {"max_bs": 8}}
        fake = {name: ModuleType(name) for name in (
            "sglang", "sglang.srt", "sglang.srt.arg_groups", "sglang.srt.arg_groups.overrides",
            "sglang.srt.arg_groups.resolution_hooks", "sglang.srt.model_executor",
            "sglang.srt.model_executor.cuda_graph_config")}
        overrides = fake["sglang.srt.arg_groups.overrides"]
        fake["sglang"].__version__ = SGLANG_RELEASE
        fake["sglang.srt.arg_groups.resolution_hooks"]._HOOKS = {}
        overrides.declare_resolution = lambda server_args, source, **fields: declared.update(fields)
        overrides.resolving_view = lambda server_args: SimpleNamespace(cuda_graph_config=built)
        fake["sglang.srt.arg_groups.resolution_hooks"].register_resolution_hook = (
            lambda name: lambda hook: hooks.setdefault(name, hook))
        graph = fake["sglang.srt.model_executor.cuda_graph_config"]
        graph.Backend, graph.Phase = SimpleNamespace(DISABLED="disabled"), SimpleNamespace(PREFILL="prefill",
                                                                                         DECODE="decode")
        graph.with_phase = lambda config, phase, **changes: {**config, phase: {**config[phase], **changes}}
        result = defaults.Plan()
        result.args.update(disable_prefill_cuda_graph=(True, ""), cuda_graph_max_bs_decode=(1, ""),
                           enable_linear_replayssm_spec=(True, ""))
        with patch.dict(sys.modules, fake), patch.object(defaults, "plan", return_value=result), \
                patch.object(defaults, "read_json", return_value=None), \
                patch.object(defaults, "device_capability", return_value=RTX), \
                patch.object(defaults, "describe", return_value=""), \
                patch.dict("os.environ", {"AX_BTREE_NODES_BY_BATCH": "", "AX_AUTO_DEFAULTS": ""}, clear=False):
            self.assertTrue(defaults.install())
            hooks["handle_linear_attn_backend"](
                SimpleNamespace(), lambda _: self.assertTrue(declared["enable_linear_replayssm_spec"]))
        self.assertEqual(declared["cuda_graph_config"],
                         {"prefill": {"backend": "disabled"}, "decode": {"max_bs": 1}})
        self.assertTrue(declared["disable_prefill_cuda_graph"])
        self.assertEqual(built["prefill"]["backend"], "breakable")   # SGLang's record is replaced, not edited

    def test_a_node_table_without_a_resolved_btree_is_refused_at_resolution(self):
        # AX_BTREE_NODES_BY_BATCH may wait for AX_BTREE from the launch defaults (config.startup_config);
        # once they are resolved, a launch whose defaults leave AX_BTREE off must not drop the table.
        import os
        import sys
        from types import ModuleType
        from unittest.mock import patch
        from ax_engine_sglang import defaults
        from ax_engine_sglang.config import get_config

        def run(environ, env_written):
            hooks = {}
            fake = {name: ModuleType(name) for name in (
                "sglang", "sglang.srt", "sglang.srt.arg_groups", "sglang.srt.arg_groups.overrides",
                "sglang.srt.arg_groups.resolution_hooks")}
            fake["sglang"].__version__ = SGLANG_RELEASE
            fake["sglang.srt.arg_groups.resolution_hooks"]._HOOKS = {}
            fake["sglang.srt.arg_groups.overrides"].declare_resolution = lambda server_args, source, **fields: None
            fake["sglang.srt.arg_groups.resolution_hooks"].register_resolution_hook = (
                lambda name: lambda hook: hooks.setdefault(name, hook))
            result = defaults.Plan()
            for name, value in env_written.items():
                result.default_env({}, name, value, "test")
            reached = []
            with patch.dict(sys.modules, fake), patch.dict(os.environ, environ, clear=True), \
                    patch.object(defaults, "plan", return_value=result), \
                    patch.object(defaults, "read_json", return_value=None), \
                    patch.object(defaults, "device_capability", return_value=RTX), \
                    patch.object(defaults, "describe", return_value=""):
                get_config.cache_clear()
                self.addCleanup(get_config.cache_clear)
                self.assertTrue(defaults.install())
                hooks["handle_speculative_decoding"](SimpleNamespace(), reached.append)
                return reached, get_config().btree_nodes_table

        table = {"AX_TREE": "1", "AX_LATTICE": "1", "FC1_TREE64": "1", "FC1_BRANCH_PILOT": "1", "FC1_FUSED": "1",
                 "FC1_TREE_N": "32", "AX_BTREE_NODES_BY_BATCH": "2:32,3:16"}
        reached, nodes = run(table, {"AX_BTREE": "4"})
        self.assertEqual((len(reached), nodes), (1, ((2, 32), (3, 16))))
        with self.assertRaisesRegex(ValueError, "did not turn AX_BTREE on"):
            run(table, {})
        reached, nodes = run({name: value for name, value in table.items() if name != "AX_BTREE_NODES_BY_BATCH"}, {})
        self.assertEqual((len(reached), nodes), (1, ()))

    def test_the_attention_default_is_declared_before_sglang_resolves_the_backend(self):
        # Deterministic inference runs between graph config and attention.
        import os
        import sys
        from types import ModuleType
        from unittest.mock import patch
        from ax_engine_sglang import defaults

        events, hooks = [], {}
        fake = {name: ModuleType(name) for name in (
            "sglang", "sglang.srt", "sglang.srt.arg_groups", "sglang.srt.arg_groups.overrides",
            "sglang.srt.arg_groups.resolution_hooks", "sglang.srt.configs", "sglang.srt.configs.qwen4_exp")}
        fake["sglang"].__version__ = QWEN4_DAY0_SGLANG
        fake["sglang.srt.arg_groups.resolution_hooks"]._HOOKS = {}
        fake["sglang.srt.configs.qwen4_exp"].Qwen4MoeConfig = object
        fake["sglang.srt.arg_groups.overrides"].declare_resolution = (
            lambda server_args, source, **fields: events.append(("declare", fields)))
        fake["sglang.srt.arg_groups.resolution_hooks"].register_resolution_hook = (
            lambda name: lambda hook: hooks.setdefault(name, hook))
        configs = {("target", "config.json"): QWEN38_27B_NVFP4, ("draft", "config.json"): DFLASH2,
                   ("qwen4", "config.json"): {"model_type": "qwen4_moe", "num_experts": 256,
                                              "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}}}
        launch = args(model_path="target", speculative_draft_model_path="draft")
        with patch.dict(sys.modules, fake), patch.dict("os.environ", {}, clear=True), \
                patch.object(defaults, "read_json", side_effect=lambda p, f, r=None: configs.get((p, f))), \
                patch.object(defaults, "device_capability", return_value=(11, 0)):
            self.assertTrue(defaults.install())
            self.assertEqual(set(hooks), {"handle_attention_backend_compatibility", "handle_moe_kernel_config",
                                          "handle_speculative_decoding", "handle_cuda_graph_config"})
            hooks["handle_cuda_graph_config"](launch, lambda _: None)
            self.assertEqual(events, [])
            for flag in ({"enable_deterministic_inference": True}, {"rl_on_policy_target": "fsdp"}):
                for backend in (None, "triton", "flashinfer"):
                    opts = args(model_path="target", speculative_draft_model_path="draft",
                                max_running_requests=8, attention_backend=backend, **flag)
                    with self.subTest(flag=flag, backend=backend), patch.dict(
                            os.environ, {"AX_SSM_POSITIONS": "8", "AX_CHAIN_WIDTH": "8"}):
                        hooks["handle_cuda_graph_config"](opts, lambda _: events.append("graph"))
                        if backend is None:
                            self.assertEqual(events, [("declare", {"attention_backend": "triton"}), "graph"])
                        else:
                            self.assertEqual(events, ["graph"])
                        events.clear()
                        opts.attention_backend = backend or "triton"
                        hooks["handle_attention_backend_compatibility"](opts, lambda _: None)
                        self.assertEqual(events, [])
                        result = defaults.resolve(opts, load=defaults.read_json, capability=(11, 0), device_name="Thor")
                        self.assertEqual(os.environ["SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM"], "0")
                        self.assertNotIn("AX_BTREE_NODES_BY_BATCH", os.environ)
                        if backend is None:
                            self.assertEqual(result.args["attention_backend"][0], "triton")
                        else:
                            self.assertNotIn("attention_backend", result.args)
            hooks["handle_attention_backend_compatibility"](launch, lambda server_args: events.append("built-in"))
            qwen = args("DFLASH", model_path="qwen4", speculative_draft_model_path="draft",
                        max_running_requests=4, speculative_num_draft_tokens=None)
            with patch.object(defaults, "device_capability", return_value=RTX):
                hooks["handle_cuda_graph_config"](qwen, lambda _: events.append("graph built-in"))
            name = "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM"
            for backend, deepgemm in ((None, None), ("triton", "1"), ("fa3", "0")):
                with self.subTest(backend=backend), patch.dict(os.environ, {} if deepgemm is None else {name: deepgemm}):
                    thor = args("DFLASH", model_path="qwen4", speculative_draft_model_path="draft",
                                max_running_requests=4, speculative_num_draft_tokens=None,
                                attention_backend=backend, enable_deterministic_inference=True)
                    hooks["handle_cuda_graph_config"](thor, lambda _: None)
                    event, declared = events.pop()
                    self.assertEqual(event, "declare")
                    self.assertEqual(declared["moe_runner_backend"], "flashinfer_cutlass")
                    self.assertEqual(os.environ[name], deepgemm or "0")
                    if backend is None:
                        self.assertEqual(declared["attention_backend"], "flashinfer")
                    else:
                        self.assertNotIn("attention_backend", declared)
                    # The following attention step must leave this decision alone.
                    thor.attention_backend = backend or declared["attention_backend"]
                    hooks["handle_attention_backend_compatibility"](thor, lambda _: None)
        self.assertEqual(events, ["built-in",   # no attention default without deterministic inference
                                  ("declare", {"speculative_draft_kv_cache_dtype": "bf16",
                                               "speculative_dflash_block_size": 4,
                                               "cuda_graph_bs_prefill": [32, 64, 128, 256]}), "graph built-in"])
        self.assertEqual(qwen._ax_qwen4_prefill_check, (32, 64, 128, 256))   # verified at the late hook

    def test_qwen4_prefill_declaration_is_verified_against_the_built_graph(self):
        import sys
        from types import ModuleType
        from ax_engine_sglang import defaults

        fake = {name: ModuleType(name) for name in ("sglang", "sglang.srt", "sglang.srt.arg_groups",
                                                    "sglang.srt.arg_groups.overrides")}
        built = {"prefill": {"bs": [4, 4096]}, "decode": {}}
        fake["sglang.srt.arg_groups.overrides"].resolving_view = (
            lambda server_args: SimpleNamespace(cuda_graph_config=built))
        launch = SimpleNamespace(_ax_qwen4_prefill_check=[32, 64, 128, 256])
        with patch.dict(sys.modules, fake), contextlib.redirect_stderr(io.StringIO()) as log:
            defaults._verify_qwen4_prefill(launch)
        self.assertIn("WARNING", log.getvalue())   # the 0db4f6a silent-fold failure class
        self.assertIn("[4, 4096]", log.getvalue())
        self.assertIsNone(launch._ax_qwen4_prefill_check)   # the probe runs once
        for phase, warns in (({"bs": [256, 32, 64, 128]}, False),
                             ({"backend": "breakable", "bs": None}, True),
                             ({"backend": "disabled", "bs": None}, False)):
            with self.subTest(phase=phase):
                built["prefill"] = phase
                launch._ax_qwen4_prefill_check = (32, 64, 128, 256)
                with patch.dict(sys.modules, fake), contextlib.redirect_stderr(io.StringIO()) as log:
                    defaults._verify_qwen4_prefill(launch)
                self.assertEqual("WARNING" in log.getvalue(), warns)
        launch._ax_qwen4_prefill_check = [32, 64, 128, 256]   # an unreadable record never breaks the launch
        with patch.dict(sys.modules, {"sglang.srt.arg_groups.overrides": None}), \
                contextlib.redirect_stderr(io.StringIO()):
            defaults._verify_qwen4_prefill(launch)
        self.assertIsNone(launch._ax_qwen4_prefill_check)

    def test_a_failed_resolution_can_be_retried_on_the_same_record(self):
        from ax_engine_sglang import defaults

        launch, calls = args(), []

        def flaky(*positional, **keywords):
            calls.append(1)
            if len(calls) == 1:
                raise LaunchConfigError("boom")
            return defaults.Plan()

        with patch.object(defaults, "plan", side_effect=flaky), \
                patch.object(defaults, "describe", return_value=""):
            with self.assertRaisesRegex(LaunchConfigError, "boom"):
                defaults.resolve(launch, environ={}, load=lambda *a: None, capability=RTX)
            self.assertFalse(getattr(launch, "_ax_defaults_resolved", False))
            defaults.resolve(launch, environ={}, load=lambda *a: None, capability=RTX)
            self.assertTrue(launch._ax_defaults_resolved)
        self.assertEqual(len(calls), 2)

    def test_the_resolver_does_not_skip_a_verified_launch(self):
        from ax_engine_sglang.defaults import resolve
        with self.assertRaisesRegex(LaunchConfigError, "AX_AUTO_DEFAULTS"):
            resolve(args(), environ={**VERIFIED, "AX_AUTO_DEFAULTS": "0"}, capability=RTX,
                    load=lambda *_: QWEN38_27B_NVFP4)

    def test_verified_refuses_stock_speculative_algorithms(self):
        with self.assertRaisesRegex(LaunchConfigError, "DFLASH verifies"):
            plan(args("DFLASH"), VERIFIED, QWEN38_27B_NVFP4, DFLASH2, capability=RTX)

    def test_parity_without_the_profile_is_unchanged(self):
        result = plan(args(), {"AX_NVFP4_VERIFY_PARITY": "1"}, QWEN38_27B_NVFP4, DFLASH2, capability=B200)
        self.assertNotIn("AX_NVFP4_VERIFY_PARITY", result.env)
        self.assertFalse(any("verified profile" in note for note in result.notes))

    def test_startup_waits_for_the_verified_defaults(self):
        config, provisional = startup_config(dict(VERIFIED), hooks_available=True)
        self.assertTrue(provisional)
        self.assertTrue(config.nvfp4_verify_parity)
        self.assertEqual(config.quality_profile, "verified")

    def test_verified_needs_the_resolution_hooks(self):
        explicit = {**VERIFIED, "AX_NVFP4_VERIFY_PARITY": "1", "AX_GDN_UNPACKED_DECODE": "1"}
        for environ, hooks in ((dict(VERIFIED), False), (explicit, False),
                               ({**explicit, "AX_AUTO_DEFAULTS": "0"}, True)):
            with self.subTest(environ=environ, hooks=hooks), self.assertRaises(ValueError):
                startup_config(environ, hooks_available=hooks)
        config, provisional = startup_config(explicit, hooks_available=True)
        self.assertFalse(provisional)

    def test_profiles_reject_contradictions(self):
        with self.assertRaisesRegex(ValueError, "contradicts"):
            PluginConfig.from_env({"AX_QUALITY_PROFILE": "fast", "AX_NVFP4_VERIFY_PARITY": "1",
                                   "AX_GDN_UNPACKED_DECODE": "1"})
        with self.assertRaisesRegex(ValueError, "verified or fast"):
            PluginConfig.from_env({"AX_QUALITY_PROFILE": "exact"})
        self.assertEqual(PluginConfig.from_env({"AX_QUALITY_PROFILE": "fast"}).quality_profile, "fast")


class DoctorTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(doctor, "TESTED_SGLANG", ("0.5.23", "1.0.1")))

    def report(self, argv, environ=None, capability=RTX, sglang="0.5.23", target=QWEN38_27B_NVFP4):
        files = {("target", "config.json"): target, ("draft", "config.json"): DFLASH2}
        options = doctor.parse(argv)
        return doctor.diagnose(options, environ or {}, load=lambda path, name, revision=None: files.get((path, name)),
                               capability=capability, sglang=sglang)

    TREE_ARGV = ["target", "--speculative-algorithm", TREE, "--speculative-draft-model-path", "draft",
                 "--speculative-num-draft-tokens", "16"]

    CHAIN_ARGV = TREE_ARGV[:-1] + ["8"]

    def test_doctor_passes_explicit_dflash_width_to_tree_validation(self):
        argv = self.TREE_ARGV[:-2] + ["--speculative-dflash-block-size", "1"]
        environ = {"FC1_TREE64": "0", "AX_CHAIN_WIDTH_BY_BATCH": "1:8", "AX_CHAIN_GRAPH_WIDTHS": "8"}
        report = self.report(argv, environ)
        self.assertEqual(report["status"], "unsupported", report)
        # Width one passes the native positive-width check but not the tree's minimum of two.
        self.assertIn("FC1_DRAFT_BLOCK must be at least 2", report["errors"][0])

    def test_doctor_refuses_a_node_table_the_launch_defaults_leave_without_btree(self):
        # One slot: no AX_BTREE default, and the resolution hook refuses the launch.
        table = {"AX_BTREE_NODES_BY_BATCH": "2:32,3:16"}
        report = self.report(self.TREE_ARGV + ["--max-running-requests", "1"], table)
        self.assertEqual(report["status"], "unsupported", report)
        self.assertRegex(" ".join(report["errors"]), "did not turn AX_BTREE on")
        # Four slots on SM120 with the replay settings: the defaults write AX_BTREE=4 and the table is taken.
        replay = {"AX_SSM_POSITIONS": "8", "AX_CHAIN_WIDTH": "8", "AX_CHAIN_GRAPH_WIDTHS": "8"}
        report = self.report(self.TREE_ARGV + ["--max-running-requests", "4"], {**table, **replay})
        self.assertEqual((report["errors"], report["derived"]["env"]["AX_BTREE"]["value"]), ([], "4"), report)

    def test_deterministic_thor_uses_static_nodes_and_explains_explicit_overrides(self):
        name = "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM"
        replay = {"AX_SSM_POSITIONS": "8", "AX_CHAIN_WIDTH": "8", "AX_CHAIN_GRAPH_WIDTHS": "8"}
        argv = self.TREE_ARGV + ["--max-running-requests", "8", "--enable-deterministic-inference"]
        for extra in ([], ["--attention-backend", "triton"]):
            with self.subTest(extra=extra):
                report = self.report(argv + extra, replay, capability=(11, 0))
                self.assertEqual(report["errors"], [])
                self.assertEqual(report["derived"]["env"][name]["value"], "0")
                self.assertNotIn("AX_BTREE_NODES_BY_BATCH", report["derived"]["env"])
                self.assertIn("--chunked-prefill-size -1", doctor.render(report))
                settings = report["derived"]["args"]
                if extra:
                    self.assertNotIn("attention_backend", settings)
                else:
                    self.assertEqual(settings["attention_backend"]["value"], "triton")
                forced = self.report(argv + extra + ["--chunked-prefill-size", "-1"],
                                     {**replay, name: "1", "AX_BTREE_NODES_BY_BATCH": "2:32,5:16"}, capability=(11, 0))
                self.assertEqual(forced["errors"], [])
                self.assertNotIn(name, forced["derived"]["env"])
                self.assertIn(f"{name} explicitly enabled", doctor.render(forced))
                self.assertNotIn("AX_BTREE_NODES_BY_BATCH", forced["derived"]["env"])
                self.assertIn("AX_BTREE_NODES_BY_BATCH can change greedy outputs", doctor.render(forced))
                self.assertNotIn("splitting a prompt", doctor.render(forced))

    def test_doctor_distinguishes_prefill_budget_and_graph_size(self):
        argv = self.TREE_ARGV + ["--chunked-prefill-size", "-1", "--max-prefill-tokens", "4096"]
        launch = self.report(argv + ["--cuda-graph-bs-prefill", "32", "256", "512"], {}, capability=(11, 0))
        self.assertEqual(launch["unchecked_flags"], [])
        self.assertIn("4096 tokens per prefill batch", doctor.render(launch))
        self.assertIn("Largest requested prefill graph covers 512 tokens", doctor.render(launch))
        control = self.report(argv, {}, capability=(11, 0))
        self.assertNotIn("Largest requested prefill graph", doctor.render(control))
        self.assertNotIn("tokens per prefill batch", doctor.render(self.report(self.TREE_ARGV, {})))

    def test_doctor_recognizes_prefill_limit_and_token_units(self):
        for count, expected in (("4Ki", 4096), ("4.096k", 4096), ("1M", 1000000)):
            argv = self.TREE_ARGV + ["--prefill-max-requests", "1", "--max-prefill-tokens", count]
            report = self.report(argv, {}, capability=(11, 0))
            self.assertEqual(report["unchecked_flags"], [])
            self.assertIn(f"{expected} tokens per prefill batch", doctor.render(report))
            self.assertIn("Prefill request limit per batch is 1", doctor.render(report))
        for limit in ("-1", "0"):
            invalid = self.report(self.TREE_ARGV + ["--prefill-max-requests", limit], {})
            self.assertIn("--prefill-max-requests must be positive", " ".join(invalid["errors"]))

    def test_doctor_records_requested_page_size_separately_from_the_prefill_budget(self):
        report = self.report(self.TREE_ARGV + ["--page-size", "64", "--chunked-prefill-size", "1024"], {},
                             capability=(11, 0))
        self.assertEqual(report["unchecked_flags"], [])
        self.assertIn("Requested 64 tokens per KV page", doctor.render(report))
        self.assertNotIn("tokens per prefill batch", doctor.render(report))
        invalid = self.report(self.TREE_ARGV + ["--page-size", "0"], {})
        self.assertIn("--page-size must be positive", invalid["errors"])

    def test_doctor_reports_the_node_table_default(self):
        # SM120, eight slots: the launch defaults write the table, unless the decode graph list would
        # give three requests the graph of a larger batch. A Jetson Thor gets its own table, without Triton attention.
        replay = {"AX_SSM_POSITIONS": "8", "AX_CHAIN_WIDTH": "8", "AX_CHAIN_GRAPH_WIDTHS": "8"}
        argv = self.TREE_ARGV + ["--max-running-requests", "8"]
        report = self.report(argv, replay, capability=(12, 0))
        self.assertEqual((report["errors"], report["derived"]["env"]["AX_BTREE_NODES_BY_BATCH"]["value"]),
                         ([], "2:32,4:16"), report)
        self.assertFalse(report["gdn_chain_replay"]["requested"])
        self.assertTrue(report["gdn_chain_replay"]["automatic"])
        self.assertIn("GDN chain replay: eligible (selected automatically)", doctor.render(report))
        self.assertNotIn("(set AX_GDN_CHAIN_REPLAY=1)", doctor.render(report))
        self.assertIn("AX_BTREE_NODES_BY_BATCH", report["experimental_features"])
        self.assertEqual(doctor.parse(argv + ["--cuda-graph-bs-decode", "1", "8"]).cuda_graph_bs_decode, [1, 8])
        self.assertIsNone(doctor.parse(argv).cuda_graph_bs_decode)
        # The list ends at the first token that is not a number: a model path after it is not a size.
        late = doctor.parse(["--cuda-graph-bs-decode", "1", "8", "target", "--max-running-requests", "8"])
        self.assertEqual((late.cuda_graph_bs_decode, late.max_running_requests, late.unchecked, late.model_path),
                         ([1, 8], 8, ["target"], None))
        between = doctor.parse(["target", "--cuda-graph-bs-decode", "2", "--max-running-requests", "8"])
        self.assertEqual((between.cuda_graph_bs_decode, between.max_running_requests, between.model_path),
                         ([2], 8, "target"))
        for extra, environ in ((["--cuda-graph-bs-decode", "1", "8"], replay),
                               ([], {**replay, "AX_BTREE_NODES_BY_BATCH": "0"})):
            with self.subTest(extra=extra, environ=environ):
                report = self.report(argv + extra, environ, capability=(12, 0))
                self.assertEqual(report["errors"], [], report)
                self.assertNotIn("AX_BTREE_NODES_BY_BATCH", report["derived"]["env"])
                self.assertNotIn("AX_BTREE_NODES_BY_BATCH", report["experimental_features"])
        kept = self.report(argv + ["--cuda-graph-bs-decode", "1", "2", "3", "4", "8"], replay, capability=(12, 0))
        self.assertEqual(kept["derived"]["env"]["AX_BTREE_NODES_BY_BATCH"]["value"], "2:32,4:16")
        thor = self.report(argv, replay, capability=(11, 0))
        self.assertEqual((thor["errors"], thor["derived"]["env"]["AX_BTREE"]["value"]), ([], "8"), thor)
        self.assertEqual(thor["derived"]["env"]["AX_BTREE_NODES_BY_BATCH"]["value"], "2:32,5:16")
        self.assertNotIn("attention_backend", thor["derived"]["args"])

    def test_a_tree_launch_is_supported_without_an_exact_output_claim(self):
        report = self.report(self.TREE_ARGV)
        self.assertEqual((report["status"], report["errors"], report["route"]), ("supported", [], "tree"))
        self.assertEqual(report["derived"]["env"]["AX_GDN_LAYERS"]["value"], "48")
        self.assertEqual(report["quality"]["exact_output"]["status"], EXPERIMENTAL)
        self.assertFalse(report["quality"]["claims_exact_output"])
        chain = self.report(self.CHAIN_ARGV, CHAIN)
        self.assertEqual((chain["status"], chain["errors"], chain["route"]), ("supported", [], "chain"))
        self.assertEqual(chain["quality"]["exact_output"]["status"], EXACT_MEASURED)
        self.assertTrue(chain["quality"]["claims_exact_output"])
        refused = self.report(self.TREE_ARGV, VERIFIED)
        self.assertEqual(refused["status"], "unsupported")
        self.assertIn("Use the chain route", refused["errors"][0])
        self.assertEqual(report["target"]["qualified_as"], "qwen3.8-27b-nvfp4")
        self.assertTrue(report["gdn_chain_replay"]["eligible"])
        self.assertFalse(report["gdn_chain_replay"]["automatic"])
        self.assertIn("(set AX_GDN_CHAIN_REPLAY=1)", doctor.render(report))
        json.dumps(report)

    def test_verified_on_an_unmeasured_gpu_is_unsupported(self):
        report = self.report(self.TREE_ARGV, VERIFIED, capability=B200)
        self.assertEqual(report["status"], "unsupported")
        self.assertEqual(len(report["errors"]), 1)
        self.assertIn("SM100", report["errors"][0])
        self.assertEqual(report["quality"]["exact_output"]["status"], UNSUPPORTED)

    def test_doctor_lists_the_thor_search_and_index_experiments(self):
        replay = {"AX_SSM_POSITIONS": "8", "AX_CHAIN_WIDTH": "8", "AX_CHAIN_GRAPH_WIDTHS": "8"}
        result = self.report(self.TREE_ARGV + ["--max-running-requests", "4"],
                             {**replay, "AX_BTREE_FUSED_BUILD": "1"}, capability=(11, 0))
        self.assertFalse(result["errors"])
        self.assertIn("AX_BTREE_FUSED_BUILD=1", result["experimental_features"])
        qwen4 = {"model_type": "qwen4_moe", "text_config": {"num_experts": 256},
                 "quantization_config": QWEN38_27B_NVFP4["quantization_config"]}
        result = self.report(["target", "--speculative-algorithm", "DFLASH",
                              "--speculative-draft-model-path", "draft", "--disable-radix-cache"],
                             {"AX_QSA_SHORT_CONTEXT": "1"}, capability=(11, 0), target=qwen4)
        self.assertFalse(result["errors"])
        self.assertIn("AX_QSA_SHORT_CONTEXT=1", result["experimental_features"])
        self.assertFalse(result["quality"]["claims_exact_output"])

    def test_experimental_features_and_untested_sglang_are_flagged(self):
        adaptive = self.report(self.TREE_ARGV + ["--max-running-requests", "8"],
                               {"AX_POLICY_MODE": "adaptive", "AX_CHAIN_GRAPH_WIDTHS": "16 8"})
        self.assertEqual((adaptive["status"], adaptive["policy_mode"]), ("experimental", "adaptive"))
        self.assertEqual(adaptive["experimental_features"], ["AX_POLICY_MODE=adaptive"])
        table = self.report(self.TREE_ARGV + ["--max-running-requests", "8"],
                            {"AX_CHAIN_WIDTH_BY_BATCH": "1:16,5:8", "AX_CHAIN_GRAPH_WIDTHS": "16 8"})
        self.assertEqual((table["status"], table["errors"]), ("experimental", []))
        self.assertEqual(table["experimental_features"], ["AX_CHAIN_WIDTH_BY_BATCH"])
        single = self.report(self.TREE_ARGV, {"AX_CHAIN_WIDTH_BY_BATCH": "1:16,5:8", "AX_CHAIN_GRAPH_WIDTHS": "16 8"})
        self.assertTrue(any("no effect with one running request" in note for note in single["derived"]["notes"]), single)
        untested = self.report(self.TREE_ARGV, sglang="0.6.0")
        self.assertEqual(untested["status"], "unsupported")
        self.assertIn("AX_ALLOW_UNTESTED_SGLANG=1", untested["errors"][0])
        allowed = self.report(self.TREE_ARGV, {"AX_ALLOW_UNTESTED_SGLANG": "1"}, sglang="0.6.0")
        self.assertEqual((allowed["status"], allowed["errors"]), ("experimental", []))
        self.assertEqual(self.report(self.TREE_ARGV, sglang=None)["status"], "experimental")
        self.assertEqual(self.report(self.TREE_ARGV, capability=None)["status"], "experimental")

    def test_decode_graph_rules_match_the_plugin(self):
        from ax_engine_sglang.config import server_args_error
        environ = {"AX_CHAIN_WIDTH_BY_BATCH": "1:16,4:8", "AX_CHAIN_GRAPH_WIDTHS": "16 8"}
        config = PluginConfig.from_env(environ)
        for options in ({"disable_decode_cuda_graph": True}, {"disable_cuda_graph": True},
                        {"cuda_graph_backend_decode": "disabled"}, {"disaggregation_mode": "prefill"},
                        {"cuda_graph_config": {"decode": {"backend": "disabled"}},
                         "cuda_graph_backend_decode": "full"},
                        {"cuda_graph_config": SimpleNamespace(decode=SimpleNamespace(backend="disabled"))}):
            with self.subTest(options=options):
                launch = SimpleNamespace(speculative_num_draft_tokens=16, **options)
                self.assertIn("needs decode CUDA graphs", server_args_error(config, launch))
        for options in ({}, {"disable_decode_cuda_graph": True, "cuda_graph_backend_decode": "full"},
                        {"disable_cuda_graph": True, "cuda_graph_config": {"decode": {"backend": "full"}}},
                        {"disaggregation_mode": "prefill", "cuda_graph_backend_decode": "full"},
                        {"disable_decode_cuda_graph": True,
                         "cuda_graph_config": SimpleNamespace(decode=SimpleNamespace(backend="full"))}):
            with self.subTest(options=options):
                launch = SimpleNamespace(speculative_num_draft_tokens=16, **options)
                self.assertIsNone(server_args_error(config, launch))

        argv = self.TREE_ARGV + ["--max-running-requests", "8"]
        for extra in (["--disable-decode-cuda-graph"], ["--disable-cuda-graph"],
                      ["--cuda-graph-backend-decode", "disabled"]):
            with self.subTest(extra=extra):
                report = self.report(argv + extra, environ)
                self.assertEqual(report["status"], "unsupported", report)
                self.assertIn("AX_CHAIN_WIDTH_BY_BATCH needs decode CUDA graphs", report["errors"][0])
                self.assertEqual(report["unchecked_flags"], [])
        for extra in (["--disable-decode-cuda-graph", "--cuda-graph-backend-decode", "full"],
                      ["--disable-cuda-graph", "--cuda-graph-config", '{"decode":{"backend":"full"}}']):
            with self.subTest(extra=extra):
                report = self.report(argv + extra, environ)
                self.assertEqual((report["errors"], report["unchecked_flags"]), ([], []), report)

        private = self.report(argv + ["--disable-decode-cuda-graph"], {
            "AX_CHAIN_WIDTH": "8", "AX_CHAIN_GRAPH_WIDTHS": "8", "AX_CHAIN_ATTN": "trtllm_mha",
        })
        self.assertIn("AX_CHAIN_ATTN needs decode CUDA graphs", private["errors"][0])

        adaptive_env = {"AX_SSM_POSITIONS": "8", "AX_CHAIN_WIDTH": "8", "AX_CHAIN_GRAPH_WIDTHS": "8",
                        "AX_BTREE_NODES_BY_BATCH": "adaptive"}
        adaptive = PluginConfig.from_env({
            "AX_LATTICE": "1", "FC1_TREE64": "1", "FC1_BRANCH_PILOT": "1", "FC1_TREE_N": "32",
            "FC1_FUSED": "1", "AX_BTREE": "8", "AX_CHAIN_WIDTH": "8", "AX_CHAIN_GRAPH_WIDTHS": "8",
            "AX_BTREE_NODES_BY_BATCH": "adaptive",
        })
        launch = SimpleNamespace(speculative_num_draft_tokens=16, disable_decode_cuda_graph=True)
        self.assertIn("AX_BTREE_NODES_BY_BATCH=adaptive needs decode CUDA graphs",
                      server_args_error(adaptive, launch))
        static = PluginConfig.from_env({
            "AX_LATTICE": "1", "FC1_TREE64": "1", "FC1_BRANCH_PILOT": "1", "FC1_TREE_N": "32",
            "FC1_FUSED": "1", "AX_BTREE": "8", "AX_CHAIN_WIDTH": "8",
        })
        launch.cuda_graph_bs_decode = [2, 4]
        self.assertIsNone(server_args_error(static, launch))
        report = self.report(argv + ["--disable-decode-cuda-graph"], adaptive_env)
        self.assertIn("AX_BTREE_NODES_BY_BATCH=adaptive needs decode CUDA graphs", report["errors"][0])

        report = self.report(argv + ["--cuda-graph-bs-decode", "1"], adaptive_env)
        self.assertIn("needs a decode graph size between 2 and AX_BTREE=8", report["errors"][0])
        for extra in (["--cuda-graph-bs-decode", "1", "2", "4"],
                      ["--cuda-graph-bs-decode", "1", "2", "4", "--cuda-graph-max-bs-decode", "1"],
                      ["--cuda-graph-bs-decode", "1", "16"]):
            with self.subTest(extra=extra):
                report = self.report(argv + extra, adaptive_env)
                self.assertEqual(report["errors"], [], report)
        for sizes in (["2", "4"], ["16"]):
            with self.subTest(sizes=sizes):
                report = self.report(argv + ["--cuda-graph-bs-decode", *sizes], adaptive_env)
                self.assertIn("AX_BTREE needs batch size 1", report["errors"][0])
        report = self.report(argv + ["--cuda-graph-config", '{"decode":{"bs":[]}}'], adaptive_env)
        self.assertIn("AX_BTREE needs batch size 1", report["errors"][0])
        manual = {"AX_AUTO_DEFAULTS": "0", "AX_LATTICE": "1", "FC1_TREE64": "1",
                  "FC1_BRANCH_PILOT": "1", "FC1_TREE_N": "32", "FC1_FUSED": "1", "AX_BTREE": "8",
                  "AX_CHAIN_WIDTH": "8", "AX_CHAIN_GRAPH_WIDTHS": "8", "AX_BTREE_NODES_BY_BATCH": "adaptive"}
        report = self.report(self.TREE_ARGV + ["--cuda-graph-bs-decode", "1", "2"], manual)
        self.assertEqual(report["errors"], [], report)   # native DFlash defaults an omitted request limit to 48
        report = self.report(argv + ["--enable-pdmux"], adaptive_env)
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["unchecked_flags"], ["--enable-pdmux"])

        for extra in (["--cuda-graph-backend-decode", "bogus"], ["--cuda-graph-config", "[]"]):
            with self.subTest(extra=extra), contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit) as stopped:
                doctor.parse(argv + extra)
            self.assertEqual(stopped.exception.code, 2)

    def test_replay_eligibility_names_the_missing_requirement(self):
        argv = ["target", "--speculative-algorithm", "DFLASH", "--speculative-draft-model-path", "draft",
                "--speculative-num-draft-tokens"]
        missing = self.report(argv + ["12"], {"AX_GDN_CHAIN_REPLAY": "1"})
        self.assertEqual(missing["status"], "unsupported")
        self.assertIn("--speculative-num-draft-tokens 8", missing["errors"][0])
        for radix in ([], ["--disable-radix-cache"]):      # with or without the radix cache
            ready = self.report(argv + ["8"] + radix, {"AX_GDN_CHAIN_REPLAY": "1"})
            self.assertEqual((ready["status"], ready["gdn_chain_replay"]["eligible"]), ("experimental", True))
            self.assertTrue(ready["gdn_chain_replay"]["requested"])
            self.assertFalse(ready["gdn_chain_replay"]["automatic"])
            self.assertNotIn("(set AX_GDN_CHAIN_REPLAY=1)", doctor.render(ready))

    def test_b12x_down128_is_experimental_on_a_qualified_replay_launch(self):
        argv = ["target", "--speculative-algorithm", "DFLASH", "--speculative-draft-model-path", "draft",
                "--speculative-num-draft-tokens", "8", "--disable-radix-cache"]
        report = self.report(argv, {"AX_GDN_CHAIN_REPLAY": "1", "AX_NVFP4_B12X_DOWN128": "1"})
        self.assertEqual(report["status"], "experimental")
        self.assertEqual(report["experimental_features"], ["AX_GDN_CHAIN_REPLAY=1", "AX_NVFP4_B12X_DOWN128=1"])
        self.assertEqual(report["derived"]["args"]["fp4_gemm_runner_backend"]["value"], "flashinfer_cutedsl")

    def test_invalid_settings_are_reported_once(self):
        report = self.report(self.TREE_ARGV, {"AX_POLICY_MODE": "adaptive", "AX_CHAIN_GRAPH_WIDTHS": "16"})
        self.assertEqual(report["status"], "unsupported")
        self.assertEqual(len(report["errors"]), 1)
        self.assertIn("at least two widths", report["errors"][0])
        both = self.report(self.TREE_ARGV + ["--speculative-adaptive"],
                           {"AX_POLICY_MODE": "adaptive", "AX_CHAIN_GRAPH_WIDTHS": "16 8"})
        self.assertIn("--speculative-adaptive", both["errors"][0])

    def test_settings_refused_when_the_plugin_loads_are_refused_here(self):
        # The plugin validates before SGLang resolves --speculative-num-draft-tokens (block 24 until then).
        argv = ["target", "--speculative-algorithm", TREE, "--speculative-draft-model-path", "draft",
                "--speculative-num-draft-tokens", "32"]
        report = self.report(argv, {"AX_CHAIN_WIDTH": "32"})
        self.assertEqual(report["status"], "unsupported")
        self.assertIn("chain width 32 outside 2..24", report["errors"][0])
        explicit = self.report(argv, {"AX_CHAIN_WIDTH": "32", "FC1_DRAFT_BLOCK": "32"})
        self.assertEqual((explicit["status"], explicit["errors"]), ("supported", []))

    def test_adaptive_launch_rules_match_the_plugin(self):
        environ = {"AX_POLICY_MODE": "adaptive", "AX_CHAIN_GRAPH_WIDTHS": "16 8", "AX_ALLOW_UNTESTED_SGLANG": "1"}
        head = ["target", "--speculative-algorithm", TREE, "--speculative-draft-model-path", "draft"]
        block16 = ["--speculative-num-draft-tokens", "16"]
        # SGLang 0.5.22 derives no FC1_DRAFT_BLOCK: the worker drafts --speculative-num-draft-tokens.
        for argv, version, message in ((head + block16 + ["--speculative-adaptive"], "0.5.23", "--speculative-adaptive"),
                                       (head + block16 + ["--tp-size", "2"], "0.5.23", "one GPU"),
                                       (head + ["--speculative-num-draft-tokens", "8"], "0.5.22",
                                        "exceeds the draft block 8")):
            with self.subTest(message=message):
                report = self.report(argv, environ, sglang=version)
                self.assertEqual(report["status"], "unsupported")
                self.assertIn(message, report["errors"][0])
        self.assertEqual(self.report(head + block16, environ, sglang="0.5.22")["errors"], [])

    def test_server_argument_rules(self):
        from ax_engine_sglang.config import server_args_error
        adaptive = PluginConfig.from_env({"AX_POLICY_MODE": "adaptive", "AX_CHAIN_GRAPH_WIDTHS": "16 8"})
        tree64 = PluginConfig.from_env({"AX_POLICY_MODE": "adaptive", "AX_CHAIN_GRAPH_WIDTHS": "16 8",
                                        "FC1_TREE64": "1", "FC1_DRAFT_BLOCK": "16"})
        self.assertIsNone(server_args_error(adaptive, SimpleNamespace(speculative_num_draft_tokens=16)))
        self.assertIsNone(server_args_error(adaptive, SimpleNamespace(tp_size=None)))
        self.assertIn("draft block 8", server_args_error(adaptive, SimpleNamespace(speculative_num_draft_tokens=8)))
        # With FC1_TREE64=1 the plugin replaces the flag with the tree size; the block is FC1_DRAFT_BLOCK.
        self.assertIsNone(server_args_error(tree64, SimpleNamespace(speculative_num_draft_tokens=8)))
        self.assertIn("one GPU", server_args_error(adaptive, SimpleNamespace(pp_size=2)))
        self.assertIsNone(server_args_error(PluginConfig.from_env({}), SimpleNamespace(tp_size=2)))

    def test_the_ssm_cap_serves_the_radix_cache_with_the_fused_tree_only(self):
        environ = {"AX_SSM_POSITIONS": "8", "AX_CHAIN_WIDTH": "8"}
        self.assertEqual(self.report(self.TREE_ARGV, environ)["errors"], [])    # fc1_fused.track_checkpoint
        recurrent = {**environ, "FC1_FUSED": "0", "AX_GDN_RECURRENT_VERIFY": "1"}
        self.assertEqual(self.report(self.TREE_ARGV, recurrent)["errors"],
                         ["AX_SSM_POSITIONS without FC1_FUSED=1 requires --disable-radix-cache"])
        self.assertEqual(self.report(self.TREE_ARGV + ["--disable-radix-cache"], recurrent)["errors"], [])
        ranks = self.report(self.TREE_ARGV + ["--tp-size", "2"], environ)       # validated on one rank
        # The fused tree refuses TP before the radix-cache rule suggests a fix that cannot help.
        self.assertIn("FC1_FUSED=1 (the fused tree) supports TP1 and PP1", ranks["errors"][0])

    def test_the_ssm_cap_sees_the_radix_cache_the_launcher_turns_off(self):
        environ = {"AX_NVFP4_VERIFY_PARITY": "1", "AX_SSM_POSITIONS": "8", "AX_CHAIN_WIDTH": "8"}
        report = self.report(self.TREE_ARGV, environ)
        self.assertEqual(report["errors"], [])
        self.assertTrue(report["derived"]["args"]["disable_radix_cache"]["value"])

    def test_backend_flags_reach_the_launch_rules(self):
        report = self.report(self.TREE_ARGV + ["--attention-backend", "triton"], {"AX_NVFP4_VERIFY_PARITY": "1"})
        self.assertEqual(report["status"], "unsupported")
        self.assertIn("--attention-backend flashinfer, got triton", report["errors"][0])

    def test_flags_outside_the_rules_are_named(self):
        report = self.report(self.TREE_ARGV + ["--port", "30001"])
        self.assertEqual((report["status"], report["unchecked_flags"]), ("supported", ["--port", "30001"]))
        self.assertIn("not checked (flags outside the launch rules): --port 30001", doctor.render(report))

    def test_the_model_comes_first_as_with_serve(self):
        late = self.report(["--port", "30001", "target", "--speculative-algorithm", TREE])
        self.assertIn("no target model", late["errors"][0])     # 30001 is --port's value, not the model
        self.assertEqual(late["unchecked_flags"], ["--port", "30001", "target"])
        named = self.report(["--port", "30001", "--model-path", "target", *self.TREE_ARGV[1:]])
        self.assertEqual((named["status"], named["target"]["path"]), ("supported", "target"))

    def test_every_server_argument_the_rules_read_is_a_flag(self):
        import re
        read = set(ATTENTION_FLAGS)   # read through a loop in tree_attention_sm110
        for name in ("defaults.py", "config.py"):
            source = (Path(__file__).resolve().parents[1] / "ax_engine_sglang" / name).read_text()
            read |= set(re.findall(r'getattr\((?:args|server_args), "([a-z_0-9]+)"', source))
        read -= {"_ax_defaults_resolved", "_ax_attention_choice", "_ax_qwen4_dflash_target",
                 "_ax_qwen4_prefill_check"}
        self.assertEqual(read - {field for _, field, _, _ in doctor.SERVER_FLAGS}, set())

    def test_replay_rules_see_the_parallelism_flags(self):
        argv = ["target", "--speculative-algorithm", "DFLASH", "--speculative-draft-model-path", "draft",
                "--speculative-num-draft-tokens", "8", "--disable-radix-cache"]
        self.assertTrue(self.report(argv)["gdn_chain_replay"]["eligible"])
        for extra in (["--tp-size", "2"], ["--speculative-eagle-topk", "2"], ["--enable-page-major-kv-layout"]):
            with self.subTest(extra=extra):
                self.assertFalse(self.report(argv + extra)["gdn_chain_replay"]["eligible"])

    def test_only_the_verified_profile_claims_exact_output(self):
        cases = (
            (self.TREE_ARGV, {"AX_QUALITY_PROFILE": "fast"}, "supported", False),
            (self.TREE_ARGV, {}, "supported", False),
            (self.CHAIN_ARGV, CHAIN, "supported", True),
            (self.TREE_ARGV, VERIFIED, "unsupported", False),
        )
        for argv, environ, status, claimed in cases:
            with self.subTest(environ=environ, status=status):
                report = self.report(argv, environ)
                self.assertEqual(report["status"], status)
                self.assertEqual(report["quality"]["claims_exact_output"], claimed)
                self.assertEqual("not claimed" in doctor.render(report), not claimed)
        fast = self.report(self.TREE_ARGV, {"AX_QUALITY_PROFILE": "fast"})
        self.assertIn("fast profile: this launch makes no exact-output claim", fast["derived"]["notes"])

    def test_a_malformed_capability_is_a_usage_error(self):
        for value in ("x", "12"):
            with self.subTest(value=value), contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit) as stopped:
                doctor.parse(["target", "--sm", value])
            self.assertEqual(stopped.exception.code, 2)
        self.assertEqual(doctor.parse(["target", "--sm", "12.0"]).sm, (12, 0))

    def test_cuda_graph_batch_sizes_must_be_non_empty_and_positive(self):
        for flag in ("--cuda-graph-bs-decode", "--cuda-graph-bs-prefill"):
            for argv in ([flag + "=-1"], [flag + "=0"], [flag], [flag, "0"], [flag, "-1"],
                         [flag, "²"], [flag, "9" * 5000]):
                with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()), \
                        self.assertRaises(SystemExit) as stopped:
                    doctor.parse(["target", *argv])
                self.assertEqual(stopped.exception.code, 2)
            self.assertEqual(doctor.parse(["target", flag, "1", "8"]).model_path, "target")
            self.assertEqual(doctor.parse(["target", flag + "=8"]).model_path, "target")

    def test_sglang_0_5_22_derives_nothing(self):
        report = self.report(self.TREE_ARGV, {**VERIFIED, "AX_ALLOW_UNTESTED_SGLANG": "1"}, sglang="0.5.22")
        self.assertEqual(report["status"], "unsupported")
        self.assertIn("needs the launch defaults", report["errors"][0])
        plain = self.report(self.TREE_ARGV, {"AX_ALLOW_UNTESTED_SGLANG": "1"}, sglang="0.5.22")
        self.assertEqual((plain["errors"], plain["derived"]["env"]), ([], {}))

    def test_a_launch_needs_a_target(self):
        report = self.report(["--speculative-algorithm", TREE, "--speculative-num-draft-tokens", "16"])
        self.assertEqual(report["status"], "unsupported")
        self.assertIn("no target model", report["errors"][0])

    def test_explicit_humming_requires_an_importable_package(self):
        argv = ["target", "--speculative-algorithm", "DFLASH", "--speculative-draft-model-path", "draft",
                "--speculative-num-draft-tokens", "8"]
        with patch("importlib.util.find_spec", return_value=None):
            report = self.report(argv, {"AX_NVFP4_HUMMING": "1", "AX_AUTO_DEFAULTS": "0"},
                                 capability=(9, 0), sglang=SGLANG_RELEASE)
        self.assertEqual(report["status"], "unsupported")
        self.assertIn("requires humming-kernels", " ".join(report["errors"]))

    def test_non_object_model_configs_are_unreadable(self):
        for target in ([], "nope", ["Qwen"], 3):
            with self.subTest(target=target):
                report = self.report(self.TREE_ARGV, target=target)
                self.assertFalse(report["target"]["readable"])
                self.assertIn("could not read config.json of target", report["warnings"])
        options = doctor.parse(self.TREE_ARGV)
        files = {("target", "config.json"): QWEN38_27B_NVFP4, ("draft", "config.json"): "bad"}
        report = doctor.diagnose(options, {}, load=lambda path, name, revision=None: files.get((path, name)),
                                 capability=RTX, sglang=SGLANG_RELEASE)
        self.assertIsNone(report["drafter"]["kind"])
        self.assertEqual(report["status"], "unsupported")

    def test_invalid_architectures_are_rejected_without_crashing(self):
        for architectures in ("Qwen3_5ForConditionalGeneration", [1], [None],
                              ["Qwen3_5ForConditionalGeneration", 1]):
            with self.subTest(architectures=architectures):
                target = {**QWEN38_27B_NVFP4, "architectures": architectures}
                report = self.report(["target"], target=target)
                self.assertEqual(report["status"], "unsupported")
                self.assertIsNone(report["target"]["qualified_as"])
                self.assertIn("architectures", " ".join(report["errors"]))
        options = doctor.parse(self.TREE_ARGV)
        files = {("target", "config.json"): QWEN38_27B_NVFP4,
                 ("draft", "config.json"): {**DFLASH2, "architectures": [1]}}
        report = doctor.diagnose(options, {}, load=lambda path, name, revision=None: files.get((path, name)),
                                 capability=RTX, sglang=SGLANG_RELEASE)
        self.assertEqual(report["status"], "unsupported")
        self.assertIsNone(report["drafter"]["kind"])
        self.assertIn("invalid architectures", " ".join(report["errors"]))

    def test_invalid_nested_target_configs_are_rejected_without_crashing(self):
        cases = (
            {"text_config": "x"},
            {"text_config": {"layer_types": ["linear_attention"], "linear_num_value_heads": "nope"}},
            {"text_config": {"layer_types": ["linear_attention"], "linear_num_value_heads": []}},
            {"text_config": {"layer_types": "linear_attention", "linear_num_value_heads": 48}},
            {"text_config": {"layer_types": 5, "linear_num_value_heads": 48}},
            {"text_config": {"layer_types": True, "linear_num_value_heads": 48}},
        )
        for nested in cases:
            with self.subTest(nested=nested):
                target = {**QWEN38_27B_NVFP4, **nested}
                report = self.report(["target"], target=target)
                self.assertEqual(report["status"], "unsupported")
                self.assertIsNone(report["target"]["qualified_as"])
                self.assertIn("invalid target config.json", " ".join(report["errors"]))
                self.assertIn("text_config", " ".join(report["errors"]))

    def test_invalid_quantization_configs_are_rejected_without_crashing(self):
        cases = (
            ({**QWEN38_27B_NVFP4, "quantization_config": "x"}, None),
            ({**QWEN38_27B, "text_config": {**QWEN38_27B["text_config"], "quantization_config": []}}, None),
            (QWEN38_27B_NVFP4, {"quantization": "x"}),
            (QWEN38_27B_NVFP4, {"quantization": []}),
        )
        for target, quant in cases:
            with self.subTest(target=target, quant=quant):
                files = {("target", "config.json"): target, ("target", "hf_quant_config.json"): quant}
                report = doctor.diagnose(doctor.parse(["target"]), {},
                                         load=lambda path, name, revision=None: files.get((path, name)),
                                         capability=RTX, sglang=SGLANG_RELEASE)
                self.assertEqual(report["status"], "unsupported")
                self.assertIn("quantization", " ".join(report["errors"]))

    def test_an_unreadable_target_is_reported(self):
        report = self.report(["missing", "--speculative-algorithm", TREE, "--speculative-num-draft-tokens", "16"])
        self.assertEqual(report["status"], "unsupported")
        self.assertIn("could not read config.json of missing", report["warnings"])

    def test_cli_prints_json_and_fails_on_unsupported(self):
        report = self.report(self.TREE_ARGV, VERIFIED, capability=B200)
        output = io.StringIO()
        with patch.object(doctor, "diagnose", return_value=report), contextlib.redirect_stdout(output), \
                patch.object(sys, "argv", ["ax-engine-sglang", "doctor", "target", "--sm", "10.0", "--json"]), \
                self.assertRaises(SystemExit) as stopped:
            cli.main()
        self.assertEqual(stopped.exception.code, 1)
        self.assertEqual(json.loads(output.getvalue())["status"], "unsupported")

    def test_release_pinned_features_stay_unsupported_on_an_allowed_untested_runtime(self):
        argv = ["target", "--speculative-algorithm", "DFLASH", "--speculative-draft-model-path", "draft",
                "--speculative-num-draft-tokens", "8"]
        cases = (
            ({"AX_NVFP4_HUMMING": "1", "AX_AUTO_DEFAULTS": "0"}, (9, 0)),
            ({"AX_NVFP4_B12X_DOWN128": "1", "AX_GDN_CHAIN_REPLAY": "1", "AX_AUTO_DEFAULTS": "0"}, RTX),
            ({"AX_GDN_CHAIN_REPLAY": "1", "AX_AUTO_DEFAULTS": "0"}, RTX),
            ({"AX_MINIMAX_ATTN_W8A16": "1", "AX_AUTO_DEFAULTS": "0"}, RTX),
        )
        for environ, capability in cases:
            with self.subTest(environ=environ), patch("importlib.util.find_spec", return_value=object()):
                report = self.report(argv, {**environ, "AX_ALLOW_UNTESTED_SGLANG": "1"},
                                     capability=capability, sglang="0.5.23")
                self.assertEqual(report["status"], "unsupported")
                self.assertTrue(any("requires SGLang 1.0.1" in error for error in report["errors"]), report)

    def test_untested_runtime_versions_are_warnings_with_a_repair_command(self):
        versions = {"torch": "2.15.0", "cuda": "13.2", "flashinfer": "0.7.4"}
        options = doctor.parse(self.TREE_ARGV)
        files = {("target", "config.json"): QWEN38_27B_NVFP4, ("draft", "config.json"): DFLASH2}
        load = lambda path, name, revision: files.get((path, name))
        report = doctor.diagnose(options, {}, load=load, capability=RTX, sglang=SGLANG_RELEASE,
                                 runtime_versions=versions)
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["status"], "experimental")
        self.assertIn("PyTorch CUDA build should be 13.4, found 13.2", report["warnings"][1])
        self.assertEqual(len(report["warnings"]), 3)
        for issue in report["warnings"]:
            self.assertIn("'torch==2.15.0+cu134' 'flashinfer_python[cu13]==0.7.7'", issue)
        report = doctor.diagnose(options, {}, load=load, capability=RTX, sglang=SGLANG_RELEASE,
                                 runtime_versions={"torch": "2.15.0+cu134", "cuda": "13.4", "flashinfer": "0.7.7"})
        self.assertEqual(report["warnings"], [])

    def test_reads_cuda_build_without_importing_torch(self):
        distribution = SimpleNamespace(
            version="2.15.0",
            locate_file=lambda _: SimpleNamespace(read_text=lambda: 'cuda: Optional[str] = "13.2"'),
        )
        with patch.dict(sys.modules, {"torch": None}), \
                patch.object(doctor.metadata, "distribution", return_value=distribution), \
                patch.object(doctor.metadata, "version", return_value="0.7.7"):
            self.assertEqual(doctor._runtime_versions(), {"torch": "2.15.0", "cuda": "13.2", "flashinfer": "0.7.7"})
            distribution.version = "2.15.0+cu134"
            self.assertEqual(doctor._runtime_versions()["cuda"], "13.4")

    def test_day0_doctor_skips_runtime_version_probe(self):
        with patch.object(doctor, "_sglang_version", return_value=QWEN4_DAY0_SGLANG), \
                patch.object(doctor, "_runtime_versions") as versions, \
                patch.object(doctor, "read_json", return_value=None), contextlib.redirect_stdout(io.StringIO()):
            doctor.main(["--sm", "11.0"])
        versions.assert_not_called()

    def test_text_report_lists_the_refusal(self):
        text = doctor.render(self.report(self.TREE_ARGV, VERIFIED, capability=B200))
        self.assertIn("status: unsupported", text)
        self.assertIn("GPU: SM100", text)
        self.assertIn("error: ax-engine-sglang: AX_QUALITY_PROFILE=verified refused", text)


if __name__ == "__main__":
    unittest.main()
