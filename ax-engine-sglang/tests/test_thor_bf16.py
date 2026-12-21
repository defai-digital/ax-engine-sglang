"""Offline checks for the SM110 deterministic BF16 matmul override."""
import hashlib
import inspect
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ax_engine_sglang import ax_thor_bf16 as mm, doctor
from ax_engine_sglang.compat import QWEN4_DAY0_SGLANG, check_sglang, installation
from ax_engine_sglang.config import PluginConfig, startup_config
from ax_engine_sglang.defaults import LaunchConfigError, plan, resolve


FLAG = mm.FEATURE
ENV = {FLAG: "1", "AX_ALLOW_UNTESTED_SGLANG": "1"}
TARGET = {"model_type": "qwen4_moe", "text_config": {"num_experts": 256, "hidden_size": 2048,
                                                      "num_hidden_layers": 40},
          "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}}
DRAFT = {"architectures": ["DFlash2DraftModel"], "dflash_config": {"block_size": 8},
         "dtype": "bfloat16", "hidden_size": 2048}
ARGS = dict(speculative_algorithm="DFLASH", speculative_use_block_verification=True,
            enable_deterministic_inference=True, speculative_num_draft_tokens=8,
            speculative_draft_attention_backend="triton", max_running_requests=8)
TFLAG = mm.TENDEM_FEATURE
TENV = {TFLAG: "1", "AX_LATTICE": "1", "AX_TREE": "1", "AX_CHAIN_WIDTH": "8",
        "AX_CHAIN_GRAPH_WIDTHS": "8", "AX_CHAIN_DRAFT_WIDTHS": "8", "AX_SSM_POSITIONS": "8",
        "FC1_TREE_N": "32", "AX_BTREE_NODES_BY_BATCH": "0"}
TREE_TARGET = {"architectures": ["Qwen3_5ForConditionalGeneration"],
               "text_config": {"hidden_size": 5120, "num_hidden_layers": 64,
                               "linear_key_head_dim": 128, "linear_value_head_dim": 128,
                               "linear_num_value_heads": 48, "layer_types": ["linear_attention"] * 48 +
                               ["full_attention"] * 16},
               "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"}}
TENDEM = {**DRAFT, "hidden_size": 5120, "num_hidden_layers": 5, "quantization_config": {
    "quant_algo": "NVFP4", "producer": {"name": "ax-tendem nvfp4_drafter.py, axquant.nvfp4 RTN"}}}
TREE_ARGS = dict(speculative_algorithm="FC1_DFLASH_TREE", enable_deterministic_inference=True,
                 speculative_num_draft_tokens=16, max_running_requests=8, attention_backend="triton",
                 disable_radix_cache=True, page_size=64, chunked_prefill_size=1024)
PAIRING = {"schema": "tendem-pairing-v1", "serve": {"speculative_algorithm": "FC1_DFLASH_TREE",
                                                   "speculative_num_draft_tokens": 16, "tree_nodes": 32}}


class LaunchTests(unittest.TestCase):
    def test_tendem_needs_the_pinned_tree_build(self):
        self.assertFalse(PluginConfig.from_env({}).tendem_bf16_tiles)
        config, _ = startup_config(TENV, hooks_available=True)
        self.assertTrue(config.tendem_bf16_tiles)
        for version in ("1.0.0", QWEN4_DAY0_SGLANG, "1.0.0+local"):
            with patch.dict(sys.modules, {"sglang": SimpleNamespace(__version__=version)}):
                if version == "1.0.0":
                    self.assertEqual(check_sglang(config), version)
                else:
                    with self.assertRaisesRegex(RuntimeError, TFLAG):
                        check_sglang(config)
        for feature in (FLAG, "AX_DFLASH_MIXED_GREEDY", "AX_DFLASH_DRAFT_VOCAB", "AX_NVFP4_VERIFY_PARITY",
                        "AX_QWEN4_STABLE_HC", "AX_TREE_SAMPLING", "AX_BTREE_NATIVE", "AX_GDN_UNPACKED_DECODE"):
            with self.subTest(feature=feature), self.assertRaisesRegex(ValueError, TFLAG):
                PluginConfig.from_env({TFLAG: "1", feature: "1"})

    def test_tendem_requires_mixed_nvfp4_fixed_tree_and_replay(self):
        def select(target=TREE_TARGET, draft=TENDEM, env=TENV, pairing=None, **kw):
            args = SimpleNamespace(**{**TREE_ARGS, **kw})
            return plan(args, env, target, draft, capability=(11, 0), pairing=pairing)

        for slots in (4, 8):
            launch = select(max_running_requests=slots)
            self.assertIn(TFLAG, " ".join(launch.notes))
            self.assertEqual(launch.env["AX_BTREE"][0], str(slots))
            self.assertEqual(launch.env["AX_GDN_CHAIN_REPLAY"][0], "1")
            self.assertEqual(launch.env["SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM"][0], "0")
            self.assertEqual(launch.env["SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT"][0], "0")
        inferred = select(pairing=PAIRING, speculative_num_draft_tokens=None)
        self.assertEqual(inferred.args["speculative_num_draft_tokens"][0], 16)
        self.assertEqual(inferred.env["FC1_DRAFT_BLOCK"][0], "16")
        for wrong in ({"speculative_algorithm": "DFLASH"}, {"tree_nodes": 16}, {"speculative_num_draft_tokens": 8}):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(LaunchConfigError, "tendem.json"):
                select(pairing={**PAIRING, "serve": {**PAIRING["serve"], **wrong}})
        for kw in ({"target": None}, {"target": TARGET}, {"draft": None}, {"draft": DRAFT},
                   {"pairing": {}}, {"pairing": {**PAIRING, "schema": "other"}},
                   {"draft": {**TENDEM, "quantization_config": {"quant_algo": "NVFP4"}}},
                   {"draft": {**TENDEM, "num_hidden_layers": 6}}, {"draft": {**TENDEM, "dtype": "float16"}},
                   {"draft": {**TENDEM, "dflash_config": {"block_size": 16}}},
                   {"speculative_algorithm": "DFLASH"}, {"speculative_num_draft_tokens": None},
                   {"speculative_num_draft_tokens": 32}, {"speculative_dflash_block_size": 8},
                   {"disable_radix_cache": False}, {"enable_deterministic_inference": False},
                   {"chunked_prefill_size": -1}, {"page_size": 1}, {"enable_pdmux": True},
                   {"prefill_attention_backend": "flashinfer"}, {"attention_backend": None},
                   {"speculative_draft_attention_backend": "flashinfer"}, {"max_running_requests": 3},
                   {"env": {**TENV, "AX_GDN_CHAIN_REPLAY": "0"}}, {"env": {**TENV, "AX_BTREE": "2"}},
                   {"env": {**TENV, "AX_SSM_POSITIONS": "4"}}, {"env": {**TENV, "FC1_FUSED": "0"}},
                   {"env": {**TENV, "AX_BTREE_NODES_BY_BATCH": "5:16"}}, {"env": {**TENV, "AX_TREE": "0"}},
                   {"env": {**TENV, "FC1_TREE_N": "16"}}, {"env": {**TENV, FLAG: "1"}}):
            with self.subTest(kw=kw), self.assertRaisesRegex(LaunchConfigError, TFLAG):
                select(**kw)
        with self.assertRaisesRegex(LaunchConfigError, TFLAG):
            resolve(SimpleNamespace(**TREE_ARGS), environ={**TENV, "AX_AUTO_DEFAULTS": "0"},
                    load=lambda *_: None, capability=(11, 0))

    def test_resolution_marks_only_the_selected_policy_and_only_after_success(self):
        for args, env, target, draft, feature in ((TREE_ARGS, TENV, TREE_TARGET, TENDEM, TFLAG),
                                                  (ARGS, ENV, TARGET, DRAFT, FLAG)):
            files = {("target", "config.json"): target, ("draft", "config.json"): draft}
            launch = SimpleNamespace(**args, model_path="target", speculative_draft_model_path="draft")

            def apply(**overrides):
                return resolve(launch, environ={**env, **overrides}, load=lambda p, n, *_: files.get((p, n)),
                               capability=(11, 0))

            with self.assertRaisesRegex(LaunchConfigError, feature):
                apply(SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT="1")
            self.assertFalse(hasattr(launch, "_ax_bf16_tiles"))
            apply()
            self.assertEqual(launch._ax_bf16_tiles, feature)
            self.assertTrue(launch._ax_defaults_resolved)

    def test_doctor_checks_tendem_version(self):
        files = {("target", "config.json"): TREE_TARGET, ("draft", "config.json"): TENDEM}
        argv = ["target", "--speculative-algorithm", "FC1_DFLASH_TREE", "--speculative-draft-model-path", "draft",
                "--speculative-num-draft-tokens", "16", "--disable-radix-cache", "--attention-backend", "triton",
                "--page-size", "64", "--chunked-prefill-size", "1024",
                "--enable-deterministic-inference", "--max-running-requests", "8"]
        for version in ("1.0.0", "1.0.0+local", None):
            d = doctor.diagnose(doctor.parse(argv), TENV, load=lambda p, n, revision=None: files.get((p, n)),
                                capability=(11, 0), sglang=version)
            if version == "1.0.0":
                self.assertEqual(d["status"], "experimental", d["errors"])
                self.assertIn(TFLAG + "=1", d["experimental_features"])
            else:
                self.assertEqual(d["status"], "unsupported")
                self.assertIn(TFLAG, " ".join(d["errors"]))

    def test_opt_in_and_version_pin(self):
        self.assertFalse(PluginConfig.from_env({}).thor_bf16_tiles)
        config = PluginConfig.from_env(ENV)
        self.assertTrue(config.thor_bf16_tiles)
        for version in (QWEN4_DAY0_SGLANG, "1.0.0", QWEN4_DAY0_SGLANG + ".patched"):
            with patch.dict(sys.modules, {"sglang": SimpleNamespace(__version__=version)}):
                if version == QWEN4_DAY0_SGLANG:
                    self.assertEqual(check_sglang(config), version)
                else:
                    with self.assertRaisesRegex(RuntimeError, FLAG):
                        check_sglang(config)
        for key in ("AX_QSA_STABLE_TOPK", "AX_QSA_SHORT_CONTEXT", "AX_DFLASH_DRAFT_VOCAB",
                    "AX_QWEN4_STABLE_HC", "AX_NVFP4_VERIFY_PARITY", "AX_GDN_CHAIN_REPLAY",
                    "AX_QUALITY_PROFILE", "AX_QWEN4_MTP3"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, FLAG):
                PluginConfig.from_env({**ENV, key: "verified" if key == "AX_QUALITY_PROFILE" else "1"})

    def test_launch_requires_measured_shape_and_backends(self):
        def select(sm=(11, 0), target=TARGET, draft=DRAFT, env=ENV, **kw):
            return plan(SimpleNamespace(**{**ARGS, **kw}), env, target, draft, capability=sm)

        for kw in ({}, {"speculative_num_draft_tokens": 4, "max_running_requests": 4},
                   {"speculative_num_draft_tokens": None, "speculative_dflash_block_size": 4}):
            launch = select(**kw)
            self.assertIn(FLAG, " ".join(launch.notes))
            self.assertEqual(launch.env["SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM"][0], "0")
        for kw in ({"sm": (12, 0)}, {"sm": None}, {"tp_size": 2}, {"device": "cpu"}, {"target": None},
                   {"target": {**TARGET, "quantization_config": {}}}, {"target": {**TARGET, "text_config": {}}},
                   {"draft": None}, {"draft": {**DRAFT, "hidden_size": 4096}}, {"draft": {**DRAFT, "dtype": "fp16"}},
                   {"draft": {**DRAFT, "quantization_config": {"quant_algo": "NVFP4"}}},
                   {"speculative_algorithm": "EAGLE"}, {"speculative_num_draft_tokens": 6},
                   {"speculative_draft_attention_backend": "flashinfer"}, {"speculative_use_block_verification": False},
                   {"enable_deterministic_inference": False}, {"max_running_requests": 1},
                   {"rl_on_policy_target": "fsdp"}, {"env": {**ENV, "AX_AUTO_DEFAULTS": "0"}},
                   {"env": {**ENV, "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM": "1"}},
                   {"env": {**ENV, "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT": "true"}}):
            with self.subTest(kw=kw), self.assertRaisesRegex(LaunchConfigError, FLAG):
                select(**kw)

    def test_doctor_checks_draft_version_and_chunk(self):
        files = {("target", "config.json"): TARGET, ("draft", "config.json"): DRAFT}
        argv = ["target", "--speculative-algorithm", "DFLASH", "--speculative-draft-model-path", "draft",
                "--speculative-num-draft-tokens", "8", "--speculative-use-block-verification",
                "--enable-deterministic-inference", "--max-running-requests", "8",
                "--speculative-draft-attention-backend", "triton"]

        def report(args, version=QWEN4_DAY0_SGLANG, env=ENV):
            return doctor.diagnose(doctor.parse(args), env, load=lambda p, n, revision=None: files.get((p, n)),
                                   capability=(11, 0), sglang=version)

        valid = report(argv)
        self.assertEqual(valid["status"], "experimental", valid)
        self.assertIn(FLAG + "=1", valid["experimental_features"])
        for invalid in (report(argv, "1.0.0"), report(argv[:-2])):
            self.assertEqual(invalid["status"], "unsupported", invalid)
            self.assertIn(FLAG, " ".join(invalid["errors"]))
        short = argv + ["--chunked-prefill-size", "1024"]
        split = "SGLANG_FLASHINFER_PREFILL_SPLIT_TILE_SIZE"
        self.assertIn(split, " ".join(report(short)["errors"]))
        self.assertIn(split, " ".join(report(short + ["--decode-attention-backend", "triton"])["errors"]))
        self.assertEqual(report(short, env={**ENV, split: "1024"})["status"], "experimental")

    def test_raw_launch_cannot_skip_guards_with_auto_defaults_off(self):
        args = SimpleNamespace(**ARGS)
        env = {**ENV, "AX_AUTO_DEFAULTS": "0"}
        with self.assertRaisesRegex(LaunchConfigError, FLAG):
            resolve(args, environ=env, load=lambda *_: None, capability=(11, 0))
        self.assertEqual(vars(args), ARGS)


class TileTests(unittest.TestCase):
    def test_worker_checks_backend_before_loading_and_rolls_back_on_failure(self):
        ops = SimpleNamespace(torch=SimpleNamespace(bfloat16="bf16"), _matmul_persistent_triton=object())
        original = ops._matmul_persistent_triton
        installed = object()
        gpu = SimpleNamespace(major=11, minor=0, multi_processor_count=20)
        torch = SimpleNamespace(__version__="2.14.1+cu130", device=Mock(return_value="cuda:0"),
                                cuda=SimpleNamespace(get_device_properties=Mock(return_value=gpu)))
        attempts = []

        class Runner:
            device = "cuda"
            gpu_id = 0
            server_args = SimpleNamespace(enable_deterministic_inference=True)

            def load_model(self):
                attempts.append(ops._matmul_persistent_triton)
                if len(attempts) <= 2:
                    raise RuntimeError("test weight error")
                return "loaded"

        modules = {"torch": torch, "triton": SimpleNamespace(__version__="3.8.0"),
                   "sglang.srt.model_executor.model_runner": SimpleNamespace(ModelRunner=Runner),
                   "sglang.srt.batch_invariant_ops": SimpleNamespace(batch_invariant_ops=ops)}
        runner = Runner()
        native = Runner.load_model
        with patch.dict(sys.modules, modules), installation() as patches:
            mm.install()
            mm.install()
            with self.assertRaisesRegex(RuntimeError, TFLAG):
                mm.install(tendem=True)
            with self.assertRaisesRegex(RuntimeError, "resolution"):
                runner.load_model()
            runner.server_args._ax_bf16_tiles = TFLAG
            with self.assertRaisesRegex(RuntimeError, "resolution"):
                runner.load_model()
            runner.server_args._ax_bf16_tiles = FLAG
            with patch.object(gpu, "multi_processor_count", 16), self.assertRaisesRegex(RuntimeError, "20-SM"):
                runner.load_model()
            with self.assertRaisesRegex(RuntimeError, "Triton matmul"):
                runner.load_model()
            self.assertFalse(attempts)
            patches.rollback()
        self.assertIs(Runner.load_model, native)
        # The worker executes after plugin registration, in a separate transaction.
        with patch.dict(sys.modules, modules), patch.object(mm, "_installed", False), \
                patch.object(Runner, "load_model", native), patch.object(mm, "_check_backend"), \
                patch.object(mm, "rebuild_function", return_value=installed):
            mm.install()
            wrapper = Runner.load_model
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, "weight error"):
                    runner.load_model()
                self.assertIs(ops._matmul_persistent_triton, original)
                self.assertFalse(hasattr(ops, "_ax_thor_configs"))
                self.assertIs(Runner.load_model, wrapper)
                self.assertEqual(mm._installed, FLAG)
            self.assertEqual(runner.load_model(), "loaded")
            self.assertIs(ops._matmul_persistent_triton, installed)
        self.assertEqual(attempts, [installed] * 3)
        self.assertEqual(ops._ax_thor_tiles_installed, (FLAG, "cuda:0"))

    def test_tendem_worker_requires_cache_disabled_even_with_resolved_marker(self):
        class Runner:
            device = "cuda"
            server_args = SimpleNamespace(enable_deterministic_inference=True, _ax_bf16_tiles=TFLAG,
                                          disable_radix_cache=False)

            def load_model(self):
                raise AssertionError("invalid configuration reached weight loading")

        modules = {"torch": SimpleNamespace(__version__="2.14.1+cu130"),
                   "triton": SimpleNamespace(__version__="3.8.0"),
                   "sglang.srt.model_executor.model_runner": SimpleNamespace(ModelRunner=Runner)}
        with patch.dict(sys.modules, modules), installation() as patches:
            mm.install(tendem=True)
            with self.assertRaisesRegex(RuntimeError, "disable-radix-cache"):
                Runner().load_model()
            patches.rollback()

    def test_qwen4_rules_end_at_the_measured_shapes(self):
        for k in (2048, 8192):
            for m in (1, 16, 17, 32, 33, 64):
                expected = (16, 32, 2) if m <= 16 else (32, 16, 2) if m <= 32 else (64, 32, 4)
                self.assertEqual(mm.qwen4_tiles(m, 256, k), expected)
        for n in (512, 640):
            self.assertEqual(mm.qwen4_tiles(32, n, 2048), (32, 64, 2))
            self.assertEqual(mm.qwen4_tiles(33, n, 2048), (64, 64, 4))
        for n, k in ((1024, 2048), (2048, 512), (2048, 2048), (2048, 4096), (2048, 6144), (8192, 256)):
            self.assertEqual(mm.qwen4_tiles(32, n, k), (32, 128, 4))
            self.assertEqual(mm.qwen4_tiles(33, n, k), (64, 128, 4))
        for shape in ((0, 256, 8192), (65, 256, 8192), (4, 256, 4096), (8, 2048, 8192),
                      (8, 8192, 2048), (4, 2048, 256), (8, 512, 4096), (4, 96, 5120)):
            self.assertIsNone(mm.qwen4_tiles(*shape))

    def test_tendem_rules_end_at_the_measured_shapes(self):
        for n, limit, first in ((96, 256, (16, 32, 2)), (256, 128, (32, 32, 2)), (1280, 64, (32, 128, 4))):
            for m in (1, 32, 64, limit):
                self.assertEqual(mm.tendem_tiles(m, n, 5120), first if m <= 64 else (64, 32, 4))
            for m in (0, limit + 1):
                self.assertIsNone(mm.tendem_tiles(m, n, 5120))
        for shape in ((1, 256, 2048), (8, 96, 4096), (64, 128, 5120), (32, 2560, 5120)):
            self.assertIsNone(mm.tendem_tiles(*shape))

    def test_only_dense_aligned_bias_free_bf16_uses_private_launch(self):
        orig = dict(BLOCK_SIZE_M=128, BLOCK_SIZE_N=128, BLOCK_SIZE_K=64,
                    GROUP_SIZE_M=8, num_stages=3, num_warps=8)
        stock = {"bf16": dict(orig), "fp32": {}}
        choose = mm._choose_config(mm.qwen4_tiles, "cuda:0", "bf16")

        def tensor(shape, stride, **kw):
            return SimpleNamespace(**{**dict(shape=shape, stride=lambda: stride, data_ptr=lambda: 16,
                                             device="cuda:0", dtype="bf16"), **kw})

        a, b = tensor((8, 2048), (2048, 1)), tensor((2048, 256), (1, 2048))
        with self.assertLogs(mm.__name__, "INFO") as logs:
            for _ in range(2):
                result = choose(stock, a, b, "bf16", None)
                self.assertEqual(result["bf16"], dict(orig, BLOCK_SIZE_M=16, BLOCK_SIZE_N=32, num_warps=2))
                self.assertIs(result["fp32"], stock["fp32"])
        self.assertEqual(len(logs.output), 1)
        self.assertEqual(stock["bf16"], orig)
        for value in ({"dtype": "fp16"}, {"device": "cuda:1"}, {"stride": lambda: (1, 1)},
                      {"data_ptr": lambda: 18}):
            for index in (0, 1):
                operands = [a, b]
                operands[index] = SimpleNamespace(**{**vars(operands[index]), **value})
                self.assertIs(choose(stock, *operands, "bf16", None), stock)
        self.assertIs(choose(stock, a, b, "bf16", object()), stock)
        self.assertIs(choose(stock, a, b, "fp32", None), stock)
        self.assertIs(choose(stock, a, tensor((2048, 4096), (1, 2048)), "bf16", None), stock)

    def test_source_pin_and_install_rollback(self):
        def candidate():
            pass

        ops = SimpleNamespace(_ENABLE_MM_DEEPGEMM=False, _ENABLE_MM_FALLBACK_VARIANT=False,
                              _matmul_persistent_triton=candidate, torch=SimpleNamespace(bfloat16="bf16"))
        with self.assertRaisesRegex(RuntimeError, "_matmul_persistent_triton"):
            mm._check_backend(ops)
        source = hashlib.sha256(inspect.getsource(candidate).encode()).hexdigest()
        with patch.dict(mm._SOURCE, {"_matmul_persistent_triton": source}, clear=True):
            for name in ("_ENABLE_MM_DEEPGEMM", "_ENABLE_MM_FALLBACK_VARIANT"):
                with patch.object(ops, name, True), self.assertRaisesRegex(RuntimeError, FLAG):
                    mm._check_backend(ops)
            replacement = Mock()
            with patch.object(mm, "rebuild_function", return_value=replacement) as rebuild:
                with self.assertRaisesRegex(RuntimeError, "rollback"), installation():
                    mm._install_backend(ops, "cuda:0")
                    mm._install_backend(ops, "cuda:0")
                    with self.assertRaisesRegex(RuntimeError, TFLAG):
                        mm._install_backend(ops, "cuda:0", tendem=True)
                    with self.assertRaisesRegex(RuntimeError, FLAG):
                        mm._install_backend(ops, "cuda:1")
                    rebuild.assert_called_once()
                    self.assertIs(ops._matmul_persistent_triton, replacement)
                    raise RuntimeError("rollback")
            self.assertIs(ops._matmul_persistent_triton, candidate)
            self.assertFalse(hasattr(ops, "_ax_thor_configs"))
            self.assertFalse(hasattr(ops, "_ax_thor_tiles_installed"))
