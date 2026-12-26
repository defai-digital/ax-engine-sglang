"""CPU regression checks for startup failures, route policy and worker isolation."""
from contextvars import Context
from contextlib import contextmanager
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ax_engine_sglang import ax_state_cap
from ax_engine_sglang.compat import installation, patch_attribute, patch_item, check_sglang
from ax_engine_sglang.config import PluginConfig, get_config
from ax_engine_sglang.policy import RoundFeatures, chain_width, use_tree
from ax_engine_sglang.runtime import activate_worker, current_runtime


class PredecessorTests(unittest.TestCase):
    def test_chain_predecessors_are_only_saved_for_the_ngram_tree(self):
        fake_torch = SimpleNamespace(int64=object())
        with patch.dict(sys.modules, {"torch": fake_torch}):
            from ax_engine_sglang import ax_chain

        worker = SimpleNamespace()
        state = SimpleNamespace(kind="chain")
        req = SimpleNamespace()
        batch = SimpleNamespace(reqs=[req])
        candidates, accepted = MagicMock(), MagicMock()
        with (patch.object(ax_chain, "current_runtime", return_value=state),
              patch.object(ax_chain, "torch", fake_torch),
              patch.object(ax_chain, "_TREE", True), patch.object(ax_chain, "_DUMP", "oracle")):
            with patch.object(ax_chain, "_CONFIG", PluginConfig(lattice=True)), patch.object(ax_chain, "_dump") as dump:
                ax_chain.record_accept(worker, batch, candidates, accepted)
                candidates.gather.assert_not_called()
                accepted.to.assert_not_called()
                self.assertIsNone(ax_chain.pre1_for(req))
                dump.assert_called_once_with(batch, "chain", candidates, accepted)

            with patch.object(ax_chain, "_CONFIG", PluginConfig(lattice=False)), patch.object(ax_chain, "_dump"):
                ax_chain.record_accept(worker, batch, candidates, accepted)
                self.assertIsNotNone(ax_chain.pre1_for(req))
                candidates.gather.assert_called_once()

    def test_lattice_builder_can_replay_without_an_ngram_predecessor(self):
        with patch.dict(sys.modules, {"torch": ModuleType("torch")}):
            from ax_engine_sglang import ax_lattice

        builder = ax_lattice.LatticeBuilder.__new__(ax_lattice.LatticeBuilder)
        builder.sampler = SimpleNamespace(fc1_cand=["candidates"], fc1_lat=["scores"], fc1_tail=["tail"])
        builder.inputs = MagicMock()
        builder.cand, builder.lat, builder.tail, builder.root, builder.graph = (MagicMock() for _ in range(5))
        builder.tokens = MagicMock()
        builder.depth, builder.parent, builder.anc, builder.nxt, builder.sib = range(5)
        with patch.object(ax_lattice, "_DEBUG", 0), patch.object(ax_lattice, "_DUPCHECK", False):
            tree = builder(None, "anchor", None)
        builder.root.copy_.assert_called_once_with("anchor")
        builder.inputs.check.assert_called_once_with()
        for view in (builder.cand, builder.lat, builder.tail):
            view.copy_.assert_not_called()
        builder.graph.replay.assert_called_once_with()
        self.assertEqual(tree[1:], tuple(range(5)))


class ConfigTests(unittest.TestCase):
    def test_mtp3_rejects_stable_hc(self):
        with self.assertRaisesRegex(ValueError, "AX_QWEN4_STABLE_HC"):
            PluginConfig.from_env({"AX_QWEN4_MTP3": "1", "AX_QWEN4_STABLE_HC": "1"})

    def test_defaults_and_ring_only(self):
        self.assertFalse(PluginConfig.from_env({}).tree_requested)
        self.assertFalse(PluginConfig.from_env({"AX_QSA_RING": "16"}).tree_requested)
        self.assertTrue(PluginConfig.from_env({"FC1_TREE64": "1"}).tree_requested)
        stable = PluginConfig.from_env({"AX_QSA_STABLE_TOPK": "1"})
        self.assertTrue(stable.qsa_stable_topk)
        self.assertFalse(stable.tree_requested)
        self.assertFalse(stable.qsa_short_context)
        short = PluginConfig.from_env({"AX_QSA_SHORT_CONTEXT": "1"})
        self.assertTrue(short.qsa_short_context)
        self.assertFalse(short.tree_requested)
        joint = PluginConfig.from_env({"AX_EAGLE_JOINT_SAMPLING": "1"})
        self.assertTrue(joint.eagle_joint_sampling)
        self.assertFalse(joint.tree_requested)
        dflash = PluginConfig.from_env({"AX_DFLASH_JOINT_SAMPLING": "1"})
        self.assertTrue(dflash.dflash_joint_sampling)
        self.assertFalse(PluginConfig.from_env({}).dflash_joint_sampling)
        unpacked = PluginConfig.from_env({"AX_GDN_UNPACKED_DECODE": "1"})
        self.assertTrue(unpacked.gdn_unpacked_decode)
        self.assertFalse(unpacked.tree_requested)

    def test_multiuser_configuration(self):
        config = PluginConfig.from_env({
            "FC1_TREE64": "1", "FC1_DRAFT_BLOCK": "16", "FC1_FUSED": "1",
            "AX_CHAIN_WIDTH": "8", "AX_CHAIN_GRAPH_WIDTHS": "16 8",
            "AX_CHAIN_DRAFT_WIDTHS": "8", "AX_CHAIN_ATTN": "trtllm_mha",
            "AX_SSM_POSITIONS": "16",
        })
        self.assertEqual(chain_width(config, 16, 0), 8)

    def test_invalid_inputs_fail_before_importing_runtime(self):
        invalid = (
            {"AX_QSA_RING": "6"}, {"AX_QSA_RING": "-4"}, {"AX_TREE": "yes"},
            {"FC1_DRAFT_BLOCK": "1"}, {"AX_CHAIN_WIDTH": "0"},
            {"AX_CHAIN_WIDTH": "999"}, {"AX_CHAIN_GRAPH_WIDTHS": "8 8"},
            {"AX_CHAIN_GRAPH_WIDTHS": "8"}, {"AX_CHAIN_DRAFT_WIDTHS": "8"},
            {"AX_CHAIN_ATTN": "triton"}, {"AX_CHAIN_SCHEDULE": "8x0"},
            {"AX_CHAIN_SCHEDULE": "8x10001"}, {"AX_CHAIN_SCHEDULE": "8xbad"},
            {"AX_MINIMAX_PP_EAGLE3": "1"},
            {"AX_SSM_POSITIONS": "8"},
            {"FC1_FUSED": "1", "AX_CHAIN_WIDTH": "16", "AX_SSM_POSITIONS": "8"},
            {"FC1_TREE64": "1", "FC1_DRAFT_BLOCK": "33"},
        )
        for env in invalid:
            with self.subTest(env=env), self.assertRaises(ValueError):
                PluginConfig.from_env(env)

    def test_schedule_precedence_and_round_index(self):
        config = PluginConfig.from_env({"AX_CHAIN_WIDTH": "4", "AX_CHAIN_SCHEDULE": "8x2,16x1"})
        self.assertEqual([chain_width(config, 24, i) for i in range(5)], [8, 8, 16, 8, 8])
        with self.assertRaises(ValueError):
            chain_width(config, 4, 0)

    def test_policy_capability_matrix(self):
        for sampled in (False, True):
            config = PluginConfig(tree_sampling=sampled)
            for requests in (0, 1, 2):
                for grammar in (False, True):
                    for logprobs in (False, True):
                        for custom in (False, True):
                            for greedy in (False, True):
                                for min_p in (False, True):
                                    features = RoundFeatures(requests, grammar, logprobs, custom, greedy, min_p)
                                    expected = (requests == 1 and not grammar and not logprobs and not custom
                                                and (greedy or (sampled and not min_p)))
                                    self.assertEqual(use_tree(config, features), expected)
        self.assertFalse(use_tree(PluginConfig(tree=False), RoundFeatures(1)))

    def test_a_long_single_request_leaves_the_tree(self):
        config = PluginConfig.from_env({"AX_TREE_MAX_CONTEXT": "1000", "AX_TREE_SAMPLING": "1"})
        for greedy in (True, False):
            for context, expected in ((0, True), (1000, True), (1001, False)):
                with self.subTest(greedy=greedy, context=context):
                    self.assertEqual(use_tree(config, RoundFeatures(1, greedy=greedy, context=context)), expected)
        for unlimited in (PluginConfig(), PluginConfig.from_env({"AX_TREE_MAX_CONTEXT": "0"})):
            self.assertTrue(use_tree(unlimited, RoundFeatures(1, context=10 ** 6)))
        for value in ("-1", "64k"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "AX_TREE_MAX_CONTEXT"):
                PluginConfig.from_env({"AX_TREE_MAX_CONTEXT": value})


class RuntimeTests(unittest.TestCase):
    def test_worker_state_does_not_leak(self):
        first, second = SimpleNamespace(), SimpleNamespace()
        state = activate_worker(first)
        state.kind, state.host_kv_len, state.fused_context = "tree", 128, object()
        state.round_info["width"] = 16
        state.stats["tree"] = 3
        activate_worker(second)
        self.assertIsNone(current_runtime().kind)
        self.assertIsNone(current_runtime().host_kv_len)
        self.assertIsNone(current_runtime().fused_context)
        self.assertIsNone(current_runtime().round_info["width"])
        self.assertEqual(current_runtime().stats["tree"], 0)
        self.assertIs(activate_worker(first), state)
        self.assertEqual(state.stats["tree"], 3)

    def test_independent_execution_contexts(self):
        left, right = Context(), Context()
        self.assertIsNot(left.run(current_runtime), right.run(current_runtime))

    def test_worker_adopts_buffers_captured_before_its_initialization(self):
        runner = SimpleNamespace()
        captured = activate_worker(runner)
        captured.fused_context = object()
        captured.host_kv_len = 77
        worker = SimpleNamespace(target_worker=SimpleNamespace(model_runner=runner))
        self.assertIs(activate_worker(worker), captured)
        self.assertIs(worker._ax_runtime, runner._ax_runtime)
        self.assertEqual(current_runtime().host_kv_len, 77)


class PatchTests(unittest.TestCase):
    def test_rollback_restores_inherited_methods_and_module_entries(self):
        class Base:
            def method(self):
                return "base"
        class Child(Base):
            pass
        entries = {"existing": 1}
        with self.assertRaisesRegex(RuntimeError, "injected"):
            with installation():
                patch_attribute(Child, "method", lambda self: "patched")
                patch_attribute(Child, "marker", True)
                patch_item(entries, "existing", 2)
                with installation():
                    patch_item(entries, "new", 3)
                raise RuntimeError("injected failure")
        self.assertNotIn("method", vars(Child))
        self.assertFalse(hasattr(Child, "marker"))
        self.assertEqual(Child().method(), "base")
        self.assertEqual(entries, {"existing": 1})

    def test_success_keeps_patches(self):
        target = SimpleNamespace(value=1)
        with installation():
            patch_attribute(target, "value", 2)
        self.assertEqual(target.value, 2)

    def test_failed_assignment_preserves_original_error_and_restores_prior_patch(self):
        class ReadOnly:
            @property
            def value(self):
                return 1
        target = SimpleNamespace(value=1)
        with self.assertRaises(AttributeError):
            with installation():
                patch_attribute(target, "value", 2)
                patch_attribute(ReadOnly(), "value", 3)
        self.assertEqual(target.value, 1)

    def test_unsupported_version_requires_explicit_override(self):
        with patch.dict(sys.modules, {"sglang": SimpleNamespace(__version__="0.5.99")}):
            with self.assertRaisesRegex(RuntimeError, "untested SGLang"):
                check_sglang(PluginConfig())
            self.assertEqual(check_sglang(PluginConfig(allow_untested_sglang=True)), "0.5.99")

    def test_qwen4_mtp3_accepts_only_the_pinned_snapshot(self):
        from ax_engine_sglang.compat import QWEN4_MTP3_SGLANG

        config = PluginConfig.from_env({"AX_QWEN4_MTP3": "1"})
        with patch.dict(sys.modules, {"sglang": SimpleNamespace(__version__=QWEN4_MTP3_SGLANG)}):
            with self.assertRaisesRegex(RuntimeError, "untested SGLang"):
                check_sglang(PluginConfig())
            self.assertEqual(check_sglang(config), QWEN4_MTP3_SGLANG)
        with patch.dict(sys.modules, {"sglang": SimpleNamespace(__version__="1.0.1")}):
            with self.assertRaisesRegex(RuntimeError, "AX_QWEN4_MTP3=1 requires"):
                check_sglang(config)


class StartupTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {}, clear=True)
        self.env.start()
        get_config.cache_clear()
        self.addCleanup(self.env.stop)
        self.addCleanup(get_config.cache_clear)

    def load_plugin(self):
        registry = {}
        class Algorithm:
            @staticmethod
            def register(name, **kwargs):
                def decorate(factory):
                    registry[name] = factory
                    return factory
                return decorate

            def uses_block_verify(self):
                return True

            def create_worker(self, server_args):
                raise AssertionError("the registry makes the tree worker")
        Algorithm.DFLASH = Algorithm()
        class Ring:   # sglang.srt.environ.EnvBool(True), as SGLang 1.0.1 declares the drafter's KV ring
            name = "SGLANG_ENABLE_DFLASH_DRAFT_KV_RING"

            def is_set(self):
                return self.name in os.environ

            def get(self):
                return os.environ.get(self.name, "true").lower() in ("1", "true")

            @contextmanager
            def override(self, value):
                with patch.dict(os.environ, {self.name: str(value)}):
                    yield
        modules = {
            "sglang": SimpleNamespace(__version__="1.0.1"),
            "sglang.srt.environ": SimpleNamespace(envs=SimpleNamespace(SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=Ring())),
            "sglang.srt.speculative.spec_info": SimpleNamespace(SpeculativeAlgorithm=Algorithm),
            "sglang.srt.speculative.spec_registry": SimpleNamespace(CustomSpecAlgo=object),
            "sglang.srt.arg_groups.overrides": SimpleNamespace(
                resolving_view=lambda args: args, declare_resolution=lambda *args, **kwargs: None),
            "sglang.srt.arg_groups.resolution_hooks": SimpleNamespace(
                _HOOKS={}, register_resolution_hook=lambda name: lambda hook: hook),
        }
        context = patch.dict(sys.modules, modules)
        context.start()
        self.addCleanup(context.stop)
        name = "ax_engine_sglang._startup_test_plugin"
        spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / "ax_engine_sglang/plugin.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        self.addCleanup(sys.modules.pop, name, None)
        spec.loader.exec_module(module)
        return module, registry

    def test_ring_only_does_not_import_or_install_tree_worker(self):
        os.environ["AX_QSA_RING"] = "16"
        plugin, registry = self.load_plugin()
        calls = []
        fixes = {name: SimpleNamespace(install=lambda n=name: calls.append(n))
                 for name in ("ax_rng", "ax_qsa", "ax_ple")}
        with patch.dict(sys.modules, fixes), patch.object(plugin, "_install_tree_hooks") as tree, patch.object(sys, "path", list(sys.path)):
            plugin.register()
            plugin.register()
        self.assertEqual(calls, ["ax_rng", "ax_qsa", "ax_ple"])
        tree.assert_not_called()
        self.assertIn("FC1_DFLASH_TREE", registry)
        self.assertFalse(plugin._tree_installed)

    def test_the_tree_algorithm_answers_as_dflash(self):
        plugin, _ = self.load_plugin()
        self.assertTrue(plugin.TreeSpec().uses_block_verify())     # CustomSpecAlgo's own answer is False
        self.assertNotIn("create_worker", vars(plugin.TreeSpec))
        self.assertIs(plugin.TreeSpec.get_num_tokens_per_req_for_target_verify, plugin._verify_width)

    def test_standalone_replay_loads_tendem_without_tree_hooks(self):
        from ax_engine_sglang import ax_dflash_activity, ax_gdn_chain_replay, defaults, tendem

        os.environ["AX_GDN_CHAIN_REPLAY"] = "1"
        plugin, _ = self.load_plugin()
        modules = {name: SimpleNamespace(install=lambda: None)
                   for name in ("ax_rng", "ax_qsa", "ax_ple", "ax_adaptive_live")}
        with patch.dict(sys.modules, modules), patch.object(sys, "path", list(sys.path)), \
                patch.object(defaults, "install", return_value=True), patch.object(ax_dflash_activity, "install"), \
                patch.object(ax_gdn_chain_replay, "install") as replay, patch.object(tendem, "install") as draft, \
                patch.object(plugin, "_install_tree_hooks") as tree:
            plugin.register()
            plugin.register()
            replay.assert_called_once_with()
            draft.assert_called_once_with()
            tree.assert_not_called()

    def test_mixed_greedy_requires_launch_hooks_and_installs_once(self):
        from ax_engine_sglang import ax_dflash_mixed, defaults
        from ax_engine_sglang.compat import QWEN4_DAY0_SGLANG

        os.environ.update(AX_DFLASH_MIXED_GREEDY="1", AX_ALLOW_UNTESTED_SGLANG="1")
        plugin, registry = self.load_plugin()
        modules = {name: SimpleNamespace(install=lambda: None)
                   for name in ("ax_rng", "ax_qsa", "ax_ple", "ax_adaptive_live")}
        modules["sglang"] = SimpleNamespace(__version__=QWEN4_DAY0_SGLANG)
        with patch.dict(sys.modules, modules), patch.object(sys, "path", list(sys.path)), \
                patch.object(defaults, "install", return_value=False) as hooks, \
                patch.object(ax_dflash_mixed, "install") as selector:
            with self.assertRaisesRegex(RuntimeError, "resolution hooks"):
                plugin.register()
            selector.assert_not_called()
            self.assertFalse(plugin._registered)
            self.assertEqual(registry, {})
            hooks.return_value = True
            plugin.register()
            plugin.register()
            selector.assert_called_once_with()
            self.assertEqual(hooks.call_count, 2)
        self.assertTrue(plugin._registered)

    def test_qwen4_native_mtp3_does_not_install_unrelated_patches(self):
        from ax_engine_sglang import defaults
        from ax_engine_sglang.compat import QWEN4_MTP3_SGLANG

        os.environ["AX_QWEN4_MTP3"] = "1"
        plugin, registry = self.load_plugin()
        with patch.dict(sys.modules, {"sglang": SimpleNamespace(__version__=QWEN4_MTP3_SGLANG)}), \
                patch.object(defaults, "install", return_value=True) as hooks, \
                patch.object(plugin, "_install_fixes") as fixes:
            plugin.register()
        hooks.assert_called_once_with()
        fixes.assert_not_called()
        self.assertTrue(plugin._registered)
        self.assertEqual(registry, {})

    def test_fa3_tree_warmup_reuses_the_runner_mask(self):
        plugin, _ = self.load_plugin()
        runner = SimpleNamespace(
            is_draft_worker=False, spec_algorithm=plugin.TreeSpec(),
            prefill_attention_backend_str="fa3", decode_attention_backend_str="triton",
        )
        spec = SimpleNamespace(speculative_attention_mode="prefill", speculative_eagle_topk=2)
        mode = SimpleNamespace(is_target_verify=lambda: True)
        mask, existing = object(), object()
        runtime = SimpleNamespace(get_spec=lambda: spec)
        with patch.dict(sys.modules, {"sglang.srt.runtime_context": runtime}):
            for label, options, expected in (
                ("target FA3", {}, mask),
                ("stock DFlash", {"algorithm": object()}, None),
                ("draft", {"draft": True}, None),
                ("prefill dummy", {"target_verify": False}, None),
                ("chain", {"topk": 1}, None),
                ("Triton prefill", {"prefill": "triton"}, None),
                ("FlashInfer prefill", {"prefill": "flashinfer"}, None),
                ("Triton decode", {"attention_mode": "decode"}, None),
                ("FA3 decode", {"attention_mode": "decode", "prefill": "triton", "decode": "fa3"}, mask),
                ("existing mask", {"mask": existing}, existing),
            ):
                with self.subTest(label=label):
                    current = SimpleNamespace(**vars(runner))
                    current.spec_algorithm = options.get("algorithm", current.spec_algorithm)
                    current.is_draft_worker = options.get("draft", False)
                    current.prefill_attention_backend_str = options.get("prefill", "fa3")
                    current.decode_attention_backend_str = options.get("decode", "triton")
                    spec.speculative_attention_mode = options.get("attention_mode", "prefill")
                    spec.speculative_eagle_topk = options.get("topk", 2)
                    mode.is_target_verify = lambda: options.get("target_verify", True)
                    info = SimpleNamespace(custom_mask=options.get("mask"))
                    plugin._supply_tree_warmup_mask(current, mode, info, mask)
                    self.assertIs(info.custom_mask, expected)

    def test_fa3_factory_keeps_the_draft_graph_linear(self):
        plugin, _ = self.load_plugin()

        def native(runner):
            return SimpleNamespace(fa_impl_ver=runner.version, topk=2)

        build = plugin._build_tree_fa3_backend(native)
        for version, draft, algorithm, expected in (
            (3, True, plugin.TreeSpec(), 1),
            (3, False, object(), 2),
            (3, True, object(), 2),
            (4, True, plugin.TreeSpec(), 2),
        ):
            with self.subTest(version=version, draft=draft, algorithm=type(algorithm).__name__):
                runner = SimpleNamespace(is_draft_worker=draft, spec_algorithm=algorithm, version=version)
                self.assertEqual(build(runner).topk, expected)

    def test_fa3_factory_binds_eager_width_to_target_instances(self):
        plugin, _ = self.load_plugin()

        class Backend:
            fa_impl_ver = 3
            topk = 2
            speculative_num_draft_tokens = 32

            def init_forward_metadata(self, batch):
                if batch.fail:
                    raise ValueError(self.speculative_num_draft_tokens)
                return self.speculative_num_draft_tokens

            def forward_extend(self):
                return None

        spec = SimpleNamespace(speculative_attention_mode="prefill")
        runner = SimpleNamespace(is_draft_worker=False, spec_algorithm=plugin.TreeSpec(),
                                 prefill_attention_backend_str="fa3", server_args=SimpleNamespace())
        batch = SimpleNamespace(spec_algorithm=runner.spec_algorithm, fail=False,
                                forward_mode=SimpleNamespace(is_target_verify=lambda: True),
                                spec_info=SimpleNamespace(draft_token_num=8))
        runtime = SimpleNamespace(get_spec=lambda: spec)
        extend = Backend.forward_extend
        build = plugin._build_tree_fa3_backend(lambda runner: Backend())
        with (patch.dict(sys.modules, {"sglang.srt.runtime_context": runtime}),
              patch.object(plugin, "get_config", return_value=PluginConfig(branch_pilot=True)),
              patch.object(plugin, "_install_fa3_warmup") as warmup):
            backend = build(runner)
            stock = build(SimpleNamespace(spec_algorithm=object()))
        warmup.assert_called_once_with()
        self.assertIs(backend.forward_extend.__func__, extend)
        self.assertEqual(backend.init_forward_metadata(batch), 8)
        self.assertEqual(stock.init_forward_metadata(batch), 32)
        self.assertEqual(backend.speculative_num_draft_tokens, 32)
        batch.fail = True
        with self.assertRaisesRegex(ValueError, "^8$"):
            backend.init_forward_metadata(batch)
        self.assertEqual(backend.speculative_num_draft_tokens, 32)
        batch.fail = False
        batch.forward_mode.is_target_verify = lambda: False
        self.assertEqual(backend.init_forward_metadata(batch), 32)

    def test_fa3_installer_rebuilds_warmup_and_rolls_back_the_registry(self):
        plugin, _ = self.load_plugin()

        class BaseRunner:
            def _dummy_run(self, buffers):
                mr = self.model_runner
                capture_forward_mode = SimpleNamespace(is_target_verify=lambda: True)
                spec_info = SimpleNamespace(custom_mask=None)
                if spec_info is not None and (
                    capture_forward_mode.is_target_verify()
                ):
                    return spec_info.custom_mask

        def native(runner):
            return None

        registry = {"fa3": native}
        runner = BaseRunner()
        runner.model_runner = SimpleNamespace(
            is_draft_worker=False, spec_algorithm=plugin.TreeSpec(), prefill_attention_backend_str="fa3")
        buffers = SimpleNamespace(custom_mask=object())
        spec = SimpleNamespace(speculative_attention_mode="prefill", speculative_eagle_topk=2)
        modules = {
            "sglang.srt.layers.attention.attention_registry": SimpleNamespace(ATTENTION_BACKENDS=registry),
            "sglang.srt.model_executor.runner.base_runner": SimpleNamespace(BaseRunner=BaseRunner),
            "sglang.srt.runtime_context": SimpleNamespace(get_spec=lambda: spec),
            "sglang.srt.layers.attention.flashattention_backend": None,
        }
        with patch.dict(sys.modules, modules), self.assertRaisesRegex(RuntimeError, "abort installation"):
            with installation():
                plugin._install_tree_fa3()
                self.assertIsNot(registry["fa3"], native)
                self.assertIsNone(runner._dummy_run(buffers))
                plugin._install_fa3_warmup()
                self.assertIs(runner._dummy_run(buffers), buffers.custom_mask)
                rebuilt = BaseRunner._dummy_run
                plugin._install_fa3_warmup()
                self.assertIs(BaseRunner._dummy_run, rebuilt)
                capped = ax_state_cap.mark_dummy_run(BaseRunner._dummy_run)
                patch_attribute(BaseRunner, "_dummy_run", capped)
                plugin._install_fa3_warmup()
                self.assertIs(BaseRunner._dummy_run, capped)
                self.assertIs(runner._dummy_run(buffers), buffers.custom_mask)
                raise RuntimeError("abort installation")
        self.assertIs(registry["fa3"], native)
        self.assertIsNone(runner._dummy_run(buffers))

    def test_tree_initialization_failure_rolls_back_and_can_retry(self):
        os.environ["FC1_TREE64"] = "1"
        plugin, _ = self.load_plugin()
        target = SimpleNamespace(value="original")
        def fail(config):
            patch_attribute(target, "value", "patched")
            raise RuntimeError("missing upstream anchor")
        with patch.object(plugin, "_install_fixes"), patch.object(plugin, "_install_tree_hooks", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "missing upstream anchor"):
                plugin.register()
        self.assertEqual(target.value, "original")
        self.assertFalse(plugin._tree_installed)
        self.assertFalse(plugin._registered)
        with patch.object(plugin, "_install_fixes"), patch.object(plugin, "_install_tree_hooks"):
            plugin.register()
        self.assertTrue(plugin._tree_installed)

    def test_tree_spec_reserves_the_largest_verify_width(self):
        plugin, _ = self.load_plugin()
        args = SimpleNamespace(speculative_num_draft_tokens=8)
        self.assertEqual(plugin.TreeSpec().resolve_max_speculative_num_draft_tokens(args), 8)
        os.environ.update({"FC1_TREE64": "1", "FC1_TREE_N": "32", "FC1_DRAFT_BLOCK": "16"})
        get_config.cache_clear()
        self.assertEqual(plugin.TreeSpec().resolve_max_speculative_num_draft_tokens(args), 32)
        args.speculative_num_draft_tokens = None
        self.assertIsNone(plugin.TreeSpec().resolve_max_speculative_num_draft_tokens(args))

    def test_tree_rejects_unported_v1_verify_layouts(self):
        plugin, _ = self.load_plugin()
        plugin.SpeculativeAlgorithm.DFLASH = SimpleNamespace(handle_server_args=lambda args: None)
        args = SimpleNamespace(speculative_dflash_draft_kv_ring=True)
        with patch.object(plugin, "_install_tree") as tree:
            with self.assertRaisesRegex(ValueError, "draft_kv_ring"):
                plugin.TreeSpec().handle_server_args(args)
            os.environ["SGLANG_RAGGED_VERIFY_MODE"] = "compact"
            args.speculative_dflash_draft_kv_ring = False
            with self.assertRaisesRegex(ValueError, "RAGGED_VERIFY_MODE=static"):
                plugin.TreeSpec().handle_server_args(args)
        tree.assert_not_called()

    def test_tree_keeps_the_automatic_draft_kv_ring_off(self):
        plugin, _ = self.load_plugin()
        ring = sys.modules["sglang.srt.environ"].envs.SGLANG_ENABLE_DFLASH_DRAFT_KV_RING

        def native(args):   # SGLang resolves the ring from the switch when the drafter's backend has one
            args.speculative_dflash_draft_kv_ring = ring.get()
        plugin.SpeculativeAlgorithm.DFLASH = SimpleNamespace(handle_server_args=native)
        args = SimpleNamespace(speculative_dflash_draft_kv_ring=False)
        with patch.object(plugin, "_install_tree") as tree, patch.object(plugin, "server_args_error", return_value=None):
            plugin.TreeSpec().handle_server_args(args)
            self.assertFalse(args.speculative_dflash_draft_kv_ring)
            self.assertFalse(ring.is_set())   # the switch is restored for the rest of the process
            tree.assert_called_once()
            os.environ[ring.name] = "0"
            plugin.TreeSpec().handle_server_args(args)
            os.environ[ring.name] = "1"
            with self.assertRaisesRegex(ValueError, "DRAFT_KV_RING=1"):
                plugin.TreeSpec().handle_server_args(args)
        self.assertEqual(tree.call_count, 2)

    def test_invalid_configuration_precedes_any_upstream_changes(self):
        os.environ["AX_SSM_POSITIONS"] = "8"
        plugin, _ = self.load_plugin()
        with patch.object(plugin, "_install_fixes") as fixes:
            with self.assertRaises(ValueError):
                plugin.register()
        fixes.assert_not_called()

    def test_registration_failure_rolls_back_installed_hooks(self):
        os.environ["FC1_TREE64"] = "1"
        plugin, _ = self.load_plugin()
        target = SimpleNamespace(value="original")

        def install(config):
            patch_attribute(target, "value", "patched")

        with patch.object(plugin, "_install_fixes"), patch.object(plugin, "_install_tree_hooks", install):
            with patch.object(plugin.SpeculativeAlgorithm, "register", side_effect=RuntimeError("registry error")):
                with self.assertRaisesRegex(RuntimeError, "registry error"):
                    plugin.register()
            self.assertEqual(target.value, "original")
            self.assertFalse(plugin._tree_installed)
            plugin.register()
        self.assertEqual(target.value, "patched")

    @unittest.skipIf(importlib.util.find_spec("sglang") is None, "needs SGLang")
    def test_generated_worker_uses_the_iteration_plan(self):
        from ax_engine_sglang import worker_gen

        source = worker_gen.generate()
        self.assertNotIn("kv_loc_plan", source)
        self.assertIn("iteration_ids", source)
        self.assertIn("positions_2d = positions_2d[:, :block_size].contiguous()", source)
        compile(source, "<generated-tree-worker>", "exec")

    def test_capture_routes_only_tree_runners_to_tree_metadata(self):
        os.environ["FC1_BRANCH_PILOT"] = "1"
        plugin, _ = self.load_plugin()
        from ax_engine_sglang import runtime

        class Runner:
            def __init__(self, algorithm, draft=False):
                self.model_runner = SimpleNamespace(
                    is_draft_worker=draft, server_args=SimpleNamespace(speculative_algorithm=algorithm))
                self.buffers = SimpleNamespace(custom_mask=None)
                self.speculative_num_draft_tokens = 16
                self.capture_bs = self.compile_bs = [1, 2]

            def capture(self):
                return chain.is_tree(), self.get_spec_info(16), self.capture_bs

            def get_spec_info(self, num_tokens, ragged_verify_layout=None):
                return "stock"

            def can_run_graph(self, forward_batch):
                return True

        modules = {
            "torch": ModuleType("torch"),
            "sglang.srt.model_executor.runner.decode_cuda_graph_runner": SimpleNamespace(DecodeCudaGraphRunner=Runner),
            "sglang.srt.speculative.dflash_info": SimpleNamespace(DFlashVerifyInput=type("Verify", (), {})),
            "sglang.srt.speculative.eagle_info": SimpleNamespace(EagleVerifyInput=lambda **kwargs: "tree"),
            "sglang.srt.model_executor.forward_batch_info": SimpleNamespace(CaptureHiddenMode=SimpleNamespace(FULL=1)),
        }
        for name in ("ax_state_cap", "worker_gen", "ax_lattice"):
            modules[name] = SimpleNamespace(install=lambda: None)

        with patch.dict(sys.modules, modules):
            from ax_engine_sglang import ax_chain as chain
            with patch.dict(sys.modules, {"ax_chain": chain}), patch.object(chain, "install", chain._install_main_only), \
                    patch.object(plugin, "_install_tree_fa3"), patch.object(plugin, "_install_fa3_warmup"):
                runtime.activate_worker(SimpleNamespace())
                plugin._install_tree_hooks(get_config())
                self.assertEqual(Runner("EAGLE").capture(), (False, "stock", [1, 2]))
                self.assertEqual(Runner("FC1_DFLASH_TREE").capture(), (True, "tree", [1]))
                current_runtime().kind = "tree"
                chain_runner = Runner("FC1_DFLASH_TREE")
                chain_runner._ax_chain_width = 8
                self.assertEqual(chain_runner.get_spec_info(8, ragged_verify_layout="layout"), "stock")
                self.assertEqual(Runner("FC1_DFLASH_TREE", draft=True).capture(), (False, "stock", [1, 2]))
                self.assertEqual(current_runtime().kind, "tree")
                missing_batch_one = Runner("FC1_DFLASH_TREE")
                missing_batch_one.capture_bs = missing_batch_one.compile_bs = [2, 4]
                with self.assertRaisesRegex(RuntimeError, "batch size 1"):
                    missing_batch_one.capture()
                class GraphRunner(Runner):
                    pass
                class TreeWorker:
                    def init_cuda_graphs(self):
                        pass
                graphs = SimpleNamespace(DFlashTreeWorkerV2=TreeWorker)
                with patch.dict(sys.modules, {
                        "sglang.srt.model_executor.runner.decode_cuda_graph_runner":
                            SimpleNamespace(DecodeCudaGraphRunner=GraphRunner)}):
                    chain._install_graphs(graphs)
                with patch.object(chain, "_TREE", False):
                    unused_main = GraphRunner("FC1_DFLASH_TREE")
                    unused_main.capture_bs = unused_main.compile_bs = [2, 4]
                    self.assertEqual(unused_main.capture(), (False, "stock", []))
                    self.assertFalse(hasattr(unused_main, "max_bs"))
                current_runtime().kind = "chain"
                self.assertTrue(Runner("EAGLE").can_run_graph(None))
                self.assertFalse(Runner("FC1_DFLASH_TREE").can_run_graph(None))
                worker = SimpleNamespace(block_size=16)
                state = activate_worker(worker)
                state.kind, state.host_kv_len = "tree", 128
                chain.begin_round(worker)
                self.assertFalse(chain.is_tree())
                self.assertIsNone(state.host_kv_len)
                state.kind, state.tree_nodes = "btree", 16
                self.assertEqual(plugin._verify_width(None, 32, False), 16)
                chain.begin_round(worker)
                self.assertIsNone(state.tree_nodes)

    def test_kv_trace_can_retry_after_a_partial_install(self):
        from ax_engine_sglang import ax_nxt_debug

        class Draft:
            def prepare_for_decode(self, batch):
                pass

        original = Draft.prepare_for_decode
        modules = {"sglang.srt.speculative.dflash_info_v2": SimpleNamespace(DFlashDraftInputV2=Draft)}
        with patch.dict(sys.modules, modules), patch.object(ax_nxt_debug, "_installed", False):
            with self.assertRaises(AttributeError):
                ax_nxt_debug.install(SimpleNamespace())
            self.assertIs(Draft.prepare_for_decode, original)
            self.assertFalse(ax_nxt_debug._installed)

    def test_state_cap_import_failure_does_not_mark_installed(self):
        from ax_engine_sglang import ax_state_cap
        with patch.object(ax_state_cap, "POS", 8), patch.object(ax_state_cap, "_installed", False), patch.dict(sys.modules, {"sglang.srt.mem_cache.kv_cache_configurator": None}):
            for _ in range(2):
                with self.assertRaises(ImportError):
                    ax_state_cap.install()
                self.assertFalse(ax_state_cap._installed)

    def test_state_cap_failed_second_patch_leaves_first_untouched(self):
        from ax_engine_sglang import ax_state_cap
        class Pool:
            pass
        class Budget:
            pass
        modules = {
            "sglang.srt.mem_cache.memory_pool": SimpleNamespace(MambaPool=Pool),
            "sglang.srt.mem_cache.kv_cache_configurator": SimpleNamespace(KVCacheConfigurator=Budget),
        }
        original = Pool.__init__
        with patch.object(ax_state_cap, "POS", 8), patch.object(ax_state_cap, "_installed", False), patch.dict(sys.modules, modules), patch.object(ax_state_cap, "_rebuild", side_effect=[lambda self: None, RuntimeError("budget anchor")]):
            with self.assertRaisesRegex(RuntimeError, "budget anchor"):
                ax_state_cap.install()
            self.assertIs(Pool.__init__, original)
            self.assertFalse(ax_state_cap._installed)

    def test_state_cap_guards_verify_wider_than_the_cache(self):
        from ax_engine_sglang import ax_state_cap

        class Rows:
            def __init__(self, values):
                self.values, self.shape = list(values), (len(values),)

            def new_full(self, shape, value):
                return Rows([value] * shape[0])

        seen = []
        verify = ax_state_cap.guard_verify(lambda self, **kw: seen.append(kw["intermediate_state_indices"].values))
        cache = SimpleNamespace(shape=(9, 8, 48, 128, 128))   # 8 slots + pad row, 8 positions each
        verify(None, intermediate_states_buffer=cache, intermediate_state_indices=Rows(range(8)), cache_steps=8)
        self.assertEqual(seen[-1], list(range(8)))   # a chain round inside the cap is untouched
        with self.assertRaisesRegex(RuntimeError, "AX_SSM_POSITIONS"):
            verify(None, intermediate_states_buffer=cache, intermediate_state_indices=Rows(range(8)), cache_steps=32)
        dummy = ax_state_cap.mark_dummy_run(lambda self: verify(
            None, intermediate_states_buffer=cache, intermediate_state_indices=Rows(range(8)), cache_steps=32))
        dummy(None)
        self.assertEqual(seen[-1], [-1] * 8)   # the warmup dummy skips every snapshot
        self.assertEqual(ax_state_cap._dummy_runs[0], 0)

    def test_dflash_worker_options_are_refused_on_the_tree_worker(self):
        tree = {"AX_GDN_CHAIN_REPLAY": "1", "FC1_FUSED": "1", "AX_CHAIN_WIDTH": "8", "AX_SSM_POSITIONS": "8"}
        PluginConfig.from_env(tree)
        for name in ("AX_DFLASH_KV_GRAPH", "AX_DFLASH_KV_DIRECT", "AX_DFLASH_PLAN_REUSE"):
            with self.subTest(name=name):
                PluginConfig.from_env({"AX_GDN_CHAIN_REPLAY": "1", name: "1"})
                with self.assertRaisesRegex(ValueError, f"{name} works with .*DFLASH only"):
                    PluginConfig.from_env({**tree, name: "1"})

    def test_state_cap_refuses_the_unified_arena(self):
        from ax_engine_sglang.config import server_args_error
        config = PluginConfig(ssm_positions=8, fused=True)
        launch = dict(disable_radix_cache=True, tp_size=1, pp_size=1, dp_size=1)
        self.assertIsNone(server_args_error(config, SimpleNamespace(**launch)))
        self.assertIn("--enable-unified-memory",
                      server_args_error(config, SimpleNamespace(**launch, enable_unified_memory=True)))

    def test_state_cap_budget_only_removes_snapshot_bytes(self):
        params = SimpleNamespace(
            layers=[0, 1],
            shape=SimpleNamespace(temporal=(4, 8, 2)),
            dtype=SimpleNamespace(temporal=SimpleNamespace(itemsize=4)),
        )
        with patch.object(ax_state_cap, "POS", 8):
            per_position = 2 * 4 * 8 * 2 * 4
            for conv_bytes in (1024, 4096):  # deduplicated and dense layouts
                for width in (4, 8, 32):
                    reserved = ax_state_cap.snapshot_bytes(params, width, conv_bytes + width * per_position)
                    self.assertEqual(reserved, conv_bytes + min(width, 8) * per_position)


if __name__ == "__main__":
    unittest.main()
