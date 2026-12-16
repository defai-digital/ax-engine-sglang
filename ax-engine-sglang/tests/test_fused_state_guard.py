"""The fused tree refuses GDN state it would index out of bounds (TP/PP ranks, wrong AX_GDN_* values)."""
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))


def _load_fused(environ):
    """Load fc1_fused with Triton and the kernel modules stubbed: only the Python state check runs."""
    triton = ModuleType("triton")
    triton.jit = lambda fn=None, **kw: fn if fn is not None else (lambda f: f)
    language = ModuleType("triton.language")
    language.constexpr = object
    triton.language = language
    kernels = ModuleType("ax_btree_kernels")
    kernels.snapshot_block = kernels.snapshot_grid = lambda *args, **kw: None
    stubs = {"triton": triton, "triton.language": language, "tree_kernels": ModuleType("tree_kernels"),
             "ax_btree_kernels": kernels, "torch": sys.modules.get("torch") or ModuleType("torch")}
    from ax_engine_sglang.config import get_config
    with patch.dict(os.environ, environ, clear=True), patch.dict(sys.modules, stubs):
        get_config.cache_clear()
        try:
            spec = importlib.util.spec_from_file_location("fc1_fused_guard_test",
                                                          PACKAGE / "ax_engine_sglang/fc1_fused.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        finally:
            get_config.cache_clear()
    return module


def _pool(shape):
    temporal = SimpleNamespace(shape=shape)
    state = SimpleNamespace(temporal=temporal)
    return SimpleNamespace(mamba_pool=SimpleNamespace(get_speculative_mamba2_params_all_layers=lambda: state))


class FusedStateGuardTests(unittest.TestCase):
    ENV = {"AX_GDN_LAYERS": "48", "AX_GDN_HEADS": "48"}

    def test_full_state_passes_and_each_pool_is_checked(self):
        fused = _load_fused(self.ENV)
        pool = _pool((48, 9, 48, 128, 128))
        temporal = pool.mamba_pool.get_speculative_mamba2_params_all_layers().temporal
        self.assertIs(fused._spec_state(pool).temporal, temporal)
        self.assertIs(fused._CHECKED_STATE, temporal)
        self.assertIs(fused._spec_state(pool).temporal, temporal)     # the same pool is not checked again
        # Another worker's pool in the same process is checked on its own.
        with self.assertRaisesRegex(RuntimeError, "supports TP1 and PP1"):
            fused._spec_state(_pool((24, 9, 48, 128, 128)))
        self.assertIs(fused._CHECKED_STATE, temporal)

    def test_partial_or_mismatched_state_is_refused(self):
        for shape in ((48, 9, 24, 128, 128),    # a TP2 rank holds half the value heads
                      (24, 9, 48, 128, 128),    # a PP2 rank holds half the layers
                      (48, 9, 48, 64, 128),     # another head width
                      (48, 9, 48, 128)):        # another layout
            with self.subTest(shape=shape):
                fused = _load_fused(self.ENV)
                with self.assertRaisesRegex(RuntimeError, "supports TP1 and PP1"):
                    fused._spec_state(_pool(shape))
                self.assertIsNone(fused._CHECKED_STATE)

    def test_verify_layers_are_checked_before_their_kernels(self):
        fused = _load_fused(self.ENV)

        def shapes(heads=48, q_width=128, v_width=128, pool=(9, 48, 128, 128)):
            q = SimpleNamespace(shape=(1, 32, 16, q_width))
            v = SimpleNamespace(shape=(1, 32, heads, v_width))
            return q, v, SimpleNamespace(shape=pool, dim=lambda: len(pool))

        fused._check_layer({}, *shapes())
        for kw in ({"heads": 24, "pool": (9, 24, 128, 128)},     # a TP2 rank's value heads
                   {"q_width": 64}, {"v_width": 64}, {"pool": (9, 48, 128, 64)}, {"pool": (48, 128, 128)}):
            with self.subTest(kw=kw), self.assertRaisesRegex(RuntimeError, "value heads of 128 x 128"):
                fused._check_layer({}, *shapes(**kw))
        with self.assertRaisesRegex(RuntimeError, "48 Gated-DeltaNet layers"):
            fused._check_layer(dict.fromkeys(range(48)), *shapes())


class FusedLaunchRuleTests(unittest.TestCase):
    def test_fused_tree_refuses_tensor_and_pipeline_parallel_launches(self):
        from ax_engine_sglang.config import PluginConfig, server_args_error
        fused = PluginConfig.from_env({"AX_LATTICE": "1", "FC1_TREE64": "1", "FC1_BRANCH_PILOT": "1",
                                       "FC1_TREE_N": "32", "FC1_DRAFT_BLOCK": "16", "FC1_FUSED": "1",
                                       "AX_SSM_POSITIONS": "8", "AX_CHAIN_WIDTH": "8"})
        base = dict(disable_radix_cache=True, speculative_num_draft_tokens=16)
        # The review's case: TP2 with the radix cache off passed every earlier rule.
        for parallel in ({"tp_size": 2}, {"pp_size": 2}):
            with self.subTest(parallel=parallel):
                self.assertIn("FC1_FUSED=1 (the fused tree) supports TP1 and PP1",
                              server_args_error(fused, SimpleNamespace(**base, **parallel)))
        self.assertIsNone(server_args_error(fused, SimpleNamespace(**base, tp_size=1, pp_size=1)))
        # Data-parallel ranks each hold the whole model.
        self.assertIsNone(server_args_error(fused, SimpleNamespace(**base, dp_size=2)))
        unfused = PluginConfig.from_env({"AX_CHAIN_WIDTH": "8"})
        self.assertIsNone(server_args_error(unfused, SimpleNamespace(**base, tp_size=2)))
        # Launch defaults set FC1_FUSED=1 on chain-only tree launches too; they never run the fused tree.
        chain_only = PluginConfig.from_env({"FC1_TREE64": "1", "FC1_BRANCH_PILOT": "1", "FC1_TREE_N": "16",
                                            "FC1_DRAFT_BLOCK": "16", "FC1_FUSED": "1", "AX_TREE": "0"})
        self.assertIsNone(server_args_error(chain_only, SimpleNamespace(**base, tp_size=2)))
        # With the radix cache on, TP2 hears about the fused tree first, not a radix-cache fix that cannot help.
        self.assertIn("FC1_FUSED=1 (the fused tree) supports TP1 and PP1",
                      server_args_error(fused, SimpleNamespace(speculative_num_draft_tokens=16, tp_size=2)))


if __name__ == "__main__":
    unittest.main()
