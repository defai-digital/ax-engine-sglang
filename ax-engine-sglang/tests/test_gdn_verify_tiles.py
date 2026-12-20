"""Offline launch selection for the GDN verify and state update kernels."""
from concurrent.futures import ThreadPoolExecutor
import importlib.util
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ax_engine_sglang.ax_gdn_verify_tiles import (
    CONV_TILE, RING_BLOCK_V, ConvUpdateKernel, _select_with_ring_tile, _wrap_ring, ring_verify_call,
    tree_conv_tile, tree_finish_launch, tree_gdn_launch, tree_snapshot_tile,
)
from ax_engine_sglang.config import PluginConfig

torch = SimpleNamespace(float32="fp32", bfloat16="bf16")


def tensor(dtype="fp32", shape=(1, 64, 48, 128)):
    return SimpleNamespace(dtype=dtype, shape=shape)


def ring_kwargs(**extra):
    return {"cache_ring": True, "initial_state_source": tensor(), "v": tensor(), "is_kda": False, **extra}


class InverseBenchmark(unittest.TestCase):
    def test_keeps_real_intermediate_and_detects_a_missed_launch(self):
        path = Path(__file__).resolve().parents[2] / "benchmarks/sglang/bench_tree_finish.py"
        spec = importlib.util.spec_from_file_location("bench_tree_finish", path)
        bench = importlib.util.module_from_spec(spec)
        fake_torch = SimpleNamespace(inference_mode=lambda: lambda fn: fn)
        calls = []

        def invert(matrix, nodes, *, direct_rows):
            calls.append((matrix, nodes, direct_rows))

        module = SimpleNamespace(invert_blocks=invert)
        with patch.object(sys, "path", sys.path.copy()), patch.dict(
            sys.modules, {"torch": fake_torch, "fc1_block_inverse": module}
        ):
            spec.loader.exec_module(bench)

            def verify(matrix, launch):
                module.invert_blocks(matrix, 32, direct_rows=True)
                return ("output",)

            bench.verify_layer = verify
            matrix = object()
            self.assertEqual(bench.verify_with_inverse(matrix, {"direct_rows": True}), ("output", matrix))
            self.assertEqual(calls, [(matrix, 32, True)])
            self.assertIs(module.invert_blocks, invert)
            with self.assertRaisesRegex(ValueError, "dispatch"):
                bench.verify_with_inverse(matrix, {})
            self.assertIs(module.invert_blocks, invert)
            self.assertEqual(len(calls), 1)


class TreeFinish(unittest.TestCase):
    def select(self, capability=(11, 0), nodes=32, batch=4, **extra):
        rows = batch * nodes
        args = dict(q=tensor("bf16", (1, rows, 16, 128)), v=tensor("bf16", (1, rows, 48, 128)),
                    state=tensor("fp32", (9, 48, 128, 128)))
        return tree_finish_launch(capability, nodes, torch=torch, **{**args, **extra})

    def test_thor_single_and_batched_tree_launches(self):
        for nodes in (16, 32):
            for batch in range(1, 9):
                width = 128 if nodes == 32 and batch >= 4 else 64
                self.assertEqual(self.select(nodes=nodes, batch=batch), {"BV": width, "finish_warps": 4})

    def test_direct_inverse_is_independent_and_scoped_to_measured_tree_shapes(self):
        self.assertFalse(PluginConfig.from_env({}).gdn_tree_inverse)
        config = PluginConfig.from_env({"AX_GDN_TREE_INVERSE": "1"})
        self.assertTrue(config.gdn_tree_inverse)
        self.assertFalse(config.gdn_tree_finish)

        def launch(sm=(11, 0), nodes=32, batch=4, dtype="bf16", finish=False, inverse=True):
            rows = batch * nodes
            return tree_gdn_launch(sm, nodes, tensor(dtype, (1, rows, 16, 128)),
                                   tensor(dtype, (1, rows, 48, 128)), tensor("fp32", (9, 48, 128, 128)),
                                   torch, finish=finish, inverse=inverse)

        for nodes in (16, 32):
            for batch in range(1, 9):
                opts = dict(nodes=nodes, batch=batch)
                reference = self.select(**opts)
                self.assertEqual(launch(**opts), {"direct_rows": True})
                self.assertEqual(launch(**opts, inverse=False), {})
                self.assertEqual(launch(**opts, finish=True, inverse=False), reference)
                self.assertEqual(launch(**opts, finish=True), dict(reference, direct_rows=True))
        for sm in (None, (10, 0), (11, 1), (12, 0)):
            self.assertEqual(launch(sm=sm), {})
        for override in (dict(nodes=64), dict(batch=9), dict(batch=0), dict(dtype="fp16")):
            self.assertEqual(launch(**override), {})

    def test_disabled_and_unmeasured_launches_keep_callers_warp_count(self):
        for capability in (None, (10, 0), (11, 1), (12, 0)):
            self.assertEqual(self.select(capability=capability), {})
        for args in (dict(nodes=64), dict(batch=0), dict(batch=9),
                     dict(q=tensor("bf16", (1, 127, 16, 128)), v=tensor("bf16", (1, 127, 48, 128))),
                     dict(q=tensor("bf16", (1, 128, 8, 128))), dict(v=tensor("bf16", (1, 128, 48, 64))),
                     dict(v=tensor("bf16", (1, 128, 32, 128))), dict(v=tensor("bf16", (1, 32, 48, 128))),
                     dict(q=tensor("fp16", (1, 128, 16, 128))), dict(v=tensor("fp16", (1, 128, 48, 128))),
                     dict(state=tensor("bf16", (9, 48, 128, 128))), dict(state=tensor("fp32", (9, 32, 128, 128)))):
            with self.subTest(args=args):
                self.assertEqual(self.select(**args), {})

    def test_independent_of_ring_and_conv(self):
        tree = PluginConfig.from_env({"AX_GDN_TREE_FINISH": "1"})
        self.assertTrue(tree.gdn_tree_finish)
        self.assertFalse(tree.gdn_verify_tiles)
        self.assertFalse(tree.gdn_tree_conv)
        self.assertFalse(tree.gdn_tree_snapshot)
        self.assertFalse(PluginConfig.from_env({"AX_GDN_VERIFY_TILES": "1"}).gdn_tree_finish)

    def test_group_nodes_only_for_the_thor_projection(self):
        config = PluginConfig.from_env({"AX_GDN_TREE_CONV": "1"})
        self.assertTrue(config.gdn_tree_conv)
        self.assertFalse(config.gdn_verify_conv)
        self.assertFalse(config.gdn_tree_finish)

        def select(sm=(11, 0), nodes=32, batch=8, channels=10240, dtype="bf16", pitch=16384,
                   window_stride=(30720, 3, 1), state_stride=(3, 1), bias=None, width=4):
            x = tensor(dtype, (batch, channels, nodes))
            x.stride = lambda: (nodes * pitch, 1, pitch)
            state = tensor("bf16", (9, channels, 3))
            state.stride = lambda: (channels * 3, *state_stride)
            window = tensor("bf16", (9, 32, channels, 3))
            window.stride = lambda: (32 * channels * 3, *window_stride)
            return tree_conv_tile(sm, x, state, tensor("bf16", (channels, width)), bias, window, torch)

        for nodes in (16, 32):
            for batch in range(1, 9):
                self.assertEqual(select(nodes=nodes, batch=batch), 4)
        for args in (dict(sm=None), dict(sm=(10, 0)), dict(sm=(12, 0)), dict(nodes=64), dict(channels=4096),
                     dict(batch=0), dict(batch=9), dict(pitch=10240), dict(bias=object()), dict(width=3),
                     dict(dtype="fp32"), dict(window_stride=(1, 18, 1)), dict(state_stride=(1, 10240))):
            with self.subTest(args=args):
                self.assertEqual(select(**args), 1)

    def test_persistent_snapshot_tile(self):
        def width(sm=(11, 0), nodes=32, layers=48, heads=48, dtype="fp32", stride=(128, 1), path=(8, 16)):
            state = tensor(dtype, (layers, 9, heads, 128, 128))
            state.stride = lambda: (9 * heads * 16384, heads * 16384, 16384, *stride)
            return tree_snapshot_tile(sm, nodes, state, SimpleNamespace(shape=path, ndim=len(path)), torch)

        for shape in ((1, 16), (2, 15), (4, 8), (8, 16)):
            self.assertEqual(width(path=shape), 128)
            self.assertEqual(width(nodes=16, path=shape), 128)
        for args in (dict(sm=None), dict(sm=(10, 0)), dict(sm=(12, 0)), dict(nodes=64), dict(layers=24),
                     dict(heads=32), dict(dtype="bf16"), dict(stride=(1, 128)), dict(path=(9, 16)),
                     dict(path=(2, 32)), dict(path=(8,)), dict(path=(0, 16)), dict(path=(1, 0))):
            with self.subTest(args=args):
                self.assertEqual(width(**args), 32)


class RingVerify(unittest.TestCase):
    def setUp(self):
        self.native = lambda *a, **k: (32, 1)
        self.select = _select_with_ring_tile(self.native)
        self.seen = []

        def original(*args, **kwargs):
            self.seen.append(self.select(8, 16, 48, 128, 128, False))
            return "o"

        self.call = _wrap_ring(original, torch)

    def test_fp32_ring_verify_runs_the_narrow_tile_then_resets_the_call_local_state(self):
        self.assertEqual(self.call(**ring_kwargs()), "o")
        self.assertEqual(self.seen, [(RING_BLOCK_V, 1)])
        self.assertEqual(self.select(), (32, 1))

    def test_other_calls_keep_sglang_selection(self):
        for kwargs in (ring_kwargs(cache_ring=False), ring_kwargs(is_kda=True),
                       ring_kwargs(initial_state_source=tensor("bf16")), ring_kwargs(intermediate_states_buffer=object()),
                       ring_kwargs(match_cutedsl_decode=True)):
            self.assertFalse(ring_verify_call(kwargs, torch))
            self.call(**kwargs)
        self.call("positional")
        self.assertEqual(self.seen, [(32, 1)] * 6)

    def test_call_local_state_reset_after_an_error(self):
        def failing(**kwargs):
            raise RuntimeError("launch")

        call = _wrap_ring(failing, torch)
        with self.assertRaises(RuntimeError):
            call(**ring_kwargs())
        self.assertEqual(self.select(), (32, 1))

    def test_nested_unrelated_call_keeps_the_native_tile_and_restores_the_outer_tile(self):
        seen = []

        def original(**kwargs):
            seen.append(self.select())
            if kwargs.get("nested"):
                self.call(**ring_kwargs(cache_ring=False))
                seen.append(self.select())

        self.call = _wrap_ring(original, torch)
        self.call(**ring_kwargs(nested=True))
        self.assertEqual(seen, [(RING_BLOCK_V, 1), (32, 1), (RING_BLOCK_V, 1)])
        self.assertEqual(self.select(), (32, 1))

    def test_concurrent_unrelated_call_keeps_the_native_tile(self):
        entered, release = threading.Event(), threading.Event()
        seen = []

        def original(**kwargs):
            seen.append(self.select())
            if kwargs.get("pause"):
                entered.set()
                assert release.wait(2)
                seen.append(self.select())

        call = _wrap_ring(original, torch)
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(call, **ring_kwargs(pause=True))
            try:
                self.assertTrue(entered.wait(2))
                call(**ring_kwargs(cache_ring=False))
            finally:
                release.set()
            future.result(timeout=2)
        self.assertEqual(seen, [(RING_BLOCK_V, 1), (32, 1), (RING_BLOCK_V, 1)])
        self.assertEqual(self.select(), (32, 1))

    def test_flag(self):
        self.assertTrue(PluginConfig.from_env({"AX_GDN_VERIFY_TILES": "1"}).gdn_verify_tiles)
        self.assertFalse(PluginConfig.from_env({}).gdn_verify_tiles)


class Kernel:
    def __init__(self):
        self.calls, self.fn = [], "jit"

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.calls.append((grid, args, kwargs))


class ConvTile(unittest.TestCase):
    def test_window_saving_launch_takes_the_tile(self):
        kernel = Kernel()
        ConvUpdateKernel(kernel)["grid"]("x", SAVE_INTERMEDIATE=True, BLOCK_N=256)
        self.assertEqual(kernel.calls, [("grid", ("x",), {"SAVE_INTERMEDIATE": True, **CONV_TILE})])

    def test_other_launches_unchanged_and_attributes_forwarded(self):
        kernel = Kernel()
        proxy = ConvUpdateKernel(kernel)
        proxy["grid"]("x", SAVE_INTERMEDIATE=False, BLOCK_N=256)
        self.assertEqual(kernel.calls, [("grid", ("x",), {"SAVE_INTERMEDIATE": False, "BLOCK_N": 256})])
        self.assertEqual(proxy.fn, "jit")


if __name__ == "__main__":
    unittest.main()
