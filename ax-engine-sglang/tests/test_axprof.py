"""Check the benchmark profiler without SGLang, PyTorch or a GPU."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


class LatticeProfile(unittest.TestCase):
    def test_wraps_both_builders_and_masks_without_changing_results(self):
        spec = importlib.util.spec_from_file_location(
            "axprof", Path(__file__).resolve().parents[2] / "benchmarks/sglang/axprof.py")
        profiler = importlib.util.module_from_spec(spec)
        with patch("atexit.register"):
            spec.loader.exec_module(profiler)
        profiler.SYNC = profiler.NVTX = False

        class Single:
            def __call__(self, *, root):
                return root

        class Batched:
            def __call__(self, roots):
                return roots

        fast = SimpleNamespace(tree_mask=Mock(return_value="single"))
        batched = SimpleNamespace(BatchedLatticeBuilder=Batched, tree_mask=Mock(return_value="batch"))
        profiler.wrap_lattice(SimpleNamespace(LatticeBuilder=Single), batched, fast)
        self.assertEqual(Single()(root=3), 3)
        self.assertEqual(Batched()([1, 2]), [1, 2])
        self.assertEqual(fast.tree_mask(3), "single")
        self.assertEqual(batched.tree_mask(1, 2), "batch")
        self.assertEqual({name: stat[0] for name, stat in profiler.acc.items()},
                         {"lattice.single": 1, "lattice.batched": 1, "mask.single": 1, "mask.batched": 1})
