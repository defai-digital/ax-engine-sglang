"""AX_GDN_PREFILL_POOL: Q/K/V prepare only takes shapes its one-launch kernel fills completely."""
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
triton = types.ModuleType("triton")
triton.jit = lambda **kwargs: (lambda fn: fn)
triton.next_power_of_2 = lambda n: 1 << (n - 1).bit_length()
language = types.ModuleType("triton.language")
language.constexpr = int
stubs = {"torch": types.ModuleType("torch"), "triton": triton, "triton.language": language}
with patch.dict(sys.modules, stubs):
    from ax_engine_sglang.ax_gdn_qkv_prepare import fusable


class Tensor:
    def __init__(self, shape, *, strides=(10240, 128, 1), contiguous=False):
        self.shape, self.ndim, self._strides = tuple(shape), len(shape), strides
        self.dtype, self.device, self._contiguous = "bf16", "cuda", contiguous

    def stride(self, dim):
        return self._strides[dim]

    def is_contiguous(self):
        return self._contiguous


class FusableTests(unittest.TestCase):
    def test_supported_strided_views(self):
        q, k = Tensor((7, 16, 128)), Tensor((7, 16, 128))
        self.assertTrue(fusable(q, k, Tensor((7, 48, 128))))

    def test_partial_value_head_tile_falls_back(self):
        q, k = Tensor((7, 16, 128)), Tensor((7, 16, 128))
        self.assertFalse(fusable(q, k, Tensor((7, 24, 128))))

    def test_mismatched_value_width_falls_back(self):
        q, k = Tensor((7, 16, 128)), Tensor((7, 16, 128))
        self.assertFalse(fusable(q, k, Tensor((7, 16, 64))))

    def test_int32_token_offset_and_contiguous_inputs_fall_back(self):
        q, k = Tensor((300000, 16, 128)), Tensor((300000, 16, 128))
        self.assertFalse(fusable(q, k, Tensor((300000, 48, 128))))
        q, k = Tensor((1000000, 16, 128), strides=(2048, 128, 1)), Tensor((1000000, 16, 128), strides=(2048, 128, 1))
        self.assertFalse(fusable(q, k, Tensor((1000000, 48, 128), strides=(2048, 128, 1))))
        q, k = Tensor((7, 16, 128), contiguous=True), Tensor((7, 16, 128), contiguous=True)
        self.assertFalse(fusable(q, k, Tensor((7, 48, 128), contiguous=True)))

    def test_zero_token_stride_and_invalid_head_width_fall_back(self):
        q, k = Tensor((7, 16, 128), strides=(0, 128, 1)), Tensor((7, 16, 128), strides=(0, 128, 1))
        self.assertFalse(fusable(q, k, Tensor((7, 48, 128), strides=(0, 128, 1))))
        q, k = Tensor((7, 16, 96)), Tensor((7, 16, 96))
        self.assertFalse(fusable(q, k, Tensor((7, 48, 96))))


if __name__ == "__main__":
    unittest.main()
