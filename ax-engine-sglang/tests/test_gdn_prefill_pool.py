"""AX_GDN_PREFILL_POOL: FlashInfer GDN prefill reads and writes the fp32 state pool in place, offline."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ax_engine_sglang.ax_gdn_prefill_pool import _wrap_extend, pool_call
from ax_engine_sglang.config import PluginConfig


class Tensor:
    def __init__(self, name, shape=(1, 200, 48, 128), dtype="bf16", contiguous=True):
        self.name, self.shape, self.dtype, self.device, self.contiguous = name, shape, dtype, "cuda", contiguous

    def __getitem__(self, index):
        return Tensor(f"{self.name}[{index}]", self.shape[1:], self.dtype, self.contiguous)

    def is_contiguous(self):
        return self.contiguous

    def to(self, dtype):
        return Tensor(f"{self.name}.to({dtype})", self.shape, dtype)

    def clamp(self, min):
        return Tensor(f"{self.name}.clamp({min})", self.shape, self.dtype)

    def view(self, *shape):
        return ("view", self.name, shape)


torch = SimpleNamespace(float32="fp32", exp=lambda t: Tensor(f"exp({t.name})", t.shape, t.dtype))


class Kernel:
    use_state_pool = True
    _prefill_needs_fp32_state = False

    def __init__(self):
        self.calls = []

    def _prefill_fn(self, **kwargs):
        self.calls.append(kwargs)


def args(output=None, states_dtype="fp32", checkpoints=0):
    q = Tensor("q", (1, 200, 16, 128))
    v = Tensor("v", (1, 200, 48, 128))
    return dict(q=q, k=Tensor("k", q.shape), v=v, g=Tensor("g", (1, 200, 48), "fp32"),
                beta=Tensor("beta", (1, 200, 48), "fp32"), ssm_states=Tensor("pool", (12, 48, 128, 128), states_dtype),
                cache_indices=Tensor("ci", (1,), "int32"), query_start_loc=Tensor("qsl", (2,), "int32"),
                num_state_checkpoints=checkpoints,
                output=Tensor("out", (1, 200, 48, 128)) if output is None else output)


class PrefillPool(unittest.TestCase):
    def setUp(self):
        self.fallback = []
        self.prepared = []

        def original(kernel, *a, **kw):
            self.fallback.append(kw)
            return "sglang"

        def prepare(q, k, v):
            self.prepared.append((q.name, k.name, v.name))
            return "qf", "kf", "vf"

        self.extend = _wrap_extend(original, prepare, torch)

    def call(self, kernel, a):
        a = dict(a)
        q, k, v, g, beta = (a.pop(n) for n in ("q", "k", "v", "g", "beta"))
        return self.extend(kernel, q, k, v, g, beta, **a)

    def test_pool_call_passes_the_pool_and_slot_ids(self):
        kernel = Kernel()
        out = self.call(kernel, args())
        self.assertEqual(out, (("view", "out[0]", (1, 200, 48, 128)), None, None))
        (kw,) = kernel.calls
        self.assertIs(kw["initial_state"], kw["output_state"])
        self.assertEqual(kw["initial_state"].name, "pool")
        self.assertEqual(kw["state_indices"].name, "ci.clamp(0)")
        self.assertEqual(kw["cu_seqlens"].name, "qsl")
        self.assertEqual(kw["output"].name, "out[0]")
        self.assertEqual(kw["g"].name, "exp(g[0].to(fp32))")
        self.assertTrue(kw["output_final_state"])
        self.assertFalse(kw["use_qk_l2norm_in_kernel"])
        self.assertEqual(self.prepared, [("q[0]", "k[0]", "v[0]")])
        self.assertEqual(self.fallback, [])

    def test_other_calls_keep_sglang_extend(self):
        cases = [args(states_dtype="bf16"), args(checkpoints=2),
                 args(output=Tensor("out", (1, 199, 48, 128))), args(output=Tensor("out", contiguous=False)),
                 args(output=Tensor("out", dtype="fp16"))]
        none = args(); none["output"] = None
        cases.append(none)
        for a in cases:
            self.assertEqual(self.call(Kernel(), a), "sglang")
        sm120 = Kernel(); sm120._prefill_needs_fp32_state = True
        self.assertEqual(self.call(sm120, args()), "sglang")
        hopper = Kernel(); hopper.use_state_pool = False
        self.assertEqual(self.call(hopper, args()), "sglang")
        self.assertEqual(len(self.fallback), len(cases) + 2)
        self.assertEqual(self.fallback[0]["cache_indices"].name, "ci")

    def test_pool_call_predicate(self):
        a = args()
        self.assertTrue(pool_call(Kernel(), a["q"], a["v"], a["ssm_states"], 0, a["output"], torch))
        self.assertFalse(pool_call(Kernel(), a["q"], a["v"], a["ssm_states"], 0, None, torch))

    def test_flag(self):
        self.assertTrue(PluginConfig.from_env({"AX_GDN_PREFILL_POOL": "1"}).gdn_prefill_pool)
        self.assertFalse(PluginConfig.from_env({}).gdn_prefill_pool)


if __name__ == "__main__":
    unittest.main()
