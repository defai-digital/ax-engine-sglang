import sys
from types import ModuleType, SimpleNamespace
import unittest

try:
    import torch
except ImportError:
    torch = None

from ax_engine_sglang import ax_dflash_sampling


class CudaLogits:
    """CPU logits that report a CUDA device, the only thing the filter reads besides the values."""
    is_cuda = True

    def __init__(self, values):
        self.values = values

    def __truediv__(self, other):
        return self.values / other


def top_k_renorm(probs, top_ks):
    # FlashInfer's cutoff keeps every token tied with the k-th.
    cutoff = torch.stack([row.sort(descending=True).values[k - 1] for row, k in zip(probs, top_ks.tolist())])
    kept = probs.masked_fill(probs < cutoff[:, None], 0)
    return kept / kept.sum(-1, keepdim=True)


def top_p_renorm(probs, top_ps):
    ordered = probs.sort(descending=True).values
    count = (ordered.cumsum(-1) < top_ps[:, None]).sum(-1, keepdim=True)
    kept = probs.masked_fill(probs < ordered.gather(-1, count), 0)
    return kept / kept.sum(-1, keepdim=True)


def request_top_p_renorm(probs, top_ps, sampling_info, renorm):
    rows = sampling_info.request_filtered_rows
    filtered = renorm(probs, top_ps)
    if rows is not None:
        filtered[rows] = probs[rows]
    return filtered


@unittest.skipIf(torch is None, "PyTorch is not installed")
class JointSamplingTests(unittest.TestCase):
    def setUp(self):
        def native(**kwargs):
            return "native"

        names = ("sglang", "sglang.kernels", "sglang.kernels.ops", "sglang.kernels.ops.speculative",
                 "sglang.kernels.ops.speculative.dspark", "sglang.kernels.ops.speculative.dspark.dspark_accept",
                 "sglang.srt", "sglang.srt.runtime_context", "sglang.srt.speculative",
                 "sglang.srt.speculative.dflash_utils", "sglang.srt.speculative.spec_sampling_mask",
                 "sglang.srt.speculative.uno_utils", "sglang.srt.speculative.dspark_components",
                 "sglang.srt.speculative.dspark_components.dspark_verify", "sglang.srt.layers",
                 "sglang.srt.layers.sampling_renorm")
        modules = {name: ModuleType(name) for name in names}
        for name, module in modules.items():
            parent, _, child = name.rpartition(".")
            if parent:
                setattr(modules[parent], child, module)
        self.users = [modules[name] for name in names if name.endswith(
            ("dspark_accept", "dflash_utils", "spec_sampling_mask", "uno_utils", "dspark_verify"))]
        for module in self.users:
            module.build_speculative_verify_target_probs = native
        utils = modules["sglang.srt.speculative.dflash_utils"]
        utils._dflash_top_k_renorm_prob, utils._dflash_top_p_renorm_prob = top_k_renorm, top_p_renorm
        modules["sglang"].__version__ = "1.0.1"
        modules["sglang.srt.layers.sampling_renorm"].request_top_p_renorm = request_top_p_renorm
        self.spec = SimpleNamespace(speculative_algorithm="FC1_DFLASH_TREE")
        self.kernel = SimpleNamespace(sampling_backend="flashinfer")
        context = modules["sglang.srt.runtime_context"]
        context.get_spec = lambda: self.spec
        context.get_exec = lambda: SimpleNamespace(kernel=self.kernel)
        # Restore these names only: patch.dict would also drop the PyTorch modules a test loads lazily,
        # and PyTorch cannot register their operators a second time.
        for name, module in modules.items():
            if name in sys.modules:
                self.addCleanup(sys.modules.__setitem__, name, sys.modules[name])
            else:
                self.addCleanup(sys.modules.pop, name, None)
            sys.modules[name] = module
        ax_dflash_sampling.install()

    def build(self, **changes):
        facts = dict(need_top_k=True, need_top_p=True, need_min_p=False)
        facts.update((k, changes.pop(k)) for k in tuple(changes) if k in facts)
        info = SimpleNamespace(facts=SimpleNamespace(**facts), temperatures=torch.ones(1, 1),
                               top_ks=torch.tensor([2]), top_ps=torch.tensor([0.95]), sampling_seeds=None,
                               request_filtered_rows=None)
        vars(info).update(changes)
        logits = CudaLogits(torch.tensor([[0.4, 0.25, 0.25, 0.1]]).log())
        return self.users[0].build_speculative_verify_target_probs(
            next_token_logits=logits, sampling_info=info, draft_token_num=1, bs=1)

    def test_keeps_tokens_tied_at_the_top_k_cutoff(self):
        self.assertEqual(len({module.build_speculative_verify_target_probs for module in self.users}), 1)
        torch.testing.assert_close(self.build(), torch.tensor([[[0.4, 0.25, 0.25, 0.0]]]) / 0.9)

    def test_watermarked_rows_skip_top_p_only(self):
        top_p = dict(top_ps=torch.tensor([0.3]))
        torch.testing.assert_close(self.build(**top_p), torch.tensor([[[1.0, 0.0, 0.0, 0.0]]]))
        torch.testing.assert_close(self.build(**top_p, request_filtered_rows=torch.tensor([0])),
                                   torch.tensor([[[0.4, 0.25, 0.25, 0.0]]]) / 0.9)

    def test_leaves_other_filters_to_sglang(self):
        for change in (dict(need_top_k=False), dict(need_top_p=False), dict(need_min_p=True),
                       dict(sampling_seeds=torch.tensor([1]))):
            with self.subTest(change=change):
                self.assertEqual(self.build(**change), "native")
        self.kernel.sampling_backend = "pytorch"
        self.assertEqual(self.build(), "native")
        self.kernel.sampling_backend, self.spec.speculative_algorithm = "flashinfer", "DFLASH"
        self.assertEqual(self.build(), "native")


if __name__ == "__main__":
    unittest.main()
