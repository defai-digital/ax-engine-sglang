"""AX_GDN_PREFILL_GRAPH: static per-bucket tables and backend support for the captured GDN extend, offline."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ax_engine_sglang.ax_gdn_prefill_graph import GDNPrefillGraphMetadata, launch_exact, launch_padded, supported
from ax_engine_sglang.config import PluginConfig

try:
    import numpy as np
except ImportError:  # the tables are built with numpy, as in SGLang's kda_prefill_graph
    np = None
try:
    import torch
except ImportError:
    torch = None

PAD = -1


def tables(num_tokens, lens, cap=8, block_m=8):
    meta = GDNPrefillGraphMetadata.__new__(GDNPrefillGraphMetadata)
    meta.num_tokens, meta.max_seqs = num_tokens, max(1, min(num_tokens, cap))
    meta.max_conv_blocks = -(-num_tokens // block_m) + meta.max_seqs
    meta.block_m, meta.pad_slot_id, meta.np = block_m, PAD, np
    flat = meta.host_tables(lens)
    s = meta.max_seqs + 1
    return meta, list(flat[:s]), [tuple(r) for r in flat[s:s + 2 * meta.max_conv_blocks].reshape(-1, 2)], flat[-1]


@unittest.skipIf(np is None, "numpy not installed")
class Tables(unittest.TestCase):
    def test_one_sequence_pads_empty_sequences_and_conv_rows(self):
        meta, cu, conv, total = tables(32, [20])
        self.assertEqual(cu, [0, 20, 20, 20, 20, 20, 20, 20, 20])
        self.assertEqual(conv[:3], [(0, 0), (0, 1), (0, 2)])
        self.assertTrue(all(row == (PAD, 0) for row in conv[3:]))
        self.assertEqual(len(conv), 32 // 8 + 8)
        self.assertEqual(total, 20)

    def test_several_sequences(self):
        _, cu, conv, total = tables(64, [9, 1, 16])
        self.assertEqual(cu[:4], [0, 9, 10, 26])
        self.assertEqual(cu[4:], [26] * 5)
        self.assertEqual(conv[:5], [(0, 0), (0, 1), (1, 0), (2, 0), (2, 1)])
        self.assertEqual(conv[5], (PAD, 0))
        self.assertEqual(total, 26)

    def test_small_bucket_caps_sequences_at_its_tokens(self):
        meta, cu, _, _ = tables(4, [3])
        self.assertEqual(meta.max_seqs, 4)
        self.assertEqual(cu, [0, 3, 3, 3, 3])

    def test_can_fit(self):
        meta, *_ = tables(16, [1])
        self.assertTrue(meta.can_fit([8, 8]))
        self.assertFalse(meta.can_fit([9, 8]))
        self.assertFalse(meta.can_fit([1] * 9))


@unittest.skipIf(np is None or torch is None, "numpy and torch not installed")
class Fill(unittest.TestCase):
    def test_replay_refreshes_one_static_padding_mask(self):
        meta = GDNPrefillGraphMetadata(num_tokens=16, max_seqs_cap=8, cache_index_dtype=torch.int32,
                                       device="cpu", torch=torch, np=np, block_m=8, pad_slot_id=-1)
        mask = meta.pad_mask
        with patch.object(torch.Tensor, "pin_memory", lambda tensor: tensor):
            meta.fill(extend_seq_lens=[9, 1], cache_indices=torch.tensor([3, 4], dtype=torch.int32),
                      extend_prefix_lens=torch.tensor([0, 5], dtype=torch.int32))
            self.assertEqual(meta.pad_mask.tolist(), [False] * 10 + [True] * 6)
            self.assertEqual(meta.state_indices[:3].tolist(), [3, 4, 0])
            self.assertEqual(meta.has_initial_state[:3].tolist(), [False, True, False])
            meta.fill(extend_seq_lens=[3], cache_indices=torch.tensor([7], dtype=torch.int32),
                      extend_prefix_lens=torch.tensor([4], dtype=torch.int32))
        self.assertIs(meta.pad_mask, mask)
        self.assertEqual(meta.pad_mask.tolist(), [False] * 3 + [True] * 13)
        self.assertEqual(meta.state_indices[:3].tolist(), [7, 0, 0])
        self.assertEqual(meta.has_initial_state[:3].tolist(), [True, False, False])
        with patch.object(torch.Tensor, "pin_memory", lambda tensor: tensor):
            meta.fill(extend_seq_lens=[16], cache_indices=torch.tensor([9], dtype=torch.int32),
                      extend_prefix_lens=torch.tensor([0], dtype=torch.int32))
        self.assertFalse(meta.pad_mask.any())


class Launch(unittest.TestCase):
    """FlashInfer between segments takes the batch's sequences, captured it takes every table slot."""

    def setUp(self):
        self.calls = []
        self.meta = SimpleNamespace(num_seqs=2, cu_seqlens="cu[:9]", state_indices="slots[:8]",
                                    cu_views=[None] + [f"cu[:{n + 1}]" for n in range(1, 9)],
                                    state_views=[None] + [f"slots[:{n}]" for n in range(1, 9)])

    def launch(self, fn):
        fn(lambda **kw: self.calls.append(kw), self.meta, "q", "k", "v", "g", "beta", "pool", "out")
        (kw,) = self.calls
        self.assertEqual((kw["q"], kw["k"], kw["v"], kw["g"], kw["beta"]), ("q", "k", "v", "g", "beta"))
        self.assertEqual((kw["initial_state"], kw["output_state"], kw["output"]), ("pool", "pool", "out"))
        self.assertTrue(kw["output_final_state"])
        self.assertFalse(kw["use_qk_l2norm_in_kernel"])
        return kw["cu_seqlens"], kw["state_indices"]

    def test_exact_reads_the_batch_prefix(self):
        self.assertEqual(self.launch(launch_exact), ("cu[:3]", "slots[:2]"))

    def test_padded_reads_every_slot(self):
        self.assertEqual(self.launch(launch_padded), ("cu[:9]", "slots[:8]"))


class Support(unittest.TestCase):
    class Kernel:
        use_state_pool = True
        _prefill_needs_fp32_state = False

    def backend(self, kernel=None, mis=False, dtype="fp32"):
        pool = SimpleNamespace(mamba_pool=SimpleNamespace(mamba_cache=SimpleNamespace(temporal=SimpleNamespace(dtype=dtype))))
        return SimpleNamespace(kernel_dispatcher=SimpleNamespace(extend_kernel=kernel or self.Kernel()), enable_mis=mis,
                               req_to_token_pool=pool)

    def test_flashinfer_pool_kernel_without_extra_buffer(self):
        self.assertTrue(supported(self.backend(), self.Kernel, extra_buffer=False, fp32="fp32"))

    def test_refused(self):
        self.assertFalse(supported(self.backend(), self.Kernel, extra_buffer=True, fp32="fp32"))
        self.assertFalse(supported(self.backend(mis=True), self.Kernel, extra_buffer=False, fp32="fp32"))
        self.assertFalse(supported(self.backend(kernel=object()), self.Kernel, extra_buffer=False, fp32="fp32"))
        hopper = self.Kernel(); hopper.use_state_pool = False
        self.assertFalse(supported(self.backend(kernel=hopper), self.Kernel, extra_buffer=False, fp32="fp32"))
        sm120 = self.Kernel(); sm120._prefill_needs_fp32_state = True
        self.assertFalse(supported(self.backend(kernel=sm120), self.Kernel, extra_buffer=False, fp32="fp32"))
        # SGLang runs the FlashInfer extend on a bf16 pool on SM100; the captured path needs fp32.
        self.assertFalse(supported(self.backend(dtype="bf16"), self.Kernel, extra_buffer=False, fp32="fp32"))
        self.assertFalse(supported(SimpleNamespace(kernel_dispatcher=SimpleNamespace(extend_kernel=self.Kernel()),
                                                   enable_mis=False), self.Kernel, extra_buffer=False, fp32="fp32"))

    def test_flag(self):
        self.assertTrue(PluginConfig.from_env({"AX_GDN_PREFILL_GRAPH": "1"}).gdn_prefill_graph)
        self.assertFalse(PluginConfig.from_env({}).gdn_prefill_graph)


if __name__ == "__main__":
    unittest.main()
