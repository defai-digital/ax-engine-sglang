"""AX_GDN_PREFILL_GRAPH: static per-bucket tables and backend support for the captured GDN extend, offline."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ax_engine_sglang.ax_gdn_prefill_graph import (
    GDNPrefillGraphMetadata, _patch_backend, launch_exact, launch_padded, supported,
)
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
        self.assertFalse(meta.can_fit([9, -1]))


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
            self.assertEqual(meta.state_indices[:3].tolist(), [3, 4, -1])
            self.assertEqual(meta.has_initial_state[:3].tolist(), [False, True, False])
            meta.fill(extend_seq_lens=[3], cache_indices=torch.tensor([7], dtype=torch.int32),
                      extend_prefix_lens=torch.tensor([4], dtype=torch.int32))
        self.assertIs(meta.pad_mask, mask)
        self.assertEqual(meta.pad_mask.tolist(), [False] * 3 + [True] * 13)
        self.assertEqual(meta.state_indices[:3].tolist(), [7, -1, -1])
        self.assertEqual(meta.has_initial_state[:3].tolist(), [True, False, False])
        with patch.object(torch.Tensor, "pin_memory", lambda tensor: tensor):
            meta.fill(extend_seq_lens=[16], cache_indices=torch.tensor([9], dtype=torch.int32),
                      extend_prefix_lens=torch.tensor([0], dtype=torch.int32))
        self.assertFalse(meta.pad_mask.any())

    def test_an_unassigned_row_of_the_batch_takes_the_reserved_slot(self):
        meta = GDNPrefillGraphMetadata(num_tokens=16, max_seqs_cap=4, cache_index_dtype=torch.int32,
                                       device="cpu", torch=torch, np=np, block_m=8, pad_slot_id=-1)
        with patch.object(torch.Tensor, "pin_memory", lambda tensor: tensor):
            meta.fill(extend_seq_lens=[4, 9], cache_indices=torch.tensor([-1, 5], dtype=torch.int32),
                      extend_prefix_lens=torch.tensor([0, 0], dtype=torch.int32))
        self.assertEqual(meta.state_indices.tolist(), [0, 5, -1, -1])
        self.assertEqual(meta.state_views[2].tolist(), [0, 5])

    def test_request_padding_does_not_launch_dummy_sequences(self):
        meta = GDNPrefillGraphMetadata(num_tokens=16, max_seqs_cap=4, cache_index_dtype=torch.int32,
                                       device="cpu", torch=torch, np=np, block_m=8, pad_slot_id=-1)
        with patch.object(torch.Tensor, "pin_memory", lambda tensor: tensor):
            for lengths, count in (([4, 9, 0], 2), ([2, 0], 1), ([0, 0], 0)):
                # Empty request rows can retain a valid slot and a nonzero prefix.
                indices = torch.tensor([3, 1][:count] + [7] * (len(lengths) - count))
                meta.fill(extend_seq_lens=lengths, cache_indices=indices,
                          extend_prefix_lens=torch.full((len(lengths),), 5, dtype=torch.int32))
                self.assertEqual(meta.num_seqs, count)
                self.assertEqual(meta.pad_mask.sum(), 16 - sum(lengths))
                self.assertEqual(meta.cache_indices.tolist(), [3, 1][:count] + [-1] * (4 - count))
                self.assertEqual(meta.state_indices.tolist(), [3, 1][:count] + [-1] * (4 - count))
                self.assertEqual(meta.has_initial_state.tolist(), [True] * count + [False] * (4 - count))
                call = Mock()
                launch_exact(call, meta, *([None] * 7))
                if count:
                    self.assertEqual(call.call_args.kwargs["state_indices"].tolist(), [3, 1][:count])
                else:
                    call.assert_not_called()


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
        # FlashInfer turns its context-parallel kernels off for a call with this argument.
        self.assertNotIn("output_state_indices", self.calls[0])

    def test_padded_reads_every_slot(self):
        self.assertEqual(self.launch(launch_padded), ("cu[:9]", "slots[:8]"))
        # A padded slot (-1) is only allowed, and its write only skipped, with this argument.
        self.assertEqual(self.calls[0]["output_state_indices"], "slots[:8]")


class Support(unittest.TestCase):
    class Kernel:
        _prefill_fn = staticmethod(lambda **kwargs: None)
        _prefill_needs_fp32_state = False

    def backend(self, kernel=None, mis=False, dtype="fp32"):
        tensor = SimpleNamespace(dtype=dtype, is_contiguous=lambda: True)
        cache = SimpleNamespace(temporal=tensor, conv=[tensor])
        return SimpleNamespace(kernel_dispatcher=SimpleNamespace(extend_kernel=kernel or self.Kernel()), enable_mis=mis,
                               is_draft_worker=False, enable_unified_memory=False,
                               state_pool=SimpleNamespace(mamba_cache=cache))

    def test_flashinfer_pool_kernel_without_extra_buffer(self):
        self.assertTrue(supported(self.backend(), self.Kernel, extra_buffer=False, fp32="fp32"))

    def test_refused(self):
        self.assertFalse(supported(self.backend(), self.Kernel, extra_buffer=True, fp32="fp32"))
        self.assertFalse(supported(self.backend(mis=True), self.Kernel, extra_buffer=False, fp32="fp32"))
        self.assertFalse(supported(self.backend(kernel=object()), self.Kernel, extra_buffer=False, fp32="fp32"))
        unavailable = self.Kernel()
        unavailable._prefill_fn = None
        self.assertFalse(supported(self.backend(kernel=unavailable), self.Kernel, False, "fp32"))
        sm120 = self.Kernel(); sm120._prefill_needs_fp32_state = True
        self.assertFalse(supported(self.backend(kernel=sm120), self.Kernel, extra_buffer=False, fp32="fp32"))
        # SGLang runs the FlashInfer extend on a bf16 pool on SM100; the captured path needs fp32.
        self.assertFalse(supported(self.backend(dtype="bf16"), self.Kernel, extra_buffer=False, fp32="fp32"))
        draft = self.backend()
        draft.is_draft_worker = True
        self.assertFalse(supported(draft, self.Kernel, False, "fp32"))
        unified = self.backend()
        unified.enable_unified_memory = True
        self.assertFalse(supported(unified, self.Kernel, False, "fp32"))
        for attr in ("temporal", "conv"):
            backend = self.backend()
            tensor = SimpleNamespace(dtype="fp32", is_contiguous=lambda: False)
            setattr(backend.state_pool.mamba_cache, attr, tensor if attr == "temporal" else [tensor])
            self.assertFalse(supported(backend, self.Kernel, False, "fp32"))

    def test_flag(self):
        self.assertTrue(PluginConfig.from_env({"AX_GDN_PREFILL_GRAPH": "1"}).gdn_prefill_graph)
        self.assertFalse(PluginConfig.from_env({}).gdn_prefill_graph)


@unittest.skipIf(np is None or torch is None, "needs numpy and torch")
class BackendHooks(unittest.TestCase):
    """The v1 backend owns translation, refresh, active metadata and eager reset."""

    def setUp(self):
        class Backend:
            prefill_graph_metadata = None
            prefill_graph_max_seqs = 128
            req_to_token_pool = SimpleNamespace(size=5)  # no layer cache on v1 request pools
            device = "cpu"

            def supports_prefill_graph_extend(self):
                return self.native_vote

            def init_prefill_graph_metadata(self, batch):
                return "native bucket"

            def _prefill_graph_cache_indices(self, batch):
                return batch.resolved_slots

            def _fill_prefill_graph_metadata(self, *, meta, forward_batch, cache_indices):
                meta.fill(extend_seq_lens=forward_batch.extend_seq_lens_cpu, cache_indices=cache_indices,
                          extend_prefix_lens=forward_batch.extend_prefix_lens, track_rows=None)
                self.prefill_graph_metadata = meta

            def forward_extend(self, layer, forward_batch, mixed_qkv, a, b, **kwargs):
                return "native extend"

        self.enterContext(patch.object(torch.Tensor, "pin_memory", lambda t: t))
        conv = SimpleNamespace(CAUSAL_CONV1D_FWD_BLOCK_M=8, PAD_SLOT_ID=-1)
        self.conv = Mock(side_effect=lambda x, *args, **kwargs: x)
        deps = {"torch": torch, "conv": self.conv, "prepare": lambda q, k, v: (q, k, v), "launch": launch_exact}
        _patch_backend(Backend, eligible=lambda obj: obj.eligible, max_seqs=8, conv=conv, np=np, deps=deps)
        self.backend = Backend()
        self.backend.eligible = True
        self.layer = SimpleNamespace(layer_id=29, conv_weights=None, bias=None, activation="silu",
                                     num_v_heads=1, head_v_dim=2)
        self.batch = SimpleNamespace(extend_seq_lens_cpu=[3, 2], positions=torch.arange(8),
                                     extend_prefix_lens=torch.tensor([0, 1]), resolved_slots=torch.tensor([4, 2]),
                                     forward_mode=SimpleNamespace(is_extend_without_speculative=lambda: True))
        self.cache = SimpleNamespace(conv=[torch.zeros(6, 6, 3)], temporal=torch.zeros(6, 1, 2, 2))
        self.backend.state_layer_cache = Mock(return_value=self.cache)
        self.backend._split_prefill_qkv = lambda layer, x: x.view(1, 8, 1, 6).chunk(3, -1)
        self.backend._prefill_gates = lambda layer, a, b: (torch.zeros(1, 8, 1), torch.ones(1, 8, 1))
        self.launch = Mock(side_effect=lambda **kw: kw["output"].fill_(7))
        self.backend.kernel_dispatcher = SimpleNamespace(extend_kernel=SimpleNamespace(_prefill_fn=self.launch))

    def forward(self, output=None, tokens=8):
        return self.backend.forward_extend(self.layer, self.batch, torch.zeros(tokens, 6), None, None,
                                           linear_attn_output=output)

    def capture(self):
        self.assertTrue(self.backend.supports_prefill_graph_extend())
        self.assertEqual(self.backend.prefill_graph_max_seqs, 5)
        return self.backend.init_prefill_graph_metadata(self.batch)

    def test_delegates_native_votes_buckets_and_extends(self):
        self.backend.eligible = False
        for vote in (True, False):
            self.backend.native_vote = vote
            self.assertIs(self.backend.supports_prefill_graph_extend(), vote)
            self.assertEqual(self.backend.prefill_graph_max_seqs, 128)
            self.assertEqual(self.backend.init_prefill_graph_metadata(self.batch), "native bucket")
            self.backend.prefill_graph_metadata = object()
            self.assertEqual(self.forward(), "native extend")
        self.backend.state_layer_cache.assert_not_called()

    def test_routed_layer_and_real_prefix_refresh(self):
        meta = self.capture()
        output = torch.full((1, 8, 1, 2), float("nan"))
        result = self.forward(output)
        self.assertEqual(result.data_ptr(), output.data_ptr())
        self.backend.state_layer_cache.assert_called_once_with(29)
        self.assertIs(self.conv.call_args.kwargs["conv_states"], self.cache.conv[0])
        self.assertEqual(self.conv.call_args.kwargs["cache_indices"].tolist(), [4, 2, -1, -1, -1])
        self.assertIs(self.launch.call_args.kwargs["initial_state"], self.cache.temporal)
        self.assertEqual(self.launch.call_args.kwargs["state_indices"].tolist(), [4, 2])
        self.assertTrue((output[:, :5] == 7).all())
        self.assertFalse(output[:, 5:].any())
        self.batch.extend_seq_lens_cpu = [1]
        self.backend._fill_prefill_graph_metadata(meta=meta, forward_batch=self.batch, cache_indices=torch.tensor([3]))
        output = self.forward()
        self.assertEqual(self.launch.call_args.kwargs["state_indices"].tolist(), [3])
        self.assertEqual(self.launch.call_args.kwargs["cu_seqlens"].tolist(), [0, 1])
        self.assertFalse(output[:, 1:].any())
        self.batch.forward_mode.is_extend_without_speculative = lambda: False
        self.assertEqual(self.forward(), "native extend")
        self.backend.prefill_graph_metadata = None
        self.batch.forward_mode.is_extend_without_speculative = lambda: True
        self.assertEqual(self.forward(), "native extend")

    def test_invalid_shape_or_checkpoint_fails_before_state_updates(self):
        meta = self.capture()
        with self.assertRaisesRegex(RuntimeError, "state checkpoints"):
            meta.fill(extend_seq_lens=[1], cache_indices=None, extend_prefix_lens=None, track_rows=object())
        with self.assertRaisesRegex(RuntimeError, "captured 8"):
            self.forward(tokens=4)
        for output in (torch.zeros(1, 7, 1, 2), torch.zeros(1, 8, 1, 2, dtype=torch.float16),
                       torch.zeros(1, 8, 1, 4)[..., ::2]):
            with self.assertRaisesRegex(ValueError, "contiguous"):
                self.forward(output)
        self.conv.assert_not_called()
        self.launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
