"""AX_GDN_VERIFY_CONV: which conv update launches take the one-store-per-column kernel, offline."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ax_engine_sglang.ax_gdn_verify_conv import ARGS, ChainVerifyConv, chain_dedup_call
from ax_engine_sglang.config import PluginConfig

ARG_NAMES = ("x_ptr", "w_ptr", "bias_ptr", "conv_state_ptr", "cache_seqlens_ptr", "conv_state_indices_ptr",
             "num_accept_tokens_ptr", "intermediate_conv_window_ptr", "intermediate_state_indices_ptr",
             "retrieve_next_token_ptr", "retrieve_next_sibling_ptr", "retrieve_parent_token_ptr", "o_ptr",
             "batch", "dim", "seqlen", "state_len", "num_cache_lines",
             "stride_x_seq", "stride_x_dim", "stride_x_token", "stride_w_dim", "stride_w_width",
             "stride_conv_state_seq", "stride_conv_state_dim", "stride_conv_state_tok", "stride_state_indices",
             "stride_inter_seq", "stride_inter_step", "stride_inter_dim", "stride_inter_win",
             "stride_intermediate_state_indices",
             "stride_retrieve_next_token_seq", "stride_retrieve_next_token_token",
             "stride_retrieve_next_sibling_seq", "stride_retrieve_next_sibling_token",
             "stride_retrieve_parent_token_seq", "stride_retrieve_parent_token_token",
             "stride_o_seq", "stride_o_dim", "stride_o_token", "pad_slot_id")
META = dict(HAS_BIAS=False, KERNEL_WIDTH=4, SILU_ACTIVATION=True, IS_CONTINUOUS_BATCHING=True, IS_SPEC_DECODING=False,
            NP2_STATELEN=4, NP2_SEQLEN=8, USE_PAD_SLOT=True, BLOCK_N=256, SAVE_INTERMEDIATE=True,
            HAS_EAGLE_TREE_CUSTOM_ATTN_MASK=False, USE_GDC=True, launch_pdl=True)


def args(**over):
    """A chain verify launch of eight requests x eight draft tokens on the deduplicated window view."""
    named = dict(x_ptr="x", w_ptr="w", bias_ptr=None, conv_state_ptr="state", cache_seqlens_ptr=None,
                 conv_state_indices_ptr="idx", num_accept_tokens_ptr=None, intermediate_conv_window_ptr="win",
                 intermediate_state_indices_ptr="widx", retrieve_next_token_ptr=None,
                 retrieve_next_sibling_ptr=None, retrieve_parent_token_ptr=None, o_ptr="out",
                 batch=8, dim=10240, seqlen=8, state_len=3, num_cache_lines=33,
                 stride_x_seq=81920, stride_x_dim=1, stride_x_token=10240, stride_w_dim=4, stride_w_width=1,
                 stride_conv_state_seq=30720, stride_conv_state_dim=3, stride_conv_state_tok=1,
                 stride_state_indices=1, stride_inter_seq=102400, stride_inter_step=1, stride_inter_dim=10,
                 stride_inter_win=1, stride_intermediate_state_indices=1,
                 stride_retrieve_next_token_seq=0, stride_retrieve_next_token_token=0,
                 stride_retrieve_next_sibling_seq=0, stride_retrieve_next_sibling_token=0,
                 stride_retrieve_parent_token_seq=0, stride_retrieve_parent_token_token=0,
                 stride_o_seq=81920, stride_o_dim=1, stride_o_token=10240, pad_slot_id=-1)
    named.update(over)
    return tuple(named[name] for name in ARG_NAMES)


class Kernel:
    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        return lambda *a, **kw: self.calls.append((grid, a, kw))


class Routing(unittest.TestCase):
    def setUp(self):
        self.stock, self.own = Kernel(), Kernel()
        self.proxy = ChainVerifyConv(self.stock, ARG_NAMES, self.own)

    def test_chain_verify_takes_the_own_kernel(self):
        self.proxy[("stock grid",)](*args(), **META)
        self.assertEqual(self.stock.calls, [])
        (grid, a, kw), = self.own.calls
        self.assertEqual(grid, (8, 80))
        self.assertEqual(a[:8], ("x", "w", None, "state", "idx", "win", "widx", "out"))
        self.assertEqual(a[8:11], (8, 10240, 8))
        # window strides: sequence, channel, column (the step stride equals the column stride)
        self.assertEqual(a[20:24], (102400, 10, 1, 1))
        self.assertEqual(a[-1], -1)
        self.assertEqual(kw, dict(HAS_BIAS=False, SILU_ACTIVATION=True, USE_PAD_SLOT=True, BLOCK_N=128, num_warps=4,
                                  USE_GDC=True, launch_pdl=True))

    def test_other_launches_keep_the_stock_kernel(self):
        cases = [(args(), {**META, "SAVE_INTERMEDIATE": False}),                     # decode
                 (args(), {**META, "HAS_EAGLE_TREE_CUSTOM_ATTN_MASK": True}),         # tree verify
                 (args(), {**META, "KERNEL_WIDTH": 3}),
                 (args(), {**META, "IS_SPEC_DECODING": True}),
                 (args(), {**META, "IS_CONTINUOUS_BATCHING": False}),
                 (args(stride_inter_step=30720, stride_inter_dim=3), META),          # dense windows
                 (args(state_len=4), META), (args(seqlen=2), META), (args(cache_seqlens_ptr="ring"), META),
                 (args(batch=3), META),                                              # small batches
                 (args(intermediate_state_indices_ptr=None), META)]
        for a, meta in cases:
            self.proxy[("g",)](*a, **meta)
        self.assertEqual(self.own.calls, [])
        self.assertEqual(len(self.stock.calls), len(cases))
        self.assertEqual(self.stock.calls[0], (("g",), cases[0][0], cases[0][1]))

    def test_predicate_and_flag(self):
        self.assertTrue(chain_dedup_call(dict(zip(ARG_NAMES, args())), META))
        self.assertLessEqual(set(ARGS), set(ARG_NAMES))
        self.assertTrue(PluginConfig.from_env({"AX_GDN_VERIFY_CONV": "1"}).gdn_verify_conv)
        self.assertFalse(PluginConfig.from_env({}).gdn_verify_conv)


if __name__ == "__main__":
    unittest.main()
