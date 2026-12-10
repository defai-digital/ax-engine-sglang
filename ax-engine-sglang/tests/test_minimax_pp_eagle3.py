"""Guard the MiniMax PP2 EAGLE3 capture and proxy contract without a GPU."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ax_engine_sglang import ax_minimax_pp_eagle3 as patch
from ax_engine_sglang.config import PluginConfig


class MiniMaxPPEagle3Test(unittest.TestCase):
    def test_opt_in(self):
        self.assertFalse(PluginConfig.from_env({}).minimax_pp_eagle3)
        self.assertTrue(PluginConfig.from_env({patch.FEATURE: "1"}).minimax_pp_eagle3)

    def test_validation_is_narrow_and_does_not_rewrite_algorithm(self):
        with tempfile.TemporaryDirectory() as root:
            target, draft = Path(root) / "target", Path(root) / "draft"
            target.mkdir()
            draft.mkdir()
            (target / "config.json").write_text(json.dumps(dict(
                model_type="minimax_m2", hidden_size=3072, num_hidden_layers=62, vocab_size=200064,
            )))
            draft_config = dict(architectures=["LlamaForCausalLMEagle3"], hidden_size=3072,
                                num_hidden_layers=1, vocab_size=200064, draft_vocab_size=200064)
            (draft / "config.json").write_text(json.dumps(draft_config))
            cfg = NS(speculative_algorithm="EAGLE3", tp_size=1, pp_size=2, dp_size=1, attn_cp_size=1,
                     device="cuda", enable_two_batch_overlap=False, enable_single_batch_overlap=False,
                     speculative_eagle_topk=1, speculative_num_steps=3, speculative_num_draft_tokens=4,
                     model_path=target, speculative_draft_model_path=draft)
            self.assertTrue(patch._accept_pp_eagle3(cfg, True))
            self.assertEqual(cfg.speculative_algorithm, "EAGLE3")
            with self.assertRaisesRegex(ValueError, "SGLANG_ENABLE_PP_SPEC"):
                patch._accept_pp_eagle3(cfg, False)
            for key, value in [("tp_size", 2), ("enable_two_batch_overlap", True), ("speculative_eagle_topk", 2),
                               ("speculative_num_draft_tokens", 5)]:
                bad = NS(**{**vars(cfg), key: value})
                with self.subTest(key=key), self.assertRaises(ValueError):
                    patch._accept_pp_eagle3(bad, True)
            self.assertFalse(patch._accept_pp_eagle3(NS(speculative_algorithm="EAGLE"), True))
            draft_config["draft_vocab_size"] = 32000
            (draft / "config.json").write_text(json.dumps(draft_config))
            self.assertTrue(patch._accept_pp_eagle3(cfg, True))
            draft_config["draft_vocab_size"] = 60000
            (draft / "config.json").write_text(json.dumps(draft_config))
            with self.assertRaisesRegex(ValueError, "32K or full-vocabulary"):
                patch._accept_pp_eagle3(cfg, True)

    def test_same_capture_indices_in_each_partition_as_single_rank(self):
        for explicit in (None, [1, 30, 58]):
            self.assertEqual(patch._capture_plan(62, 0, 31, explicit), ([2], 0))
            self.assertEqual(patch._capture_plan(62, 31, 62, explicit), ([31, 59], 1))
            self.assertEqual(patch._capture_plan(62, 0, 34, explicit), ([2, 31], 0))
            self.assertEqual(patch._capture_plan(62, 34, 62, explicit), ([59], 2))
        with self.assertRaisesRegex(ValueError, "ascending"):
            patch._capture_plan(62, 31, 62, [30, 1, 58])

    def test_patch_keeps_native_lm_head_capture_at_tail_only(self):
        def native(self, _layer_ids):
            self.capture_aux_hidden_states = self.pp_group.is_last_rank

        wrapped = patch._set_capture(native)
        for rank, local, width in [(0, [2], 0), (1, [31, 59], 3072)]:
            first, last = [(0, 31), (31, 62)][rank]
            model = NS(model=NS(start_layer=first, end_layer=last),
                       pp_group=NS(world_size=2, is_last_rank=rank == 1),
                       config=NS(num_hidden_layers=62, hidden_size=3072))
            wrapped(model)
            self.assertEqual(model.capture_aux_hidden_states, rank == 1)
            self.assertEqual(model.model.layers_to_capture, local)
            self.assertEqual(patch._get_proxy_width(model), width)

    def test_proxy_preserves_order_and_rejects_missing_or_mismatched_features(self):
        prefix = NS(shape=(8, 3072), dtype="bf16", device="cuda")
        prefix.contiguous = lambda: prefix
        hidden = NS(shape=(8, 3072), dtype="bf16", device="cuda")
        proxy = NS(tensors={"hidden_states": hidden})
        early = patch._return_proxy(proxy, [prefix], True, self.fail)
        tail = []
        patch._prepend_prefix(tail, early, 3072, hidden)
        late = [object(), object()]
        tail.extend(late)
        self.assertEqual(tail, [prefix, *late])
        for wrong in ({}, {patch.PROXY_KEY: NS(shape=(9, 3072), dtype="bf16")},
                      {patch.PROXY_KEY: NS(shape=(8, 6144), dtype="bf16")},
                      {patch.PROXY_KEY: NS(shape=(8, 3072), dtype="fp32")},
                      {patch.PROXY_KEY: NS(shape=(8, 3072), dtype="bf16", device="cpu")}):
            with self.assertRaisesRegex(RuntimeError, "incompatible"):
                patch._prepend_prefix([], NS(tensors=wrong), 3072, hidden)

    def test_forward_rejects_a_stale_graph_request_before_native_replay(self):
        calls = []
        forward = patch._checked_forward(lambda *args: calls.append(args) or "output")
        runner = NS(model=NS(_ax_minimax_pp_eagle3=True, model=NS(_ax_eagle3_prefix_width=3072)))
        hidden = NS(shape=(8, 3072), dtype="bf16", device="cuda")
        proxy = NS(tensors={"hidden_states": hidden})
        with self.assertRaisesRegex(RuntimeError, "incompatible"):
            forward(runner, "batch", pp_proxy_tensors=proxy)
        self.assertFalse(calls)
        proxy.tensors[patch.PROXY_KEY] = hidden
        self.assertEqual(forward(runner, "batch", pp_proxy_tensors=proxy), "output")
        self.assertEqual(calls, [(runner, "batch", None, proxy)])

    def test_dummy_proxy_matches_live_token_axis(self):
        hidden = NS(shape=(8, 3072), new_zeros=lambda shape: shape)
        runner = NS(model_runner=NS(get_pp_proxy_dspark_hidden_size=lambda: 3072,
                                    model=NS(_ax_minimax_pp_eagle3=True)))
        alloc = patch._dummy_buffers(lambda _: NS(pp_proxy_tensors={"hidden_states": hidden}))
        self.assertEqual(alloc(runner).pp_proxy_tensors[patch.PROXY_KEY], (8, 3072))


if __name__ == "__main__":
    unittest.main()
