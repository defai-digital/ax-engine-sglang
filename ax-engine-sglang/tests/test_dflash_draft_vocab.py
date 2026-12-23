from array import array
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ax_engine_sglang import ax_dflash_draft_vocab as vocab, doctor
from ax_engine_sglang.ax_dflash_draft_vocab import HISTORY, LEADING_ROWS, TAIL_START, VOCAB_SIZE
from ax_engine_sglang.ax_dflash_draft_vocab import history_in_subset, pack_weight, request_in_subset, subset_topk, use_subset
from ax_engine_sglang.compat import QWEN4_DAY0_SGLANG, check_sglang
from ax_engine_sglang.config import PluginConfig


class DraftVocabularyTests(unittest.TestCase):
    def test_only_qwen4_subset_requires_the_measured_graph_runtime(self):
        env = {"AX_DFLASH_DRAFT_VOCAB": "1", "AX_QWEN4_STABLE_HC": "1", "AX_ALLOW_UNTESTED_SGLANG": "1"}
        config = PluginConfig.from_env(env)
        files = {("target", "config.json"): {"model_type": "qwen4_moe", "text_config": {"num_experts": 256},
                                             "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}},
                 ("draft", "config.json"): {"architectures": ["DFlash2DraftModel"], "dflash_config": {"block_size": 8}}}
        args = doctor.parse(["target", "--speculative-algorithm", "DFLASH", "--speculative-draft-model-path", "draft",
                             "--speculative-num-draft-tokens", "4", "--speculative-use-block-verification"])
        for version in ("1.0.1", QWEN4_DAY0_SGLANG + "1", QWEN4_DAY0_SGLANG):
            with self.subTest(version=version), patch.dict(sys.modules, sglang=SimpleNamespace(__version__=version)):
                report = doctor.diagnose(args, env, load=lambda p, n, revision=None: files.get((p, n)),
                                         capability=(11, 0), sglang=version)
                if version == QWEN4_DAY0_SGLANG:
                    self.assertEqual(check_sglang(config), version)
                    self.assertEqual(report["status"], "experimental", report)
                else:
                    with self.assertRaisesRegex(RuntimeError, "AX_DFLASH_DRAFT_VOCAB"):
                        check_sglang(config)
                    self.assertEqual(report["status"], "unsupported")
                    self.assertIn("AX_DFLASH_DRAFT_VOCAB", " ".join(report["errors"]))
        with patch.dict(sys.modules, sglang=SimpleNamespace(__version__="1.0.1")):
            replay = PluginConfig.from_env({"AX_DFLASH_DRAFT_VOCAB": "1", "AX_GDN_CHAIN_REPLAY": "1"})
            self.assertEqual(check_sglang(replay), "1.0.1")
            self.assertEqual(check_sglang(PluginConfig(qwen4_stable_hc=True)), "1.0.1")

    def test_biased_or_incomplete_heads_keep_native_sampler(self):
        weight = SimpleNamespace(is_cuda=True, ndim=2, shape=(VOCAB_SIZE, 2048))
        head = SimpleNamespace(weight=weight, org_vocab_size=VOCAB_SIZE)
        self.assertTrue(vocab._supported_head(head))
        head.bias = object()
        self.assertFalse(vocab._supported_head(head))
        head.bias = None
        self.assertTrue(vocab._supported_head(head))
        for changes in ({"org_vocab_size": None}, {"org_vocab_size": VOCAB_SIZE - 1}, {"weight": None}):
            self.assertFalse(vocab._supported_head(SimpleNamespace(**{**vars(head), **changes})))
        weight.shape = (VOCAB_SIZE - 1, 2048)
        self.assertFalse(vocab._supported_head(head))

    def test_id_ranges_include_global_special_token_tail(self):
        self.assertTrue(history_in_subset([0, LEADING_ROWS - 1, TAIL_START, VOCAB_SIZE - 1], []))
        for token in (-1, LEADING_ROWS, TAIL_START - 1, VOCAB_SIZE):
            with self.subTest(token=token):
                self.assertFalse(history_in_subset([token], []))
        self.assertFalse(history_in_subset([], []))

    def test_recent_history_combines_prompt_and_committed_tokens(self):
        excluded = LEADING_ROWS
        prompt = array("q", [excluded, 1, 2])
        self.assertFalse(history_in_subset(prompt, array("q", [3] * (HISTORY - 3))))
        self.assertTrue(history_in_subset(prompt, array("q", [3] * (HISTORY - 2))))
        self.assertFalse(history_in_subset(prompt, array("q", [3] * HISTORY + [excluded])))
        self.assertTrue(history_in_subset(prompt, array("q", [excluded] + [3] * HISTORY)))

    def test_request_history_matches_the_last_committed_tokens(self):
        import random

        rng = random.Random(7)
        tokens = (1, 2, LEADING_ROWS, TAIL_START, TAIL_START - 1)
        for _ in range(200):
            prompt = array("q", (rng.choice(tokens) for _ in range(rng.randrange(0, 90))))
            req = SimpleNamespace(origin_input_ids=prompt, output_ids=array("q"))
            for _ in range(rng.randrange(1, 40)):
                if req.output_ids and rng.random() < 0.05:
                    req.output_ids.pop()
                elif rng.random() < 0.03:
                    req.output_ids = array("q", req.output_ids)
                else:
                    req.output_ids.extend(rng.choice(tokens) for _ in range(rng.randrange(0, 9)))
                recent = (prompt + req.output_ids)[-HISTORY:]
                self.assertEqual(request_in_subset(req), bool(recent) and all(map(vocab.in_subset, recent)))

    def test_refilled_prompt_is_rechecked(self):
        req = SimpleNamespace(origin_input_ids=[0] * HISTORY, output_ids=[1])
        self.assertTrue(request_in_subset(req))
        req.origin_input_ids[-1] = LEADING_ROWS
        self.assertFalse(request_in_subset(req))
        req.output_ids.extend([2] * (HISTORY - 1))
        self.assertTrue(request_in_subset(req))

    def test_refilled_tail_is_rechecked(self):
        req = SimpleNamespace(origin_input_ids=array("q", [1]), output_ids=array("q", [3] * HISTORY))
        self.assertTrue(request_in_subset(req))
        req.output_ids.pop()
        req.output_ids.append(LEADING_ROWS)
        self.assertFalse(request_in_subset(req))

    def test_large_truncation_refilled_between_checks_matches_full_rescan(self):
        req = SimpleNamespace(origin_input_ids=array("q", [1]), output_ids=array("q", [3] * HISTORY))
        self.assertTrue(request_in_subset(req))
        del req.output_ids[-20:]
        req.output_ids.append(LEADING_ROWS)
        req.output_ids.extend([3] * 19)
        self.assertFalse(request_in_subset(req))
        self.assertEqual(request_in_subset(req), history_in_subset(req.origin_input_ids, req.output_ids))

    def test_batch_requires_greedy_and_all_recent_histories_in_subset(self):
        mode = SimpleNamespace(is_idle=lambda: False, is_extend=lambda: False)
        greedy = SimpleNamespace(facts=SimpleNamespace(all_greedy=True))
        req = SimpleNamespace(origin_input_ids=[1], output_ids=[2])
        batch = SimpleNamespace(forward_mode=mode, is_extend_in_batch=False, has_grammar=False,
                                sampling_info=greedy, reqs=[req, req])
        self.assertTrue(use_subset(batch))
        for changes in ({"has_grammar": True}, {"is_extend_in_batch": True}, {"reqs": []},
                        {"sampling_info": None},
                        {"sampling_info": SimpleNamespace(facts=SimpleNamespace(all_greedy=False))},
                        {"reqs": [req, SimpleNamespace(origin_input_ids=[LEADING_ROWS], output_ids=[])]}):
            with self.subTest(changes=changes):
                self.assertFalse(use_subset(SimpleNamespace(**{**vars(batch), **changes})))
        batch.sampling_info = SimpleNamespace(is_all_greedy=True)
        self.assertTrue(use_subset(batch, day0=True))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required for the tensor check")
    def test_projection_excludes_gap_and_remaps_tail_ids(self):
        import torch

        weight = torch.zeros(VOCAB_SIZE, 1)
        weight[LEADING_ROWS] = 10
        weight[LEADING_ROWS - 1] = 2
        weight[TAIL_START] = 3
        head = SimpleNamespace(quant_method=None, weight=pack_weight(weight))
        ids, values = subset_topk(torch.ones(1, 1), head, 2, torch.topk)
        self.assertEqual(ids.tolist(), [[TAIL_START, LEADING_ROWS - 1]])
        self.assertEqual(values.tolist(), [[3.0, 2.0]])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required for the tensor check")
    def test_dense_views_see_in_place_updates_and_map_both_intervals(self):
        import torch

        full = torch.zeros(VOCAB_SIZE, 2, dtype=torch.bfloat16)
        head = vocab.dense_views(full)
        self.assertEqual(full.data_ptr(), head.weight.data_ptr())
        self.assertEqual(full[TAIL_START].data_ptr(), head.tail_weight[-vocab.TAIL_ROWS].data_ptr())
        self.assertEqual(head.tail_weight.shape[0], vocab.DENSE_TAIL_ROWS)
        full[TAIL_START - 1] = 12  # The extra rows of the tail GEMM cannot enter the top-k.
        full[LEADING_ROWS] = 10
        full[LEADING_ROWS - 1, 0] = 2
        full[TAIL_START, 1] = 3
        inputs = torch.ones(1, 2)
        ids, values = subset_topk(inputs, head, 2, torch.topk)
        self.assertEqual(ids.tolist(), [[TAIL_START, LEADING_ROWS - 1]])
        self.assertEqual(values.tolist(), [[3.0, 2.0]])
        full[-1, 0] = 4
        ids, values = subset_topk(inputs, head, 2, torch.topk)
        self.assertEqual(ids.tolist(), [[VOCAB_SIZE - 1, TAIL_START]])
        self.assertEqual(values.tolist(), [[4.0, 3.0]])
        self.assertEqual(full[LEADING_ROWS].tolist(), [10, 10])
        self.assertEqual(head.layout, vocab._layout(full))
        self.assertNotEqual(head.layout, vocab._layout(full.clone()))
        self.assertNotEqual(head.layout, vocab._layout(full.T))

    def test_both_radix_topk_exports(self):
        self.assertIs(vocab._topk(SimpleNamespace(radix_topk=max)), max)
        self.assertIs(vocab._topk(SimpleNamespace(_radix_topk=min)), min)
        with self.assertRaisesRegex(RuntimeError, "radix top-k"):
            vocab._topk(SimpleNamespace())

    def test_draft_vocab_is_opt_in_and_excludes_tree_sampling(self):
        self.assertFalse(PluginConfig.from_env({}).dflash_draft_vocab)
        with self.assertRaisesRegex(ValueError, "requires AX_GDN_CHAIN_REPLAY"):
            PluginConfig.from_env({"AX_DFLASH_DRAFT_VOCAB": "1"})
        config = PluginConfig.from_env({"AX_DFLASH_DRAFT_VOCAB": "1", "AX_GDN_CHAIN_REPLAY": "1"})
        self.assertTrue(config.dflash_draft_vocab)
        stable = {"AX_DFLASH_DRAFT_VOCAB": "1", "AX_QWEN4_STABLE_HC": "1"}
        self.assertFalse(PluginConfig.from_env(stable).gdn_chain_replay)
        for flag in ("AX_GDN_CHAIN_REPLAY", "AX_QWEN4_MTP3", "AX_LATTICE", "AX_NVFP4_VERIFY_PARITY"):
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                PluginConfig.from_env({**stable, flag: "1"})


class DraftGraphTests(unittest.TestCase):
    def setUp(self):
        self.model = SimpleNamespace(_ax_dflash_vocab_head=object())
        self.runner = SimpleNamespace(
            model_runner=SimpleNamespace(model=self.model, is_draft_worker=True),
            backend=SimpleNamespace(_pool="native"),
            attn_backend=SimpleNamespace(prefill_cuda_graph_metadata={4: [object()]}),
            attention_graph_variants=None, ragged_verify_mode=False,
            capture_forward_mode=SimpleNamespace(is_target_verify=lambda: True))
        self.calls = []

    def hooks(self, legacy=False, triton_backend=None):
        def record(runner, size, forward, stream, label, attention):
            self.calls.append((size, stream, label, attention, runner.backend._pool))
            if label == vocab.GRAPH_VARIANT:
                state = vocab._capture_subset.get()
                self.assertIs(state.model, self.model)
                state.projected = forward()
            return size

        if legacy:
            def capture(runner, size, forward, stream_idx=None, variant_label=None, attention_variant=None):
                return record(runner, size, forward, stream_idx, variant_label, attention_variant)

            def key(runner, size, stream_idx=None, variant_label=None, attention_variant=None):
                return size, stream_idx, variant_label, attention_variant
        else:
            def capture(runner, size, forward, variant_label=None, attention_variant=None):
                return record(runner, size, forward, None, variant_label, attention_variant)

            def key(runner, size, variant_label=None, attention_variant=None):
                return size, None, variant_label, attention_variant

        return vocab._graph_hooks(capture, key, SimpleNamespace, SimpleNamespace,
                                  SimpleNamespace(graph_pool_handle=lambda: "subset"), triton_backend=triton_backend)

    class Triton:
        def __init__(self):
            import torch
            self.is_draft_runner = True
            self._verify_mask = None
            self.max_kv_len = 1863
            self.cuda_graph_kv_indices = torch.empty(8 * 8 * self.max_kv_len, dtype=torch.int64)
            self.kv_indptr = torch.arange(9, dtype=torch.int32)
            self.qo_indptr = torch.arange(9, dtype=torch.int32)
            self.mask_indptr = torch.arange(9, dtype=torch.int64)
            self.window_lengths = {"full": 2047}
            self.window_write_sub_pools = ()
            self.window_kv_indptr = {"full": self.kv_indptr.clone()}
            self.cuda_graph_window_kv_indices = {"full": torch.empty(8 * 8 * 2047, dtype=torch.int64)}
            self.cuda_graph_window_kv_offsets = {"full": torch.arange(8, dtype=torch.int32)}
            self.metadata(4)

        def metadata(self, size):
            window = SimpleNamespace(
                kv_indptr=self.window_kv_indptr["full"][:size + 1],
                kv_indices=self.cuda_graph_window_kv_indices["full"],
                kv_offsets=self.cuda_graph_window_kv_offsets["full"][:],
                aligned_kv_indptr=None, aligned_kv_indices=None, out_cache_loc=None)
            self.forward_metadata = SimpleNamespace(
                max_extend_len=8, custom_mask=None, windows={"full": window},
                kv_indices=self.cuda_graph_kv_indices[:], kv_indptr=self.kv_indptr[:size + 1],
                qo_indptr=self.qo_indptr[:size + 1], mask_indptr=self.mask_indptr[:size + 1])
            return True

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required for the tensor check")
    def test_triton_recaptures_views_of_shared_replay_storage(self):
        self.runner.captured_req_width = 8
        attention = self.runner.attn_backend = self.Triton()
        capture, key = self.hooks(triton_backend=self.Triton)
        for size in (4, 1):
            attention.metadata(size)
            capture(self.runner, size, lambda: attention.metadata(size))
        token = vocab._replay_subset.set(self.model)
        try:
            for size in (1, 4):
                self.assertEqual(key(self.runner, size)[2], vocab.GRAPH_VARIANT)
            self.assertIsNone(key(self.runner, 2)[2])
        finally:
            vocab._replay_subset.reset(token)
        attention.metadata(2)
        attention.forward_metadata.custom_mask = object()
        capture(self.runner, 2, lambda: self.fail("unsupported size captured"))
        self.assertEqual({key[0] for key in self.runner._ax_dflash_vocab_keys}, {1, 4})
        attention.mask_indptr = attention.mask_indptr.clone()
        attention.metadata(2)
        with self.assertRaisesRegex(RuntimeError, "between capture sizes"):
            capture(self.runner, 2, lambda: True)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required for the tensor check")
    def test_triton_skips_unknown_metadata_and_unsupported_runners(self):
        self.runner.captured_req_width = 8
        attention = self.runner.attn_backend = self.Triton()
        meta = attention.forward_metadata
        capture, _ = self.hooks(triton_backend=self.Triton)
        for attr, value in (("kv_indices", meta.kv_indices.clone()), ("kv_indptr", attention.kv_indptr[1:6]),
                            ("qo_indptr", attention.qo_indptr[::2]), ("mask_indptr", None),
                            ("custom_mask", object()), ("windows", {"local": object()}), ("max_extend_len", 4)):
            with self.subTest(attr=attr):
                original = getattr(meta, attr)
                setattr(meta, attr, value)
                capture(self.runner, 4, lambda: self.fail("unsupported layout captured"))
                setattr(meta, attr, original)
        window = meta.windows["full"]
        for attr in ("kv_indptr", "kv_indices", "kv_offsets", "aligned_kv_indices", "out_cache_loc"):
            original = getattr(window, attr)
            setattr(window, attr, original.clone() if original is not None else object())
            capture(self.runner, 4, lambda: self.fail("unsupported window captured"))
            setattr(window, attr, original)
        attention.cuda_graph_kv_indices = attention.cuda_graph_kv_indices[:4 * 8 * attention.max_kv_len - 1]
        attention.metadata(4)
        capture(self.runner, 4, lambda: self.fail("undersized indices"))
        self.runner.attn_backend = attention = self.Triton()
        attention.cuda_graph_window_kv_indices["full"] = attention.cuda_graph_window_kv_indices["full"][:4 * 8 * 2047 - 1]
        attention.metadata(4)
        capture(self.runner, 4, lambda: self.fail("undersized window indices"))
        self.runner.attn_backend = attention = self.Triton()
        attention.cuda_graph_window_kv_offsets["full"] = attention.cuda_graph_window_kv_offsets["full"][:3]
        attention.metadata(4)
        capture(self.runner, 4, lambda: self.fail("undersized window offsets"))
        self.runner.attn_backend = self.Triton()
        self.hooks()[0](self.runner, 4, lambda: self.fail("non-Qwen4 route captured"))
        self.runner.attn_backend = type("OtherTriton", (self.Triton,), {})()
        capture(self.runner, 4, lambda: self.fail("unverified subclass captured"))
        self.assertFalse(hasattr(self.runner, "_ax_dflash_vocab_keys"))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required for the tensor check")
    def test_triton_rejects_replaced_buffers_during_capture(self):
        self.runner.captured_req_width = 8
        attention = self.runner.attn_backend = self.Triton()
        capture, _ = self.hooks(triton_backend=self.Triton)

        def invalidate():
            attention.cuda_graph_kv_indices = attention.cuda_graph_kv_indices.clone()
            return attention.metadata(4)

        capture(self.runner, 4, lambda: True)
        with self.assertRaisesRegex(RuntimeError, "different Triton buffers"):
            capture(self.runner, 4, invalidate)
        self.assertFalse(self.runner._ax_dflash_vocab_keys)
        self.assertEqual(self.runner.backend._pool, "native")
        self.assertIsNone(vocab._capture_subset.get())

    def test_selects_only_captured_size_stream_and_default_label(self):
        for legacy in (True, False):
            capture, key = self.hooks(legacy)
            stream = (2,) if legacy else ()
            index = 2 if legacy else None
            self.calls.clear()
            self.assertEqual(capture(self.runner, 4, lambda: True, *stream, None, None), 4)
            self.assertEqual(self.calls, [(4, index, None, None, "native"),
                                          (4, index, vocab.GRAPH_VARIANT, None, "subset")])
            self.assertEqual(key(self.runner, 4, *stream), (4, index, None, None))
            token = vocab._replay_subset.set(self.model)
            try:
                self.assertEqual(key(self.runner, 4, *stream, None, None), (4, index, vocab.GRAPH_VARIANT, None))
                self.assertIsNone(key(self.runner, 3, *stream)[2])
                self.assertEqual(key(self.runner, 4, *stream, variant_label="other")[2], "other")
                self.assertIsNone(key(self.runner, 4, *stream, attention_variant="other")[2])
                if legacy:
                    self.assertIsNone(key(self.runner, 4, stream_idx=1)[2])
                self.runner.model_runner.is_draft_worker = False
                self.assertIsNone(key(self.runner, 4, *stream)[2])
                self.runner.model_runner.is_draft_worker = True
            finally:
                vocab._replay_subset.reset(token)
            capture(self.runner, 4, lambda: True, *stream, "other")
            capture(self.runner, 4, lambda: True, *stream, attention_variant="other")
            self.assertEqual(len(self.calls), 4)
            self.assertEqual(self.runner.backend._pool, "native")
            self.assertIsNone(vocab._capture_subset.get())

    def test_failed_capture_restores_pool_and_does_not_publish_key(self):
        def fail():
            raise RuntimeError("capture failed")

        capture, _ = self.hooks()
        capture(self.runner, 4, lambda: True)
        self.assertTrue(self.runner._ax_dflash_vocab_keys)
        with self.assertRaisesRegex(RuntimeError, "capture failed"):
            capture(self.runner, 4, fail)
        self.assertFalse(self.runner._ax_dflash_vocab_keys)
        self.assertIsNone(vocab._capture_subset.get())
        self.assertEqual(self.runner.backend._pool, "native")

    def test_unused_projection_and_replaced_plans_cannot_be_replayed(self):
        capture, _ = self.hooks()
        capture(self.runner, 4, lambda: False, variant_label=None)
        self.assertFalse(self.runner._ax_dflash_vocab_keys)

        def invalidate():
            self.runner.attn_backend.prefill_cuda_graph_metadata = {4: [object()]}
            return True

        with self.assertRaisesRegex(RuntimeError, "plan buffers"):
            capture(self.runner, 4, invalidate)
        self.assertFalse(self.runner._ax_dflash_vocab_keys)
