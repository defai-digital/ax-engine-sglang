"""Offline contracts for the Qwen4 and Tendem DFlash2 selector patch."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ax_engine_sglang import ax_dflash_mixed as mixed, doctor
from ax_engine_sglang.compat import QWEN4_DAY0_SGLANG, check_sglang, installation
from ax_engine_sglang.config import PluginConfig
from ax_engine_sglang.defaults import LaunchConfigError, plan, resolve


FLAG = "AX_DFLASH_MIXED_GREEDY"
ENV = {FLAG: "1", "AX_ALLOW_UNTESTED_SGLANG": "1"}
TARGET = {"model_type": "qwen4_moe", "text_config": {"num_experts": 256},
          "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}}
DRAFT = {"architectures": ["DFlash2DraftModel"], "dflash_config": {"block_size": 8}}
ARGS = dict(speculative_algorithm="DFLASH", speculative_use_block_verification=True,
            enable_deterministic_inference=True, speculative_num_draft_tokens=4)


class MixedRouteTests(unittest.TestCase):
    def test_opt_in_and_version_are_independent(self):
        self.assertFalse(PluginConfig.from_env({}).dflash_mixed_greedy)
        config = PluginConfig.from_env(ENV)
        self.assertTrue(config.dflash_mixed_greedy)
        for value in ("true", "on", "2"):
            with self.assertRaisesRegex(ValueError, FLAG):
                PluginConfig.from_env({FLAG: value})
        for version in ("1.0.1", "0.5.24.dev1", QWEN4_DAY0_SGLANG + "1", QWEN4_DAY0_SGLANG):
            with patch.dict(sys.modules, sglang=SimpleNamespace(__version__=version)):
                if version == QWEN4_DAY0_SGLANG:
                    self.assertEqual(check_sglang(config), version)
                    with self.assertRaisesRegex(RuntimeError, "untested"):
                        check_sglang(PluginConfig.from_env({FLAG: "1"}))
                else:
                    with self.assertRaisesRegex(RuntimeError, FLAG):
                        check_sglang(config)

    def test_incompatible_experiments(self):
        for key in ("AX_QWEN4_STABLE_HC", "AX_QSA_SHORT_CONTEXT", "AX_QSA_STABLE_TOPK",
                    "AX_QWEN4_MTP3", "AX_DFLASH_DRAFT_VOCAB",
                    "AX_NVFP4_VERIFY_PARITY", "AX_QUALITY_PROFILE", "FC1_TREE64"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, FLAG):
                PluginConfig.from_env({**ENV, key: "verified" if key == "AX_QUALITY_PROFILE" else "1"})

    def test_replay_requires_a_different_pinned_runtime_and_native_draft_path(self):
        env = {**ENV, "AX_GDN_CHAIN_REPLAY": "1"}
        config = PluginConfig.from_env(env)
        for version in ("1.0.1", QWEN4_DAY0_SGLANG, "1.0.0", "1.0.1+modified"):
            with self.subTest(version=version), patch.dict(sys.modules, {"sglang": SimpleNamespace(__version__=version)}):
                if version == "1.0.1":
                    self.assertEqual(check_sglang(config), version)
                else:
                    with self.assertRaisesRegex(RuntimeError, FLAG):
                        check_sglang(config)
        for key in ("AX_DFLASH_KV_GRAPH", "AX_DFLASH_KV_DIRECT", "AX_DFLASH_PLAN_REUSE", "AX_DRAFT_MODEL",
                    "AX_DFLASH_DRAFT_VOCAB", "AX_LATTICE", "FC1_BRANCH_PILOT"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, FLAG):
                PluginConfig.from_env({**env, key: "1"})
        with self.assertRaisesRegex(LaunchConfigError, FLAG):
            plan(SimpleNamespace(**ARGS), env, TARGET, DRAFT, capability=(11, 0))

    def test_guard_before_server_mutation(self):
        def launch(sm=(11, 0), target=TARGET, draft=DRAFT, **args):
            return plan(SimpleNamespace(**{**ARGS, **args}), ENV, target, draft, capability=sm)
        for args in ({}, {"speculative_num_draft_tokens": 8}, {"speculative_num_draft_tokens": None}):
            self.assertIn(FLAG, " ".join(launch(**args).notes))
        for args in ({"sm": (12, 0)}, {"sm": None}, {"device": "cpu"}, {"tp_size": 2}, {"dp_size": 2},
                     {"pp_size": 2}, {"speculative_algorithm": "EAGLE"}, {"speculative_num_draft_tokens": 3},
                     {"speculative_use_block_verification": False}, {"enable_deterministic_inference": False},
                     {"rl_on_policy_target": "fsdp"}, {"draft": {"architectures": ["DFlashDraftModel"]}},
                     {"target": {**TARGET, "quantization_config": {}}}, {"target": None}, {"draft": None}):
            with self.subTest(args=args), self.assertRaisesRegex(LaunchConfigError, FLAG):
                launch(**args)
        args = SimpleNamespace(**ARGS)
        with self.assertRaisesRegex(LaunchConfigError, FLAG):
            resolve(args, environ={**ENV, "AX_AUTO_DEFAULTS": "0"}, load=lambda *_: None, capability=(11, 0))
        self.assertEqual(vars(args), ARGS)

    def test_doctor_applies_same_guards(self):
        files = {("target", "config.json"): TARGET, ("draft", "config.json"): DRAFT}
        argv = ["target", "--speculative-algorithm", "DFLASH", "--speculative-draft-model-path", "draft",
                "--speculative-num-draft-tokens", "4", "--speculative-use-block-verification",
                "--enable-deterministic-inference"]
        def report(args, version=QWEN4_DAY0_SGLANG):
            return doctor.diagnose(doctor.parse(args), ENV, load=lambda p, n, revision=None: files.get((p, n)),
                                   capability=(11, 0), sglang=version)
        valid = report(argv)
        self.assertEqual(valid["status"], "experimental", valid)
        self.assertIn(FLAG + "=1", valid["experimental_features"])
        for invalid in (report(argv, "1.0.1"), report(argv[:-1])):
            self.assertEqual(invalid["status"], "unsupported", invalid)
            self.assertIn(FLAG, " ".join(invalid["errors"]))


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required for the selector tensors")
class SelectorTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        self.regular = Mock(return_value=(torch.tensor([1, 2, 0], dtype=torch.int32),
                                          torch.tensor([3, 0, 3]), torch.tensor([0, 1, 0], dtype=torch.int32)))
        regular = self.regular

        class Worker:
            def _selector_sampling_accept(self, *, candidates, next_token_logits, candidate_ids, q_rows,
                                          sampling_info, draft_input, cutoff_verify_lens=None):
                return regular(candidates, next_token_logits, candidate_ids, q_rows,
                               sampling_info, draft_input, cutoff_verify_lens)

        def select(*, greedy_mask, **kwargs):
            def choose(name):
                return torch.where(greedy_mask, kwargs["greedy_" + name], kwargs["sampling_" + name])
            return SimpleNamespace(correct_len=choose("len"), bonus=choose("bonus"), cap_trim_lens=choose("trim"))

        self.greedy = Mock(return_value=(torch.tensor([3, 0, 1], dtype=torch.int32), torch.tensor([0, 2, 1]),
                                         torch.tensor([0, 0, 2], dtype=torch.int32)))
        self.choose = Mock(side_effect=select)

        class SparseVerify:
            eligible = Mock(return_value=True)

        self.sparse = SparseVerify()
        modules = {
            "sglang": SimpleNamespace(__version__="1.0.1"),
            "sglang.srt.speculative.dflash_worker_v2": SimpleNamespace(DFlashWorkerV2=Worker),
            "sglang.srt.speculative.dflash_sparse_verify": SimpleNamespace(DFlashSparseVerify=SparseVerify),
            "sglang.kernels.ops.speculative.dspark.dspark_accept": SimpleNamespace(
                AcceptGreedy=SimpleNamespace(execute=self.greedy), SelectMixedAccept=SimpleNamespace(execute=self.choose)),
        }
        self.enterContext(patch.dict(sys.modules, modules))
        self.enterContext(patch.object(mixed, "_installed", False))
        self.worker = Worker()
        self.info = SimpleNamespace(facts=SimpleNamespace(all_greedy=False, any_greedy=True),
                                    top_ks=torch.tensor([1, 20, 1], dtype=torch.int32))
        self.kwargs = dict(candidates=torch.zeros((3, 4), dtype=torch.int64),
                           next_token_logits=torch.tensor([[0., 3., -torch.inf, 3.]] * 12),
                           candidate_ids=object(), q_rows=object(), sampling_info=self.info, draft_input=object(),
                           cutoff_verify_lens=torch.tensor([4, 3, 2], dtype=torch.int32))

    def test_first_max_and_cutoff_passed_to_greedy_only_sampled_rows_preserved(self):
        mixed.install()
        result = self.worker._selector_sampling_accept(**self.kwargs)
        self.regular.assert_called_once()
        self.assertEqual(self.regular.call_args.args, tuple(self.kwargs.values()))
        self.greedy.assert_called_once()
        kw = self.greedy.call_args.kwargs
        self.assertEqual(kw["target_predict"].tolist(), [1] * 12)
        self.assertIs(kw["cutoff_verify_lens"], self.kwargs["cutoff_verify_lens"])
        self.assertEqual(kw["verify_num_draft_tokens"], 4)
        self.assertEqual([t.tolist() for t in result], [[3, 2, 1], [0, 0, 1], [0, 1, 2]])
        self.choose.assert_called_once()

    def test_invalid_inputs_rejected_before_native_draws(self):
        mixed.install()
        torch = self.torch
        for key, value in (("candidates", torch.zeros(3)),
                           ("candidates", torch.zeros(3, 3, dtype=torch.int64)),
                           ("next_token_logits", torch.zeros(3, 4, 4)),
                           ("next_token_logits", torch.zeros(12, 0)),
                           ("next_token_logits", torch.zeros(12, 4, dtype=torch.int32)),
                           ("next_token_logits", torch.empty(12, 4, device="meta"))):
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, "selector inputs"):
                self.worker._selector_sampling_accept(**{**self.kwargs, key: value})
        for top_ks in (self.info.top_ks[:1], self.info.top_ks.long(), self.info.top_ks.view(-1, 1)):
            self.info.top_ks = top_ks
            with self.assertRaisesRegex(RuntimeError, "selector inputs"):
                self.worker._selector_sampling_accept(**self.kwargs)
        self.regular.assert_not_called()
        self.greedy.assert_not_called()

    def test_processed_logits_use_torch_argmax_semantics(self):
        mixed.install()
        torch = self.torch
        logits = self.kwargs["next_token_logits"]
        logits[0, 2] = torch.nan
        logits[1].fill_(-torch.inf)
        self.worker._selector_sampling_accept(**self.kwargs)
        self.assertTrue(torch.equal(self.greedy.call_args.kwargs["target_predict"], logits.argmax(-1)))

    def test_homogeneous_and_native_errors(self):
        mixed.install()
        for greedy in (True, False):
            self.info.facts.all_greedy = self.info.facts.any_greedy = greedy
            self.assertIs(self.worker._selector_sampling_accept(**self.kwargs), self.regular.return_value)
        self.info.facts.any_greedy = True
        self.regular.side_effect = ValueError("native failure")
        with self.assertRaisesRegex(ValueError, "native failure"):
            self.worker._selector_sampling_accept(**self.kwargs)
        self.assertEqual(self.regular.call_count, 3)
        self.greedy.assert_not_called()

        self.choose.assert_not_called()

    def test_sparse_verify_defers_mixed_batches_to_the_dense_selector(self):
        native = self.sparse.eligible
        mixed.install()
        verify = SimpleNamespace(batch=SimpleNamespace(sampling_info=self.info))
        self.assertFalse(self.sparse.eligible(verify=verify, max_top_k=20, shard_width=64))
        native.assert_not_called()
        self.info.facts.any_greedy = False
        self.assertTrue(self.sparse.eligible(verify=verify, max_top_k=20, shard_width=64))
        native.assert_called_once_with(self.sparse, verify=verify, max_top_k=20, shard_width=64)

    def test_rollback_and_api_drift(self):
        original = self.worker._selector_sampling_accept.__func__
        with self.assertRaisesRegex(RuntimeError, "later hook"), installation():
            mixed.install()
            replacement = self.worker._selector_sampling_accept.__func__
            mixed.install()
            self.assertIs(self.worker._selector_sampling_accept.__func__, replacement)
            raise RuntimeError("later hook")
        self.assertIs(self.worker._selector_sampling_accept.__func__, original)
        self.assertFalse(mixed._installed)
        with self.assertRaisesRegex(RuntimeError, "signature"):
            mixed.wrap_selector(lambda self, **kwargs: None)
        mixed.install()
        good = self.regular.return_value
        for value in (good[:2], (good[0], good[1].int(), good[2]), (good[0][:1], *good[1:])):
            self.regular.return_value = value
            with self.assertRaisesRegex(RuntimeError, "selector tensors"):
                self.worker._selector_sampling_accept(**self.kwargs)
        self.greedy.assert_not_called()
