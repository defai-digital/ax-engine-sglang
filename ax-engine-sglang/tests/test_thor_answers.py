"""CPU checks for the normal-EOS latency and numerical answer benchmark."""

from decimal import Decimal
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

SCRIPTS = Path(__file__).resolve().parents[2] / "benchmarks/sglang"
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    import bench_thor_answers as bench


class AnswerTests(unittest.TestCase):
    def setUp(self):
        self.prompts = [dict(id=f"example-{i}", ids=[i], task="gsm8k", expected=Decimal(i)) for i in range(8)]
        self.info = dict(max_running_requests=4, random_seed=42, disable_radix_cache=True,
                         speculative_algorithm="DFLASH", context_length=1792, admin_api_key="private",
                         speculative_num_draft_tokens=8, speculative_dflash_block_size=8,
                         speculative_draft_attention_backend="triton", min_free_slots_delay=1,
                         enable_deterministic_inference=True)
        self.enterContext(patch("sys.stdout", io.StringIO()))
        self.idle = self.enterContext(patch.object(bench, "idle"))
        self.post = self.enterContext(patch.object(bench, "post", side_effect=self.respond))
        self.override = {}

    def respond(self, url, payload, timeout):
        self.assertEqual(url, "http://example/generate")
        self.assertFalse(payload["sampling_params"]["ignore_eos"])
        replies = []
        for name, (i,) in zip(payload["rid"], payload["input_ids"], strict=True):
            meta = dict(id=name, prompt_tokens=1, cached_tokens=0, completion_tokens=2, spec_verify_ct=1,
                        finish_reason=dict(type="stop"))
            meta.update(self.override)
            replies.append(dict(text=f"reasoning\n#### {i}", output_ids=[i, 42], meta_info=meta))
        return replies

    def test_scores(self):
        def score(text):
            return bench.score(text, Decimal("-1234.5"))

        self.assertEqual(score("Steps\n#### -1,234.50\n"), (True, True))
        self.assertEqual(score("#### 1\n#### -1234.5"), (True, False))
        self.assertEqual(score("The answer is $-1234.5."), (True, False))
        self.assertEqual(score("Final result\n-1234.5."), (True, False))
        self.assertEqual(score("#### 1\nAnswer: -1234.5"), (False, False))
        self.assertEqual(score("unknown"), (False, False))

    def test_render(self):
        tokenizer = Mock()
        tokenizer.encode.return_value = [21]
        item = dict(task="python-trace", id="one", question="print(0)", expected="0")
        result = bench.prepare([dict(task="open"), item], tokenizer)
        self.assertEqual(result, [dict(id="one", task=item["task"], expected=Decimal(0), ids=[21])])
        tokenizer.apply_chat_template.assert_called_once_with(
            [dict(role="user", content=item["question"] + bench.INSTRUCTION)],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        with self.assertRaises(ValueError):
            bench.prepare([item, item], tokenizer)

    def test_unscored_questions_and_limit(self):
        tokenizer = Mock()
        tokenizer.encode.side_effect = [[i] for i in range(8)]
        items = [dict(id=i, question=f"Explain example {i}") for i in range(8)]
        prompts = bench.prepare(items, tokenizer, unscored=True)
        tokenizer.apply_chat_template.assert_any_call(
            [dict(role="user", content="Explain example 0")],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        self.assertNotIn("expected", prompts[0])
        result = bench.measure("http://example", prompts, self.info, cap=32)
        self.assertFalse(result["scored"])
        self.assertEqual(result["cap"], 32)
        self.assertNotIn("Explain example", json.dumps(result))
        for row in result["results"][1]["rows"]:
            self.assertNotIn("correct", row)
            self.assertNotIn("strict", row)
            self.assertEqual(row["task"], "open")
        self.assertEqual({call.args[1]["sampling_params"]["max_new_tokens"]
                          for call in self.post.call_args_list}, {32})

    def test_unscored_validation(self):
        with self.assertRaises(ValueError):
            bench.prepare([dict(id=1, question="  ")], Mock(), unscored=True)
        for cap in (0, 1, 2.5, 1792):
            with self.assertRaises(ValueError):
                bench.measure("http://example", self.prompts, self.info, cap=cap)
        self.prompts[0].pop("expected")
        with self.assertRaises(ValueError):
            bench.measure("http://example", self.prompts, self.info)
        self.post.assert_not_called()

    def test_timing_and_hashes(self):
        result = bench.measure("http://example", self.prompts, self.info, reverse=True)
        self.assertEqual(result["slots"], 4)
        self.assertEqual(result["server"]["max_running_requests"], 4)
        self.assertEqual(result["server"]["speculative_dflash_block_size"], 8)
        self.assertEqual(result["server"]["speculative_draft_attention_backend"], "triton")
        self.assertTrue(result["server"]["enable_deterministic_inference"])
        self.assertEqual(result["server"]["min_free_slots_delay"], 1)
        self.assertEqual(self.idle.call_count, 4)
        self.assertEqual(self.post.call_count, (4 + 8) + (1 + 2))
        self.assertEqual([p["mode"] for p in result["results"]], ["refill", "fixed"])
        self.assertEqual([len(p["rpc_s"]) for p in result["results"]], [8, 2])
        self.assertNotIn("private", json.dumps(result))
        self.assertNotIn("reasoning", json.dumps(result))
        for group in result["results"]:
            self.assertEqual([r["sha256"] for r in group["rows"]], [bench.digest([i, 42]) for i in range(8)])
            self.assertTrue(all(row["strict"] for row in group["rows"]))

    def test_server_and_prompt_guards(self):
        for change in (dict(context_length=1536), dict(random_seed=0), dict(max_running_requests=3),
                       dict(speculative_num_draft_tokens=4), dict(speculative_draft_attention_backend=None),
                       dict(enable_deterministic_inference=None),
                       dict(disable_radix_cache=False), dict(speculative_algorithm="MTP")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                bench.measure("http://example", self.prompts, {**self.info, **change})
        with self.assertRaises(ValueError):
            bench.measure("http://example", self.prompts[:5], self.info)
        self.post.assert_not_called()

    def test_cli_uses_local_tokenizer(self):
        target = Path(self.enterContext(tempfile.TemporaryDirectory()))
        items, out = target / "items.json", target / "timings.json"
        items.write_text(json.dumps([dict(id=str(i), task="gsm8k", question="Question", expected=i)
                                     for i in range(4)]))
        loader = Mock()
        loader.from_pretrained.return_value.encode.side_effect = [[i] for i in range(4)]
        self.enterContext(patch.dict(sys.modules, transformers=Mock(AutoTokenizer=loader)))
        self.enterContext(patch.object(bench, "urlopen", return_value=io.BytesIO(json.dumps(self.info).encode())))
        args = [str(items), str(target), str(out), "--base-url", "http://example/"]
        bench.main(args)
        loader.from_pretrained.assert_called_once_with(target, local_files_only=True, trust_remote_code=False)
        self.assertEqual(len(json.loads(out.read_bytes())["results"]), 2)
        with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
            bench.main(args)

    def test_unscored_cli(self):
        target = Path(self.enterContext(tempfile.TemporaryDirectory()))
        items, out = target / "items.json", target / "timings.json"
        items.write_text(json.dumps([dict(id=i, question="A question") for i in range(4)]))
        loader = Mock()
        loader.from_pretrained.return_value.encode.side_effect = [[i] for i in range(4)]
        self.enterContext(patch.dict(sys.modules, transformers=Mock(AutoTokenizer=loader)))
        self.enterContext(patch.object(bench, "urlopen", return_value=io.BytesIO(json.dumps(self.info).encode())))
        bench.main([str(items), str(target), str(out), "--base-url", "http://example",
                    "--unscored", "--max-tokens", "384"])
        result = json.loads(out.read_bytes())
        self.assertEqual(result["cap"], 384)
        self.assertFalse(result["scored"])
        self.assertEqual({call.args[1]["sampling_params"]["max_new_tokens"]
                          for call in self.post.call_args_list}, {64, 384})

    def test_tendem_chain_reports_width_in_the_token_count(self):
        info = dict(self.info, version="1.0.0", context_length=4096, attention_backend="triton",
                    speculative_use_block_verification=False, speculative_dflash_block_size=None,
                    enable_linear_replayssm_spec=True)
        for change in (dict(enable_linear_replayssm_spec=False), dict(speculative_num_draft_tokens=4),
                       dict(speculative_use_block_verification=True), dict(speculative_draft_attention_backend=None)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                bench.measure("http://example", self.prompts, {**info, **change})
        self.post.assert_not_called()
        result = bench.measure("http://example", self.prompts, info)
        self.assertEqual(result["server"]["speculative_num_draft_tokens"], 8)
        self.assertIsNone(result["server"]["speculative_dflash_block_size"])

    def test_tree_reports_verification_nodes(self):
        info = {**self.info, "speculative_algorithm": "FC1_DFLASH_TREE", "speculative_num_draft_tokens": 32}
        for change in (dict(enable_deterministic_inference=None), dict(speculative_num_draft_tokens=8),
                       dict(speculative_num_draft_tokens=32.0)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                bench.measure("http://example", self.prompts, {**info, **change})
        self.post.assert_not_called()
        result = bench.measure("http://example", self.prompts, info)
        self.assertEqual(result["server"]["speculative_num_draft_tokens"], 32)

    def test_omitted_stop_is_distinct_from_an_incomplete_answer(self):
        self.override = dict(completion_tokens=3)
        rows, _ = bench.request("http://example", self.prompts[:1], 3, False)
        self.assertEqual(rows[0]["tokens"], 2)
        self.assertTrue(rows[0]["omitted_stop"])
        self.assertEqual(rows[0]["sha256"], bench.digest([0, 42]))
        with self.assertRaises(ValueError):
            bench.request("http://example", self.prompts[:1], 2, False)
        for count in (4, 3.0, True):
            self.override = dict(completion_tokens=count)
            with self.subTest(count=count), self.assertRaises(ValueError):
                bench.request("http://example", self.prompts[:1], 4, False)

    def test_response_validation(self):
        for change in (dict(prompt_tokens=0), dict(cached_tokens=1), dict(spec_verify_ct=0),
                       dict(finish_reason=dict(type="length")), dict(id="wrong"), dict(completion_tokens=1)):
            self.override = change
            with self.subTest(change=change), self.assertRaises(ValueError):
                bench.request("http://example", self.prompts, 64, False)
        self.override = {}
        with self.assertRaises(ValueError):
            bench.request("http://example", self.prompts, 64, True)
        self.override = dict(spec_verify_ct=None)
        result = bench.measure("http://example", self.prompts, {**self.info, "speculative_algorithm": None})
        self.assertTrue(result["ar"])
        self.assertEqual(result["results"][0]["mode"], "fixed")
