"""CPU checks for the normal-EOS latency and numerical answer benchmark."""

from copy import deepcopy
from decimal import Decimal
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

SCRIPTS = Path(__file__).resolve().parents[2] / "benchmarks/sglang"
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    import bench_thor_answers as bench
    import compare_thor_answers as compare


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
        self.assertNotIn("answer_key_sha256", result)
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
        self.assertEqual(result["answer_key_sha256"], bench.answer_key_digest(self.prompts))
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

    def test_reversed_protocol_detects_lost_credit_at_unchanged_score(self):
        before = bench.measure("http://example", self.prompts, self.info)
        after = bench.measure("http://example", self.prompts, self.info, reverse=True)
        for reply, index in ((before["results"][0], 0), (after["results"][1], 1)):
            reply["rows"][index].update(sha256=bench.digest([index, 43]), correct=False, strict=False)
        result = compare.compare_runs(before, after)
        self.assertEqual(result["order"], dict(reference=["fixed", "refill"], candidate=["refill", "fixed"]))
        fixed = result["pairs"]["fixed"]
        self.assertEqual(fixed["reference"]["strict"], fixed["candidate"]["strict"])
        self.assertEqual(fixed["changed_outputs"], ["example-0", "example-1"])
        change = dict(lost=["example-1"], gained=["example-0"])
        self.assertEqual(fixed["scores"], dict(strict=change, correct=change))
        self.assertEqual(result["pairs"]["refill"]["changed_outputs"], [])
        self.assertEqual(result["fixed_to_refill"]["reference"]["changed_outputs"], ["example-0"])
        self.assertEqual(result["fixed_to_refill"]["candidate"]["scores"]["strict"],
                         dict(lost=[], gained=["example-1"]))
        self.assertTrue(result["answer_key_verified"])
        self.check_cli(before, after, "--no-score-loss", status=1)
        self.check_cli(before, after, "--require-counts")
        perfect = bench.measure("http://example", self.prompts, self.info)
        self.check_cli(before, perfect, "--no-score-loss")
        before["results"][0]["rows"][0]["correct"] = True
        self.check_cli(perfect, before, "--no-score-loss", status=1)  # lost strict credit only
        self.check_cli(before, perfect, "--no-score-loss")

    def test_answer_key_uses_exact_numeric_values(self):
        def fingerprint(*numbers):
            return bench.answer_key_digest([dict(expected=Decimal(x)) for x in numbers])
        self.assertEqual(fingerprint("0", "5", "3200"), fingerprint("-0", "5.00", "3.2E+3"))
        self.assertNotEqual(fingerprint("5", "32"), fingerprint("5", "320"))
        self.assertNotEqual(fingerprint("32", "5"), fingerprint("5", "32"))
        self.assertNotEqual(fingerprint("1"), fingerprint("1." + "0" * 32 + "1"))

    def check_cli(self, left, right, *options, status=0):
        with tempfile.TemporaryDirectory() as directory, patch("sys.stdout", io.StringIO()) as out:
            paths = [str(Path(directory) / name) for name in ("ref.json", "candidate.json")]
            for path, data in zip(paths, (left, right)):
                Path(path).write_text(json.dumps(data))
            with patch("sys.stderr", io.StringIO()):
                if status:
                    with self.assertRaises(SystemExit) as cm:
                        compare.main([*paths, *options])
                    self.assertEqual(cm.exception.code, status)
                else:
                    compare.main([*paths, *options])
            if status != 2:
                self.assertEqual(json.loads(out.getvalue()), compare.compare_runs(left, right))

    def test_verification_changes_cannot_cancel_and_stop_metadata_is_separate(self):
        before = bench.measure("http://example", self.prompts, self.info)
        after = deepcopy(before)
        before["results"][0]["rows"][0]["verify"] = 2
        after["results"][0]["rows"][1]["verify"] = 2
        pair = compare.compare_runs(before, after)["pairs"]["fixed"]
        self.assertEqual(pair["changed_verifications"], [dict(id="example-0", before=2, after=1),
                                                        dict(id="example-1", before=1, after=2)])
        self.check_cli(before, after, "--require-counts", status=1)
        self.check_cli(before, after, "--require-exact")
        after["results"][1]["rows"][4]["omitted_stop"] = True
        pair = compare.compare_runs(before, after)["pairs"]["refill"]
        self.assertEqual(pair["changed_metadata"], [dict(id="example-4", fields=["omitted_stop"])])
        self.check_cli(before, after, "--require-exact", status=1)

    def test_target_only_and_immediate_stop(self):
        spec = bench.measure("http://example", self.prompts, self.info)
        row = spec["results"][0]["rows"][0]
        row.update(tokens=1, sha256=bench.digest([1]), verify=0)
        self.override = dict(spec_verify_ct=0)
        target = bench.measure("http://example", self.prompts, dict(self.info, speculative_algorithm=None))
        result = compare.compare_runs(target, spec)
        self.assertIsNone(result["pairs"]["fixed"]["changed_verifications"])
        self.assertEqual(result["pairs"]["fixed"]["changed_outputs"], ["example-0"])
        self.check_cli(target, spec, "--require-counts", status=2)
        self.check_cli(target, target, "--require-counts", status=2)
        row.update(omitted_stop=True)
        with self.assertRaises(ValueError):
            compare.compare_runs(target, spec)

    def test_unscored_and_legacy_comparisons(self):
        prompts = [dict(id=p["id"], ids=p["ids"], task="open") for p in self.prompts]
        unscored = bench.measure("http://example", prompts, self.info)
        self.check_cli(unscored, unscored, "--require-counts", "--require-exact")
        self.check_cli(unscored, unscored, "--no-score-loss", status=2)
        scored = bench.measure("http://example", self.prompts, self.info)
        older = deepcopy(scored)
        del older["answer_key_sha256"]
        self.assertFalse(compare.compare_runs(scored, older)["answer_key_verified"])
        self.check_cli(scored, older, "--no-score-loss", status=2)
        self.check_cli(older, older, "--no-score-loss", status=2)
        older["answer_key_sha256"] = bench.digest(["other"])
        with self.assertRaisesRegex(ValueError, "answer key"):
            compare.compare_runs(scored, older)

    def test_misaligned_or_incomplete_comparisons_fail_before_reporting(self):
        a = bench.measure("http://example", self.prompts, self.info)
        for change in (dict(prompt_sha256="0" * 64), dict(seed=0), dict(slots=8), dict(cap=64),
                       dict(server=dict(a["server"], disable_radix_cache=False)),
                       dict(results=a["results"][:1]), dict(results=[a["results"][0]] * 2)):
            with self.subTest(field=next(iter(change))), self.assertRaises(ValueError):
                compare.compare_runs(a, dict(a, **change))
        for change in (dict(verify=True), dict(verify=0), dict(tokens=-1), dict(finish="length"),
                       dict(correct=False, strict=True), dict(sha256="bad"), dict(id="example-1")):
            b = deepcopy(a)
            b["results"][0]["rows"][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare.compare_runs(a, b)
        b = deepcopy(a)
        b["results"][1]["rows"].reverse()
        with self.assertRaisesRegex(ValueError, "order"):
            compare.compare_runs(b, b)
        b["results"][0]["rpc_s"][0] = math.nan
        with self.assertRaisesRegex(ValueError, "timings"):
            compare.compare_runs(a, b)

    def test_comparator_rejects_same_file(self):
        with tempfile.TemporaryDirectory() as directory, patch("sys.stderr", io.StringIO()) as err:
            path = Path(directory) / "answers.json"
            path.write_text(json.dumps(bench.measure("http://example", self.prompts, self.info)))
            with self.assertRaises(SystemExit) as cm:
                compare.main([str(path), str(path)])
            self.assertEqual(cm.exception.code, 2)
            self.assertIn("two different files", err.getvalue())
