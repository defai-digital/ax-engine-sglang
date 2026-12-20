"""Regression tests for the CPU sides of the serving gates."""
from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks" / "sglang"))

import mixed_requests_check as mixed
import sglang_teacher_check as teacher
import stress_multiuser as stress


class TeacherTests(unittest.TestCase):
    def setUp(self):
        self.meta = {"prompt_tokens": 3, "finish_reason": {"type": "length"},
                     "input_token_logprobs": [None, [-0.75, 7, ""]],
                     "input_top_logprobs": [None, [[-0.75, 7, ""], [-0.25, 8, ""]]]}

    def test_teacher_uses_highest_score_even_when_entries_are_out_of_order(self):
        self.assertEqual(teacher.score_response(self.meta, [7], 3, "test"), [
            {"pos": 0, "committed": 7, "best": 8, "regret": 0.5}])

    def test_teacher_rejects_invalid_scores_or_incomplete_responses(self):
        cases = [
            ({"input_token_logprobs": [None, [float("nan"), 7]]}, "non-finite"),
            ({"input_top_logprobs": [None, [[float("inf"), 7]]]}, "non-finite"),
            ({"input_top_logprobs": [None, [[0.1, 7]]]}, "positive"),
            ({"input_top_logprobs": [None, [[-0.9, 8]]]}, "exceeds"),
            ({"finish_reason": {"type": "abort"}}, "did not finish"),
            ({"prompt_tokens": 2}, "full prompt"),
        ]
        for patch_values, expected in cases:
            with self.subTest(expected=expected), self.assertRaisesRegex(ValueError, expected):
                teacher.score_response({**self.meta, **patch_values}, [7], 3, "test")

    def test_failed_teacher_rerun_invalidates_an_old_verdict(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / "out.json"
            out.write_text('{"passed": true}')
            argv = ["teacher", "--base-url", "http://unused", "--server-log", str(root / "log"),
                    "--ids", str(root / "missing"), "--out", str(out)]
            modules = {"transformers": SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda _: None)),
                       "prompts": SimpleNamespace(load_prompt_sets=None)}
            with patch.object(sys, "argv", argv), patch.dict(sys.modules, modules):
                with self.assertRaises(FileNotFoundError):
                    teacher.main()
            self.assertFalse(out.exists())


class MixedRequestTests(unittest.TestCase):
    def response(self, content, finish="stop", **choice_fields):
        return {"choices": [{"message": {"content": content}, "finish_reason": finish, **choice_fields}]}

    def test_incomplete_or_malformed_success_responses_fail(self):
        for response in ({}, self.response("partial", "abort"), self.response(" ")):
            with self.subTest(response=response):
                self.assertIsNotNone(mixed.check("greedy", 200, response))

    def test_schema_requires_types_and_logprobs_require_usage(self):
        self.assertIsNone(mixed.check("json_schema", 200, self.response('{"name": "Python", "year": 1991}')))
        for invalid in ('["name", "year"]', '{"name": 1, "year": 1991}', '{"name": "Python", "year": true}'):
            with self.subTest(invalid=invalid):
                self.assertIsNotNone(mixed.check("json_schema", 200, self.response(invalid)))
        response = self.response("Python", logprobs={"content": [{}]})
        self.assertIsNotNone(mixed.check("logprobs", 200, response))
        response["usage"] = {"completion_tokens": 1}
        self.assertIsNone(mixed.check("logprobs", 200, response))


class StressTests(unittest.TestCase):
    def run_stress(self, post, abort=0, usage=(0, 0.1, 0.1), live=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, log, out = (root / name for name in ("ids.json", "server.log", "out.json"))
            inputs.write_text("[[10]]")
            log.touch()
            argv = ["stress", "--input-ids", str(inputs), "--server-log", str(log), "--out", str(out),
                    "--n-ref", "1", "--n-stress", "1", "--abort", str(abort)]
            if live:
                argv.append("--abort-after-first-chunk")
            with (patch.object(sys, "argv", argv), patch.object(stress, "post", post),
                  patch.object(stress, "last_usage", return_value=usage), patch.object(stress.time, "sleep"),
                  patch.object(stress.random.Random, "uniform", return_value=0), redirect_stdout(io.StringIO())):
                with self.assertRaises(SystemExit) as finished:
                    stress.main()
            return finished.exception.code, json.loads(out.read_text())

    @staticmethod
    def chunk(ids, finish=None):
        meta = {"finish_reason": {"type": finish} if finish else None}
        return b"data: " + json.dumps(dict(output_ids=ids, meta_info=meta)).encode() + b"\n\n"

    def test_live_abort_waits_for_progress_and_drains_the_stream(self):
        prefix = b": keepalive\n" + self.chunk([]) + self.chunk([10, 11])
        body = prefix + self.chunk([10, 11, 12]) + self.chunk([10, 11, 12], "abort") + b"data: [DONE]\n"
        stream = io.BytesIO(body)
        observed = []

        def post(url, data, **kwargs):
            if url.endswith("/abort_request"):
                observed.append((data["rid"], stream.tell()))
                return {}
            return {"output_ids": [12], "meta_info": {"finish_reason": {"type": "stop"}}}

        with patch.object(stress.urllib.request, "urlopen", return_value=stream) as opened:
            code, report = self.run_stress(post, abort=1, live=True)
        self.assertEqual(code, 0, report)
        sent = json.loads(opened.call_args.args[0].data)
        self.assertTrue(sent["stream"])
        self.assertEqual(sent["sampling_params"]["max_new_tokens"], 512)
        self.assertTrue(sent["sampling_params"]["ignore_eos"])
        self.assertEqual(observed, [(sent["rid"], len(prefix) - 1)])
        self.assertTrue(stream.closed)
        self.assertTrue(report["abort_after_first_chunk"])
        self.assertEqual(report["client_abort_probability"], 1)
        self.assertEqual((report["requests"], report["workers"], report["seed"]), (1, 24, 0))
        self.assertEqual(report["stress"]["selected"], 1)
        self.assertEqual(report["stress"]["aborted_sent"], 1)
        self.assertEqual(report["stress"]["aborted_seen"], 1)

    def test_live_abort_rejects_early_finish_missed_abort_and_incomplete_stream(self):
        done = b"data: [DONE]\n"
        for data, sent in ((done, 0), (self.chunk([1], "stop") + done, 0),
                           (b"data: []\n" + done, 0), (self.chunk([True]) + done, 0),
                           (self.chunk([-1]) + done, 0),
                           (b'data: {"output_ids":[1],"meta_info":{"id":"other"}}\n' + done, 0),
                           (self.chunk([1]) + self.chunk([1], "stop") + done, 1),
                           (self.chunk([1]) + self.chunk([2], "abort") + done, 1),
                           (self.chunk([1]) + self.chunk([1], "abort"), 1)):
            calls = []
            with self.subTest(data=data), patch.object(stress.urllib.request, "urlopen", return_value=io.BytesIO(data)):
                with self.assertRaises(ValueError):
                    stress.cancel_live_stream("http://test", [123], "live", 512, lambda: calls.append(True))
                self.assertEqual(len(calls), sent)

    def test_an_aborted_request_may_carry_its_last_accept_run(self):
        aborted = {"output_ids": list(range(70)), "meta_info": {"finish_reason": {"type": "abort"}}}
        self.assertEqual(stress.generation_result(aborted, 64, allow_abort=True), (aborted["output_ids"], "abort"))
        with self.assertRaisesRegex(ValueError, "70/64 tokens"):   # not asked for: still a failure
            stress.generation_result(aborted, 64)
        for output, finish in ((list(range(70)), "length"), ([1, -2], "abort"), (None, "abort")):
            with self.subTest(finish=finish), self.assertRaisesRegex(ValueError, "malformed"):
                stress.generation_result({"output_ids": output, "meta_info": {"finish_reason": finish}}, 64,
                                         allow_abort=True)

    def test_unsolicited_abort_fails_the_stress_gate(self):
        def post(url, body, **kwargs):
            finish = "abort" if "rid" in body else "stop"
            return {"output_ids": [12], "meta_info": {"finish_reason": {"type": finish}}}

        code, report = self.run_stress(post)
        self.assertEqual(code, 1)
        self.assertEqual(report["stress"]["errors"], 1)

    def test_matching_non_idle_usage_cannot_pass(self):
        def post(url, body, **kwargs):
            return {"output_ids": [12], "meta_info": {"finish_reason": {"type": "stop"}}}

        code, report = self.run_stress(post, usage=(3, 0.1, 0.1))
        self.assertEqual(code, 1)
        self.assertFalse(report["usage_returned"])

    def test_cancellation_must_be_observed_when_requested(self):
        attempted = threading.Event()

        def post(url, body, **kwargs):
            if url.endswith("/abort_request"):
                attempted.set()
                return {}
            if "rid" in body:
                self.assertTrue(attempted.wait(2))
            return {"output_ids": [12], "meta_info": {"finish_reason": {"type": "stop"}}}

        code, report = self.run_stress(post, abort=1)
        self.assertEqual(code, 1)
        self.assertEqual(report["stress"]["aborted_sent"], 1)
        self.assertFalse(report["cancellation_exercised"])

    def test_successful_cancellation_and_idle_usage_pass(self):
        attempted = threading.Event()

        def post(url, body, **kwargs):
            if url.endswith("/abort_request"):
                attempted.set()
                return {}
            if "rid" in body:
                self.assertTrue(attempted.wait(2))
                return {"output_ids": [], "meta_info": {"finish_reason": {"type": "abort"}}}
            return {"output_ids": [12], "meta_info": {"finish_reason": {"type": "stop"}}}

        code, report = self.run_stress(post, abort=1)
        self.assertEqual(code, 0)
        self.assertTrue(report["usage_returned"])
        self.assertTrue(report["cancellation_exercised"])


class RadixMultiturnTests(unittest.TestCase):
    """benchmarks/sglang/radix_multiturn.py: what counts as a served checkpoint and an equal first token."""

    def setUp(self):
        import radix_multiturn
        self.tool = radix_multiturn

    def row(self, **changes):
        row = {"prompt_tokens": 100, "conversation_tokens": 440, "cached_tokens": 256, "flushed_cached_tokens": 0,
               "expected_checkpoint": 256, "decode_checkpoint": True, "first_token_equal": True,
               "probability_difference": 0.01, "shared_candidates": 5, "probe_equal": True,
               "probe_common_prefix": 48, "first_seconds": 0.05, "flushed_first_seconds": 0.09,
               "token": 7, "logprob": -0.5, "turn_output_ids": [1, 2, 3], "probe_ids": [4, 5]}
        return {**row, **changes}

    def test_every_expected_checkpoint_must_be_served(self):
        passed = lambda rows: self.tool.summarize(8, rows, 0.5)["passed"]
        self.assertTrue(passed([self.row(), self.row()]))
        short = self.row(expected_checkpoint=None, cached_tokens=0, decode_checkpoint=False)   # crossed none
        self.assertTrue(passed([self.row(), short]))
        self.assertFalse(passed([short, short]))                                    # nothing was exercised
        self.assertFalse(passed([self.row(), self.row(cached_tokens=0, decode_checkpoint=False)]))
        self.assertFalse(passed([self.row(), self.row(expected_checkpoint=512)]))   # an older checkpoint only
        self.assertFalse(passed([self.row(), self.row(flushed_cached_tokens=256)])) # the reference hit the cache
        self.assertTrue(passed([self.row(), self.row(probability_difference=0.33)]))   # stock SGLang's own size
        self.assertFalse(passed([self.row(), self.row(probability_difference=0.6)]))
        self.assertFalse(passed([self.row(), self.row(probability_difference=float("nan"))]))

    def test_a_first_token_flip_passes_only_as_a_near_tie(self):
        difference = self.tool.probability_difference
        exp = math.exp
        warm = {"token": 7, "candidates": {7: -0.70, 9: -0.72, 4: -6.0}}
        self.assertAlmostEqual(difference(warm, {"token": 7, "candidates": {7: -0.71, 9: -0.72, 4: -6.0}}),
                               exp(-0.70) - exp(-0.71))
        self.assertAlmostEqual(difference(warm, {"token": 9, "candidates": {7: -0.73, 9: -0.69, 2: -6.1}}),
                               exp(-0.69) - exp(-0.72))
        self.assertEqual(difference(warm, {"token": 3, "candidates": {3: -0.1, 5: -3.0}}), float("inf"))
        self.assertTrue(math.isnan(difference(warm, {"token": 7, "candidates": {7: -0.7, 9: float("nan"), 4: -6.0}})))
        # an unlikely candidate that moves by nats is numerical noise, a likely one is not
        sure = {"token": 7, "candidates": {7: -0.01, 9: -5.5, 4: -11.0}}
        self.assertLess(difference(sure, {"token": 7, "candidates": {7: -0.02, 9: -6.1, 4: -15.2}}), 0.01)
        self.assertGreater(difference(sure, {"token": 7, "candidates": {7: -0.70, 9: -0.72, 4: -11.0}}), 0.4)

    def test_reference_compares_warm_requests_on_equal_first_turns(self):
        summarize = lambda rows, reference, tolerance=0.0: self.tool.summarize(8, rows, 0.5, reference, tolerance)
        same = summarize([self.row(), self.row()], [self.row(), self.row()])
        self.assertTrue(same["passed"])
        self.assertEqual(same["reference_conversations"], 2)
        self.assertEqual(same["reference_logprob_difference_max"], 0.0)
        # another checkpoint under the same input: the warm request moves
        moved = summarize([self.row(), self.row(logprob=-0.52)], [self.row(), self.row()])
        self.assertFalse(moved["passed"])
        self.assertAlmostEqual(moved["reference_logprob_difference_max"], 0.02)
        self.assertTrue(summarize([self.row(), self.row(logprob=-0.52)], [self.row(), self.row()], 0.05)["passed"])
        self.assertFalse(summarize([self.row(), self.row(token=9)], [self.row(), self.row()], 0.05)["passed"])
        # another first turn is another input: not compared, and no comparable conversation does not fail
        other = summarize([self.row(), self.row(logprob=-3.0, turn_output_ids=[9])], [self.row(), self.row()])
        self.assertTrue(other["passed"])
        self.assertEqual(other["reference_conversations"], 1)
        none = summarize([self.row(turn_output_ids=[9])], [self.row()])
        self.assertTrue(none["passed"])
        self.assertIsNone(none["reference_logprob_difference_max"])
        # a conversation that restored no decode checkpoint on one of the servers is a prefill there
        short = self.row(expected_checkpoint=None, cached_tokens=0, decode_checkpoint=False, logprob=-2.0)
        self.assertEqual(summarize([self.row(), short], [self.row(), self.row()])["reference_conversations"], 1)
        self.assertEqual(summarize([self.row(), self.row()], [self.row(), short])["reference_conversations"], 1)
        # a NaN fails, and so do reports from other prompts
        self.assertFalse(summarize([self.row(), self.row(logprob=float("nan"))], [self.row(), self.row()], 0.05)["passed"])
        with self.assertRaises(SystemExit):
            summarize([self.row(), self.row()], [self.row(), self.row(prompt_tokens=77)])
        # a client count the reference did not run: nothing to compare
        self.assertEqual(summarize([self.row()], [])["reference_conversations"], 0)
        # without a reference the summary has no reference fields
        self.assertNotIn("reference_conversations", self.tool.summarize(8, [self.row()], 0.5))
