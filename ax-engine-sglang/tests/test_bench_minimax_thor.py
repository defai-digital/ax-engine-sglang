"""CPU checks for the MiniMax complete-answer benchmark."""

import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "sglang"))
import bench_minimax_thor as bench


class MiniMaxQualityTest(unittest.TestCase):
    def test_text_records_spec_counters_in_the_sglext_stream_chunk(self):
        counters = {"spec_verify_ct": 4, "spec_num_proposed_drafts": 4, "spec_num_correct_drafts": 3}
        stream = [
            {"choices": [{"text": "answer", "finish_reason": "length"}]},
            {"choices": [], "sglext": {"spec_tokens_details": {**counters, "spec_accept_rate": 0.75}}},
            {"usage": {"prompt_tokens": 10, "completion_tokens": 7}},
        ]
        with patch.object(bench, "request", return_value=self.sse(stream)) as call:
            result = bench.text_request("url", "m27", 7, 0, [42], capture_spec=True)
        self.assertEqual(result["spec"], counters)
        self.assertTrue(call.call_args.args[1]["return_spec_tokens_details"])

    def test_text_requires_valid_counters_only_when_requested(self):
        stream = [
            {"choices": [{"text": "answer", "finish_reason": "length"}]},
            {"usage": {"prompt_tokens": 10, "completion_tokens": 7}},
        ]
        with patch.object(bench, "request", side_effect=lambda *a, **kw: self.sse(stream)) as call:
            self.assertNotIn("spec", bench.text_request("url", "m27", 7, 0, [42]))
            self.assertNotIn("return_spec_tokens_details", call.call_args.args[1])
            with self.assertRaisesRegex(RuntimeError, "speculative counters"):
                bench.text_request("url", "m27", 7, 0, [42], capture_spec=True)

    @staticmethod
    def sse(chunks):
        return io.BytesIO(b"".join(b"data: " + json.dumps(item).encode() + b"\n\n" for item in chunks))

    def test_extracts_only_the_visible_answer_for_inline_and_split_reasoning(self):
        self.assertEqual(bench.visible_answer("<think>draft</think>\nAnswer"), "Answer")
        self.assertEqual(bench.visible_answer(" Answer "), "Answer")
        self.assertEqual(bench.visible_answer("<think>unfinished"), "")
        self.assertEqual(bench.final_choice("<think>draft</think> A."), "A")
        self.assertIsNone(bench.final_choice("A because the subtraction gives 16"))

    def test_correct_letter_requires_a_completed_response(self):
        case = (0, bench.QUALITY_CASES[0])
        with patch.object(bench, "chat_answer", return_value=("A", "length")):
            self.assertFalse(bench.quality_request("url", "m27", case)["correct"])
        with patch.object(bench, "chat_answer", return_value=("A", "stop")):
            self.assertTrue(bench.quality_request("url", "m27", case)["correct"])

    def test_open_answers_keep_incomplete_results_without_inline_thoughts(self):
        results = {"q1": ("<think>draft</think> 好", "stop", 10),
                   "q2": ("<think>unfinished", "length", 2048),
                   "q3": ("Partial answer", "length", 2048)}
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(bench, "OPEN_QUALITY_CASES", [("x", "q1"), ("y", "q2"), ("z", "q3")]),
              patch.object(bench, "chat_reply", side_effect=lambda _, __, prompt, ___, **kw: results[prompt])):
            out = Path(tmp) / "open"
            bench.run_open_quality(SimpleNamespace(
                out=out, url="url", model="m27", clients=4, max_tokens=2048, sampling="greedy",
                cases=("x", "y", "z"), seeds=(42,),
            ))
            receipt = json.loads((out / "open-quality.json").read_text())

        self.assertEqual((receipt["clients"], receipt["max_tokens"], receipt["complete"]), (4, 2048, 1))
        self.assertEqual(receipt["sampling"], {"seed": 42, "temperature": 0, "top_p": 1})
        self.assertEqual([row["answer"] for row in receipt["rows"]], ["好", "", ""])
        self.assertEqual([row["finish_reason"] for row in receipt["rows"]], ["stop", "length", "length"])
        self.assertEqual([row["completion_tokens"] for row in receipt["rows"]], [10, 2048, 2048])

    def test_open_quality_can_repeat_one_prompt_with_distinct_request_seeds(self):
        reply = {"choices": [{"message": {"content": "Answer"}, "finish_reason": "stop"}],
                 "usage": {"completion_tokens": 23}}
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(bench, "read_json", return_value=reply) as call):
            out = Path(tmp) / "repeat"
            bench.run_open_quality(SimpleNamespace(
                out=out, url="url", model="m27", clients=4, max_tokens=3072, sampling="minimax-m27",
                cases=("tradeoff",), seeds=(42, 43, 44, 45),
            ))
            receipt = json.loads((out / "open-quality.json").read_text())
        self.assertEqual(receipt["sampling"], {"seeds": [42, 43, 44, 45], **bench.OPEN_SAMPLING["minimax-m27"]})
        self.assertEqual([(r["id"], r["seed"], r["completion_tokens"]) for r in receipt["rows"]],
                         [("tradeoff", seed, 23) for seed in (42, 43, 44, 45)])
        self.assertEqual({entry.args[1]["seed"] for entry in call.call_args_list}, {42, 43, 44, 45})

    def test_open_sampling_preset_uses_declared_minimax_parameters(self):
        reply = {"choices": [{"message": {"content": "Answer"}, "finish_reason": "stop"}]}
        with patch.object(bench, "read_json", return_value=reply) as call:
            self.assertEqual(bench.chat_answer("url", "m27", "prompt", 2048, sampling="minimax-m27"),
                             ("Answer", "stop"))
        payload = call.call_args.args[1]
        self.assertEqual((payload["seed"], payload["temperature"], payload["top_p"], payload["top_k"]),
                         (42, 1.0, 0.95, 40))

    def test_open_quality_keeps_other_answers_when_a_server_request_fails(self):
        def reply(*args, seed, **kwargs):
            if seed == 43:
                raise HTTPError("url", 500, "server error", {}, io.BytesIO())
            return "Complete answer", "stop", 20

        with (tempfile.TemporaryDirectory() as tmp, patch.object(bench, "chat_reply", side_effect=reply)):
            out = Path(tmp) / "repeat"
            bench.run_open_quality(SimpleNamespace(
                out=out, url="url", model="m27", clients=4, max_tokens=3072, sampling="minimax-m27",
                cases=("tradeoff",), seeds=(42, 43, 44),
            ))
            receipt = json.loads((out / "open-quality.json").read_text())
        self.assertEqual((receipt["complete"], receipt["request_errors"]), (2, 1))
        self.assertEqual([row["finish_reason"] for row in receipt["rows"]], ["stop", "error", "stop"])
        self.assertEqual(receipt["rows"][1]["request_error"], {"type": "HTTPError", "status": 500})

    def test_text_sweeps_selected_loads_in_both_orders_after_warmup(self):
        calls = []

        def fake_pass(args, prompts, indices, clients):
            calls.append((clients, list(indices)))
            return {"c": clients, "wall_s": 4, "output_tok_s": 128, "ttft_p50_s": 0.5,
                    "requests": [{"completion_tokens": 64, "ttft_s": 0.5} for _ in indices]}

        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(bench, "text_pass", side_effect=fake_pass)):
            tokens = Path(tmp) / "tokens.json"
            tokens.write_text(json.dumps([[i] for i in range(len(bench.PROMPTS))]))
            out = Path(tmp) / "sweep"
            bench.run_text(SimpleNamespace(out=out, token_ids=tokens, clients=[2, 4]))
            summary = json.loads((out / "summary.json").read_text())

        self.assertEqual(calls[:2], [(2, [8, 9]), (4, [8, 9, 8, 9])])
        self.assertEqual([c for c, _ in calls[2:]], [2, 4, 4, 2])
        self.assertTrue(all(indices == list(range(8)) for _, indices in calls[2:]))
        self.assertEqual(summary["2"], {"pooled_output_tok_s": 128, "ttft_p50_s": 0.5})
