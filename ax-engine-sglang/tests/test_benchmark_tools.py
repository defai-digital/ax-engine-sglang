"""CPU regressions for streamed timing, diagnostic provenance and round audits."""
import hashlib
import importlib
import io
import json
import subprocess
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / name) for name in ("benchmarks/baselines", "benchmarks/sglang", "ax-engine-sglang")]

from accept_oracle import audit_round, load_rounds, match_responses
from bench_qwen4_dflash2 import compare_tokens, load_reference, stream_pass, stream_request, valid_prompt
from compare_qwen4_runs import compare_runs
from common import is_diagnostic
from paired_speed import decode_seconds, group, main as paired_speed, points
from summarize import main as summarize
import token_identity

with patch.dict(sys.modules, {"openai": SimpleNamespace(AsyncOpenAI=None)}):
    bench_speed = importlib.import_module("bench_speed")


def chunk(content=None, finish=None, tokens=None):
    choices = [] if tokens is not None else [
        SimpleNamespace(delta=SimpleNamespace(content=content), finish_reason=finish)]
    usage = None if tokens is None else SimpleNamespace(completion_tokens=tokens)
    return SimpleNamespace(choices=choices, usage=usage)


def stream_client(*chunks):
    async def stream():
        for item in chunks:
            yield item

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=AsyncMock(side_effect=lambda **kwargs: stream()))))


class Qwen4StreamTests(unittest.TestCase):
    @staticmethod
    def response(*events, done=True):
        data = b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)
        return io.BytesIO(data + (b"data: [DONE]\n\n" if done else b""))

    def test_uses_token_deltas_and_ignores_late_usage_for_tpot(self):
        response = self.response(
            {"choices": [{"index": 0, "prompt_token_ids": [11], "text": "", "token_ids": [7, 8]}]},
            {"choices": [{"index": 0, "token_ids": [9, 10], "finish_reason": "length"}]},
            {"choices": [], "usage": {"completion_tokens": 4}},
        )
        with patch("bench_qwen4_dflash2.urlopen", return_value=response) as open_url, patch(
                "bench_qwen4_dflash2.time.perf_counter", side_effect=[10, 12, 14, 25, 26, 27]):
            row = stream_request("http://server/v1/completions", "qwen", [11], 4, 42)
        payload = json.loads(open_url.call_args.args[0].data)
        self.assertEqual(payload["prompt"], [11])
        self.assertEqual(payload["seed"], 42)
        self.assertTrue(payload["return_token_ids"])
        self.assertNotIn("return_spec_tokens_details", payload)
        self.assertTrue(payload["stream_options"]["include_usage"])
        self.assertEqual(row, dict(output_ids=[7, 8, 9, 10], tokens=4, first_chunk_tokens=2,
                                   seconds=17, ttft_s=2, tpot_s=1))

    def test_default_stream_ignores_unsolicited_speculative_details(self):
        response = self.response(
            {"choices": [{"index": 0, "token_ids": [7, 8], "finish_reason": "length"}]},
            {"choices": [], "sglext": {"spec_tokens_details": {"spec_verify_ct": 1}}},
            {"choices": [], "usage": {"completion_tokens": 2}},
        )
        with patch("bench_qwen4_dflash2.urlopen", return_value=response):
            row = stream_request("http://server", "qwen", [11], 2, 42)
        self.assertNotIn("spec_verify_ct", row)
        self.assertEqual(row["output_ids"], [7, 8])

    def test_verify_counts_use_the_same_stream_and_sum_request_counts(self):
        def serve(request, **kwargs):
            body = json.loads(request.data)
            self.assertTrue(body["return_spec_tokens_details"])
            count = body["prompt"][0]
            return self.response(
                {"choices": [{"index": 0, "token_ids": [7, 8, 9, 10], "finish_reason": "length"}]},
                {"choices": [], "sglext": {"spec_tokens_details": {"spec_verify_ct": count}}},
                {"choices": [], "usage": {"completion_tokens": 4}},
            )

        with patch("bench_qwen4_dflash2.urlopen", side_effect=serve) as open_url:
            result = stream_pass([[1], [3]], [1, 0], 2, "http://server", "qwen", length=4, seed=42,
                                 verify_counts=True)
        self.assertEqual(open_url.call_count, 2)
        self.assertEqual([r["spec_verify_ct"] for r in result["requests"]], [3, 1])
        self.assertEqual(result["request_verifications"], 4)
        self.assertEqual(result["tokens_per_verify"], 2)

    def test_verify_counts_reject_missing_duplicate_and_invalid_extensions(self):
        finish = {"choices": [{"index": 0, "token_ids": [7, 8], "finish_reason": "length"}]}
        usage = {"choices": [], "usage": {"completion_tokens": 2}}
        detail = {"sglext": {"spec_tokens_details": {"spec_verify_ct": 1}}}
        invalid = [[], [detail, detail], [{"sglext": []}], [{"sglext": {"spec_tokens_details": []}}]]
        invalid.extend([{"sglext": {"spec_tokens_details": {"spec_verify_ct": value}}}]
                       for value in (0, -1, True, None, "1", 1.5))
        for events in invalid:
            with self.subTest(events=events), patch("bench_qwen4_dflash2.urlopen",
                    return_value=self.response(finish, *events, usage)), self.assertRaises(ValueError):
                stream_request("http://server", "qwen", [11], 2, 42, verify_counts=True)

    def test_stream_cli_excludes_warmup_verifications(self):
        from bench_qwen4_dflash2 import main

        def serve(request, timeout):
            index = json.loads(request.data)["prompt"][0]
            return self.response(
                {"choices": [{"index": 0, "token_ids": [7, 8, 9], "finish_reason": "length"}]},
                {"sglext": {"spec_tokens_details": {"spec_verify_ct": 2 if index < 8 else 1}}},
                {"choices": [], "usage": {"completion_tokens": 3}},
            )

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "prompts.json"
            output = Path(directory) / "pass.json"
            source.write_text(json.dumps([[i] for i in range(32)]))
            argv = ["bench", str(source), str(output), "--stream-token-ids", "--verify-counts",
                    "--max-tokens", "3", "--concurrency", "2"]
            with patch.object(sys, "argv", argv), patch("bench_qwen4_dflash2.urlopen", side_effect=serve) as handler:
                with redirect_stdout(io.StringIO()):
                    main()
            self.assertEqual(handler.call_count, 32)
            result, = json.loads(output.read_text())
            self.assertEqual([row["index"] for row in result["requests"]], list(range(8, 32)))
            self.assertEqual(result["request_verifications"], 24)
            self.assertEqual(result["tokens_per_verify"], 3)

    def test_single_chunk_does_not_have_tpot(self):
        response = self.response(
            {"choices": [{"index": 0, "token_ids": [7], "finish_reason": "length"}]},
            {"choices": [], "usage": {"completion_tokens": 1}},
        )
        with patch("bench_qwen4_dflash2.urlopen", return_value=response):
            self.assertIsNone(stream_request("http://server", "qwen", [11], 1, None)["tpot_s"])

    def test_rejects_missing_delta_or_done(self):
        for ids, done in (([], True), ([7], False)):
            with self.subTest(ids=ids, done=done), patch("bench_qwen4_dflash2.urlopen", return_value=self.response(
                    {"choices": [{"index": 0, "token_ids": ids, "finish_reason": "length"}]},
                    {"choices": [], "usage": {"completion_tokens": 1}}, done=done)):
                with self.assertRaisesRegex(ValueError, "incomplete token stream"):
                    stream_request("http://server", "qwen", [11], 1, None)

    def test_rejects_a_rewritten_prompt(self):
        response = self.response({"choices": [{"index": 0, "prompt_token_ids": [12], "token_ids": [7]}]})
        with patch("bench_qwen4_dflash2.urlopen", return_value=response):
            with self.assertRaisesRegex(ValueError, "different input token IDs"):
                stream_request("http://server", "qwen", [11], 1, None)

    def test_rejects_a_choice_without_an_index(self):
        response = self.response({"choices": [{"token_ids": [7]}]})
        with patch("bench_qwen4_dflash2.urlopen", return_value=response):
            with self.assertRaisesRegex(ValueError, "unexpected choice"):
                stream_request("http://server", "qwen", [11], 1, None)

    def test_accepts_an_empty_trailing_choice_after_the_finish(self):
        for trailing in ({"index": 0, "text": "", "token_ids": []}, {"index": 0, "finish_reason": "length"}):
            with self.subTest(trailing=trailing), patch("bench_qwen4_dflash2.urlopen", return_value=self.response(
                    {"choices": [{"index": 0, "token_ids": [7], "finish_reason": "length"}]},
                    {"choices": [trailing]},
                    {"choices": [], "usage": {"completion_tokens": 1}})):
                self.assertEqual(stream_request("http://server", "qwen", [11], 1, None)["output_ids"], [7])

    def test_rejects_tokens_or_a_new_finish_after_the_finish(self):
        for trailing in ({"index": 0, "token_ids": [8]}, {"index": 0, "finish_reason": "stop"}):
            with self.subTest(trailing=trailing), patch("bench_qwen4_dflash2.urlopen", return_value=self.response(
                    {"choices": [{"index": 0, "token_ids": [7], "finish_reason": "length"}]},
                    {"choices": [trailing]})):
                with self.assertRaisesRegex(ValueError, "after finish='length'"):
                    stream_request("http://server", "qwen", [11], 1, None)

    def test_names_a_server_without_token_ids(self):
        response = self.response({"choices": [{"index": 0, "text": "hello", "finish_reason": "length"}]},
                                 {"choices": [], "usage": {"completion_tokens": 1}})
        with patch("bench_qwen4_dflash2.urlopen", return_value=response):
            with self.assertRaisesRegex(ValueError, "does not support return_token_ids"):
                stream_request("http://server", "qwen", [11], 1, None)

    def test_rejects_malformed_usage_and_choices(self):
        for event, message in (({"usage": 3}, "usage must be an object"),
                               ({"choices": {"index": 0}}, "choices must be a list")):
            with self.subTest(event=event), patch("bench_qwen4_dflash2.urlopen",
                                                  return_value=self.response(event)):
                with self.assertRaisesRegex(ValueError, message):
                    stream_request("http://server", "qwen", [11], 1, None)

    def test_pass_errors_name_the_prompt_and_error_type(self):
        with patch("bench_qwen4_dflash2.stream_request", side_effect=KeyError("index")):
            with self.assertRaisesRegex(ValueError, r"prompt 0: KeyError: 'index'"):
                stream_pass([[11]], [0], 1, "http://server", "qwen", length=1, seed=None)

    def test_text_prompts_are_accepted_only_without_token_streams(self):
        self.assertTrue(valid_prompt("hello", token_ids=False))
        self.assertFalse(valid_prompt("hello", token_ids=True))
        self.assertTrue(valid_prompt([1, 2], token_ids=True))
        for prompt in ("", [], [-1], [True], None):
            with self.subTest(prompt=prompt):
                self.assertFalse(valid_prompt(prompt, token_ids=False))

    def test_compares_first_mismatch_and_requires_matched_prompts(self):
        shared = dict(c=1, prompt_sha256="same", max_tokens=3, seed=42)
        expected = dict(**shared, requests=[dict(index=8, output_ids=[1, 2, 3])])
        actual = dict(**shared, requests=[dict(index=8, output_ids=[1, 4, 5])])
        self.assertEqual(compare_tokens(expected, actual),
                         dict(identical=0, total=1, differences=[dict(index=8, output_position=1,
                              reference_token_id=2, candidate_token_id=4)]))
        with self.assertRaisesRegex(ValueError, "different concurrency, prompts"):
            compare_tokens(expected, {**actual, "prompt_sha256": "different"})

    def test_reference_requires_every_request_and_valid_token_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reference.json"
            rows = [dict(index=i, output_ids=[i]) for i in range(8, 32)]
            record = dict(c=8, prompt_sha256="same", max_tokens=1, seed=None, requests=rows)
            path.write_text(json.dumps([record]))
            self.assertEqual(load_reference(path, [8], "same", 1, None), [record])
            rows[0]["output_ids"] = [True]
            path.write_text(json.dumps([record]))
            with self.assertRaisesRegex(ValueError, "invalid token data at prompt 8"):
                load_reference(path, [8], "same", 1, None)
            path.write_text(json.dumps([{**record, "requests": rows[1:]}]))
            with self.assertRaisesRegex(ValueError, "missing measured requests"):
                load_reference(path, [8], "same", 1, None)


class Qwen4OfflineTests(unittest.TestCase):
    def setUp(self):
        rows = [dict(index=i, output_ids=[1, 2], tokens=2, seconds=0.5) for i in range(8, 32)]
        self.receipt = [dict(c=8, prompt_sha256="a" * 64, max_tokens=2, seed=None,
                             requests=rows, wall_s=2.0)]

    def test_rechecks_verification_counts_and_pairs_only_when_available(self):
        def counted(count):
            receipt = deepcopy(self.receipt)
            for row in receipt[0]["requests"]:
                row.update(tokens=4, output_ids=[1, 2, 3, 4], spec_verify_ct=count)
            receipt[0].update(max_tokens=4, request_verifications=24 * count, tokens_per_verify=4 / count)
            return receipt

        ref, cand = counted(2), counted(1)
        result = compare_runs(ref, cand, [8])["passes"][0]
        self.assertEqual(result["reference"]["request_verifications"], 48)
        self.assertEqual(result["candidate"]["tokens_per_verify"], 4)
        self.assertEqual(result["median_paired_verification_delta"], -1)
        self.assertEqual(len(result["verification_differences"]), 24)
        balanced = deepcopy(ref)
        balanced[0]["requests"][1]["spec_verify_ct"] = 3
        balanced[0]["requests"][23]["spec_verify_ct"] = 1
        result = compare_runs(ref, balanced, [8])["passes"][0]
        self.assertEqual(result["tokens"]["identical"], 24)
        self.assertEqual(result["median_paired_verification_delta"], 0)
        self.assertEqual(result["verification_differences"], [
            dict(index=9, reference=2, candidate=3), dict(index=31, reference=2, candidate=1)])
        plain = deepcopy(ref)
        for key in ("request_verifications", "tokens_per_verify"):
            del plain[0][key]
        for request in plain[0]["requests"]:
            del request["spec_verify_ct"]
        result = compare_runs(plain, cand, [8])["passes"][0]
        self.assertNotIn("request_verifications", result["reference"])
        self.assertNotIn("median_paired_verification_delta", result)
        self.assertNotIn("verification_differences", result)
        for field, value in (("spec_verify_ct", True), ("spec_verify_ct", 0), ("spec_verify_ct", None),
                             ("request_verifications", 48), ("tokens_per_verify", 2.5)):
            bad = deepcopy(cand)
            target = bad[0]["requests"][0] if field == "spec_verify_ct" else bad[0]
            if value is None:
                del target[field]
            else:
                target[field] = value
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, "candidate"):
                compare_runs(ref, bad, [8])

    def test_matches_pass_occurrences_and_preserves_original_numbers(self):
        def schedule(clients):
            return [dict(deepcopy(self.receipt[0]), c=c, pass_number=i)
                    for i, c in enumerate(clients, 1)]

        reference = schedule([1, 2, 2, 1])
        candidate = schedule([2, 1, 1, 2])
        for record in reference + candidate:
            for row in record["requests"]:
                row.update(ttft_s=0.125, first_chunk_tokens=1)
        for row in candidate[1]["requests"]:
            row.update(ttft_s=0.25, first_chunk_tokens=2)
        candidate[1]["requests"][0]["ttft_s"] = 0.5
        candidate[1]["requests"][1]["output_ids"] = [0, 1]
        with self.assertRaisesRegex(ValueError, "candidate"):
            compare_runs(reference, candidate, [1, 2, 2, 1])
        result = compare_runs(reference, candidate, [1, 2, 2, 1], [2, 1, 1, 2])["passes"]
        self.assertEqual([r["candidate_pass_number"] for r in result], [2, 1, 4, 3])
        first = result[0]
        self.assertEqual(first["candidate"]["p95_ttft_s"], 0.25)
        self.assertEqual(first["median_paired_ttft_delta_s"], 0.125)
        self.assertEqual(first["candidate"]["first_chunk_token_counts"], {2: 24})
        self.assertEqual(first["tokens"]["identical"], 23)
        self.assertEqual(first["median_common_prefix_tokens"], 2)
        with self.assertRaisesRegex(ValueError, "equal pass counts"):
            compare_runs(reference, candidate, [1, 2, 2, 1], [2, 1, 2, 2])
        candidate[2]["pass_number"] = 4
        with self.assertRaisesRegex(ValueError, "candidate receipt: incorrect pass number"):
            compare_runs(reference, candidate, [1, 2, 2, 1], [2, 1, 1, 2])

    def test_rejects_partial_or_invalid_streaming_measurements(self):
        for key, value in (("ttft_s", None), ("ttft_s", 0.51), ("ttft_s", float("nan")),
                           ("first_chunk_tokens", 0), ("first_chunk_tokens", True)):
            bad = deepcopy(self.receipt)
            for row in bad[0]["requests"]:
                row.update(ttft_s=0.25, first_chunk_tokens=1)
            if value is None:
                del bad[0]["requests"][0][key]
            else:
                bad[0]["requests"][0][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                compare_runs(self.receipt, bad, [8])

    def test_legacy_receipt_and_numbered_repeats(self):
        reference = self.receipt + deepcopy(self.receipt)
        candidate = deepcopy(reference)
        for number, result in enumerate(candidate, 1):
            result["pass_number"] = number
        candidate[1]["requests"][0].update(output_ids=[1, 3], seconds=1.25)
        candidate[1]["wall_s"] = 4
        first, second = compare_runs(reference, candidate, [8, 8])["passes"]
        self.assertEqual(first["tokens"], dict(identical=24, total=24, differences=[]))
        self.assertEqual(second["tokens"], dict(identical=23, total=24, differences=[
            dict(index=8, output_position=1, reference_token_id=2, candidate_token_id=3)]))
        self.assertEqual(second["reference"]["output_tok_s"], 24)
        self.assertEqual(second["candidate"]["output_tok_s"], 12)
        self.assertEqual(second["candidate"]["mean_request_s"], (23 * 0.5 + 1.25) / 24)

    def test_rejects_incomplete_or_misaligned_receipts(self):
        with self.assertRaisesRegex(ValueError, "pass order"):
            compare_runs(self.receipt, self.receipt, [8, 8])
        for change in (dict(pass_number=2), dict(c=True), dict(prompt_sha256="b" * 64),
                       dict(seed=False), dict(max_tokens=2.0)):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "candidate"):
                compare_runs(self.receipt, [{**self.receipt[0], **change}], [8])
        candidate = deepcopy(self.receipt)
        del candidate[0]["seed"]
        with self.assertRaisesRegex(ValueError, "candidate"):
            compare_runs(self.receipt, candidate, [8])

    def test_cli_rejects_same_file_through_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.json"
            path.write_text(json.dumps(self.receipt))
            alias = path.with_name("restart.json")
            alias.symlink_to(path)
            result = subprocess.run([sys.executable, str(ROOT / "benchmarks/sglang/compare_qwen4_runs.py"),
                                     str(path), str(alias), "--concurrency", "8"], capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn("same file", result.stderr)
            self.assertEqual(result.stdout, "")

    def test_rejects_corrupt_timings_counts_and_ids_on_either_side(self):
        for field, value in (("wall_s", float("inf")), ("wall_s", 0), ("seconds", float("nan")),
                             ("seconds", 3), ("tokens", True), ("index", 9), ("output_ids", [1])):
            bad = deepcopy(self.receipt)
            record = bad[0] if field == "wall_s" else bad[0]["requests"][0]
            record[field] = value
            for left, right in ((bad, self.receipt), (self.receipt, bad)):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    compare_runs(left, right, [8])


class StreamingTests(unittest.IsolatedAsyncioTestCase):
    async def test_single_chunk_has_no_decode_rate_and_ignores_usage_delay(self):
        client = stream_client(chunk("multiple tokens"), chunk(finish="length"), chunk(tokens=3))
        with patch.object(bench_speed.time, "perf_counter", side_effect=[2.0, 3.0, 10.0]):
            row = await bench_speed.one_request(client, "prompt", {})
        self.assertEqual(row["ttft_s"], 1.0)
        self.assertEqual(row["total_s"], 8.0)
        self.assertIsNone(row["decode_s"])
        self.assertIsNone(row["decode_tok_s"])

    async def test_decode_interval_ends_at_last_content_chunk(self):
        client = stream_client(chunk("first"), chunk("last"), chunk(finish="stop"), chunk(tokens=3))
        with patch.object(bench_speed.time, "perf_counter", side_effect=[2.0, 3.0, 5.0, 10.0]):
            row = await bench_speed.one_request(client, "prompt", {})
        self.assertEqual(row["decode_s"], 2.0)
        self.assertEqual(row["decode_tok_s"], 1.0)

    async def test_aborted_stream_does_not_produce_a_measurement(self):
        client = stream_client(chunk("partial"), chunk(finish="abort"), chunk(tokens=2))
        with self.assertRaisesRegex(RuntimeError, "generation did not complete"):
            await bench_speed.one_request(client, "prompt", {})

    async def test_small_benchmark_warms_up_with_separate_prompts(self):
        client = stream_client(chunk("answer"), chunk(finish="stop"), chunk(tokens=2))
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(base_url="http://unused", mode="ar", preset="greedy", thinking=False,
                                   max_tokens=2, n_requests=1, concurrency=[1], sets=["code"], out=directory,
                                   server_env=Path(directory) / "env.json", prompt_file=Path(directory) / "prompts.json")
            args.server_env.write_text(json.dumps({"lane": {"AX_QSA_CHECK": "1"}}))
            args.prompt_file.write_text(json.dumps({"code": ["measure", "warmup"]}))
            with (patch.object(bench_speed, "AsyncOpenAI", return_value=client),
                  patch.object(bench_speed, "load_prompt_sets", side_effect=AssertionError("snapshot must be used")),
                  patch.object(bench_speed, "scrape_spec_metrics", return_value={})):
                await bench_speed.main_async(args)
            calls = client.chat.completions.create.call_args_list
            self.assertEqual([call.kwargs["messages"][0]["content"] for call in calls], ["warmup", "measure"])
            report = json.loads((Path(directory) / "ar/speed_greedy.json").read_text())
            self.assertEqual(report["results"][0]["request_decode_seconds"], [None])
            self.assertEqual(report["results"][0]["prompt_sha256"], hashlib.sha256(b'["measure"]').hexdigest())
            self.assertTrue(report["diagnostic"])


class BenchmarkToolTests(unittest.TestCase):
    def test_paired_speed_rejects_different_ordered_prompts(self):
        with tempfile.TemporaryDirectory() as directory:
            left, right = (Path(directory) / f"{side}.json" for side in ("left", "right"))
            for path, digest in ((left, "a" * 64), (right, "b" * 64)):
                path.write_text(json.dumps({"results": [{"prompt_set": "code", "concurrency": 1,
                                                        "prompt_sha256": digest}]}))
            with (patch.object(sys, "argv", ["paired_speed.py", str(left), str(right)]),
                  redirect_stdout(io.StringIO()),
                  self.assertRaisesRegex(SystemExit, "ordered prompt digests must match")):
                paired_speed()

    def test_paired_speed_rejects_different_workload_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            left, right = (Path(directory) / f"{side}.json" for side in ("left", "right"))
            left.write_text(json.dumps({"results": [
                {"prompt_set": "code", "concurrency": 1, "prompt_sha256": "a", "output_tok_s": 1.0},
                {"prompt_set": "math", "concurrency": 1},
            ]}))
            right.write_text(json.dumps({"results": [
                {"prompt_set": "code", "concurrency": 1, "prompt_sha256": "a", "output_tok_s": 1.0},
            ]}))
            for extra in ([], ["--sets", "chat"]):
                with (self.subTest(extra=extra),
                      patch.object(sys, "argv", ["paired_speed.py", str(left), str(right), *extra]),
                      redirect_stdout(io.StringIO()),
                      self.assertRaisesRegex(SystemExit, "different prompt set and concurrency levels")):
                    paired_speed()
            with (patch.object(sys, "argv", ["paired_speed.py", str(left), str(right), "--sets", "code"]),
                  redirect_stdout(io.StringIO())):
                paired_speed()

    def test_paired_statistics_exclude_the_same_unmeasurable_pairs(self):
        rows = [[0.0, 1.0, 3.0, 5], [0.0, 1.0, 100.0, 5], [0.0, 1.0, 20.0, 1]]
        a = decode_seconds({"requests": rows, "request_decode_seconds": [0.5, None, 1.0]})
        b = decode_seconds({"requests": rows})
        self.assertEqual(group(rows, rows, a, b, [0, 1, 2]), (4.0, 4.0))

    def test_server_side_diagnostic_switches_disqualify_speed_results(self):
        active_flags = ("AX_FORCE_SYNC", "AX_CHAIN_CHECK", "AX_LATTICE_DUPCHECK", "AX_NXT_DEBUG",
                        "AX_QSA_CHECK", "AX_ROUND_DUMP", "TORCH_PROFILE_STEPS", "NSYS_TRACE",
                        "TRT_ITER_STATS")
        for name in active_flags:
            with self.subTest(flag=name):
                self.assertTrue(is_diagnostic({name: "1"}))
        self.assertFalse(is_diagnostic({"AX_LATTICE_DEBUG": "0", "AX_CHAIN_CHECK": "0", "AX_QSA_RING": "16"}))
        self.assertFalse(is_diagnostic({"NSYS_TRACE": "0", "TRT_ITER_STATS": "0"}))

    def test_nsys_captures_then_shuts_down_its_own_session(self):
        with tempfile.TemporaryDirectory(prefix="ax trace ") as directory:
            script = r"""
set -eu
source benchmarks/sglang/nsys_trace.sh
nsys() {
    if [[ "$1" == "--version" ]]; then echo "test nsys"; return; fi
    printf '%s\n' "$1" >> "$trace_log"
    case "$1" in
        launch)
            [[ "$2" == "--session-new=$nsys_session" ]]
            [[ " $* " != *" --sample="* ]]
            ;;
        start)
            [[ "$3" == "--output=$nsys_report" ]]
            [[ "$4" == "--sample=none" && "$5" == "--cpuctxsw=none" ]]
            printf 'trace\n' > "$nsys_report.nsys-rep"
            ;;
        stop|shutdown) [[ "$2" == "--session=$nsys_session" ]] ;;
    esac
}
NSYS_TRACE=1
trace_log="$1/calls"
nsys_trace_init
nsys_trace_prepare 1 "$1"
"${nsys_launch[@]}" test-server
nsys_trace_start
nsys_trace_stop
nsys_trace_cleanup
"""
            subprocess.run(["bash", "-c", script, "nsys-test", directory], cwd=ROOT, check=True)
            output = Path(directory)
            self.assertEqual((output / "calls").read_text().splitlines(), ["launch", "start", "stop", "shutdown"])
            self.assertEqual((output / "decode.nsys-rep").read_text(), "trace\n")

    def test_diagnostic_baseline_is_excluded_from_speed_comparisons(self):
        row = dict(prompt_set="code", concurrency=1, output_tok_s=30.0,
                   per_req_decode_tok_s_p50=20.0, ttft_s_p50=0.5)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for mode, diagnostic in (("ar", True), ("mtp2", False)):
                path = root / mode / "speed_greedy.json"
                path.parent.mkdir()
                path.write_text(json.dumps({"diagnostic": diagnostic, "results": [row]}))
            with self.assertRaisesRegex(SystemExit, "diagnostic timings"):
                points(root / "ar/speed_greedy.json")
            with redirect_stdout(io.StringIO()) as out:
                summarize(root)
            self.assertIn("| ar (diagnostic) | code | 1 | 30.0 | 20.0 | 0.500 | - | - | - |", out.getvalue())
            self.assertIn("| mtp2 | code | 1 | 30.0 | 20.0 | 0.500 | - | - | 1.00x |", out.getvalue())

    def test_identity_collection_refuses_a_short_prompt_set_before_warmup(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(out=str(Path(directory) / "ids.jsonl"), n=2, warmup=1,
                                   base_url="http://unused", expect_algorithm=None, sets=["math"])
            modules = {"transformers": SimpleNamespace(AutoTokenizer=None),
                       "prompts": SimpleNamespace(load_prompt_sets=lambda n: {"math": ["one"]})}
            with (patch.dict(sys.modules, modules), patch.object(token_identity, "server_info",
                  return_value={"model_path": "test"}), patch.object(token_identity, "post") as post):
                with self.assertRaisesRegex(SystemExit, "math has 1 prompts, requested 2"):
                    token_identity.collect(args)
            post.assert_not_called()
            self.assertFalse(Path(args.out).exists())

    def test_oracle_checks_bonus_from_saved_output(self):
        row = {"kind": "chain", "tokens": [10, 20], "accept": 1}
        count, accepted, bonus = audit_round(row, 0, [10, 20, 30], [10, 20, 31])
        self.assertEqual(count, 2)
        self.assertEqual(accepted, [])
        self.assertEqual(bonus, {"pos": 2, "server_token": 30, "bonus": True})
        self.assertEqual(audit_round(row, 0, [10], [10]), (0, [], None))

    def test_oracle_does_not_follow_rejected_drafts_past_bonus(self):
        row = {"kind": "chain", "tokens": [10, 20, 30], "accept": 0}
        count, (accepted,), bonus = audit_round(row, 0, [10, 21, 30], [10, 20, 30])
        self.assertEqual(count, 1)
        self.assertEqual(accepted["oracle_accept"], 1)
        self.assertTrue(accepted["oracle_accept_is_lower_bound"])
        self.assertEqual(accepted["pos"], bonus["pos"])
        _, (accepted,), bonus = audit_round(row, 0, [10, 20, 30], [10, 20, 30])
        self.assertTrue(accepted["structural"])
        self.assertIsNone(bonus)

    def test_oracle_checks_later_accept_errors_on_their_committed_prefixes(self):
        row = {"kind": "tree", "tokens": [10, 21, 31], "accept": 2}
        count, accepted, bonus = audit_round(row, 0, [10, 21, 31], [10, 20, 30])
        self.assertEqual(count, 2)
        self.assertEqual([error["pos"] for error in accepted], [1, 2])
        self.assertIsNone(bonus)

    def test_oracle_requires_a_dump_for_each_repeated_response(self):
        row = {"kind": "chain", "tokens": [10, 20], "accept": 1}
        saved = [(("code", 0), [10, 20, 30], "sha")] * 2
        with self.assertRaisesRegex(ValueError, "1 saved responses have no matching round dump"):
            match_responses({"pass1": [row]}, saved)
        rounds = {"pass1": [row], "pass2": [row], "warmup": [{**row, "tokens": [5, 6]}]}
        matches = match_responses(rounds, saved)
        self.assertEqual([match[0] for match in matches], ["pass1", "pass2"])

    def test_oracle_accepts_output_clipping_but_rejects_a_divergent_dump(self):
        clipped = {"kind": "chain", "tokens": [10, 248046, 198], "accept": 2}
        saved = [(("code", 0), [10, 248046], "sha")]
        matches = match_responses({"clipped": [clipped]}, saved)
        self.assertEqual([match[0] for match in matches], ["clipped"])
        divergent = {"kind": "chain", "tokens": [10, 20, 30], "accept": 2}
        with self.assertRaisesRegex(ValueError, "1 saved responses have no matching round dump"):
            match_responses({"bad": [divergent]}, saved)

    def test_oracle_prefers_exact_matches_before_clipped_prefixes(self):
        short = {"kind": "chain", "tokens": [10, 20], "accept": 1}
        long = {"kind": "chain", "tokens": [10, 20, 30], "accept": 2}
        saved = [(("code", 0), [10, 20], "sha-a"), (("math", 0), [10, 20, 30], "sha-b")]
        for rounds in ({"short": [short], "long": [long]}, {"long": [long], "short": [short]}):
            with self.subTest(order=list(rounds)):
                matches = match_responses(rounds, saved)
                self.assertEqual({rid: item[0] for rid, _, _, item in matches},
                                 {"short": ("code", 0), "long": ("math", 0)})

    def test_oracle_reserves_exact_outputs_before_matching_warmup(self):
        saved = [(("code", 0), [10, 20, 30], "sha")]
        exact = {"kind": "chain", "tokens": [10, 20, 30], "accept": 2}
        for tokens in ([10, 20], [10, 20, 30, 40]):
            warmup = {"kind": "chain", "tokens": tokens, "accept": len(tokens) - 1}
            with self.subTest(tokens=tokens):
                matches = match_responses({"warmup": [warmup], "measured": [exact]}, saved)
                self.assertEqual([match[0] for match in matches], ["measured"])

    def test_oracle_resolves_shared_prefix_after_exact_match_in_dump_order(self):
        saved = [(("code", 0), [10, 20, 30], "sha-a"), (("math", 0), [10, 20, 40], "sha-b")]
        prefix = {"kind": "chain", "tokens": [10, 20], "accept": 1}
        exact = {"kind": "chain", "tokens": [10, 20, 30], "accept": 2}
        matches = match_responses({"prefix": [prefix], "exact": [exact]}, saved)
        self.assertEqual([(rid, item[0]) for rid, _, _, item in matches],
                         [("prefix", ("math", 0)), ("exact", ("code", 0))])
        with self.assertRaisesRegex(ValueError, "more than one saved response"):
            match_responses({"prefix": [prefix]}, saved)

    def test_oracle_rejects_duplicate_or_reordered_round_numbers(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rounds.jsonl"
            for index in (5, 4):
                rows = [{"rid": "first", "round": 5}, {"rid": "second", "round": 5},
                        {"rid": "first", "round": index}]
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))
                with self.subTest(index=index), self.assertRaisesRegex(ValueError, "non-increasing"):
                    load_rounds(path)
