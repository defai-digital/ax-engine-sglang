"""Offline checks for live HTTP connection turnover."""
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[2] / "benchmarks/sglang"
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    import check_stream_reuse as reuse


def chat_reply(request):
    body = json.loads(request.data)
    rid = body["messages"][0]["content"]

    def event(content=None, finish=None):
        return dict(id=rid, choices=[dict(delta=dict(content=content), finish_reason=finish)])

    def encode(value):
        return ("data: " + json.dumps(value) + "\n\n").encode()

    messages = [event(), event("one"), event(""), event("two"), event(finish="length"),
                dict(choices=[], usage=dict(completion_tokens=body["max_tokens"]))]
    return b"".join(map(encode, messages)) + b"data: [DONE]\n\n"


class StreamReuseTests(unittest.TestCase):
    def test_drop_closes_after_two_nonempty_chunks_without_draining(self):
        release = threading.Event()
        release.set()
        for drop in (False, True):
            remaining = []

            class Response(io.BytesIO):
                def close(self):
                    if not self.closed:
                        remaining.append(self.read())
                    super().close()

            with patch.object(reuse, "urlopen", side_effect=lambda req, timeout: Response(chat_reply(req))):
                reuse.peer("http://localhost", "qwen", 1, drop, threading.Barrier(1), release)
            self.assertEqual(len(remaining), 1)
            self.assertEqual(b"[DONE]" in remaining[0], drop)

    def test_rejects_malformed_raw_results_before_comparison(self):
        row = dict(output_ids=[1] * 64, spec_verify_ct=10, ttft_s=.1)
        for changes in ({}, {"output_ids": [-1] * 64}, {"output_ids": [True] * 64},
                        {"spec_verify_ct": -1}, {"ttft_s": -1}, {"ttft_s": 3}):
            with patch.object(reuse, "stream", return_value={**row, **changes}), \
                    patch.object(reuse.time, "perf_counter", side_effect=(10., 11.)):
                if changes:
                    with self.assertRaises(ValueError):
                        reuse.raw("http://localhost", [1], 64)
                else:
                    self.assertEqual(reuse.raw("http://localhost", [1], 64), ([1] * 64, 10.1, 11.))

    def test_malformed_control_is_rejected(self):
        release = threading.Event()
        release.set()
        for change in (lambda body: body.replace(b"[DONE]", b"{}"),
                       lambda body: body.replace(b"64", b"63"),
                       lambda body: body.replace(b'"content": "two"', b'"content": ""'),
                       lambda body: body.replace(b'"id": "', b'"id": "wrong', 1)):
            with patch.object(reuse, "urlopen", side_effect=lambda req, timeout: io.BytesIO(change(chat_reply(req)))):
                with self.assertRaises((ValueError, KeyError)):
                    reuse.peer("http://localhost", "qwen", 1, False, threading.Barrier(1), release)

    def test_c1_controls_and_live_differences(self):
        def serve(req, timeout):
            if isinstance(req, str):
                self.assertTrue(req.endswith("/server_info"))
                return io.BytesIO(json.dumps(dict(max_running_requests=4, disable_radix_cache=True,
                                                  speculative_algorithm="DFLASH", admin_api_key="private")).encode())
            self.assertTrue(req.full_url.endswith("/v1/chat/completions"))
            payload = json.loads(req.data)
            self.assertEqual(payload["temperature"], .8 if sampled else 0)
            if sampled:
                self.assertEqual((payload["top_k"], payload["top_p"]), (20, .9))
            return io.BytesIO(chat_reply(req))

        def measured(base, ids, length):
            values = [ids[0]] * length
            if threading.current_thread() != threading.main_thread() and length == 64 and ids == [10]:
                values[5] += 1
            return values, 0, time.perf_counter() + 60

        with tempfile.TemporaryDirectory() as tmp, patch.object(reuse, "urlopen", side_effect=serve), \
                patch.object(reuse, "idle", return_value={"num_used_tokens": 0}) as idle, \
                patch.object(reuse, "load", return_value={"num_running_reqs": 4}) as load, \
                patch.object(reuse, "raw", side_effect=measured), patch("sys.stdout", io.StringIO()):
            prompts, out = Path(tmp) / "in.json", Path(tmp) / "out.json"
            prompts.write_text(json.dumps([[i] for i in range(16)]))
            for strict in (False, True):
                sampled = strict
                argv = [str(prompts), str(out)] + (["--sampled-peers"] if sampled else [])
                if strict:
                    with self.assertRaises(SystemExit) as caught:
                        reuse.main([*argv, "--require-exact"])
                    self.assertEqual(caught.exception.code, 1)
                else:
                    reuse.main(argv)
                result = json.loads(out.read_text())
                self.assertNotIn("private", out.read_text())
                self.assertEqual(result["passed"], not strict)
                self.assertEqual(result["sampled_peers"], sampled)
                self.assertEqual(len(result["waves"]), 12)
                self.assertEqual(result["before"], result["after"])
                for row in result["waves"]:
                    self.assertEqual(row["differences"], [dict(index=2, position=5)])
                    self.assertEqual(row["before_survivor_ended"], 3)
            with patch.object(reuse.time, "sleep"):
                load.return_value = {"num_running_reqs": 3}
                with self.assertRaises(SystemExit):
                    reuse.main(argv)
                self.assertFalse(json.loads(out.read_text())["passed"])
            load.return_value = {"num_running_reqs": 4}
            for position in (1, 13):
                idle.side_effect = [{"num_used_tokens": int(i == position)} for i in range(14)]
                with self.assertRaises(SystemExit):
                    reuse.main(argv)
                self.assertFalse(json.loads(out.read_text())["passed"])
