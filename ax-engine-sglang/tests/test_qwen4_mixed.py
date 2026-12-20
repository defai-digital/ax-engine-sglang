"""Exercise the fixed-group Qwen4 mixed-traffic token check without a server."""

import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "sglang"))
import check_qwen4_mixed as mixed


class MixedTrafficTests(unittest.TestCase):
    def test_sampled_only_has_no_greedy_warmup_and_reports_changed_replies(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        prompts = [[i + 100] for i in range(32)]
        source = root / "inputs.json"
        source.write_text(json.dumps(prompts))
        self.enterContext(patch.dict(mixed.WORKLOADS, {"holdout": mixed.sha256(source.read_bytes()).hexdigest()}))
        self.enterContext(patch.object(mixed, "idle", return_value={"num_used_tokens": 0}))
        self.enterContext(patch("sys.stdout", io.StringIO()))
        info = dict(random_seed=42, max_running_requests=8, disable_radix_cache=True, enable_deterministic_inference=True,
                    speculative_algorithm="DFLASH", speculative_use_block_verification=True, attention_backend="flashinfer",
                    speculative_num_draft_tokens=8, speculative_draft_attention_backend="triton")
        batches = []

        def send(base, jobs, ar, *, calls):
            self.assertFalse(ar)
            self.assertTrue(all(p["temperature"] > 0 and p["sampling_seed"] == i + 42 for i, _, p in jobs))
            batches.append([i for i, _, _ in jobs])
            calls.append(dict(tokens=len(jobs) * mixed.LENGTH))
            return {i: [len(batches)] * mixed.LENGTH for i, _, _ in jobs}

        for mode in ("fresh", "primed"):
            batches.clear()
            out = root / f"{mode}.json"
            with patch.object(mixed, "generate", side_effect=send), patch.object(
                    mixed, "urlopen", return_value=io.BytesIO(json.dumps(info).encode())):
                mixed.main([str(source), str(out), "--sampled-only", mode])
            report = json.loads(out.read_bytes())
            self.assertTrue(report["passed"])
            self.assertEqual(report["passes"], [])
            self.assertEqual(report["same_on_repeat"], dict(sampled=0, plain=0, k2=0))
            expected = [list(range(i, i + 8)) for i in (8, 16, 24)] * 6
            self.assertEqual(batches, ([expected[0]] if mode == "primed" else []) + expected)
            self.assertEqual("prime" in report, mode == "primed")
            self.assertNotIn("output_ids", out.read_text())

    def test_requires_verified_selector_configuration(self):
        info = dict(max_running_requests=8, disable_radix_cache=True, enable_deterministic_inference=True,
                    speculative_algorithm="DFLASH", speculative_use_block_verification=True,
                    attention_backend="flashinfer", speculative_num_draft_tokens=4, admin_api_key="private",
                    speculative_draft_attention_backend="triton")
        for width, draft in ((4, "triton"), (8, "flashinfer")):
            result = mixed.server_settings(dict(info, speculative_num_draft_tokens=width,
                                                speculative_draft_attention_backend=draft), 8, False)
            self.assertEqual(result["speculative_draft_attention_backend"], draft)
            self.assertNotIn("admin_api_key", result)
        for key, invalid in (("speculative_use_block_verification", False), ("speculative_num_draft_tokens", 6),
                             ("speculative_draft_attention_backend", None), ("attention_backend", "triton"),
                             ("max_running_requests", 4), ("enable_deterministic_inference", False),
                             ("speculative_algorithm", None)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                mixed.server_settings({**info, key: invalid}, 8, False)
        with self.assertRaises(ValueError):
            mixed.server_settings(info, 8, True)
        ar = dict(max_running_requests=4, disable_radix_cache=True, enable_deterministic_inference=True,
                  speculative_algorithm=None)
        self.assertIsNone(mixed.server_settings(ar, 4, True)["speculative_algorithm"])

    def test_same_reference_for_both_orders_and_all_distributions(self):
        for slots in (4, 8):
            batches = []
            prompts = [[i] for i in range(32)]

            def send(jobs):
                if len(jobs) > 1:
                    self.assertEqual(len(jobs), slots)
                    self.assertEqual(sum(i is None for i, _, _ in jobs), slots // 4)
                    batches.append(jobs)
                rows = {i: [i] * mixed.LENGTH for i, _, _ in jobs if i is not None}
                if 17 in rows and jobs[0][2].get("top_k") == 2:
                    rows[17][53] += 1
                return rows

            report = mixed.audit(prompts, slots, send)
            self.assertFalse(report["passed"])
            self.assertEqual(len(batches), 2 + 10 * (32 // slots))
            self.assertEqual(len(report["passes"]), 10)
            failed = [p for p in report["passes"] if p["differences"]]
            self.assertEqual(len(failed), 1)
            self.assertEqual((failed[0]["companions"], failed[0]["reverse"], failed[0]["identical"]),
                             ("k2", True, 23))
            self.assertEqual(failed[0]["differences"], [{"index": 17, "output_position": 53}])
            for item in report["passes"]:
                self.assertEqual(item["total"], 24)
                self.assertEqual(item["output_sha256"] == report["c1_sha256"], not item["differences"])
                self.assertEqual(item["tokens"], 3104 if item["companions"] == "early" else 4096)

    def test_rejects_bad_companion_even_when_the_measured_output_matches(self):
        jobs = [(8, [4], {}), (None, [5], mixed.COMPANIONS["early"])]

        def response(request, timeout):
            payload = json.loads(request.data)
            out = []
            for rid, params in zip(payload["rid"], payload["sampling_params"]):
                count = params["max_new_tokens"]
                meta = dict(id=rid, prompt_tokens=1, cached_tokens=0, finish_reason={"type": "length"},
                            completion_tokens=count, spec_verify_ct=1)
                out.append(dict(meta_info=meta, output_ids=[7] * count))
            if mutate is not None:
                mutate(out)
            return io.BytesIO(json.dumps(out).encode())

        def run(ar=False):
            with patch.object(mixed, "urlopen", side_effect=response):
                return mixed.generate("http://localhost", jobs, ar)

        mutate = None
        self.assertEqual(run(), {8: [7] * mixed.LENGTH})
        with self.assertRaises(ValueError):
            run(ar=True)
        for mutate in (lambda out: out.pop(), lambda out: out.reverse(),
                       lambda out: out[1]["output_ids"].pop(), lambda out: out[1]["output_ids"].append(-1),
                       lambda out: out[1]["meta_info"].update(cached_tokens=1),
                       lambda out: out[1]["meta_info"].update(spec_verify_ct=0),
                       lambda out: out[1]["meta_info"].update(finish_reason={"type": "abort"})):
            with self.assertRaises(ValueError):
                run()
