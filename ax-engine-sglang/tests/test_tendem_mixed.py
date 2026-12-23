"""Exercise the Tendem companion and seeded sampling checks without a server."""
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "sglang"))
import check_qwen4_mixed
import check_tendem_mixed as mixed


class TendemTrafficTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("sys.stdout", io.StringIO()))
        self.info = dict(version="1.0.1", context_length=4096, random_seed=42, disable_radix_cache=True,
                         enable_deterministic_inference=True, attention_backend="triton", max_running_requests=8,
                         speculative_algorithm="DFLASH", speculative_num_draft_tokens=8,
                         enable_linear_replayssm_spec=True, speculative_draft_attention_backend="triton",
                         speculative_use_block_verification=False, admin_api_key="ignored")

    def test_selector_log_distinguishes_activation_from_a_flag(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "server.log"
        note = "AX_DFLASH_MIXED_GREEDY uses the greedy argmax tie order\n"
        marker = "AX_DFLASH_MIXED_GREEDY selected greedy rows at width 8\n"
        for enabled, sampled, declaration, messages, want in (
                (True, False, note, marker, True),
                (True, False, note, "", False),
                (True, False, "", marker, False),
                (True, False, note, marker.replace("8", "4"), False),
                (True, False, note, marker + marker, False),
                (True, True, note, "", True),
                (True, True, note, marker, False),
                (False, False, "", "", True),
                (False, False, note, marker, False),
                (True, False, note, marker + "Retract requests. #retracted_reqs: 1\n", False)):
            with self.subTest(enabled=enabled, sampled=sampled, declaration=declaration, messages=messages):
                path.write_text(declaration)
                start = path.stat()
                with path.open("a") as log:
                    log.write("Prefill batch, #new-seq: 8\n" + messages)
                result = mixed.selector_record(path, start, enabled, sampled)
                self.assertEqual(result["passed"], want)
        with self.assertRaisesRegex(ValueError, "same server log"):
            mixed.selector_record(path, path.stat(), True, False)

    def test_rejects_ambiguous_controls(self):
        self.enterContext(patch("sys.stderr", io.StringIO()))
        for flags in (["--sampled-only", "fresh", "--sampled-control"], ["--expect-selector", "on"],
                      ["--server-log", "server.log"],
                      ["--expect", "tree", "--expect-selector", "off", "--server-log", "server.log"]):
            with self.subTest(flags=flags), self.assertRaises(SystemExit) as exc:
                mixed.main(["receipts", "unused-result.json", *flags])
            self.assertEqual(exc.exception.code, 2)

    def test_chain_controls_are_distinct_from_tree_and_target(self):
        chain = mixed.settings(self.info, "chain")
        self.assertNotIn("admin_api_key", chain)
        self.assertTrue(chain["enable_linear_replayssm_spec"])
        for kind in ("target", "tree"):
            with self.assertRaises(ValueError):
                mixed.settings(self.info, kind)
        for key, value in dict(version="1.0.0", enable_linear_replayssm_spec=False, speculative_dflash_block_size=4,
                               speculative_num_draft_tokens=8.0, max_running_requests=2, disable_radix_cache=False,
                               attention_backend="flashinfer", speculative_draft_attention_backend="flashinfer",
                               speculative_use_block_verification=True, enable_deterministic_inference=False).items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                mixed.settings({**self.info, key: value}, "chain")
        tree = dict(self.info, speculative_algorithm="FC1_DFLASH_TREE", speculative_num_draft_tokens=32)
        self.assertEqual(mixed.settings(tree, "tree")["speculative_num_draft_tokens"], 32)
        target = dict(self.info, speculative_algorithm=None, enable_linear_replayssm_spec=False)
        self.assertIsNone(mixed.settings(target, "target")["speculative_algorithm"])

    def test_audit_and_seeded_controls(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        families = [kind for kind in ("code", "math", "chat") for _ in range(60)]
        prompts = [[i + 10] for i in range(len(families))]
        (root / "release-prompts.ids.json").write_text(json.dumps(prompts))
        (root / "release-prompts.meta.json").write_text(json.dumps({"families": families}))
        _, indices = mixed.select_indices(families, 32, 40)
        self.enterContext(patch.dict(mixed.TENDEM_DIGESTS, {32: mixed.digest([prompts[i] for i in indices])}))
        self.enterContext(patch.object(mixed, "idle", return_value={"num_used_tokens": 0}))
        seeds = []

        def respond(request, timeout):
            body = json.loads(request.data)
            rows = []
            for rid, prompt, p in zip(body["rid"], body["input_ids"], body["sampling_params"], strict=True):
                n = p["max_new_tokens"]
                if "sampling_seed" in p:
                    seeds.append(p["sampling_seed"])
                meta = dict(id=rid, prompt_tokens=len(prompt), cached_tokens=0, completion_tokens=n,
                            spec_verify_ct=5, finish_reason={"type": "length"})
                rows.append(dict(meta_info=meta, output_ids=[prompt[0]] * n))
            return io.BytesIO(json.dumps(rows).encode())

        self.enterContext(patch.object(check_qwen4_mixed, "urlopen", side_effect=respond))
        for slots in (4, 8):
            out = root / f"result-{slots}.json"
            response = io.BytesIO(json.dumps(dict(self.info, max_running_requests=slots)).encode())
            with patch.object(mixed, "urlopen", return_value=response):
                seeds.clear()
                mixed.main([str(root), str(out), "--sampled-control"])
            report = json.loads(out.read_bytes())
            self.assertTrue(report["passed"])
            self.assertEqual(seeds, list(range(50, 74)) * 3)
            self.assertEqual(len(report["passes"]), 10)
            self.assertEqual(len(report["sampled_control"]), 3)
            for row in report["passes"]:
                self.assertEqual(len(row["calls"]), 32 // slots)
                self.assertEqual(sum(c["verifications"] for c in row["calls"]), 160)
            for row in report["sampled_control"]:
                self.assertEqual(len(row["digests"]), 24)
                self.assertEqual(sum(c["tokens"] for c in row["calls"]), 24 * mixed.LENGTH)
            self.assertNotIn("output_ids", out.read_text())

        # On a fresh process all-sampled traffic exercises no mixed selector.
        log = root / "server.log"
        log.write_text("AX_DFLASH_MIXED_GREEDY uses the greedy argmax\n"
                       "Mamba Cache is allocated. max_mamba_cache_size: 8,\n"
                       "KV Cache is allocated. dtype: torch.bfloat16, #tokens: 36864\n"
                       "KV Cache is allocated. dtype: torch.float8_e4m3fn, #tokens: 36864\n"
                       "max_total_num_tokens=36864,\n")

        def with_prefill(request, timeout):
            with log.open("a") as handle:
                handle.write("Prefill batch, #new-seq: 8\n")
            return respond(request, timeout)

        for flag in ("on", "off"):
            seeds.clear()
            out = root / f"sampling-{flag}.json"
            args = [str(root), str(out), "--sampled-only", "fresh", "--server-log", str(log), "--expect-selector", flag]
            response = io.BytesIO(json.dumps(dict(self.info, max_total_tokens=36864)).encode())
            with patch.object(mixed, "urlopen", return_value=response), patch.object(
                    check_qwen4_mixed, "urlopen", side_effect=with_prefill):
                if flag == "off":
                    with self.assertRaises(SystemExit) as error:
                        mixed.main(args)
                    self.assertEqual(error.exception.code, 1)
                else:
                    mixed.main(args)
            report = json.loads(out.read_bytes())
            self.assertEqual(report["passed"], flag == "on")
            self.assertEqual(report["selector"]["widths"], [])
            self.assertTrue(report["selector"]["declared"])
            self.assertEqual(report["same_on_repeat"], dict(sampled=24, plain=24, k2=24))
            self.assertEqual(seeds, list(range(50, 74)) * 6)
            self.assertEqual(set(report["sampled_repeat"][0]["prefix_digests"]), {"1", "4", "16"})
