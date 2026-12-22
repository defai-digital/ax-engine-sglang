"""CPU checks for the Thor context and KV capacity regression test."""
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[2] / "benchmarks/sglang"
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    import bench_thor_sustained as sustained
    import check_thor_capacity as check


class CapacityTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.log = self.folder / "server.log"
        self.log.write_text("Mamba Cache is allocated. max_mamba_cache_size: 4,\n"
                            "KV Cache is allocated. dtype: torch.bfloat16, #tokens: 8192\n"
                            "KV Cache is allocated. dtype: torch.bfloat16, #tokens: 8192\n"
                            "max_total_num_tokens=8192,\nRetract requests. #retracted_reqs: 5\n")
        self.out = self.folder / "summary.json"
        self.holdout = self.folder / "holdout.json"
        self.holdout.write_text(json.dumps([[i, i + 1] for i in range(32)]))
        self.enterContext(patch.dict(sustained.WORKLOADS, holdout=sha256(self.holdout.read_bytes()).hexdigest()))
        self.args = ["--qwen4", str(self.holdout), "--server-log", str(self.log), str(self.out)]
        self.info = dict(max_running_requests=4, max_total_tokens=8192, context_length=1792, random_seed=42,
                         disable_radix_cache=True, speculative_algorithm="DFLASH", page_size=1,
                         enable_deterministic_inference=False, api_key="private")
        self.enterContext(patch.object(check, "urlopen", side_effect=lambda *a, **kw:
                                       io.BytesIO(json.dumps(self.info).encode())))
        self.enterContext(patch("sys.stderr", io.StringIO()))
        self.enterContext(patch("sys.stdout", io.StringIO()))

    def test_inputs(self):
        labels = [name for name in ("code", "math", "chat") for _ in range(60)]
        (self.folder / "release-prompts.ids.json").write_text(json.dumps([[i] for i in range(180)]))
        (self.folder / "release-prompts.meta.json").write_text(json.dumps(dict(families=labels)))
        for context, prompts in ((4096, check.prompt_slice(None, self.folder, 32, 40)),
                                 (8192, check.prompt_slice(None, self.folder, 32, 40)),
                                 (8192, check.prompt_slice(self.holdout, None)),
                                 (1792, check.prompt_slice(self.holdout, None))):
            for slots in (4, 8):
                tests = list(check.cases(context, slots, *prompts))
                self.assertEqual(len(tests), 10)
                if context == 8192:
                    self.assertEqual([(case["lengths"][0], case["n"]) for case, _ in tests[:3]],
                                     [(8128, 64), (8064, 128), (7936, 256)])
                self.assertEqual(sum(not case["ignore"] for case, _ in tests), 2)
                for i, (case, batch) in enumerate(tests):
                    self.assertEqual([len(ids) for ids in batch], case["lengths"])
                    self.assertEqual([ids[0] for ids in batch], case["indices"])
                    self.assertEqual(len(set(case["indices"])), slots)
                    sizes = [len(ids) + case["n"] for ids in batch]
                    self.assertLessEqual(max(sizes), context)
                    if i in (1, 2, 3):
                        self.assertEqual(sizes, [context] * slots)
        self.assertEqual(list(check.cases(4096, 8, *check.prompt_slice(None, self.folder, 32, 40)))[-1][0]["indices"],
                         [96, 35, 158, 156, 39, 154, 38, 95])

    @staticmethod
    def post(url, body, **kwargs):
        count = body["sampling_params"]["max_new_tokens"]
        if "stop_token_ids" in body["sampling_params"]:
            stop_id, = body["sampling_params"]["stop_token_ids"]
            return [dict(output_ids=list(range(stop_id)), meta_info=dict(id=body["rid"][0], spec_verify_ct=1,
                         prompt_tokens=len(body["input_ids"][0]), cached_tokens=0, completion_tokens=stop_id + 1,
                         finish_reason={"type": "stop"}))]
        return [dict(output_ids=[ids[0]] * count, meta_info=dict(id=rid, spec_verify_ct=5,
                     prompt_tokens=len(ids), cached_tokens=0, completion_tokens=count, finish_reason={"type": "length"}))
                for rid, ids in zip(body["rid"], body["input_ids"], strict=True)]

    def test_metadata(self):
        def early(url, body, **kwargs):
            reply, = self.post(url, body)
            reply.update(output_ids=[1, 2])
            reply["meta_info"].update(completion_tokens=3, finish_reason={"type": "stop"})
            return [reply]

        args = ("base", [[3]], [0], 4)
        with patch.object(check, "post", early):
            self.assertEqual(list(check.fixed(*args, False, True)), [([1, 2], "stop", 3)])
            with self.assertRaises(ValueError):
                list(check.fixed(*args, True, True))
        with patch.object(check, "post", self.post):
            with self.assertRaises(ValueError):
                list(check.fixed(*args, True, False))

        def over_count(url, body, **kwargs):
            reply, = self.post(url, body)
            reply["meta_info"]["completion_tokens"] += 1
            return [reply]

        with patch.object(check, "post", over_count):
            with self.assertRaises(ValueError):
                list(check.fixed(*args, True, True))

    def test_forced_stop(self):
        with patch.object(check, "post", self.post):
            result = check.force_stop("base", [7], list(range(64)), True)
            self.assertEqual(result["position"], 4)
            self.assertEqual(result["completion_tokens"], 5)
            with self.assertRaises(ValueError):
                check.force_stop("base", [7], [0] * 64, True)
            with self.assertRaises(ValueError):
                check.force_stop("base", [7], list(range(3, 67)), True)

    def test_allocations(self):
        self.assertEqual(check.allocations(self.log, self.info, True)["recurrent_slots"], 4)
        with self.assertRaises(ValueError):
            check.allocations(self.log, self.info, False)
        with self.assertRaises(ValueError):
            check.allocations(self.log, dict(self.info, max_running_requests=8), True)
        with self.assertRaises(ValueError):
            check.allocations(self.log, dict(self.info, max_total_tokens=8193), True)

    def test_retraction_count(self):
        start = self.log.stat()
        with self.assertRaises(ValueError):
            check.retractions(self.log, start)
        with self.log.open("a") as log:
            log.write("GET /v1/loads HTTP/1.1\n")
        with self.assertRaises(ValueError):
            check.retractions(self.log, start)
        with self.log.open("a") as log:
            log.write("Prefill batch, #new-seq: 1\n")
            log.write("Retract requests. #retracted_reqs: 2\nRetract requests. #retracted_reqs: 3\n")
        self.assertEqual(check.retractions(self.log, start), 5)
        with self.log.open("a") as log:
            log.write("Retract requests. unknown\n")
        with self.assertRaises(ValueError):
            check.retractions(self.log, start)

    def test_guards(self):
        with self.assertRaises(SystemExit):
            check.main(self.args + ["--context-length", "8192"])
        with self.assertRaises(ValueError):
            next(check.cases(8191, 8, [], []))
        with self.assertRaises(SystemExit):
            check.main(self.args + ["--tendem-start", "20"])
        with self.assertRaises(SystemExit):
            check.main(self.args + ["--target-only"])
        self.info["disable_radix_cache"] = False
        with self.assertRaises(SystemExit):
            check.main(self.args)
        self.assertFalse(self.out.exists())

    def test_live_comparison(self):
        self.enterContext(patch.object(check, "post", self.post))
        self.enterContext(patch.object(check.time, "sleep"))
        self.enterContext(patch.object(check, "idle", return_value={"num_used_tokens": 0}))

        def stream(base, tokens, budget, cached, **kwargs):
            if len(tokens) == 2:
                return dict(output_ids=list(range(budget)), spec_verify_ct=5)
            self.assertIsNotNone(kwargs["group_start"])
            shift = int(fault == "changed" and len(tokens) == 1728)
            offset = tokens[0] / 1000
            return dict(output_ids=[tokens[0] + shift] * budget, spec_verify_ct=5,
                        ttft_s=offset, wall_s=len(tokens) / 100, start_s=offset,
                        first_s=offset * 2, last_s=offset + (.5 if fault == "long" else offset))

        self.enterContext(patch.object(check, "stream", stream))
        launch_log = self.log.read_text()
        for fault, strict, passed in [("", True, True), ("long", True, True), ("underfilled", False, False),
                                      ("short", False, False), ("busy", False, False),
                                      ("changed", False, True), ("changed", True, False),
                                      ("deterministic", False, False)]:
            args = self.args + (["--require-exact"] if strict else [])
            self.info["context_length"] = 8192 if fault == "long" else 1792
            self.info["max_total_tokens"] = 33792 if fault == "long" else 8192
            self.log.write_text(launch_log.replace("8192", str(self.info["max_total_tokens"])))
            if fault == "long":
                args += ["--context-length", "8192"]
            self.info["enable_deterministic_inference"] = fault == "deterministic"
            if fault == "deterministic":
                fault = "changed"
            sample = dict(num_running_reqs=3 if fault == "underfilled" else 4,
                          num_used_tokens=123 if fault == "short" else 4 * self.info["context_length"] - 64)
            serial = dict(num_running_reqs=2 if fault == "busy" else 1, num_used_tokens=1792)
            groups = [([s], 5678) for s in (serial, sample, sample)] * 10
            with patch.object(check, "monitor", side_effect=groups), \
                    patch.object(check, "retractions", return_value=0):
                self.assertEqual(check.main(args), int(not passed))
            data = self.out.read_text()
            self.out.unlink()
            self.assertNotIn("private", data)
            self.assertNotIn("output_ids", data)
            report = json.loads(data)
            self.assertEqual(report["passed"], passed)
            self.assertEqual(report["tests"][1]["runs"][2]["differences"],
                             [[i, 0] for i in range(4)] if fault == "changed" else [])
            self.assertTrue(report["tests"][-1]["runs"][-1]["paced"])
            for case in report["tests"]:
                stream_run = case["runs"][-1]
                if stream_run["mode"] == "stream":
                    times = stream_run["stream_times"]
                    self.assertEqual([t["ttft_s"] for t in times], [i / 1000 for i in case["indices"]])
                    self.assertEqual([t["wall_s"] for t in times], [n / 100 for n in case["lengths"]])
                    self.assertEqual([t["delay_s"] for t in times],
                                     [0, .06, .11, .22] if stream_run["paced"] else [0] * 4)
                    self.assertEqual(stream_run["stream_overlap_s"] > 0, fault == "long")
