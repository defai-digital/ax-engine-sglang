"""CPU contracts for the Thor Tendem comparisons."""
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[2] / "benchmarks/sglang"
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    import bench_27b_nvfp4 as generation
    import bench_tendem as bench
    import bench_tree_core as core


def response(prompt, length=128, cached=0):
    return dict(output_ids=[prompt[0]] * length, meta_info=dict(
        spec_verify_ct=length // 4, finish_reason=dict(type="length"),
        prompt_tokens=len(prompt), cached_tokens=cached))


class TendemBenchTests(unittest.TestCase):
    families = [name for name in ("code", "math", "chat") for _ in range(60)]
    prompts = [[i, i + 1] for i in range(180)]

    def test_windows_interleave_families_and_exclude_warmup(self):
        warm, screen = bench.select_indices(self.families, 0, 8)
        self.assertEqual(warm, [8, 68, 128, 9])
        warm8, same = bench.select_indices(self.families, 0, 8, max_clients=8)
        self.assertEqual(same, screen)
        self.assertEqual(warm8, warm + [69, 129, 10, 70])
        with self.assertRaisesRegex(ValueError, "overlaps"):
            bench.select_indices(self.families, 10, 16, max_clients=8)
        self.assertEqual(screen[:6], [0, 60, 120, 1, 61, 121])
        _, fresh = bench.select_indices(self.families, 32, 56)
        self.assertEqual(len(fresh), 72)
        self.assertTrue(set(fresh).isdisjoint(warm + screen))
        for start, stop in ((-1, 2), (7, 9), (9, 10), (10, 10), (32, 61)):
            with self.assertRaises(ValueError):
                bench.select_indices(self.families, start, stop)

    def test_prefill_boundary_prompts_preserve_warmups_and_ids(self):
        warm, selected = bench.select_indices(self.families, 32, 56, max_clients=8)
        source = self.prompts.copy()
        source[selected[0]] = list(range(100))
        prompts, indices = bench.boundary_inputs(source, selected)
        self.assertEqual(len(indices), 32)
        self.assertEqual(indices, selected[:32])
        self.assertEqual(prompts[indices[0]], list(range(64)))
        self.assertEqual(prompts[indices[1]], [92, 93] * 32 + [92])
        self.assertEqual(len(prompts[indices[-1]]), 3904)
        self.assertEqual([prompts[i] for i in warm], [source[i] for i in warm])
        self.assertEqual(len(source[indices[0]]), 100)
        for bad in ([], [True], [-1], "text", 1):
            source[indices[1]] = bad
            with self.assertRaisesRegex(ValueError, "index 92"):
                bench.boundary_inputs(source, selected)

    def test_prefill_boundaries_compare_reverse_fixed_to_forward_stream(self):
        lengths = []

        def varying(prompt, length):
            item = response(prompt, length)
            item["meta_info"]["spec_verify_ct"] = 1 + len(prompt) % 17
            return item

        def generate(url, inputs, length, *, check_order):
            self.assertTrue(check_order)
            lengths.append([len(ids) for ids in inputs])
            return [varying(ids, length) for ids in inputs], 0.1

        def stream(url, prompt, length, cached, *, speculative, group_start):
            return core.checked_row(varying(prompt, length), 0.1, prompt, length, cached)

        with tempfile.TemporaryDirectory() as tmp, patch.object(generation, "request_generation", generate), \
                patch.object(core, "stream", stream), patch.object(bench, "urlopen", side_effect=lambda *a, **kw: io.BytesIO(b"{}")):
            folder = Path(tmp)
            (folder / "release-prompts.ids.json").write_text(json.dumps(self.prompts))
            (folder / "release-prompts.meta.json").write_text(json.dumps(dict(families=self.families)))
            ref, out = folder / "ref.json", folder / "out.json"
            bench.main([tmp, str(ref), "--mode", "stream", "--sequence", "1", "8",
                        "--prefill-boundaries", "forward", "--max-tokens", "64", "--require-exact"])
            bench.main([tmp, str(out), "--mode", "fixed", "--sequence", "8",
                        "--prefill-boundaries", "reverse", "--max-tokens", "64",
                        "--reference", str(ref), "--require-exact"])
            first = json.loads(ref.read_text())[0]
            result, = json.loads(out.read_text())
            self.assertEqual(lengths[-4:], [list(reversed(g)) for g in reversed(bench.PREFILL_GROUPS)])
            self.assertEqual(result["prefill_boundaries"], "reverse")
            self.assertEqual(result["comparison"]["identical"], 32)
            self.assertEqual(result["comparison"]["verification_differences"], [])
            self.assertEqual(result["prompt_ids_sha256"], first["prompt_ids_sha256"])
            self.assertEqual([r["index"] for r in result["requests"]], [r["index"] for r in first["requests"]])
            for extra in ([], ["--mode", "fixed", "--sequence", "3"], ["--family-range", "0", "8"]):
                with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit) as caught:
                    bench.main([tmp, str(out), "--prefill-boundaries", "forward", *extra])
                self.assertEqual(caught.exception.code, 2)

    def test_full_context_reserves_room_for_each_reply_and_keeps_ids_aligned(self):
        seen = []
        server = dict(context_length=4096, max_running_requests=8, disable_radix_cache=True,
                      page_size=1, max_total_tokens=32768)

        def serve(url, inputs, length, *, check_order):
            self.assertTrue(check_order)
            seen.append([(ids[0], len(ids)) for ids in inputs])
            return [response(ids, length) for ids in inputs], 0.1

        def info(*args, **kwargs):
            return io.BytesIO(json.dumps(server).encode())

        with tempfile.TemporaryDirectory() as tmp, patch.object(bench, "urlopen", info), \
                patch.object(generation, "request_generation", serve):
            folder = Path(tmp)
            (folder / "release-prompts.ids.json").write_text(json.dumps(self.prompts))
            (folder / "release-prompts.meta.json").write_text(json.dumps(dict(families=self.families)))
            ref, out = folder / "ref.json", folder / "out.json"
            flags = ["--mode", "fixed", "--max-tokens", "64", "--require-exact"]
            bench.main([tmp, str(ref), *flags, "--sequence", "1", "8", "--fill-context", "forward"])
            bench.main([tmp, str(out), *flags, "--sequence", "8", "--fill-context", "reverse",
                        "--reference", str(ref)])
            result, = json.loads(out.read_text())
            self.assertEqual(result["fill_context"], "reverse")
            self.assertNotIn("prefill_boundaries", result)
            self.assertEqual(result["comparison"]["identical"], 8)
            self.assertEqual(result["settings"], server)
            self.assertEqual(seen[-1], [(i, 4032) for i in (94, 34, 153, 93, 33, 152, 92, 32)])
            self.assertTrue(all(size == 2 for _, size in seen[-2]))  # warmups
            base = [tmp, str(out), "--mode", "fixed", "--sequence", "8", "--fill-context", "forward"]
            for extra in (["--max-tokens", "4096"], ["--prefill-boundaries", "reverse"]):
                with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                    bench.main(base + extra)
            for change in (dict(max_running_requests=4), dict(context_length=8192), dict(disable_radix_cache=False)):
                with patch.dict(server, change), patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                    bench.main(base)

    def test_fixed_rejects_wrong_counts_cache_and_incomplete_rows(self):
        prompts = self.prompts[:2]
        good = response(prompts[0])
        malformed = response(prompts[1])
        malformed["meta_info"]["prompt_tokens"] = float(len(prompts[1]))
        for bad in ([good], good, [good, response(prompts[1], cached=1)],
                    [good, response(prompts[1], cached=False)], [good, malformed],
                    [good, response(prompts[1], length=127)]):
            with patch.object(generation, "request_generation", return_value=(bad, 0.5)):
                with self.assertRaises(ValueError):
                    bench.measure_ids(prompts, [0, 1], 2, "http://local", "fixed")

    def test_fixed_preserves_order_and_final_partial_group(self):
        def serve(url, inputs, length, *, check_order):
            self.assertTrue(check_order)
            return [response(prompt, length) for prompt in inputs], 1.2

        with patch.object(generation, "request_generation", side_effect=serve) as request:
            result = bench.measure_ids(self.prompts, [2, 1, 0], 2, "http://local", "fixed")
        self.assertEqual([len(c.args[1]) for c in request.call_args_list], [2, 1])
        self.assertEqual([r["index"] for r in result["requests"]], [2, 1, 0])
        self.assertEqual(result["output_tokens"], 384)
        self.assertEqual(result["tokens_per_verify"], 4)

    def test_fixed_checks_request_identity_even_for_equal_prompt_lengths(self):
        for tag in ("valid", "swapped", "missing"):
            def serve(request, **kwargs):
                body = json.loads(request.data)
                self.assertEqual(len(set(body["rid"])), 2)
                results = []
                for ids, rid in zip(body["input_ids"], body["rid"], strict=True):
                    item = response(ids)
                    if tag != "missing":
                        item["meta_info"]["id"] = rid
                    results.append(item)
                if tag == "swapped":
                    results.reverse()
                return io.BytesIO(json.dumps(results).encode())

            args = (self.prompts, [4, 5], 2, "http://local", "fixed")
            with self.subTest(tag=tag), patch.object(generation.urllib.request, "urlopen", serve):
                if tag == "valid":
                    result = bench.measure_ids(*args)
                    self.assertEqual([r["index"] for r in result["requests"]], [4, 5])
                else:
                    with self.assertRaisesRegex(ValueError, "request IDs"):
                        bench.measure_ids(*args)

    def test_fixed_rejects_invalid_verification_counts_and_ids(self):
        for count, token in ((-1, 0), (1.5, 0), (True, 0), (2, -1), (2, "0")):
            row = response(self.prompts[0], length=8)
            row["meta_info"]["spec_verify_ct"] = count
            row["output_ids"][0] = token
            with patch.object(generation, "request_generation", return_value=([row], 0.2)):
                with self.assertRaises(ValueError):
                    bench.measure_ids(self.prompts, [0], 1, "http://local", "fixed", length=8)

    def test_stream_event_times_exclude_done_and_check_the_completion_count(self):
        prompt = self.prompts[0]
        final = response(prompt, length=8)
        for count in (8, 9, 7, True):
            final["meta_info"]["completion_tokens"] = count
            data = b'data: {"output_ids":[0]}\n\ndata: ' + json.dumps(final).encode() + b'\n\ndata: [DONE]\n'
            with self.subTest(count=count), patch.object(core, "urlopen", return_value=io.BytesIO(data)), \
                    patch.object(core.time, "perf_counter", side_effect=[10., 11., 12., 13.5, 14.]):
                if count == 8:
                    row = core.stream("http://local", prompt, 8, 0, group_start=8.)
                    self.assertEqual((row["start_s"], row["first_s"], row["last_s"]), (2., 3., 4.))
                    self.assertEqual((row["ttft_s"], row["wall_s"]), (1., 4.))
                else:
                    with self.assertRaisesRegex(ValueError, "completion tokens"):
                        core.stream("http://local", prompt, 8, 0, group_start=8.)

    def test_stream_uses_generate_with_greedy_cumulative_ids(self):
        def serve(request, **kwargs):
            self.assertEqual(request.full_url, "http://local/generate")
            body = json.loads(request.data)
            self.assertEqual(body["sampling_params"], dict(temperature=0, max_new_tokens=128, ignore_eos=True))
            self.assertTrue(body["stream"])
            return io.BytesIO(b"data: " + json.dumps(response(body["input_ids"])).encode() + b"\n\ndata: [DONE]\n")

        with patch.object(core, "urlopen", side_effect=serve):
            result = bench.measure_ids(self.prompts, [2, 0, 1], 2, "http://local", "stream")
        self.assertEqual([r["output_ids"][0] for r in result["requests"]], [2, 0, 1])
        self.assertTrue(all(r["ttft_s"] > 0 for r in result["requests"]))
        for row in result["requests"]:
            self.assertGreaterEqual(row["start_s"], 0)
            self.assertEqual(row["first_s"], row["start_s"] + row["ttft_s"])
            self.assertLessEqual(row["first_s"], row["last_s"])
            self.assertLessEqual(row["last_s"], result["wall_s"])
        self.assertEqual(result["tokens_per_verify"], 4)

    def test_target_only_does_not_accept_or_invent_verification(self):
        item = response(self.prompts[0], length=8)
        args = (self.prompts, [0], 1, "http://local", "fixed", 8)
        with patch.object(generation, "request_generation", return_value=([item], 0.2)):
            with self.assertRaisesRegex(ValueError, "autoregressive"):
                bench.measure_ids(*args, speculative=False)
            del item["meta_info"]["spec_verify_ct"]
            with self.assertRaisesRegex(ValueError, "verification"):
                bench.measure_ids(*args)
            result = bench.measure_ids(*args, speculative=False)
        self.assertIs(result["autoregressive"], True)
        self.assertNotIn("tokens_per_verify", result)
        with patch.object(core, "urlopen", return_value=io.BytesIO(
                b"data: " + json.dumps(item).encode() + b"\n\ndata: [DONE]\n")):
            streamed = bench.measure_ids(self.prompts, [0], 1, "http://local", "stream", 8, speculative=False)
        self.assertEqual(bench.compare_ids(result, streamed)["identical"], 1)
        self.assertNotIn("verification_differences", bench.compare_ids(result, streamed))

    def test_reference_requires_matching_workload_order_cache_and_all_tokens(self):
        row = dict(index=0, output_ids=[1, 2], cached_tokens=0, prompt_tokens=2)
        first = dict(c=1, mode="stream", prompt_ids_sha256="hash", max_tokens=2, requests=[row])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ref.json"
            counted = dict(first, tokens_per_verify=2, requests=[dict(row, spec_verify_ct=1)])
            target = [dict(first, autoregressive=True, requests=[dict(row, spec_verify_ct=n)])
                      for n in (0, None)]
            for valid in (first, counted, *target):
                path.write_text(json.dumps([valid]))
                self.assertEqual(bench.load_reference(path, [0], self.prompts, "hash", 2), valid)
            for change in (dict(index=1), dict(spec_verify_ct=True),
                           dict(spec_verify_ct=None), dict(spec_verify_ct=0)):
                candidate = dict(requests=[{**counted["requests"][0], **change}])
                with self.subTest(change=change), self.assertRaises(ValueError):
                    bench.paired_verifications(counted, candidate)
            for invalid in ([], {}, [dict(first, mode="completion")], [dict(first, max_tokens=3)],
                            [dict(counted, tokens_per_verify=1)], [dict(first, tokens_per_verify=2)],
                            [dict(counted, requests=[dict(row, spec_verify_ct=True)])],
                            [dict(counted, autoregressive=True)],
                            [dict(first, requests=[dict(row, spec_verify_ct=1)])],
                            [dict(first, requests=[dict(row, spec_verify_ct=False)])],
                            [dict(first, autoregressive=True, requests=[dict(row, spec_verify_ct=1)])],
                            [dict(first, prompt_ids_sha256="other")], [dict(first, requests=[])],
                            *([dict(first, requests=[dict(row, **change)])] for change in (
                                dict(index=1), dict(index=False), dict(cached_tokens=1), dict(prompt_tokens=3),
                                dict(output_ids=[1]), dict(output_ids=[True, 2]), dict(output_ids=[-1, 2])))):
                path.write_text(json.dumps(invalid))
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    bench.load_reference(path, [0], self.prompts, "hash", 2)

    def test_exact_check_runs_all_passes_and_saves_first_divergence(self):
        def generate(url, inputs, length, *, check_order):
            items = [response(prompt, length) for prompt in inputs]
            if length == 8 and len(inputs) == 4 and inputs[0] == self.prompts[0]:
                items[2]["output_ids"][3:5] = [999, 998]
                items[0]["meta_info"]["spec_verify_ct"] -= 1
                items[1]["meta_info"]["spec_verify_ct"] += 1
            return items, 0.1

        info = dict(chunked_prefill_size=512, page_size=64, attention_backend="triton", unrelated="private")
        with tempfile.TemporaryDirectory() as tmp, patch.object(generation, "request_generation", generate), \
                patch.object(bench, "urlopen", side_effect=lambda *a, **kw: io.BytesIO(json.dumps(info).encode())):
            folder = Path(tmp)
            (folder / "release-prompts.ids.json").write_text(json.dumps(self.prompts))
            (folder / "release-prompts.meta.json").write_text(json.dumps(dict(families=self.families)))
            receipt = folder / "out.json"
            args = [tmp, str(receipt), "--mode", "fixed", "--sequence", "1", "4", "1", "--max-tokens", "8"]
            with self.assertRaises(SystemExit) as caught:
                bench.main([*args, "--require-exact"])
            self.assertEqual(caught.exception.code, 1)
            passes = json.loads(receipt.read_text())
            self.assertTrue(passes[0]["is_reference"])
            self.assertNotIn("comparison", passes[0])
            self.assertEqual(passes[0]["settings"], dict(chunked_prefill_size=512, page_size=64,
                                                         attention_backend="triton"))
            comparisons = [p["comparison"] for p in passes[1:]]
            self.assertEqual([c["identical"] for c in comparisons], [23, 24])
            self.assertEqual(comparisons[0]["differences"], [dict(index=120, output_position=3)])
            self.assertEqual(comparisons[0]["median_paired_verification_delta"], 0)
            self.assertEqual(comparisons[0]["verification_differences"], [
                dict(index=0, reference=2, candidate=1), dict(index=60, reference=2, candidate=3)])
            self.assertEqual(comparisons[1]["verification_differences"], [])
            self.assertEqual((comparisons[0]["reference_c"], comparisons[0]["reference_mode"]), (1, "fixed"))
            second = folder / "new.json"
            bench.main([tmp, str(second), *args[2:], "--reference", str(receipt)])
            self.assertEqual([p["comparison"] for p in json.loads(second.read_text())[1:]], comparisons)
            with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit) as caught:
                bench.main([*args, "--reference", str(receipt)])
            self.assertEqual(caught.exception.code, 2)

    def test_cli_verifies_the_autoregressive_server_before_measuring(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(bench, "measure_ids") as generate:
            root = Path(tmp)
            (root / "release-prompts.ids.json").write_text(json.dumps(self.prompts))
            (root / "release-prompts.meta.json").write_text(json.dumps(dict(families=self.families)))
            args = [tmp, str(root / "out.json"), "--mode", "stream", "--sequence", "1", "--autoregressive"]
            for info in ({}, {"speculative_algorithm": "DFLASH"}):
                with patch.object(bench, "urlopen", return_value=io.BytesIO(json.dumps(info).encode())), \
                        patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit) as caught:
                    bench.main(args)
                self.assertEqual(caught.exception.code, 2)
            generate.assert_not_called()
            generate.return_value = dict(tok_s=12)
            with patch.object(bench, "urlopen", return_value=io.BytesIO(b'{"speculative_algorithm":null}')):
                bench.main(args)
            self.assertEqual([call.kwargs["speculative"] for call in generate.call_args_list], [False, False])

    def test_cli_warms_each_batch_once_and_preserves_legacy_pass_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "release-prompts.ids.json").write_text(json.dumps(self.prompts))
            (folder / "release-prompts.meta.json").write_text(json.dumps(dict(families=self.families)))
            args = [tmp, str(folder / "out.json")]
            with patch.object(bench, "measure", return_value={"tok_s": 1}) as legacy:
                bench.main(args)
            self.assertEqual([c.args[2] for c in legacy.call_args_list], [1, 4, 1, 4, 4, 1])
            self.assertEqual([len(c.args[1]) for c in legacy.call_args_list], [4, 4, 24, 24, 24, 24])
            with patch.object(bench, "measure_ids", return_value={"tok_s": 1}) as generate:
                bench.main(args + ["--mode", "stream", "--sequence", "4", "1", "4", "--family-range", "12", "20"])
            self.assertEqual([(c.args[2], c.args[4], c.kwargs["length"]) for c in generate.call_args_list],
                             [(4, "fixed", 64), (1, "fixed", 64), (4, "stream", 128),
                              (1, "stream", 128), (4, "stream", 128)])
            self.assertEqual(generate.call_args.args[3], "http://127.0.0.1:30517")
            results = json.loads((folder / "out.json").read_text())
            self.assertEqual(len(results), 3)
            self.assertEqual(len({p["prompt_ids_sha256"] for p in results}), 1)
            self.assertEqual(len(results[0]["prompt_ids_sha256"]), 64)
            with patch.object(bench, "measure_ids", return_value={"tok_s": 1}) as generate:
                bench.main(args + ["--mode", "fixed", "--sequence", "1", "--max-tokens", "8"])
            self.assertEqual([c.kwargs["length"] for c in generate.call_args_list], [64, 8])
            self.assertEqual(json.loads((folder / "out.json").read_text())[0]["max_tokens"], 8)
