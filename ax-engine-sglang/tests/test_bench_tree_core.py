"""CPU checks for the paired SGLang radix index benchmark."""
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[2] / "benchmarks/sglang"
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    import bench_tree_core as core
    import compare_27b_restarts as restarts
    import compare_tree_core as compare


class TreeCoreTests(unittest.TestCase):
    def test_frozen_layouts_keep_the_tokens_and_change_prefix_sharing(self):
        prompts = [[i, i + 1] for i in range(8)] + [list(range(1100))]
        prime, inputs = core.workloads(prompts)
        self.assertEqual(prime, prompts[-1][:1025])
        for cold, shared in zip(inputs["cold"], inputs["shared"], strict=True):
            self.assertCountEqual(cold, shared)
            self.assertEqual(shared[:1024], prime[:1024])
        with self.assertRaisesRegex(ValueError, "distinct"):
            core.workloads([prompts[1]] * 8 + prompts[-1:])

    def test_only_the_requested_index_changes_and_fallback_is_an_error(self):
        args = Path("target"), Path("draft"), 1234
        a, left, _ = core.launch_config(*args, "python")
        b, right, _ = core.launch_config(*args, "rust")
        self.assertEqual(a, b)
        self.assertNotIn("--disable-radix-cache", a)
        self.assertEqual(left["SGLANG_RUST_BUILD_MODE"], "never")
        self.assertEqual(left.pop(core.SELECTOR), "python")
        self.assertEqual(right.pop(core.SELECTOR), "rust")
        self.assertEqual(left, right)
        for text in ("", "Tree Core: UnifiedTreeCore", "Tree Core: RustUnifiedTreeCore\nTree Core: UnifiedTreeCore"):
            with self.assertRaisesRegex(RuntimeError, "requested rust"):
                core.check_backend("rust", text, core.EXPECTED)
        with self.assertRaisesRegex(RuntimeError, "server settings"):
            core.check_backend("rust", "Tree Core: RustUnifiedTreeCore", dict(core.EXPECTED, disable_radix_cache=True))

    def test_stream_uses_first_real_token_and_verifies_cache_counters(self):
        meta = dict(prompt_tokens=1025, cached_tokens=1024, spec_verify_ct=1, finish_reason={"type": "length"})

        def read(ids, expected=1024, done=True):
            chunks = [{"output_ids": x, "meta_info": meta} for x in ids]
            payload = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
            if done:
                payload += "data: [DONE]\n\n"
            with patch.object(core, "urlopen", return_value=io.BytesIO(payload.encode())), \
                    patch.object(core.time, "perf_counter", side_effect=range(10)):
                return core.stream("http://mock", [1] * 1025, 3, expected)

        row = read([[], [1, 2], [1, 2, 3]])
        self.assertEqual(row["ttft_s"], 2)
        self.assertEqual(row["first_chunk_tokens"], 2)
        self.assertEqual(row["output_ids"], [1, 2, 3])
        for ids, cached, done in (([[1, 2], [3]], 1024, True), ([[1, 2, 3]], 1024, False),
                                  ([[1, 2, 3]], 0, True)):
            with self.assertRaises(ValueError):
                read(ids, cached, done)

    def test_fixed_trial_excludes_prime_and_checks_every_cache_hit(self):
        prompts = [[i] * (1048 + i) for i in range(8)]
        prime = [7] * 1025

        def result(size, n, hits):
            return dict(output_ids=[1] * n, meta_info=dict(prompt_tokens=size, cached_tokens=hits,
                        spec_verify_ct=2, finish_reason={"type": "length"}))

        def trial(batch):
            cold = result(len(prime), 1, 0)
            with patch.object(core, "urlopen", return_value=io.BytesIO(b"Cache flushed.")), \
                    patch.object(core.bench, "request_generation", side_effect=[(cold, 5), (batch, .75)]) as generate:
                data = core.measure("http://mock", prime, {"shared": prompts}, "shared", 8, 8, fixed_groups=True)
                self.assertEqual(generate.call_count, 2)
                generate.assert_called_with("http://mock", prompts, 8)
                return data

        batch = [result(len(prompt), 8, 1024) for prompt in prompts]
        data = trial(batch)
        self.assertEqual((data["wall_s"], data["output_tokens"]), (.75, 64))
        self.assertTrue(all(row["wall_s"] == .75 and "ttft_s" not in row for row in data["rows"]))
        with self.assertRaisesRegex(ValueError, "batch size"):
            trial(batch[:-1])
        batch[-1]["meta_info"]["cached_tokens"] = 0
        with self.assertRaisesRegex(ValueError, "prompt/cache mismatch"):
            trial(batch)
        with self.assertRaisesRegex(ValueError, "eight-request"):
            core.measure("http://mock", prime, {"shared": prompts}, "shared", 1, 8, fixed_groups=True)

    def receipt(self, folder, backend, fixed=False):
        folder.mkdir()
        cmd, flags, _ = core.launch_config(Path("target"), Path("draft"), 1234, backend)
        schedule = [["cold", 1, 8], ["shared", 1, 8], ["shared", 8, 128]] * 2
        launch = dict(command=cmd, flags=flags, prompt_sha256="a" * 64, schedule=schedule, seed=42)
        if fixed:
            schedule[:] = [trial for trial in schedule if trial[1] == 8]
            launch["fixed_groups"] = True
        (folder / "launch.json").write_text(json.dumps(launch))
        (folder / "server-info.json").write_text(json.dumps(core.EXPECTED))
        (folder / "server.log").write_text(f"Tree Core: {core.BACKENDS[backend]}")
        passes = []
        for layout, c, n in schedule:
            rows = [dict(wall_s=1, ttft_s=.2, first_chunk_tokens=1, cached_tokens=1024 if layout == "shared" else 0,
                         prompt_tokens=1050, spec_verify_ct=3, output_ids=[i] * n) for i in range(8)]
            if fixed:
                for row in rows:
                    del row["ttft_s"], row["first_chunk_tokens"]
            passes.append(dict(layout=layout, concurrency=c, length=n, output_tokens=n * 8,
                               wall_s=8 / c, rows=rows))
        (folder / "passes.json").write_text(json.dumps(passes))
        return passes

    def test_comparators_separate_batch_and_stream_latencies(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.receipt(root / "a", "python", fixed=True)
        b = self.receipt(root / "b", "rust", fixed=True)
        result = compare.compare(root / "a", root / "b")
        self.assertEqual(result["latency_unit"], "batch")
        point, = result["groups"]
        self.assertEqual(point["exact"], 16)
        self.assertNotIn("first_chunk_tokens", point["candidate"])
        report = restarts.compare([("one", root / "a", root / "b")], mode="tree-core")
        group = report["groups"]["shared_C8_tokens128"]
        self.assertEqual(group["latency_unit"], "batch")
        self.assertNotIn("median_ttft_s", group["reference"])
        path = root / "b/passes.json"
        for field in ("wall_s", "ttft_s", "first_chunk_tokens"):
            original = b[0]["rows"][0]
            b[0]["rows"][0] = {**original, field: .5}
            path.write_text(json.dumps(b))
            with self.assertRaisesRegex(ValueError, "batch timing"):
                compare.compare(root / "a", root / "b")
            b[0]["rows"][0] = original
        self.receipt(root / "c", "rust")
        with self.assertRaisesRegex(ValueError, "different launches"):
            compare.compare(root / "a", root / "c")

    def test_restart_comparison_allows_reshuffling_between_pairs_only(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for i in (0, 1):
            for backend in ("python", "rust"):
                folder = root / f"{backend}{i}"
                passes = self.receipt(folder, backend)
                if i == 1:
                    path = folder / "launch.json"
                    launch = json.loads(path.read_text())
                    launch["seed"] += 1
                    launch["schedule"].reverse()
                    path.write_text(json.dumps(launch))
                    (folder / "passes.json").write_text(json.dumps(passes[::-1]))
        pairs = [(str(i), root / f"python{i}", root / f"rust{i}") for i in (0, 1)]
        result = restarts.compare(pairs, mode="tree-core")
        self.assertEqual(len(result["groups"]), 3)
        point = result["groups"]["shared_C8_tokens128"]
        self.assertEqual(point["reference"]["first_chunk_tokens"], {1: 32})
        self.assertEqual(point["exact"], 32)
        self.assertIsNone(point["reference"]["within_build"])
        for a, b in (("rust0", "python0"), ("python0", "rust1")):
            with self.assertRaisesRegex(ValueError, "matched Python and Rust"):
                restarts.compare([("one", root / a, root / b)], mode="tree-core")

    def test_compare_preserves_each_layout_and_rejects_wrong_cache_hits(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.receipt(root / "a", "python")
        b = self.receipt(root / "b", "rust")
        b[3]["rows"][2]["output_ids"][0] = 99
        path = root / "b/passes.json"
        path.write_text(json.dumps(b))
        result = compare.compare(root / "a", root / "b")
        self.assertEqual([g["exact"] for g in result["groups"]], [15, 16, 16])
        self.assertEqual(result["groups"][1]["candidate"]["median_ttft_s"], .2)
        self.assertEqual(result["groups"][1]["candidate"]["first_chunk_tokens"], {1: 16})
        path.write_text(json.dumps(b[:-1]))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            compare.compare(root / "a", root / "b")
        b[1]["rows"][0]["cached_tokens"] = 0
        path.write_text(json.dumps(b))
        with self.assertRaisesRegex(ValueError, "cache counters"):
            compare.compare(root / "a", root / "b")
