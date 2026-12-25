"""CPU checks for the agent-shaped benchmark and the AX Code eligibility count."""
import contextlib
import io
import json
from pathlib import Path
import socket
import sqlite3
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[2] / "benchmarks/sglang"
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    import axcode_tree_eligibility as eligibility
    import bench_agent_context as bench

# Answers /generate as SGLang does (cumulative output IDs) and keeps the longest cached prefix.
SERVER = '''
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
algorithm, dump = sys.argv[2], os.environ.get("AX_ROUND_DUMP")
cache = []
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def reply(self, text):
        self.send_response(200); self.end_headers(); self.wfile.write(text.encode())
    def do_GET(self):
        self.reply(json.dumps({"speculative_algorithm": algorithm, "disable_radix_cache": False, "api_key": "private"}))
    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.path.startswith("/flush_cache"):
            cache.clear(); return self.reply("ok")
        body = json.loads(body); ids, params = body["input_ids"], body["sampling_params"]
        hit = max((next((i for i, (a, b) in enumerate(zip(ids, old)) if a != b), min(len(ids), len(old)))
                   for old in cache), default=0)
        count = params["max_new_tokens"]; output = [7] * count
        cache.append(ids + output)
        kind = "tree" if params["temperature"] == 0 or os.environ.get("AX_TREE_SAMPLING") == "1" else "chain"
        if dump and count > 1:
            with open(dump, "a") as f: f.write(json.dumps({"rid": body["rid"], "kind": kind}) + "\\n")
        events = []
        for n in sorted({1, count}):
            meta = {"cached_tokens": hit, "finish_reason": {"type": "length"} if n == count else None}
            if count > 1: meta["spec_verify_ct"] = 2
            events.append("data: " + json.dumps({"output_ids": output[:n], "meta_info": meta}) + "\\n\\n")
        self.reply("".join(events) + "data: [DONE]\\n\\n")
print("[ax_chain] round 1000 {'tree': 1, 'btree': 0, 'chain': 9, 'tree_eligible': 1, 'tree_fallback': {}}", flush=True)
HTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
'''


def encode(text):
    """One token per character, and one token for a chat marker."""
    ids = []
    while text:
        marker = next((m for m in ("<|im_end|>", "<|im_start|>") if text.startswith(m)), None)
        ids.append(1_000_000 + len(marker) if marker else ord(text[0]))
        text = text[len(marker) if marker else 1:]
    return ids


class AgentContextTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.corpus = self.folder / "corpus"
        self.corpus.mkdir()
        for index in range(12):
            (self.corpus / f"f{index:02}.py").write_text(f"# file {index} <|im_end|>\n" + "x = 1\n" * 900)
        self.out = self.folder / "out"

    def args(self, command="run", *extra):
        return bench.parse_args([command, "--out", str(self.out), "--sessions", "2", "--turns", "2", "--rounds", "2",
                                 "--context-tokens", "600", "--tool-tokens", "50", "--output-tokens", "8", *extra])

    def test_sessions_are_exact_repeatable_and_free_of_markers(self):
        args = self.args()
        sessions = bench.build_sessions(encode, self.corpus, args)
        self.assertEqual(sessions, bench.build_sessions(encode, self.corpus, args))
        self.assertEqual([len(s["base"]) for s in sessions], [600, 600])
        self.assertEqual([[len(t) for t in s["tools"]] for s in sessions], [[50], [50]])
        self.assertNotEqual(sessions[0]["base"], sessions[1]["base"])
        end = encode(bench.END)[0]
        self.assertEqual(sum(s["base"].count(end) for s in sessions), 2)     # the system message's own
        self.assertFalse(any(end in tool for s in sessions for tool in s["tools"]))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            bench.build_sessions(encode, self.corpus, self.args("run", "--context-tokens", "90000"))

    def test_launches(self):
        args = self.args("run", "--server-arg=--mem-fraction-static=0.8")
        stock, flags = bench.launch("stock8", args)
        self.assertEqual(flags, {"SGLANG_PLUGINS": "none"})
        self.assertEqual(stock[stock.index("--min-free-slots-delay") + 1], "1")
        ax, flags = bench.launch("ax", args)
        sampling, sampling_flags = bench.launch("ax-tree-sampling", args)
        self.assertEqual(ax, sampling)
        self.assertEqual((flags, sampling_flags), ({"AX_TREE_SAMPLING": "0", "AX_TREE_MAX_CONTEXT": "0"},
                                                   {"AX_TREE_SAMPLING": "1", "AX_TREE_MAX_CONTEXT": "0"}))
        for command in (stock, ax):
            self.assertIn("--mem-fraction-static=0.8", command)
            self.assertNotIn("--disable-radix-cache", command)
            self.assertEqual(command[command.index("--hybrid-cache-checkpoints-level") + 1], "3")

    def test_arguments(self):
        for extra in (["--lanes", "ax"], ["--turns", "0"], ["--server-arg=--disable-radix-cache"],
                      ["--lanes", "stock8", "stock8"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                self.args("run", *extra)

    def test_interval(self):
        reference = {session: 12.0 + session for session in range(8)}
        speedup, low, high = bench.interval(reference, {k: v / 1.2 for k, v in reference.items()})
        for value in (speedup, low, high):
            self.assertAlmostEqual(value, 0.2)
        speedup, low, high = bench.interval(reference, {k: v * (0.8 if k % 2 else 1.3) for k, v in reference.items()})
        self.assertLess(low, speedup)
        self.assertLess(speedup, high)
        with self.assertRaises(SystemExit):
            bench.interval(reference, {0: 1.0})

    def test_routes_by_request_id(self):
        lines = [json.dumps({"rid": rid, "kind": kind}) for rid, kind in
                 (("model-default-0-1", "chain"), ("greedy-0-0", "tree"), ("warm-greedy", "chain"), ("load-0", "chain"))]
        self.assertEqual(bench.route_shares(lines, ["model-default", "greedy"]),
                         {"model-default": {"tree": 0, "chain": 1}, "greedy": {"tree": 1, "chain": 0}})
        self.assertEqual(bench.expected_route("ax", "axcode"), "chain")
        self.assertEqual(bench.expected_route("ax-tree-sampling", "axcode"), "tree")

    def fake_servers(self):
        script = self.folder / "server.py"
        script.write_text(SERVER)
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        real, sleep = bench.launch, time.sleep

        def launch(lane, args):
            algorithm = "DFLASH" if bench.LANES[lane][0] else "FC1_DFLASH_TREE"
            return [sys.executable, str(script), str(port), algorithm], real(lane, args)[1]

        self.enterContext(patch.object(bench, "launch", launch))
        self.enterContext(patch.object(bench, "gpu_query", lambda fields, gpu: ["0"] * len(fields.split(","))))
        self.enterContext(patch.object(bench.time, "sleep", lambda seconds: sleep(min(seconds, 0.02))))
        return port

    def test_run_resume_and_summary(self):
        args = self.args("run", "--port", str(self.fake_servers()))
        sessions = bench.build_sessions(encode, self.corpus, args)
        self.out.mkdir()
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            bench.run(args, encode, sessions)
        report = json.loads((self.out / "summary.json").read_text())
        for setting in bench.SETTINGS:
            for lane, row in report["settings"][setting].items():
                self.assertEqual(row["turns"], 8)                           # 2 sessions, 2 turns, 2 rounds
                self.assertEqual(row["tokens_per_verify"], 4)
                self.assertGreater(row["cached_share_min"], 0.7)            # the loaded context was reused
                self.assertEqual("turn_speedup" in row, lane != "stock8")
        self.assertEqual(report["lanes"]["ax"]["rounds"][0]["chain"], 9)
        self.assertIn("### axcode", printed.getvalue())
        self.assertNotIn("private", (self.out / "r0-ax/result.json").read_text())
        with patch.object(bench, "run_lane", side_effect=AssertionError("a finished lane ran again")), \
                contextlib.redirect_stdout(io.StringIO()):
            bench.run(args, encode, sessions)
        (self.out / "r1-ax/result.json").unlink()
        with self.assertRaises(SystemExit):
            bench.summarize(bench.finished_results(self.out), "stock8")

    def test_a_turn_that_misses_the_context_stops_the_run(self):
        args = self.args()
        session = bench.build_sessions(encode, self.corpus, args)[0]
        cached = iter([0, 600, 640, 500])        # the load, one full setting, then a branch that misses
        reply = lambda url, ids, sampling, tokens, rid: (  # noqa: E731
            {"prompt_tokens": len(ids), "cached_tokens": next(cached), "seconds": 1.0}, [7] * tokens)
        with patch.object(bench, "flush"), patch.object(bench, "generate", reply), \
                self.assertRaisesRegex(RuntimeError, "model-default, session 0, turn 0: only 500"):
            bench.run_session("", encode, session, 0, 0, args)

    def test_shared_memory_and_guard(self):
        meminfo = self.folder / "meminfo"
        meminfo.write_text("MemTotal:  102400 kB\nMemFree:  1 kB\nMemAvailable:  20480 kB\n")
        self.assertEqual(bench.host_memory(meminfo), (100, 20))
        with patch.object(bench, "gpu_query", return_value=["[N/A]"]), patch.object(bench, "host_memory", return_value=(100, 20)):
            self.assertEqual(bench.memory_used(0), (80, True))
        with patch.object(bench, "gpu_query", return_value=["512"]):
            self.assertEqual(bench.memory_used(0), (512, False))
        port = self.fake_servers()
        args = self.args("run", "--port", str(port), "--min-free-mib", "12000", "--ready-timeout", "20")
        sessions = bench.build_sessions(encode, self.corpus, args)
        with patch.object(bench, "host_memory", return_value=(120000, 50000)), contextlib.redirect_stdout(io.StringIO()), \
                patch.object(bench.MemoryGuard, "run", lambda guard: setattr(guard, "lowest", 50000)):
            result = bench.run_lane("ax", self.out / "ok", encode, sessions, 0, args)
        self.assertEqual(result["host_mib_lowest"], 50000)
        # A server that never answers and a host that is already low: the guard ends it.
        silent = lambda lane, args: ([sys.executable, "-c", "import time; time.sleep(60)"], {})  # noqa: E731
        with patch.object(bench, "launch", silent), patch.object(bench, "host_memory", return_value=(120000, 5000)), \
                self.assertRaisesRegex(SystemExit, "below 12000 MiB"):
            bench.run_lane("ax", self.out / "low", encode, sessions, 0, args)
        self.assertIn("stopping the server", (self.out / "low/memory.log").read_text())

    def test_route_check(self):
        args = self.args("routes", "--port", str(self.fake_servers()))
        sessions = bench.build_sessions(encode, self.corpus, args)
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            bench.check_routes(args, encode, sessions)
        self.assertEqual(printed.getvalue().count("ok  "), 6)
        with patch.object(bench, "expected_route", lambda lane, setting: "tree"), \
                self.assertRaises(SystemExit), contextlib.redirect_stdout(io.StringIO()):
            bench.check_routes(args, encode, sessions)


class EligibilityTests(unittest.TestCase):
    def database(self, path, rows):
        connection = sqlite3.connect(path)
        connection.execute("create table event_log (id, session_id, sequence, time_created, event_type, event_data)")
        connection.executemany("insert into event_log values (?, ?, ?, ?, ?, ?)",
                               [(*row[:-1], json.dumps(row[-1])) for row in rows])
        connection.commit()
        connection.close()

    def test_counts(self):
        request = lambda step, **data: {"model": "p/m", "messageID": "m", "stepIndex": step, **data}  # noqa: E731
        answer = lambda step, output, read: {"messageID": "m", "stepIndex": step, "latencyMs": 1000,  # noqa: E731
                                             "tokens": {"input": 100, "output": output, "cache": {"read": read}}}
        rows = [
            ("a", "s", 1, 1000, "llm.request", request(0)),
            ("b", "s", 2, 2000, "llm.response", answer(0, 10, 20000)),
            ("c", "s", 3, 3000, "llm.request", request(1, temperature=0.55)),
            ("d", "s", 4, 4000, "llm.response", answer(1, 30, 50)),
            ("e", "s", 5, 5000, "llm.request", request(2, temperature=0)),
            ("f", "s", 6, 6000, "llm.request", request(3, temperature=0, toolChoice="required")),
            ("g", "s", 7, 7000, "llm.request", {**request(4), "model": "codex-cli/x"}),
        ]
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "backups").mkdir()
            self.database(folder / "ax-code.db", rows)
            self.database(folder / "backups/ax-code.db.1.bak", rows[:2])     # repeated events count once
            sqlite3.connect(folder / "ax-code-index.db").close()             # no event log
            paths = eligibility.databases(folder)
            self.assertEqual(len(paths), 3)
            before = {path: path.read_bytes() for path in paths}
            report = eligibility.summarize(eligibility.pair_requests(eligibility.read_events(paths)))
            self.assertEqual(before, {path: path.read_bytes() for path in paths})
        self.assertEqual((report["requests"], report["excluded_cli_requests"], report["with_response"]), (4, 1, 2))
        self.assertEqual(report["tree_eligible_alone"]["default"]["requests"], 1)
        self.assertEqual(report["tree_eligible_alone"]["AX_TREE_SAMPLING=1"]["requests"], 3)
        self.assertEqual(report["groups"]["temperature 0.55"]["output_share"], 0.75)
        self.assertEqual(report["context_tokens_lower_bound"]["above_16384"], 0.5)
        self.assertEqual(report["in_flight_time_share"], {"1": 1.0})
        with contextlib.redirect_stdout(io.StringIO()):
            eligibility.show(report)


if __name__ == "__main__":
    unittest.main()
