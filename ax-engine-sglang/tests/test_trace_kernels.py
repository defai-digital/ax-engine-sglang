"""CPU tests for per-stream GPU target spans in SGLang profiler traces."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks" / "sglang"))
from trace_kernels import pipeline_steps, receive_counts


def span(name, start, duration, stream=7, category="gpu_user_annotation"):
    return {"ph": "X", "cat": category, "pid": 0, "tid": stream,
            "name": name, "ts": start, "dur": duration}


class PipelineStepsTest(unittest.TestCase):
    def test_groups_gpu_target_spans_by_stream_and_ignores_other_work(self):
        streams = pipeline_steps([
            span("step[VERIFY bs=2]", 2000, 700),
            span("step[EXTEND bs=1 toks=64]", 1500, 300),
            span("step[DECODE bs=4]", 10, 5000, category="user_annotation"),
            span("step[VERIFY bs=1]", 1000, 500),
            span("step[VERIFY bs=1]", 1200, 1000, stream=8),
        ])
        result = {s["stream"]: s for s in streams}
        self.assertEqual(result[7]["scheduler_batch_sizes"], {"VERIFY bs=1": 1, "VERIFY bs=2": 1})
        self.assertEqual(result[7]["target_span_sum_ms"], 1.2)
        self.assertEqual(result[7]["elapsed_ms"], 1.7)
        self.assertEqual(result[7]["between_target_spans_p50_ms"], 0.5)
        self.assertIsNone(result[8]["between_target_spans_p50_ms"])

    def test_preserves_overlap_as_a_negative_gap(self):
        result, = pipeline_steps([
            span("step[DECODE bs=2]", 1000, 900),
            span("step[DECODE bs=2]", 1600, 100),
        ])
        self.assertEqual(result["between_target_spans_p50_ms"], -0.3)
        self.assertEqual(result["elapsed_ms"], 0.9)

    def test_receive_counts_follow_the_host_thread_and_half_open_scope(self):
        result = receive_counts([
            span("recv_res_dict_from_prev_stage", 100, 100, category="user_annotation"),
            span("recv_res_dict_from_prev_stage", 300, 100, category="user_annotation"),
            span("c10d::recv_", 199, 1, category="cpu_op"),
            span("c10d::recv_", 200, 1, category="cpu_op"),
            span("c10d::recv_", 100, 1, category="cpu_op"),
            span("c10d::recv_", 140, 1, stream=8, category="cpu_op"),
            span("c10d::recv_", 310, 1, category="cpu_op"),
        ])
        self.assertEqual(result, {"scopes": 2, "calls_per_scope": [2, 1], "median_calls": 1.5})


if __name__ == "__main__":
    unittest.main()
