"""Compare GPU kernel time between two SGLang torch-profiler traces (Chrome trace JSON, .json.gz).

  python benchmarks/sglang/trace_kernels.py A_DIR B_DIR [--top 40]
  python benchmarks/sglang/trace_kernels.py TRACE_OR_DIR --pipeline-steps

Each directory holds the trace(s) written by POST /start_profile (TORCH_PROFILE_STEPS in
benchmarks/sglang/run_baselines.sh). Kernel durations are summed by kernel name (shapes stripped) and divided by
the number of profiled scheduler steps, so the two sides compare per step even if their step counts
differ. Prints total kernel time per step, kernel launches per step, and the kernels with the largest
per-step difference. Kernel time excludes gaps between kernels (launch latency, host work), which
shows up as the difference between this total and the measured round time.
"""
import argparse
from bisect import bisect_left
import gzip
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path


def trace_files(path):
    path = Path(path)
    files = ([path] if path.is_file() else
             sorted(path.rglob("*.json.gz")) + sorted(path.rglob("*.trace.json")))
    if not files:
        raise SystemExit(f"no trace in {path}")
    return files


def trace_events(path):
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt") as stream:
        return json.load(stream).get("traceEvents", [])


def load(path):
    files = trace_files(path)
    return files, [event for file in files for event in trace_events(file)]


def summarize(events):
    kern = defaultdict(lambda: [0, 0.0])
    steps = 0
    for e in events:
        if e.get("ph") != "X":
            continue
        cat, name = e.get("cat", ""), e.get("name", "")
        if cat in ("kernel", "gpu_memcpy", "gpu_memset"):
            key = re.sub(r"<.*", "", name)[:90]
            kern[key][0] += 1
            kern[key][1] += float(e.get("dur", 0))
        elif cat == "user_annotation" and re.match(r"(?i)(profiler)?step", name):
            steps += 1
    return kern, steps


def pipeline_steps(events):
    """Summarize target annotations per GPU stream, leaving other work in the gaps."""
    streams = defaultdict(list)
    for e in events:
        if e.get("ph") != "X" or e.get("cat") != "gpu_user_annotation" or e.get("dur", 0) <= 0:
            continue
        label = re.fullmatch(r"step\[(DECODE|VERIFY) bs=(\d+)\]", e.get("name", ""))
        if label:
            streams[(e.get("pid"), e.get("tid"))].append((e["ts"], e["dur"], label[1], int(label[2])))
    out = []
    for (device, stream), spans in streams.items():
        spans.sort()
        shape_counts = defaultdict(int)
        gaps = []
        end = spans[0][0]
        for i, (start, duration, mode, batch_size) in enumerate(spans):
            shape_counts[f"{mode} bs={batch_size}"] += 1
            if i:
                gaps.append(start - end)
            end = max(end, start + duration)
        out.append({"device": device, "stream": stream, "steps": len(spans),
                    "scheduler_batch_sizes": dict(sorted(shape_counts.items())),
                    "target_span_sum_ms": sum(span[1] for span in spans) / 1000,
                    "elapsed_ms": (end - spans[0][0]) / 1000,
                    "between_target_spans_p50_ms": statistics.median(gaps) / 1000 if gaps else None})
    return out


def receive_counts(events):
    """Count distributed receive call starts within PP output-receive scopes."""
    calls = defaultdict(list)
    scopes = []
    for e in events:
        if e.get("ph") != "X":
            continue
        if e.get("name") == "c10d::recv_":
            calls[e.get("pid"), e.get("tid")].append(e["ts"])
        elif (e.get("cat") == "user_annotation" and
              e.get("name") == "recv_res_dict_from_prev_stage" and e.get("dur", 0) > 0):
            scopes.append(e)
    for timestamps in calls.values():
        timestamps.sort()
    counts = []
    for e in scopes:
        timestamps = calls.get((e.get("pid"), e.get("tid")), ())
        start, end = e["ts"], e["ts"] + e["dur"]
        counts.append(bisect_left(timestamps, end) - bisect_left(timestamps, start))
    return {"scopes": len(counts), "calls_per_scope": counts,
            "median_calls": statistics.median(counts) if counts else None}


def pipeline_report(file):
    events = trace_events(file)
    return {"file": str(file), "streams": pipeline_steps(events), "output_receives": receive_counts(events)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b", nargs="?")
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--steps", type=int, default=0, help="override the step count of both traces")
    ap.add_argument("--pipeline-steps", action="store_true",
                    help="list target steps, time between them and PP output receive counts per trace")
    args = ap.parse_args()
    if args.pipeline_steps:
        print(json.dumps([pipeline_report(file) for path in (args.a, args.b) if path
                          for file in trace_files(path)], indent=2))
        return
    if args.b is None:
        ap.error("the kernel comparison needs two trace paths")
    out = []
    for d in (args.a, args.b):
        files, ev = load(d)
        k, steps = summarize(ev)
        steps = args.steps or steps or 1
        out.append((d, k, steps))
        tot = sum(v[1] for v in k.values()) / steps
        n = sum(v[0] for v in k.values()) / steps
        print(f"{d}: {len(files)} file(s), {steps} steps, kernel time {tot / 1e3:.3f} ms/step, {n:.0f} kernels/step")
    (_, ka, sa), (_, kb, sb) = out
    names = set(ka) | set(kb)
    rows = []
    for n in names:
        a = ka.get(n, [0, 0.0]); b = kb.get(n, [0, 0.0])
        rows.append((a[1] / sa - b[1] / sb, n, a[0] / sa, a[1] / sa, b[0] / sb, b[1] / sb))
    rows.sort(key=lambda r: -abs(r[0]))
    print(f"\n{'diff us/step':>12} {'A n/step':>9} {'A us/step':>10} {'B n/step':>9} {'B us/step':>10}  kernel")
    for d, n, an, au, bn, bu in rows[:args.top]:
        print(f"{d:12.1f} {an:9.2f} {au:10.1f} {bn:9.2f} {bu:10.1f}  {n}")


if __name__ == "__main__":
    main()
