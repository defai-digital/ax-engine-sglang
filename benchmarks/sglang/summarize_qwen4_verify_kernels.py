#!/usr/bin/env python3
"""Summarize kernel launch shapes inside Nsight Qwen4 target-verify ranges."""

import argparse
from bisect import bisect_right
from collections import defaultdict
import csv
import json
from pathlib import Path
import sqlite3

LABEL = "fwd.target.TARGET_VERIFY"


def verify_windows(csv_path):
    with csv_path.open(newline="") as handle:
        for line in handle:
            if line.startswith(("Name,", '"Name",')):
                break
        else:
            raise ValueError(f"{csv_path}: no Nsight projection header")
        headers = next(csv.reader([line]))
        names = [name.removesuffix(" (ns)") for name in headers]
        if not {"Name", "Projected Start", "Projected Duration"}.issubset(names):
            raise ValueError("expected the nanosecond nvtx_gpu_proj_trace CSV format")
        spans = []
        for row in csv.DictReader(handle, fieldnames=names):
            if (row["Name"] or "").removeprefix(":") == LABEL:
                start = int(row["Projected Start"])
                elapsed = int(row["Projected Duration"])
                if start < 0 or elapsed <= 0:
                    raise ValueError("invalid target-verify span")
                spans.append((start, start + elapsed))
    spans.sort()
    if not spans:
        raise ValueError("no target-verify ranges")
    if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
        raise ValueError("overlapping target-verify spans")
    return spans


def family_of(short, full):
    if short == "Marlin":
        return "Marlin"
    if "cutlass::" in full.lower():
        return "CUTLASS"
    if "cublas" in full.lower():
        return "cuBLAS"
    return "other"


def summarize(csv_path, db_path, top=8):
    spans = verify_windows(csv_path)
    starts = [s for s, _ in spans]
    groups = defaultdict(lambda: [0, 0])
    totals = defaultdict(int)
    query = """
        SELECT k.start, k.end, short.value, full.value,
               gridX, gridY, gridZ, blockX, blockY, blockZ
        FROM CUPTI_ACTIVITY_KIND_KERNEL AS k
        JOIN StringIds AS short ON short.id = k.shortName
        JOIN StringIds AS full ON full.id = k.demangledName
    """
    with sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        for start, end, short, full, *dims in db.execute(query):
            idx = bisect_right(starts, start) - 1
            if idx < 0 or not start < end <= spans[idx][1]:
                continue
            family = family_of(short, full)
            group = groups[(family, short, full, tuple(dims))]
            group[0] += 1
            group[1] += end - start
            totals[family] += end - start
    total = sum(totals.values())
    if not total:
        raise ValueError("no kernels wholly contained in target-verify ranges")
    ranked = sorted(groups.items(), key=lambda item: (-item[1][1], item[0]))[:top]
    return dict(verify_windows=len(spans), summed_kernel_ns=total,
                family_percent={k: 100 * v / total for k, v in sorted(totals.items())},
                launch_shapes=[
                    dict(family=family, kernel=short, demangled=full, grid=dims[:3], block=dims[3:],
                         calls=calls, summed_kernel_ns=ns, share_pct=100 * ns / total)
                    for (family, short, full, dims), (calls, ns) in ranked
                ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("projection_csv", type=Path)
    parser.add_argument("nsight_sqlite", type=Path)
    parser.add_argument("--top", type=int, default=8)
    args = parser.parse_args()
    if args.top < 1:
        parser.error("--top must be positive")
    try:
        print(json.dumps(summarize(args.projection_csv, args.nsight_sqlite, args.top), indent=2))
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
