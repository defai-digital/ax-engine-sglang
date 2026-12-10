"""Combine completed Thor release receipts into a portable, publication-safe summary."""
import argparse
import json
from pathlib import Path
import re
from statistics import median

from bench_thor_v1_refresh import LANES, VERSIONS, validate_server


def read(path):
    return json.loads(path.read_text())


def paired_lanes(host_runs):
    host_names = []
    lanes = {lane: {} for lane in LANES}
    runtime = None
    for candidates in host_runs:
        runs = [read(path / "run.json") for path in candidates]
        names = {run["host"] for run in runs}
        if len(names) != 1 or names.intersection(host_names):
            raise ValueError("need separate receipts grouped by unique host")
        name = names.pop()
        host_names.append(name)
        for result, path in zip(runs, candidates, strict=True):
            versions = result["versions"]
            if (any(versions.get(key) != value for key, value in VERSIONS.items())
                    or (runtime is not None and runtime != versions)):
                raise ValueError(f"different runtime versions in {path}")
            runtime = versions
            for status in result["statuses"]:
                route = status["lane"]
                previous = lanes[route].get(name)
                if previous and previous["status"] == "complete":
                    if status["status"] == "complete":
                        raise ValueError(f"ambiguous successful reruns for {name} {route}")
                    continue
                work = read(path / route / "workload.json")
                launch = read(path / route / "launch.json")
                record = {"status": status["status"], "workload": work,
                          "expected_server_info": launch["expected_server_info"],
                          "environment": launch["environment"], "server_argv": launch["argv"][3:]}
                if status["status"] == "complete":
                    info = read(path / route / "server_info.json")
                    validate_server(info, launch["expected_server_info"], route.startswith("qwen4-"))
                    record["effective_limits"] = {key: info.get(key) for key in (
                        "max_total_tokens", "mem_fraction_static", "max_running_requests",
                        "context_length", "kv_cache_dtype", "max_total_num_tokens")}
                    passes = read(path / route / "passes.json")
                    if ([p["c"] for p in passes] != launch["planned_passes"] or
                            len(passes) != (6 if route.startswith("qwen4-") else 4) or
                            any(len(p["requests"]) != 24 or
                                any(row["tokens"] != 128 for row in p["requests"]) for p in passes)):
                        raise ValueError(f"incomplete pass matrix in {path / route}")
                    record["passes"] = [
                        {"clients": p["c"], "wall_s": p["wall_s"],
                         "tokens": sum(row["tokens"] for row in p["requests"]),
                         "repeat": p.get("repeat")}
                        for p in passes
                    ]
                    record["pooled_output_tok_s"] = {
                        str(c): sum(p["tokens"] for p in record["passes"] if p["clients"] == c)
                        / sum(p["wall_s"] for p in record["passes"] if p["clients"] == c)
                        for c in sorted({p["clients"] for p in record["passes"]})
                    }
                else:
                    server = (path / route / "server.log")
                    log = server.read_text(errors="replace") if server.exists() else ""
                    if "qwen4_moe" in log and "does not recognize this architecture" in log:
                        record["reason"] = "unrecognized_qwen4_moe"
                    elif "[1024, 5120]" in log and "[1024, 2560]" in log:
                        record["reason"] = "nvfp4_drafter_weight_shape"
                    else:
                        record["reason"] = "launch_or_client_failure"
                    record["failed_stage"] = status["stage"]
                lanes[route][name] = record
    result = {}
    for route, hosts in lanes.items():
        mean = None
        if len(hosts) == 2:
            a, b = hosts.values()
            for key in ("workload", "environment", "expected_server_info", "server_argv"):
                if a[key] != b[key]:
                    raise ValueError(f"unmatched {key} for {route}")
            if a["status"] == b["status"] == "complete":
                if a["effective_limits"] != b["effective_limits"]:
                    raise ValueError(f"different effective cache or request limits for {route}")
                x, y = (receipt["pooled_output_tok_s"] for receipt in (a, b))
                if x.keys() != y.keys():
                    raise ValueError(f"unmatched client counts for {route}")
                mean = {c: (x[c] + y[c]) / 2 for c in x}
        result[route] = {"hosts": hosts, "mean_output_tok_s_per_host": mean}
    return runtime, result


def portable_interface_bytes(raw):
    # On a direct pair, TX far above peer RX on the selected NIC indicates
    # a discontinuous offload/driver counter, not extra inference traffic.
    counters = raw["interface_bytes"]
    selected = raw["interface"]
    cleaned = [{name: stats.copy() for name, stats in host.items()} for host in counters]
    for i, host in enumerate(cleaned):
        tx = host[selected]["tx"]
        peer_rx = counters[1-i][selected]["rx"]
        if tx < 0 or tx > max(1_000_000, peer_rx) * 4:
            host[selected]["tx"] = None
            host[selected]["tx_excluded"] = "inconsistent_with_peer_rx"
    return cleaned


def pp_portable(raw):
    if "error" in raw:
        return {"status": "failed"}
    passes = raw["passes"]
    return {
        "status": "complete",
        "interface": raw["interface"],
        "interface_bytes": portable_interface_bytes(raw),
        "path_evidence": raw["path_evidence"],
        "prompt_sha256": raw["prompt_sha256"],
        "prompt_indices": raw["prompt_indices"],
        "output_tokens": raw["output_tokens"],
        "seed": raw["seed"],
        "passes": [{key: row[key] for key in ("c", "wall_s", "tok_s", "request_p50_s")}
                   for row in passes],
        "pooled_output_tok_s": {
            str(c): sum(len(p["requests"]) * raw["output_tokens"] for p in passes if p["c"] == c)
            / sum(p["wall_s"] for p in passes if p["c"] == c)
            for c in sorted({p["c"] for p in passes})
        },
        "median_pass_request_p50_s": {
            str(c): median(p["request_p50_s"] for p in passes if p["c"] == c)
            for c in sorted({p["c"] for p in passes})
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", action="append", nargs="+", type=Path, required=True,
                        help="one or more ordered receipt directories for one host (repeat for second host)")
    parser.add_argument("--commit", required=True)
    parser.add_argument("--image-digest", required=True)
    parser.add_argument("--ax-wheel-sha256")
    parser.add_argument("--network", type=Path)
    parser.add_argument("--pp2", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if (len(args.host) != 2 or not re.fullmatch(r"[0-9a-f]{40}", args.commit)
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", args.image_digest)):
        parser.error("expect two hosts, an exact Git commit and a pinned container digest")
    if args.ax_wheel_sha256 and not re.fullmatch(r"[0-9a-f]{64}", args.ax_wheel_sha256):
        parser.error("expected the matching AX wheel SHA-256 from the two builds")
    runtime, lanes = paired_lanes(args.host)
    result = {"runtime": {"versions": runtime, "ax_source_commit": args.commit,
                          "image_digest": args.image_digest}, "lanes": lanes}
    if args.ax_wheel_sha256:
        result["runtime"]["ax_wheel_sha256"] = args.ax_wheel_sha256
    if args.network:
        result["network"] = {
            name: {"status": "failed"} if "error" in values else {"status": "complete", **values}
            for name, values in read(args.network).items()
        }
    if args.pp2:
        result["stock_pp2_ar"] = {name: pp_portable(values) for name, values in read(args.pp2).items()}
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
