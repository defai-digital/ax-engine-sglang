"""Compare matched AX restarts, resampling whole launch pairs within each host."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import statistics

from compare_27b_runs import compare_passes, read_run, read_stream, summarize


def read_pair(before, after, mode):
    groups = defaultdict(lambda: ([], []))
    if mode == "tree-core":
        from compare_tree_core import read_run as read_core

        old, launch, left = read_core(before)
        new, other, right = read_core(after)
        if (old, new) != ("python", "rust") or launch != other:
            raise ValueError("expected matched Python and Rust launches in that order")
        for i, passes in enumerate((left, right)):
            for p in passes:
                key = f"{p['layout']}_C{p['concurrency']}_tokens{p['length']}"
                groups[key][i].append(p)
        # Each pair may use its own workload order seed.
        config = {k: v for k, v in launch.items() if k not in ("seed", "schedule")}
        config["workloads"] = sorted(launch["schedule"])
        config["prompt_lengths"] = {}
        for key, sides in groups.items():
            lengths = {tuple(r["prompt_tokens"] for r in p["rows"]) for side in sides for p in side}
            if len(lengths) != 1:
                raise ValueError("different TreeCore prompt lengths")
            config["prompt_lengths"][key] = lengths.pop()
        return config, groups

    launches = []
    for i, root in enumerate((before, after)):
        launch, passes = read_run(root)
        config = {k: launch[k] for k in ("command", "flags", "prompt_sha256", "fixed_groups")}
        config["workloads"] = [(p["concurrency"], len(p["rows"]), p["output_tokens"]) for p in passes]
        for p in passes:
            groups[f"C{p['concurrency']}"][i].append(p)
        if mode == "stream":
            count = len(passes[0]["rows"])
            plan, probes = read_stream(root, launch, count)
            config["stream_probes"] = plan
            for (c, tokens, repeat), p in zip(plan, probes, strict=True):
                groups[f"stream_C{c}_tokens{tokens}_requests{repeat * count}"][i].append(p)
        launches.append(config)
    if launches[0] != launches[1]:
        raise ValueError("different launches or workloads within a pair")
    return launches[0], groups


def resamples(sizes, seed):
    if min(sizes) < 2:
        return []
    rng = random.Random(seed)
    strata = []
    offset = 0
    for n in sizes:
        strata.append(range(offset, offset + n))
        offset += n
    return [[i for host in strata for i in rng.choices(host, k=len(host))] for _ in range(20_000)]


def change(points, metric, samples):
    logs = [math.log(p["candidate"][metric] / p["reference"][metric]) for p in points]
    result = dict(geomean_pct=100 * math.expm1(statistics.fmean(logs)),
                  pair_pct=[100 * math.expm1(v) for v in logs])
    if samples:
        draws = sorted(sum(logs[i] for i in row) / len(row) for row in samples)
        result["bootstrap_95_pct"] = [100 * math.expm1(draws[i]) for i in (499, 19_499)]
    return result


def within_build(by_host, side):
    """Count equal sequences at each position among all same-host restart pairs."""
    exact = requests = 0
    for pairs in by_host.values():
        runs = [[row["output_ids"] for p in pair[side] for row in p["rows"]] for pair in pairs]
        for position in zip(*runs, strict=True):
            requests += math.comb(len(runs), 2)
            exact += sum(math.comb(n, 2) for n in Counter(map(tuple, position)).values())
    return dict(exact=exact, requests=requests) if requests else None


def summarize_group(by_host, fixed, stream, samples):
    pairs = [pair for host in by_host.values() for pair in host]
    points = []
    for left, right in pairs:
        point, = compare_passes(left, right, fixed, stream=stream).values()
        points.append(point)
    result = dict(latency_unit="batch" if fixed else "request",
                  requests=sum(p["requests"] for p in points), exact=sum(p["exact"] for p in points))
    if not stream:
        result["changed_verify_counts"] = sum(p["changed_verify_counts"] for p in points)
    for i, name in enumerate(("reference", "candidate")):
        trials = [p for pair in pairs for p in pair[i]]
        pooled = summarize(trials, fixed)
        for key in ("pass_output_tok_s", "repeat_vs_first"):
            pooled.pop(key, None)
        if any("first_chunk_tokens" in r for p in trials for r in p["rows"]):
            chunks = [r.get("first_chunk_tokens") for p in trials for r in p["rows"]]
            length = len(trials[0]["rows"][0]["output_ids"])
            if any(type(n) is not int or not 1 <= n <= length for n in chunks):
                raise ValueError("missing or invalid first chunk length")
            pooled["first_chunk_tokens"] = Counter(chunks)
        pooled["within_build"] = within_build(by_host, i)
        result[name] = pooled
    metrics = ("output_tok_s", "median_s", "p95_s", "median_ttft_s", "mean_ttft_s", "p95_ttft_s",
               "tokens_per_verify", "request_verifications_s")
    result["changes"] = {}
    for metric in metrics:
        if result["reference"].get(metric) is not None and result["candidate"].get(metric) is not None:
            result["changes"][metric] = change(points, metric, samples)
    return result


def compare(pairs, mode="standard", seed=20261214):
    hosts = defaultdict(list)
    seen = set()
    common = None
    for host, before, after in pairs:
        for path in (before, after):
            file = Path(path) / "passes.json"
            stat = file.stat()
            key = (stat.st_dev, stat.st_ino)
            if key in seen:
                raise ValueError(f"reused launch {path}")
            seen.add(key)
        config, groups = read_pair(Path(before), Path(after), mode)
        if common is not None and common != config:
            raise ValueError("different launch settings or workloads across pairs")
        common = config
        hosts[host].append(groups)
    if not hosts:
        raise ValueError("no launch pairs")
    counts = {host: len(runs) for host, runs in hosts.items()}
    samples = resamples(counts.values(), seed)
    result = dict(prompt_sha256=common["prompt_sha256"], mode=mode, pairs_by_host=counts,
                  seed=seed, resamples=len(samples), groups={})
    for key in next(iter(hosts.values()))[0]:
        stream = key.startswith("stream_")
        fixed = common.get("fixed_groups", False) and not stream
        grouped = {host: [g[key] for g in runs] for host, runs in hosts.items()}
        result["groups"][key] = summarize_group(grouped, fixed, stream, samples)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=3, action="append", required=True, metavar=("HOST", "REFERENCE", "CANDIDATE"))
    parser.add_argument("--mode", choices=("standard", "stream", "tree-core"), default="standard")
    parser.add_argument("--seed", type=int, default=20261214)
    args = parser.parse_args()
    print(json.dumps(compare(args.pair, args.mode, args.seed), indent=2, allow_nan=False))
