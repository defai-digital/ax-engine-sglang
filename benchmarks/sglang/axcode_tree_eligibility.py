"""Which recorded AX Code requests could the AX tree serve?

    python benchmarks/sglang/axcode_tree_eligibility.py [--data ~/.local/share/ax-code] [--json OUT]

Reads the `llm.request` and `llm.response` events of AX Code's local event log and applies the plugin's own
rule (ax_engine_sglang/policy.py) to the sampling settings of each request. The databases are opened
read-only and the output holds counts only: no message text, session IDs or paths.

- A request without a temperature runs at the server's default. SGLang 1.0.1 takes it from the model's
  generation_config.json, which is 1.0 for Qwen3.8-27B (--server-temperature).
- toolChoice "required" makes SGLang constrain the output with a grammar.
- Some providers count cached tokens inside `input` and some beside it. The context length is therefore a
  lower bound: the larger of the two counts.
- The requests-in-flight shares use the recorded latencies, mostly of hosted models. They would differ on a
  local GPU.
- Auxiliary calls that AX Code does not log (classification, council, fixed-context queries) are missing.
- Requests through vendor CLIs (codex, grok, ...) are left out: those tools choose their own settings.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import statistics
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ax-engine-sglang"))
from ax_engine_sglang.policy import RoundFeatures, use_tree  # noqa: E402

CONTEXT_LIMITS = (8192, 16384, 65536)
PERCENTILES = (10, 50, 90, 95)


def databases(folder):
    return [*sorted(folder.glob("ax-code*.db")), *sorted((folder / "backups").glob("ax-code*.bak"))]


def read_events(paths):
    """{event id: (session, sequence, type, data)}. The backups repeat events, so the ID removes duplicates."""
    events = {}
    for path in paths:
        # A backup has no write-ahead log. Without `immutable` SQLite would try to create one beside it.
        uri = path.resolve().as_uri() + "?mode=ro" + ("&immutable=1" if path.suffix == ".bak" else "")
        connection = sqlite3.connect(uri, uri=True)
        try:
            if not connection.execute("select 1 from sqlite_master where name='event_log'").fetchone():
                continue
            for key, session, sequence, created, kind, data in connection.execute(
                    "select id, session_id, sequence, time_created, event_type, event_data from event_log "
                    "where event_type in ('llm.request', 'llm.response')"):
                events.setdefault(key, (session, sequence, created, kind, json.loads(data)))
        finally:
            connection.close()
    return events


def pair_requests(events):
    """One row per request, with the response of the same message and step when there is one."""
    sessions = defaultdict(list)
    for session, sequence, created, kind, data in events.values():
        sessions[session].append((sequence, created, kind, data))
    rows = []
    for session, items in sessions.items():
        pending = {}
        for _, created, kind, data in sorted(items, key=lambda item: item[0]):
            key = data.get("messageID"), data.get("stepIndex")
            if kind == "llm.request":
                row = {"session": session, "created": created, "model": data["model"],
                       "temperature": data.get("temperature"), "top_k": data.get("topK"),
                       "tool_choice": data.get("toolChoice"), "output": None}
                rows.append(row)
                pending[key] = row
            elif (row := pending.pop(key, None)) is not None:
                tokens = data["tokens"]
                cached = (tokens.get("cache") or {}).get("read", 0)
                row.update(output=tokens["output"] + (tokens.get("reasoning") or 0), input=tokens["input"],
                           cached=cached, context=max(tokens["input"], cached),
                           start=created - data["latencyMs"], end=created)
    return rows


def features(row, server_temperature):
    temperature = server_temperature if row["temperature"] is None else row["temperature"]
    return RoundFeatures(requests=1, grammar=row["tool_choice"] == "required",
                         greedy=temperature == 0 or row["top_k"] == 1)


def label(row):
    if row["tool_choice"] == "required":
        return "grammar (toolChoice required)"
    return "temperature not sent" if row["temperature"] is None else f"temperature {row['temperature']:g}"


def in_flight_shares(rows):
    """Share of the active time with n requests in flight."""
    edges = sorted([(row["start"], 1) for row in rows] + [(row["end"], -1) for row in rows])
    time, count, last = Counter(), 0, None
    for at, step in edges:
        if count:
            time[count] += at - last
        count, last = count + step, at
    total = sum(time.values())
    return {str(n): value / total for n, value in sorted(time.items())} if total else {}


def percentiles(values):
    if len(values) < 2:
        return {}
    cuts = statistics.quantiles(values, n=100)
    return {f"p{p}": round(cuts[p - 1]) for p in PERCENTILES}


def summarize(rows, server_temperature=1.0):
    kept = [row for row in rows if "-cli/" not in row["model"]]
    answered = [row for row in kept if row["output"] is not None]
    output = sum(row["output"] for row in answered)
    groups = {}
    for row in kept:
        group = groups.setdefault(label(row), {"requests": 0, "output_tokens": 0})
        group["requests"] += 1
        group["output_tokens"] += row["output"] or 0
    for group in groups.values():
        group["request_share"] = group["requests"] / len(kept)
        group["output_share"] = group["output_tokens"] / output if output else None
    eligible = {}
    for name, sampling in (("default", False), ("AX_TREE_SAMPLING=1", True)):
        config = SimpleNamespace(tree=True, tree_sampling=sampling, tree_max_context=0)
        count = sum(use_tree(config, features(row, server_temperature)) for row in kept)
        eligible[name] = {"requests": count, "share": count / len(kept) if kept else None}
    contexts = [row["context"] for row in answered if row["context"]]
    prompt = sum(row["input"] + row["cached"] for row in answered)
    day = lambda value: datetime.fromtimestamp(value / 1000, timezone.utc).date().isoformat()  # noqa: E731
    return {
        "requests": len(kept), "excluded_cli_requests": len(rows) - len(kept),
        "sessions": len({row["session"] for row in kept}), "with_response": len(answered),
        "first_day": day(min(row["created"] for row in kept)) if kept else None,
        "last_day": day(max(row["created"] for row in kept)) if kept else None,
        "groups": dict(sorted(groups.items(), key=lambda item: -item[1]["requests"])),
        "tree_eligible_alone": eligible,
        "in_flight_time_share": in_flight_shares(answered),
        "context_tokens_lower_bound": {**percentiles(contexts), **{
            f"above_{limit}": sum(value > limit for value in contexts) / len(contexts)
            for limit in CONTEXT_LIMITS if contexts}},
        "output_tokens": percentiles([row["output"] for row in answered]),
        "cached_prompt_share": sum(row["cached"] for row in answered) / prompt if prompt else None,
    }


def show(report):
    print(f"{report['requests']} requests in {report['sessions']} sessions, {report['first_day']} to "
          f"{report['last_day']}; {report['with_response']} with a response; "
          f"{report['excluded_cli_requests']} vendor-CLI requests left out\n")
    print("| Setting sent | Requests | Share | Share of output tokens |\n|---|---:|---:|---:|")
    for name, group in report["groups"].items():
        share = group["output_share"]
        print(f"| {name} | {group['requests']:,} | {group['request_share']:.1%} | "
              f"{'-' if share is None else f'{share:.1%}'} |")
    print("\nTree-eligible when alone in the batch:")
    for name, group in report["tree_eligible_alone"].items():
        print(f"  {name}: {group['requests']:,} ({group['share']:.1%})")
    percent = lambda values: ", ".join(  # noqa: E731
        f"{key} {value:.1%}" if isinstance(value, float) else f"{key} {value:,}" for key, value in values.items())
    print("Active time by requests in flight:", percent(report["in_flight_time_share"]))
    print("Context tokens (lower bound):", percent(report["context_tokens_lower_bound"]))
    print("Output tokens:", percent(report["output_tokens"]))
    if report["cached_prompt_share"] is not None:
        print(f"Prompt tokens read from cache: {report['cached_prompt_share']:.1%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("~/.local/share/ax-code"), help="AX Code data directory")
    parser.add_argument("--server-temperature", type=float, default=1.0,
                        help="temperature the server applies when the request sends none")
    parser.add_argument("--json", type=Path, help="also write the summary to this file")
    args = parser.parse_args()
    paths = databases(args.data.expanduser())
    if not paths:
        parser.error(f"no ax-code*.db under {args.data}")
    rows = pair_requests(read_events(paths))
    if not any("-cli/" not in row["model"] for row in rows):
        parser.error("the event log holds no API model requests")
    report = summarize(rows, args.server_temperature)
    show(report)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
