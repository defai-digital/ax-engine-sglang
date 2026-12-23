"""Summarize the raw closed-loop runs of AX Engine 1.1.0 and stock SGLang 1.0.1 into throughput.json.

    python docs/reports/data/2026-12-23-sglang-1-0-1/summarize.py results/sglang_1_0_1_port/raw

A raw file is a list of request orders: {"seed", "wall", "rows": [{"index", "output_ids", "rounds", "s"}]}.
Throughput is output tokens over wall time. The gain of an AX lane is the ratio of mean request times over the
prompts both lanes served, which is the throughput ratio of a closed loop, with a 95% interval from resampling prompts.
"""
import json
import random
import sys
from pathlib import Path
from statistics import mean, quantiles

HERE = Path(__file__).resolve().parent
GPUS = {   # key: (label, folder, grouped clients, {lane: (grouped file, one-client file)})
    "b200": ("B200", "b200-stock", 8), "h200": ("H200", "h200", 8), "rtx-pro-6000": ("RTX PRO 6000", "rtx-pro-6000-parity", 8),
    "rtx-5090": ("RTX 5090", "rtx-5090", 2), "jetson-thor": ("Jetson Thor", "jetson-thor", 8),
}
STOCK = {"stock-ar": "ar", "stock-dflash2-b8": "dflash2-b8", "stock-dflash2-b16": "dflash2-b16", "stock-dflash2-b8-delay1": "dflash2-b8-delay1",
         "stock-tendem-nvfp4-b8": "tendem-nvfp4-b8", "stock-tendem-bf16-b8": "tendem-bf16-b8", "stock-tendem-b8": "tendem-b8"}
LANES = [("ax-dflash2", ("seeds-new-dflash2-r1", "speed-ax-dflash2")), ("ax-tendem", ("seeds-new-tendem-r1", "speed-ax-tendem"))]
LANES += [(lane, (f"seeds-stock-{name}", f"speed-stock-{name}")) for lane, name in STOCK.items()]


def load(folder, names):
    return next((json.loads(p.read_text()) for n in names if (p := folder / f"{n}.json").exists()), None)


def lane(runs):
    rows = [r for run in runs for r in run["rows"]]
    tokens = [sum(len(r["output_ids"]) for r in run["rows"]) for run in runs]
    seconds, rounds = sorted(r["s"] for r in rows), sum(r["rounds"] for r in rows)
    cut = quantiles(seconds, n=20, method="inclusive")
    return {"tok_s": round(sum(tokens) / sum(run["wall"] for run in runs), 2), "orders": [round(t / run["wall"], 1) for t, run in zip(tokens, runs)],
            "requests": len(rows), "tokens_per_request": len(rows[0]["output_ids"]), "request_s_p50": round(cut[9], 3), "request_s_p95": round(cut[18], 3),
            "tokens_per_round": round(sum(tokens) / rounds, 3) if rounds else None}


def times(runs):
    out = {}
    for run in runs:
        for r in run["rows"]:
            out.setdefault(r["index"], []).append(r["s"])
    return {i: mean(v) for i, v in out.items()}


def gain(ax, stock, draws=4000):
    a, b = times(ax), times(stock)
    keys = sorted(set(a) & set(b)); rng = random.Random(0)
    ratio = lambda ks: (sum(b[k] for k in ks) / sum(a[k] for k in ks) - 1) * 100
    boot = sorted(ratio(rng.choices(keys, k=len(keys))) for _ in range(draws))
    return {"percent": round(ratio(keys), 1), "low": round(boot[int(draws * .025)], 1), "high": round(boot[int(draws * .975)], 1), "prompts": len(keys)}


def main(raw):
    result = {}
    for key, (label, folder, clients) in GPUS.items():
        folder = Path(raw) / folder / "out"
        entry = {"label": label, "clients": clients, "tendem_clients": 4 if key == "rtx-5090" else clients, "lanes": {}, "gains": {}}
        runs = {}
        for name, files in LANES:
            grouped, one = load(folder, files), load(folder, [f.replace("seeds-", "c1-").replace("speed-", "speed-c1-") for f in files])
            if grouped or one:
                runs[name] = (grouped, one)
                entry["lanes"][name] = {"grouped": lane(grouped) if grouped else None, "one": lane(one) if one else None}
        for family in ("dflash2", "tendem"):
            for name in runs:
                if f"ax-{family}" in runs and name.startswith(f"stock-{family}"):
                    entry["gains"][f"ax-{family} / {name}"] = {k: gain(runs[f"ax-{family}"][i], runs[name][i]) for i, k in enumerate(("grouped", "one"))
                                                                if runs[f"ax-{family}"][i] and runs[name][i]}
        if entry["lanes"]:
            result[key] = entry
    (HERE / "throughput.json").write_text(json.dumps(result, indent=1) + "\n")
    for key, e in result.items():
        print(f"\n{e['label']} (1 and {e['clients']} clients)")
        for n, v in e["lanes"].items():
            g, o = v["grouped"], v["one"]
            print(f"  {n:26s} C1 {o['tok_s'] if o else '-':>8} C{e['clients']} {g['tok_s'] if g else '-':>8} {g['orders'] if g else ''} t/round {o and o['tokens_per_round']} {g and g['tokens_per_round']} p50/p95 {g and g['request_s_p50']}/{g and g['request_s_p95']}")
        for n, v in e["gains"].items():
            print(f"  {n}: " + "  ".join(f"{k} {x['percent']:+.1f}% [{x['low']:+.1f}, {x['high']:+.1f}]" for k, x in v.items()))


if __name__ == "__main__":
    main(sys.argv[1])
