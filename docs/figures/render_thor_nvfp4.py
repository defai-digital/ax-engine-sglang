"""Render the paired Thor runs. Each chart uses one model, host and HTTP protocol."""
import json
from pathlib import Path

from chart_style import bar_chart


OUT = Path(__file__).resolve().parent
DATA = OUT.parent / "reports" / "data" / "2026-12-17-thor-nvfp4"


def throughput(runs, clients, backend):
    """Pool tokens and elapsed time from both starts of the selected configuration."""
    selected = [(run, p) for run in runs.values() if run["draft_attention"] == backend
                for p in run["passes"] if p["c"] == clients]
    if len(selected) != 2 or len({run["prompt_ids_sha256"] for run in runs.values()}) != 1:
        raise ValueError("expected two matched starts per configuration")
    tokens = sum(run["requests_per_pass"] * run["output_tokens_per_request"] for run, _ in selected)
    return tokens / sum(p["seconds"] for _, p in selected)


def tile_gains(measurements, slots):
    clients = (1, slots // 2, slots)
    rates = []
    for width in (4, 8):
        summary = measurements["summary"][f"{slots}w{width}"]
        row = []
        for count in clients:
            cell = summary[f"c{count}"]
            if cell["pairs"] != 4 or min(cell["per_pair_rate_gain_pct"]) <= 0:
                raise ValueError("expected four faster paired runs at every client count")
            row.append(100 * (cell["on"] / cell["off"] - 1))
        rates.append(row)
    return dict(title=f"{slots} running slots", values=rates,
                categories=["1 client", f"{slots // 2} clients", f"{slots} clients"])


def main():
    qwen4 = json.loads((DATA / "qwen4.json").read_text())
    backends = ("flashinfer", "triton")
    widths = (4, 6, 8)
    bar_chart(
        OUT / "jetson-thor-nvfp4-dflash2.svg",
        title="Jetson Thor · Qwen4-35B-A3B NVFP4 · DFlash2",
        subtitle="24 held-out prompts · 128 greedy tokens each · two starts per backend and width · four slots",
        series=[("FlashInfer draft attention", "#a34108"), ("Triton draft attention", "#0b5d36")],
        panels=[
            dict(title=title, categories=[f"Width {w}" for w in widths],
                 values=[[throughput(qwen4[f"draft_attention_{w}_old"], c, backend)
                          for w in widths] for backend in backends])
            for c, title in ((1, "1 client"), (4, "4 concurrent clients"))
        ],
        xlabel="Streaming output tokens per second · same scale in both panels",
        note="Both runs use FlashInfer target attention and the full draft vocabulary. At four clients, greedy outputs can differ.",
        description="On df-thor-01, Triton draft attention led at all three widths. "
                    "Width eight led at one client and width six led at four.",
        fmt=lambda v: f"{v:.2f}", legend_columns=2,
    )

    tiles = json.loads((DATA / "thor-tiles-http.json").read_text())["qwen4_tile"]
    bar_chart(
        OUT / "jetson-thor-nvfp4-bf16.svg",
        title="Qwen4-35B-A3B · Smaller BF16 tiles on Jetson Thor",
        subtitle="Deterministic DFlash2 · 24 prompts × 128 greedy tokens · four paired restarts per setting at 11b0ccb",
        series=[("Draft width 4", "#2455a4"), ("Draft width 8", "#0b5d36")],
        panels=[tile_gains(tiles, slots) for slots in (4, 8)],
        xlabel="Streaming throughput gain over the original tiles at the same width",
        note="The NVFP4 target and weights stayed fixed. All 1,152 paired streams matched on output IDs and verification counts.",
        description="Smaller BF16 tiles raised throughput most at one client. The gain narrowed with more clients at both widths.",
        fmt=lambda v: f"+{v:.2f}%", tick_suffix="%", legend_columns=2, headroom=0.22,
    )

    tendem = json.loads((DATA / "tendem.json").read_text())
    cases = [("four", 1), ("four", 2), ("four", 4), ("eight", 4), ("eight", 8)]
    rates = [[throughput(tendem[f"launcher_{slots}"], c, backend) for slots, c in cases]
             for backend in backends]
    bar_chart(
        OUT / "jetson-thor-nvfp4-tendem.svg",
        title="Jetson Thor · Qwen3.8-27B NVFP4 · Tendem DFlash2 NVFP4",
        subtitle="72 prompts × 128 greedy tokens · 4,096 KV positions per slot · two starts per configuration and slot count",
        series=[("Minimal AX launch", "#a34108"), ("Thor throughput launcher", "#0b5d36")],
        panels=[dict(title="Concurrent clients / running slots", values=rates,
                     categories=[f"{c} / {4 if slots == 'four' else 8}" for slots, c in cases],
                     suffix=[[""] * len(cases), [f"{(b / a - 1) * 100:+.1f}%" for a, b in zip(*rates)]])],
        xlabel="Streaming output tokens per second",
        note="The launcher changes attention, replay and tree batching. Most outputs differed between configurations.",
        description="On df-thor-02, the throughput launcher improved eight-client throughput by 74.4% "
                    "relative to the minimal paired launch. Gains include all configuration changes.",
        fmt=lambda v: f"{v:.2f}", legend_columns=2, headroom=0.19,
    )


if __name__ == "__main__":
    main()
