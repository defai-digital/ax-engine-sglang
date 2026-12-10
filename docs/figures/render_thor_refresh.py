"""Render the current Thor Tendem chart from the matched two-host receipts."""
import json
from pathlib import Path

from chart_style import bar_chart, versioned


OUT = Path(__file__).resolve().parent
DATA = OUT.parent / "reports" / "data" / "2026-12-10-thor-v1-refresh" / "measurements.json"


def main():
    data = json.loads(DATA.read_text())
    versions = data["runtime"]["versions"]
    stock = versioned("SGLang", versions["sglang"])
    ax = versioned("AX Engine", versions["ax-engine-sglang"])
    routes = [
        ("stock-bf16", f"{stock} · BF16", "#e36a12"),
        ("stock-nvfp4", f"{stock} · NVFP4", "#a34108"),
        ("ax-bf16", f"{ax} · BF16", "#37b67c"),
        ("ax-nvfp4", f"{ax} · NVFP4", "#0b5d36"),
    ]
    values = [data["lanes"][key]["mean_output_tok_s_per_host"] for key, _, _ in routes]
    bar_chart(
        OUT / "jetson-thor-tendem-v1-throughput.svg",
        title="Jetson Thor · Qwen3.8-27B NVFP4 · Tendem DFlash2",
        subtitle="Two-host mean · 24 matched prompts · 128 greedy tokens per request",
        series=[(label, color) for _, label, color in routes],
        panels=[
            {"title": title, "categories": ["All prompts"],
             "values": [[rates[str(clients)] if rates else None] for rates in values],
             "missing": "no matched result"}
            for clients, title in ((1, "1 concurrent client"), (4, "4 concurrent clients"))
        ],
        xlabel="Mean end-to-end output tokens per second per host · same scale in both panels",
        note="AX Engine is built from source. Precision labels refer to the drafter, not the common target.",
        description=f"Mean throughput per Jetson Thor at one and four clients for {stock} and {ax}, "
                    "with the BF16 and NVFP4 Tendem drafters. Missing results are not zero throughput.",
        fmt=lambda v: f"{v:.2f}", legend_columns=2,
    )


if __name__ == "__main__":
    main()
