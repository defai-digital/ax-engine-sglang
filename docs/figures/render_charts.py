"""Render the README benchmark charts in one style.

    python docs/figures/render_charts.py          # needs matplotlib

Numbers come from the README tables and linked reports. Update the matching figure and table
together. In cross-engine charts, list the stock series before the AX series. Each engine has
a light color, a standard color, and a dark color:
stock SGLang is orange, TensorRT is grey, vLLM is blue, and AX Engine is green.
The standard green matches the README banner.
"""
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import median

from chart_style import AXIS, BACKGROUND, GRID, INK, MUTED, WIDTH, bar_chart, percent, plt, save_chart, versioned

OUT = Path(__file__).resolve().parent
THOR_HC = OUT.parent / "reports" / "data" / "2026-12-06-qwen4-thor-hc"
THOR_SGLANG_V1 = OUT.parent / "reports" / "data" / "2026-12-10-sglang-v1-thor"
THOR_MINIMAX_W8A16 = OUT.parent / "reports" / "data" / "2026-12-10-minimax-thor-w8a16" / "throughput.json"
THOR_QWEN4_ENGINES = OUT.parent / "reports" / "data" / "2026-12-06-qwen4-thor-engines"
QWEN4_DETERMINISTIC = OUT.parent / "reports" / "data" / "2026-12-06-qwen4-sm120-deterministic"
QWEN4_DATACENTER = OUT.parent / "reports" / "data" / "2026-12-06-qwen4-b200-h200-v083"
SGLANG_1_0_1 = OUT.parent / "reports" / "data" / "2026-12-23-sglang-1-0-1" / "throughput.json"
QWEN4_B200_MTP3 = OUT.parent / "reports" / "data" / "2026-12-10-qwen4-b200-mtp3" / "throughput.json"

SGLANG_LIGHT = "#eea36c"   # stock SGLang AR
SGLANG = "#e36a12"         # stock SGLang speculative route
SGLANG_DARK = "#a34108"    # a second stock SGLang speculative route
VLLM_LIGHT = "#89b1e9"     # stock vLLM AR
VLLM = "#3b7ddb"           # stock vLLM speculative route
VLLM_DARK = "#1a4e9a"      # a second stock vLLM speculative route
EDGE_LIGHT = "#c5cad3"     # TensorRT AR
EDGE = "#8b939e"           # TensorRT speculative route
EDGE_DARK = "#3e4650"      # TensorRT tree
# A fourth TensorRT route sits between the standard and dark greys.
EDGE_MID = "#646c76"
AX_LIGHT = "#91d7b7"
AX = "#37b67c"             # standard green, the README banner mark
AX_DARK = "#0b5d36"
# A fourth AX route sits between the standard and dark greens.
AX_MID = "#1f8a56"
WORKLOADS = ["Code", "Math", "Chat"]


def split(*cells):
    """'a / b / c' strings to per-workload floats; None for a lane that has no result yet."""
    return [[None] * 3 if cell is None else [float(x.replace(",", "")) for x in cell.split(" / ")] for cell in cells]


def against(values, ref=1):
    """Bar-label suffixes: each series' change against series `ref` (stock vLLM), none on `ref` itself."""
    return [[None if s == ref or v is None else percent((v / values[ref][c] - 1) * 100, 1)
             for c, v in enumerate(row)] for s, row in enumerate(values)]


def vs_vllm(panel):
    return {**panel, "suffix": against(panel["values"])}


def tendem_throughput():
    path = OUT / "rtx-pro-6000-tendem-throughput.svg"
    bar_chart(
        path,
        title="RTX PRO 6000 · Qwen3.8-27B NVFP4 · Tendem DFlash2",
        subtitle="128 greedy output tokens per request · 24 prompts · two server launches per route",
        series=[("Stock SGLang", SGLANG), ("Stock TensorRT-LLM", EDGE), ("Stock vLLM", VLLM),
                ("AX BF16 drafter", AX), ("AX NVFP4 drafter", AX_DARK)],
        panels=[
            {"title": "1 concurrent client", "categories": ["All workloads"],
             "values": [[39.90], [26.20], [46.51], [47.84], [50.45]]},
            {"title": "4 concurrent clients", "categories": ["All workloads"],
             "values": [[90.27], [90.86], [106.49], [122.53], [127.68]]},
        ],
        xlabel="End-to-end output tokens per second · same scale in both panels",
        note="All stock engines use the BF16 drafter. Each pass interleaves code, math and chat.",
        fmt=lambda v: f"{v:.2f}", legend_columns=5,
        description="Pooled Tendem DFlash2 throughput for two launches per row. With the BF16 drafter, "
                    "AX leads vLLM at four clients in both launches. The one-client winner changes by launch.",
    )


def thor_host_mean(values):
    rates = [Decimal(str(value)) for value in values]
    return float((sum(rates) / len(rates)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def thor_tendem_throughput():
    path = OUT / "jetson-thor-tendem-throughput.svg"
    host_rates = [
        [[38.12, 94.63], [38.36, 111.47], [41.15, 120.84], [36.65, 96.66], [52.06, 140.2], [61.5, 148.3]],
        [[38.68, 95.47], [38.25, 112.25], [40.22, 114.56], [36.3, 98.71], [52.45, 139.65], [62.06, 149.43]],
    ]
    bar_chart(
        path,
        title="Jetson Thor · Qwen3.8-27B NVFP4 · Tendem DFlash2",
        subtitle="128 greedy output tokens per request · 24 prompts · two timed passes per host and client count",
        series=[("Stock SGLang", SGLANG), ("Edge-LLM BF16", EDGE), ("Edge-LLM NVFP4", EDGE_DARK),
                ("Stock vLLM", VLLM), ("AX BF16 drafter", AX), ("AX NVFP4 drafter", AX_DARK)],
        panels=[
            {"title": host, "categories": ["1 client", "4 clients"], "values": values, "missing": "unmeasured"}
            for host, values in zip(("Thor-01", "Thor-02"), host_rates, strict=True)
        ],
        xlabel="End-to-end output tokens per second · same scale in both panels",
        note="Each pass interleaves code, math, and chat. Precision labels refer to the drafter.",
        fmt=lambda v: f"{v:.2f}", legend_columns=3,
        description="Tendem DFlash2 throughputs at one and four concurrent clients on two Jetson Thor hosts.",
    )
    means = [[thor_host_mean(pair) for pair in zip(*rows, strict=True)]
             for rows in zip(*host_rates, strict=True)]
    bar_chart(
        OUT / "jetson-thor-tendem-mean-throughput.svg",
        title="Jetson Thor · Qwen3.8-27B NVFP4 · Tendem DFlash2",
        subtitle="Two-host mean · 24 matched prompts · 128 greedy output tokens per request",
        series=[("Stock SGLang 0.5.23 · BF16", SGLANG),
                ("TensorRT Edge-LLM 0.12.0 · BF16", EDGE),
                ("TensorRT Edge-LLM 0.12.0 · NVFP4", EDGE_DARK),
                ("Stock vLLM 0.34.0 · BF16", VLLM),
                ("ax-engine-sglang 0.7.0 · BF16", AX),
                ("ax-engine-sglang 0.7.0 · NVFP4", AX_DARK)],
        panels=[{"title": title, "categories": ["All prompts"], "values": [[rate[i]] for rate in means]}
                for i, title in enumerate(("1 concurrent client", "4 concurrent clients"))],
        xlabel="Mean end-to-end output tokens per second per host · same scale in both panels",
        note="Equal weight per host. Precision labels refer to the drafter.",
        fmt=lambda v: f"{v:.2f}", legend_columns=3,
        description="Mean Tendem DFlash2 throughput per Jetson Thor for each engine and drafter tested on both hosts.",
    )


def thor_sglang_v1_throughput():
    data = json.loads((THOR_SGLANG_V1 / "throughput.json").read_text())
    versions = data["runtime"]["versions"]
    stock = versioned("SGLang", versions["sglang"])
    ax_engine = versioned("AX Engine", versions["ax-engine-sglang"])
    routes = [
        ("ar", f"{stock} · AR", SGLANG_LIGHT),
        ("stock8", f"{stock} · DFlash2 block 8", SGLANG),
        ("stock16", f"{stock} · DFlash2 block 16", SGLANG_DARK),
        ("replay8", f"{ax_engine} · replay block 8", AX),
        ("tree32", f"{ax_engine} · tree32 block 16", AX_DARK),
    ]
    clients = data["clients"]

    def panel(group):
        return {
            "title": f"{group[0]}–{group[-1]} concurrent clients",
            "categories": [f"C{n}" for n in group],
            "values": [[data["lanes"][route][str(n)]["pooled_output_tokens_per_second"]
                        for n in group] for route, _, _ in routes],
        }

    replay_gain, tree_gain = (
        percent((data["lanes"][route]["8"]["pooled_output_tokens_per_second"] /
                 data["lanes"]["stock8"]["8"]["pooled_output_tokens_per_second"] - 1) * 100, 1)
        for route in ("replay8", "tree32")
    )
    bar_chart(
        OUT / "jetson-thor-sglang-v1-throughput.svg",
        title=f"Jetson Thor · {stock} vs. {ax_engine}",
        subtitle="Qwen3.8-27B NVFP4 · 128 greedy output tokens per request · two timed passes per client count",
        series=[(label, color) for _, label, color in routes],
        panels=[panel(clients[:2]), panel(clients[2:])],
        xlabel="End-to-end output tokens per second · same scale in both panels",
        fmt=lambda value: f"{value:.2f}", legend_columns=3,
        note=f"At C8 vs. fastest stock: AX replay {replay_gain}, AX Tree {tree_gain}.",
        description=f"Throughput of {stock} and {ax_engine} at one, two, four and eight clients on one Jetson Thor. "
                    "At eight clients, stock DFlash2 block 8 reaches 114.76 tokens/s, AX replay 139.96 and AX Tree 150.51.",
    )


def thor_minimax_m27_throughput():
    # See results/minimax_thor_speed/REPORT.md. These are whole-replica rates,
    # not averages of independent Thor measurements.
    routes = [
        ("SGLang v1.0.0 · tuned stock AR", SGLANG, 17.46, 42.72),
        ("vLLM v0.34.0 · stock decode graph", VLLM, 17.01, 38.67),
        ("AX Engine v1.0.0 · one-step EAGLE3", AX, 18.92, 27.92),
        ("AX Engine v1.0.0 · one step + PP slot", AX_DARK, 18.69, 32.77),
    ]
    bar_chart(
        OUT / "dual-thor-minimax-m27-nvfp4.svg",
        title="Two Jetson Thor hosts · MiniMax M2.7 NVFP4",
        subtitle="One PP2 replica over 10GbE QSFP · 64 greedy output tokens per request",
        series=[(label, color) for label, color, _, _ in routes],
        panels=[
            {"title": label, "categories": ["All prompts"], "values": [[row[index]] for row in routes]}
            for label, index in (("1 concurrent client", 2), ("4 concurrent clients", 3))
        ],
        xlabel="End-to-end output tokens per second · same scale in both panels",
        fmt=lambda value: f"{value:.2f}", legend_columns=2,
        note="Selected measured configurations. AX EAGLE3 improves C1 but trails tuned stock at C4.",
        description="MiniMax M2.7 NVFP4 throughput on two Thor hosts. AX one-step EAGLE3 reaches "
                    "18.92 tokens/s at one client. At four clients, its extra-slot variant reaches "
                    "32.77 tokens/s, below stock SGLang at 42.72 and stock vLLM at 38.67.",
    )


def thor_minimax_m27_w8a16_throughput():
    data = json.loads(THOR_MINIMAX_W8A16.read_text())
    versions = data["runtime"]["versions"]
    stock = versioned("Stock SGLang", versions["sglang"])
    ax = versioned("AX Engine", versions["ax-engine-sglang"])
    clients = data["clients"]
    values = [[data["lanes"][lane][str(n)]["pooled_output_tok_s"] for n in clients]
              for lane in ("stock", "ax_w8a16")]
    bar_chart(
        OUT / "dual-thor-minimax-m27-w8a16.svg",
        title="Two Jetson Thor hosts · MiniMax M2.7 NVFP4",
        subtitle="One PP2 replica over the same 10GbE QSFP link · 64 greedy output tokens per request",
        series=[(f"{stock} · BF16 attention", SGLANG), (f"{ax} · W8A16 attention (source)", AX)],
        panels=[{"title": "Autoregressive serving", "categories": [f"C{n}" for n in clients],
                 "values": values, "suffix": against(values, ref=0)}],
        xlabel="End-to-end output tokens per second for the replica",
        fmt=lambda value: f"{value:.2f}", legend_columns=2,
        note="Opt-in W8A16 uses INT8 weights for small-row projections. NVFP4 experts and BF16 KV stay unchanged.",
        description=f"Matched MiniMax M2.7 throughput with {stock} and {ax}. "
                    "The AX run uses the optional mixed-precision attention projection route.",
    )


def thor_qwen4_hc(receipts):
    clients = ("1", "2", "4")
    categories = ["1 client", "2 clients", "4 clients"]
    series = [("AX native HC", AX_LIGHT), ("AX non-atomic HC", AX_DARK)]
    routes = ("reference", "candidate")
    records = {label: json.loads(receipt.read_text()) for label, receipt in receipts.items()}
    hosts = {label: record["by_clients"] for label, record in records.items()}
    totals = {data[c][route]["repeat_total"] for data in hosts.values() for c in clients for route in routes}
    if len(totals) != 1:
        raise ValueError("inconsistent Thor repeat workloads")
    total = totals.pop()

    def panels(metric):
        return [
            {"title": label, "categories": categories,
             "values": [[data[c][route][metric] for c in clients] for route in routes]}
            for label, data in hosts.items()
        ]

    bar_chart(
        OUT / "jetson-thor-qwen4-hc-throughput.svg",
        title="Jetson Thor · Qwen4-35B-A3B NVFP4 · DFlash2",
        subtitle="Matched AX launches · width four · 128 greedy output tokens per request",
        series=series, panels=panels("output_tok_s"),
        xlabel="End-to-end output tokens per second · same scale in both panels",
        note="Two timed passes per setting. Only the target HC mixer changed.",
        fmt=lambda value: f"{value:.1f}", legend_columns=2,
        description="Measured native and non-atomic hyperconnection throughput at one, two and four clients on each Thor.",
    )
    bar_chart(
        OUT / "jetson-thor-qwen4-hc-repeatability.svg",
        title="Jetson Thor · Qwen4-35B-A3B · output repeatability",
        subtitle="Exact match across two passes through the same server · higher is better",
        series=series, panels=panels("same_output"), xmax=total, xticks=range(0, total + 1, max(1, total // 4)),
        xlabel=f"Matching 128-token output sequences (out of {total})",
        note="Within a launch only. This does not compare output with AR or certify repeatability after restart.",
        fmt=lambda value: f"{value}/{total}", legend_columns=2,
        description="Number of exact output matches across two passes of each client count, by launch and host.",
    )
    first, second = records.values()
    config = first["matched_configuration"]
    if (config != second["matched_configuration"] or
            first["study"]["prompt_sha256"] != second["study"]["prompt_sha256"]):
        raise ValueError("cannot average Qwen4 Thor results with different configurations or prompts")
    means = [[thor_host_mean(data[c][route]["output_tok_s"] for data in hosts.values())
              for c in clients] for route in routes]
    bar_chart(
        OUT / "jetson-thor-qwen4-hc-mean-throughput.svg",
        title="Jetson Thor · Qwen4-35B-A3B NVFP4 · AX DFlash2 block 4",
        subtitle=f"Two-host mean · SGLang {config['version']} · 128 greedy output tokens per request",
        series=series, panels=[{"categories": categories, "values": means}],
        xlabel="Mean end-to-end output tokens per second per host",
        note="Equal weight per host. Only the AX target HC mixer changed. No stock engines are averaged here.",
        fmt=lambda v: f"{v:.2f}", legend_columns=2,
        description="Mean native and non-atomic AX mixer throughput per Jetson Thor at one, two and four clients.",
    )


def thor_qwen4_hc_fixed(receipts):
    cases = ("run-ref5/batch-1", "run-ref5/batch-4", "run-ref-cutlass/batch-1", "run-ref-cutlass/batch-4")
    categories = ["AUTO · 4 rows", "AUTO · 16 rows", "CUTLASS · 4 rows", "CUTLASS · 16 rows"]
    routes = ("native_fused_mix_only", "eager_mix_only")
    panels = []
    for label, receipt in receipts.items():
        run = json.loads(receipt.read_text())
        if run["execution"] != "cuda_graph" or run["repeats_after_warmup"] != 128:
            raise ValueError("expected the 128-repeat fixed-input CUDA graph receipt")
        panels.append({"title": label, "categories": categories,
                       "values": [[run["results"][case]["routes"][route]["exact"] for case in cases]
                                  for route in routes]})
    bar_chart(
        OUT / "jetson-thor-qwen4-hc-fixed-replay.svg",
        title="Jetson Thor · Qwen4 hyperconnection replay",
        subtitle="Layer-zero attention mixer · fixed normalized inputs · CUDA graph replay",
        series=[("Native fused mix", AX_LIGHT), ("Separate PyTorch mix", AX_DARK)],
        panels=panels, xmax=128, xticks=(0, 32, 64, 96, 128),
        xlabel="Bit-exact mixer outputs (out of 128 replays) · same scale in both panels",
        note="Input labels describe the source trace, not the MoE backend in this mixer-only probe.",
        fmt=lambda value: f"{value}/128", legend_columns=2,
        description="Bit-exact replay counts relative to one within-route reference on each Thor. "
                    "The probe uses real checkpoint weights and frozen reconstructed residual input.",
    )


def thor_qwen4_rates(hc_receipts, engine_receipts):
    def read(root, name):
        return json.loads((root / f"{name}.json").read_text())

    data = {}
    for host in ("Thor-01", "Thor-02"):
        hc = read(hc_receipts, f"{host.lower()}-serving")["by_clients"]
        data[host] = {
            label: {c: v[key]["output_tok_s"] for c, v in hc.items()}
            for label, key in (("ax-native", "reference"), ("ax-stable", "candidate"))
        }
    sglang_ar = read(engine_receipts, "sglang-ar")["by_clients"]
    sglang = read(engine_receipts, "sglang")["by_clients"]
    vllm = read(engine_receipts, "vllm")["concurrency"]
    edge = read(engine_receipts, "edge")["by_clients"]
    data["Thor-01"]["sglang-ar"] = {c: v["output_tok_s"] for c, v in sglang_ar.items()}
    data["Thor-01"]["vllm"] = {c: v["median_tok_s"] for c, v in vllm.items()}
    data["Thor-02"]["sglang"] = {c: v["output_tok_s"] for c, v in sglang.items()}
    data["Thor-02"]["edge"] = {c: v["output_tok_s"] for c, v in edge.items()}
    return data


def thor_qwen4_engines(data):
    routes = {
        "sglang-ar": ("Stock SGLang · AR", SGLANG_LIGHT),
        "sglang": ("Stock SGLang · DFlash2 w4", SGLANG),
        "edge": ("TensorRT Edge-LLM · DFlash2 w8", EDGE),
        "vllm": ("Stock vLLM · MTP3", VLLM),
        "ax-native": ("AX · native HC", AX_LIGHT),
        "ax-stable": ("AX · non-atomic HC", AX_DARK),
    }
    clients = ("1", "2", "4")
    available = {route for host in data.values() for route in host}
    series = [item for route, item in routes.items() if route in available]
    panels = []
    for host in ("Thor-01", "Thor-02"):
        rows = data[host]
        order = [route for route in routes if route in rows]
        panels.append(dict(title=host, categories=["1 client", "2 clients", "4 clients"],
                           series=[routes[route] for route in order],
                           values=[[rows[route][c] for c in clients] for route in order]))
    bar_chart(
        OUT / "jetson-thor-qwen4-cross-engine.svg",
        title="Jetson Thor · Qwen4-35B-A3B NVFP4 · serving throughput",
        subtitle="24 matched prompts · 128 greedy output tokens per request · AX DFlash2 lanes",
        series=series, panels=panels,
        xlabel="End-to-end output tokens per second · same scale in both panels",
        note="Compare within each host. Stock engines use different decode or quantized kernel paths.",
        fmt=lambda value: f"{value:.1f}", legend_columns=3,
        description="Stock and AX inference throughput at one, two and four clients. "
                    "Each panel shows the engines measured on that host only.",
    )


def tendem_gpu_throughput(filename, gpu, grouped_clients, series, rates, *,
                          subtitle="128 greedy output tokens per request · 24 prompts · two timed passes per client count"):
    path = OUT / filename
    bar_chart(
        path,
        title=f"{gpu} · Qwen3.8-27B NVFP4 · Tendem DFlash2",
        subtitle=subtitle,
        series=series,
        panels=[
            {"title": "1 concurrent client", "categories": ["All workloads"],
             "values": [[value] for value in rates[0]]},
            {"title": f"{grouped_clients} concurrent clients", "categories": ["All workloads"],
             "values": [[value] for value in rates[1]]},
        ],
        xlabel="End-to-end output tokens per second · same scale in both panels",
        note="Precision labels refer to the drafter. Each pass interleaves code, math, and chat.",
        fmt=lambda value: f"{value:.2f}", legend_columns=len(series) if len(series) <= 5 else 3,
        description=f"Tendem DFlash2 throughput on one {gpu} at one and {grouped_clients} clients.",
    )


def tendem_additional_gpus():
    tendem_gpu_throughput(
        "b200-tendem-throughput.svg", "B200", 4,
        [("Stock SGLang", SGLANG), ("Stock TensorRT-LLM", EDGE), ("Stock vLLM", VLLM),
         ("AX BF16 drafter", AX), ("AX NVFP4 drafter", AX_DARK)],
        [[403.0, 324.53, 443.1, 605.74, 617.45], [1081.74, 649.66, 1204.44, 1493.64, 1551.86]],
    )
    tendem_gpu_throughput(
        "h200-tendem-throughput.svg", "H200", 4,
        [("Stock SGLang", SGLANG), ("Stock vLLM", VLLM), ("AX BF16 drafter", AX),
         ("AX NVFP4 drafter", AX_DARK)],
        [[282.13, 288.06, 341.55, 349.47], [655.37, 672.14, 797.04, 816.35]],
    )
    tendem_gpu_throughput(
        "h200-tendem-batched-trees.svg", "H200", 4,
        [("AX BF16 chains", AX_LIGHT), ("AX NVFP4 chains", AX_MID),
         ("AX BF16 batched trees", AX), ("AX NVFP4 batched trees", AX_DARK)],
        [[343.82, 351.00, 339.79, 350.51], [809.48, 800.71, 860.02, 873.92]],
        subtitle="Same-pod follow-up · 128 greedy output tokens per request · 24 prompts",
    )
    tendem_gpu_throughput(
        "rtx-5090-tendem-throughput.svg", "RTX 5090", 2,
        [("Stock SGLang", SGLANG), ("Stock vLLM", VLLM), ("AX BF16 drafter", AX),
         ("AX NVFP4 drafter", AX_DARK)],
        [[183.83, 170.05, 242.95, 246.99], [310.75, 263.48, 352.23, 382.51]],
    )


def qwen4_35b_dflash2_throughput():
    path = OUT / "rtx-pro-6000-qwen4-35b-throughput.svg"
    bar_chart(
        path,
        title="RTX PRO 6000 · Qwen4-35B-A3B NVFP4",
        subtitle="Initial width-eight DFlash2 baseline · eager prefill · 24 prompts · 128 output tokens · median of three passes",
        series=[("Stock SGLang DFlash2", SGLANG), ("Stock SGLang AR", SGLANG_LIGHT),
                ("Stock vLLM AR", VLLM_LIGHT), ("Stock vLLM MTP3", VLLM), ("AX DFlash2", AX)],
        panels=[
            {"title": "1 concurrent client", "categories": ["24 prompts"],
             "values": [[229.4], [158.5], [146.9], [216.8], [227.2]]},
            {"title": "8 concurrent clients", "categories": ["24 prompts"],
             "values": [[698.0], [839.5], [759.9], [916.8], [673.6]]},
        ],
        xlabel="End-to-end output tokens per second · same scale in both panels",
        legend_columns=3,
        note="Stock vLLM rejected the external DFlash2 draft. TensorRT-LLM 1.4.0rc5 failed to load the target.",
    )


def qwen4_35b_streaming_throughput():
    path = OUT / "rtx-pro-6000-qwen4-35b-streaming.svg"
    bar_chart(
        path,
        title="RTX PRO 6000 · Qwen4-35B-A3B NVFP4",
        subtitle="Width and prefill streaming follow-up · 24 prompts · 128 output tokens per request",
        series=[("Stock SGLang graphs, width 4", SGLANG), ("Stock vLLM MTP3", VLLM),
                ("AX upstream admission", AX_LIGHT), ("AX immediate admission", AX),
                ("AX prefill graphs, width 8", AX_MID), ("AX prefill graphs, width 4", AX_DARK)],
        panels=[
            {"title": "1 concurrent client", "categories": ["24 prompts"],
             "values": [[242.7], [215.8], [220.7], [227.3], [241.5], [242.4]]},
            {"title": "8 concurrent clients", "categories": ["24 prompts"],
             "values": [[981.5], [959.1], [699.3], [744.5], [825.3], [1001.4]]},
        ],
        xlabel="End-to-end output tokens per second · same scale in both panels",
        legend_columns=3,
        note="The SGLang and AX graph lanes use immediate admission and breakable prefill graphs.",
        description="Streaming throughput for AX and stock SGLang DFlash2 and stock vLLM MTP3. "
                    "Both width-four graph lanes lead vLLM at one and eight clients.",
    )


def qwen4_short_context():
    path = OUT / "rtx-pro-6000-qwen4-short-context.svg"
    bar_chart(
        path,
        title="RTX PRO 6000 · Qwen4-35B-A3B NVFP4",
        subtitle="1,792-token context limit · 24 prompts · 128 greedy output tokens per request",
        series=[("Stock SGLang DFlash2", SGLANG), ("Stock vLLM MTP3", VLLM), ("AX DFlash2, short QSA", AX)],
        panels=[
            {"title": "1 client", "categories": ["First launch", "Restart"],
             "values": [[230.5, 222.4], [214.8, 214.8], [238.2, 227.9]]},
            {"title": "8 clients", "categories": ["First launch", "Restart"],
             "values": [[873.1, 905.9], [931.5, 920.1], [911.3, 954.1]]},
        ],
        xlabel="End-to-end output tokens per second",
        legend_columns=3,
        note="TensorRT-LLM 1.4.0rc5 failed during model loading (qwen4_moe). Throughput was unavailable.",
        description="Median output tokens per second across two C1 or three C8 passes per launch. TensorRT-LLM failed before serving.",
    )


def qwen4_rtx_5090():
    path = OUT / "rtx-5090-qwen4-35b-throughput.svg"
    bar_chart(
        path,
        title="RTX 5090 · Qwen4-35B-A3B NVFP4",
        subtitle="Four request slots · 24 prompts · 128 greedy output tokens per request",
        series=[("Stock SGLang DFlash2", SGLANG), ("Stock vLLM MTP3", VLLM), ("AX DFlash2, short QSA", AX)],
        panels=[
            {"title": "1 client", "categories": ["First launch", "Restart"],
             "values": [[250.9, 240.0], [234.6, 236.6], [250.5, 237.2]]},
            {"title": "2 clients", "categories": ["First launch", "Restart"],
             "values": [[424.6, 389.3], [376.4, 384.3], [423.0, 414.9]]},
            {"title": "4 clients", "categories": ["First launch", "Restart"],
             "values": [[662.0, 634.2], [595.0, 604.7], [676.7, 661.5]]},
        ],
        xlabel="End-to-end output tokens per second",
        legend_columns=3,
        note="TensorRT-LLM 1.4.0rc5 failed during model loading (qwen4_moe).",
        description="Median of two passes per concurrency per launch on one 32 GB GeForce RTX 5090.",
    )


def qwen4_rtx_5090_launch_safeguards():
    categories = ["1 client", "2 clients", "4 clients"]
    bar_chart(
        OUT / "rtx-5090-qwen4-launch-safeguards.svg",
        title="RTX 5090 · Qwen4-35B-A3B NVFP4",
        subtitle="DFlash2 width 4 · four slots · 24 prompts per pass · 128 output tokens per request",
        series=[("Stock SGLang DFlash2", SGLANG), ("ax-engine-sglang", AX)],
        panels=[
            {"title": "First pair", "categories": categories, "values": [[244.2, 402.4, 675.3], [259.8, 421.1, 675.4]]},
            {"title": "Restart pair", "categories": categories, "values": [[256.5, 428.5, 672.1], [238.6, 390.0, 647.3]]},
        ],
        xlabel="End-to-end output tokens per second",
        legend_columns=2,
        note="Each bar is the median of two passes. The stock and AX servers were launched in ABBA order.",
        description="RTX 5090 Qwen4 throughput at one, two and four clients, with stock SGLang first and AX last in each pair.",
    )


def qwen4_rtx_5090_main_retest():
    categories = ["1 client", "2 clients", "4 clients"]
    bar_chart(
        OUT / "rtx-5090-qwen4-main-retest.svg",
        title="RTX 5090 · Qwen4-35B-A3B NVFP4",
        subtitle="Matched width-four DFlash2 · AX main 0a0e722 · 24 prompts × 128 output tokens per pass",
        series=[("Stock SGLang DFlash2", SGLANG), ("ax-engine-sglang", AX)],
        panels=[
            {"title": "First pair · Stock then AX", "categories": categories,
             "values": [[258.3, 424.7, 662.6], [257.1, 420.3, 674.5]]},
            {"title": "Restart pair · AX then Stock", "categories": categories,
             "values": [[257.1, 422.1, 673.8], [261.4, 424.2, 689.2]]},
        ],
        xlabel="End-to-end output tokens per second",
        legend_columns=2,
        note="Each bar is the median of two passes. AX led at four clients in both pairs.",
        description="Throughput on one RTX 5090 at one, two, and four concurrent requests. "
                    "Stock SGLang is shown first and AX last in each group. "
                    "AX reached 674.5 and 689.2 output tokens per second at four clients.",
    )


def qwen4_rtx_5090_optuna():
    bar_chart(
        OUT / "rtx-5090-qwen4-optuna.svg",
        title="RTX 5090 · Qwen4-35B-A3B NVFP4 tuning",
        subtitle="Four concurrent clients · independent prompts · 128 output tokens per request",
        series=[("AX default", AX_LIGHT), ("AX tuning candidate", AX)],
        panels=[
            {"title": "Width 4 · 3 buckets", "categories": ["First pair", "Restart pair"],
             "values": [[723.8, 696.9], [645.7, 610.5]]},
            {"title": "Width 8 · 4 buckets", "categories": ["First pair", "Restart pair"],
             "values": [[627.8, 694.5], [693.2, 681.8]]},
        ],
        xlabel="End-to-end output tokens per second",
        legend_columns=2,
        note="Each bar is the median of two passes. Each candidate has its own fresh reference launches.",
        description="Independent-workload RTX 5090 Qwen4 DFlash2 throughput. Width four with three buckets trails its reference in both pairs. Width eight with four buckets leads in the first pair and trails after restart.",
    )


def qwen4_rtx_5090_moe_backend():
    categories = ["1 client", "4 clients"]
    bar_chart(
        OUT / "rtx-5090-qwen4-moe-backend.svg",
        title="RTX 5090 · Qwen4-35B-A3B NVFP4 MoE backends",
        subtitle="DFlash2 width 4 · four slots · 24 prompts per pass · 128 output tokens per request",
        series=[("AX default (AUTO)", AX_LIGHT), ("AX with FlashInfer CUTLASS", AX)],
        panels=[
            {"title": "Pair 1 · AUTO launched first", "categories": categories,
             "values": [[272.5, 652.6], [262.4, 663.1]]},
            {"title": "Pair 2 · CUTLASS launched first", "categories": categories,
             "values": [[274.7, 707.0], [255.3, 634.8]]},
        ],
        xlabel="End-to-end output tokens per second · same scale in both panels",
        legend_columns=2,
        note="Each bar is the median of two passes on a fresh server. Both routes use ax-engine-sglang.",
        description="RTX 5090 throughput at one and four clients. FlashInfer CUTLASS is slower at one client in both "
                    "pairs, and its small four-client lead in the first pair reverses in the second.",
    )


def qwen4_rtx_5090_prefill():
    path = OUT / "rtx-5090-qwen4-prefill-retest.svg"
    categories = ["Short · 1 client", "Short · 2 clients", "Short · 4 clients", "Longer · 4 clients"]
    bar_chart(
        path,
        title="RTX 5090 · Qwen4-35B-A3B NVFP4 prefill retest",
        subtitle="Four request slots · 24 measured requests per pass · two passes per workload",
        series=[("AX 0.8.0", AX_LIGHT), ("AX 0.8.1 implementation", AX_DARK)],
        panels=[
            {"title": "Output throughput (tok/s) · higher is better", "categories": categories,
             "values": [[251.5, 428.1, 680.0, 214.6], [264.1, 428.9, 702.9, 218.8]]},
            {"title": "p95 time to first token (ms) · lower is better", "categories": categories,
             "values": [[48.0, 77.3, 82.1, 223.1], [42.9, 67.9, 72.3, 200.3]]},
        ],
        xlabel="", share_scale=False, legend_columns=2,
        note="Short inputs generated 128 tokens and longer inputs generated 16. One launch per version.",
        description="Paired workload results on one 32 GB RTX 5090. At four clients on short prompts, "
                    "throughput rose from 680.0 to 702.9 tok/s and p95 TTFT fell from 82.1 to 72.3 ms.",
    )


def qwen4_cross_engine():
    path = OUT / "qwen4-nvfp4-cross-engine.svg"
    sglang = ("Stock SGLang DFlash2", SGLANG)
    vllm = ("Stock vLLM MTP3", VLLM)
    ax_defaults = ("ax-engine-sglang defaults", AX)
    ax_tuned = ("ax-engine-sglang (earlier tuned)", AX_DARK)
    launches = ["RTX 5090 · C4\nFirst launch", "RTX 5090 · C4\nRestart",
                "RTX PRO 6000 · C8\nFirst launch", "RTX PRO 6000 · C8\nRestart"]
    bar_chart(
        path, title="Qwen4-35B-A3B NVFP4 · Serving throughput",
        subtitle="24 short prompts per pass · 128 output tokens per request · 4 clients on RTX 5090 and 8 on RTX PRO 6000",
        series=[sglang, vllm, ax_defaults, ax_tuned], legend_columns=4,
        panels=[
            {"title": "Stock SGLang and AX defaults", "series": [sglang, ax_defaults], "categories": launches,
             "values": [[633.4, 671.1, 906.5, 892.3], [678.3, 655.4, 936.0, 834.4]]},
            {"title": "Stock vLLM and earlier tuned AX", "series": [vllm, ax_tuned], "categories": launches,
             "values": [[595.0, 604.7, 959.1, 930.6], [676.7, 661.5, 1001.4, 999.5]]},
        ],
        xlabel="End-to-end output tokens per second",
        note="TensorRT-LLM 1.4.0rc5 failed to load the target on both GPUs.",
        description="AX defaults led stock SGLang on the first launch and trailed after restart on each GPU. "
                    "Earlier tuned AX configurations led vLLM MTP3 in both launches on each GPU.",
    )


def qwen4_sm120_deterministic(receipts):
    panels = []
    for gpu, pair in receipts.items():
        categories, values = [], [[], []]
        for graph, receipt in zip((False, True), pair, strict=True):
            data = json.loads(receipt.read_text())
            if (data["output_tokens_per_prompt"] != 128
                    or data["recorded_cuda_graph_mode"] != graph
                    or set(data["passes"]) != {"ar", "dflash"}
                    or any(bool(check["graph_batches"]["decode_true"]) != graph
                           for check in data["server_checks"].values())
                    or any(tuple(row["clients"] for row in passes) != (1, 4, 4, 1)
                           or any(row["identical"] != 24 or row["total"] != 24 for row in passes)
                           for passes in data["passes"].values())):
                raise ValueError("expected complete 128-token deterministic parity receipts")
            suffix = "graphs" if graph else "eager"
            categories.extend([f"1 client · {suffix}", f"4 clients · {suffix}"])
            for idx, route in enumerate(("ar", "dflash")):
                values[idx].extend(
                    median(row["throughput_tok_s"] for row in data["passes"][route] if row["clients"] == clients)
                    for clients in (1, 4)
                )
        panels.append({"title": gpu, "categories": categories, "values": values})
    bar_chart(
        OUT / "sm120-qwen4-deterministic-throughput.svg",
        title="SM120 · Qwen4-35B-A3B NVFP4 · deterministic reference",
        subtitle="24 prompts · 128 greedy output tokens · median of two passes per client count",
        series=[("Deterministic AR", AX_LIGHT), ("AX deterministic DFlash2", AX)],
        panels=panels, legend_columns=2,
        xlabel="End-to-end output tokens per second · higher is better",
        note="Matched deterministic settings within each pair. Not a comparison of fast stock engines.",
        description="Throughput of deterministic autoregressive and AX DFlash2 inference with one and four clients. "
                    "All measured DFlash2 outputs matched the deterministic AR reference on the same GPU.",
    )


def qwen4_sm120_deterministic_cost(receipts):
    panels = []
    for gpu, pair in receipts.items():
        fast, deterministic = (json.loads(path.read_text()) for path in pair)
        if (fast["deterministic_inference"] is not False or not fast["cuda_graphs"]
                or not deterministic["recorded_cuda_graph_mode"]
                or any(fast[key] != deterministic[key]
                       for key in ("prompt_sha256", "seed", "output_tokens_per_prompt"))):
            raise ValueError("expected matched fast and deterministic graph workloads")
        values = []
        for mode in (fast, deterministic):
            values.append([
                median(row["throughput_tok_s"] for row in mode["passes"][route] if row["clients"] == clients)
                for route in ("ar", "dflash") for clients in (1, 4)
            ])
        panels.append({"title": gpu, "categories": ["AR · 1 client", "AR · 4 clients",
                                                   "DFlash2 · 1 client", "DFlash2 · 4 clients"],
                       "values": values})
    bar_chart(
        OUT / "sm120-qwen4-deterministic-cost.svg",
        title="SM120 · Qwen4-35B-A3B NVFP4 · determinism cost",
        subtitle="Same graph settings · 24 prompts · 128 output tokens · two passes per client count",
        series=[("AX fast path", AX_LIGHT), ("AX deterministic", AX)],
        panels=panels, legend_columns=2,
        xlabel="End-to-end output tokens per second · same scale in both panels",
        note="Separate server launches on each GPU. Fast-path outputs did not match the deterministic reference.",
        description="Measured throughput with and without deterministic inference for the same graph settings, "
                    "showing AR and DFlash2 at one and four clients on each GPU.",
    )


def qwen4_datacenter_dflash2(receipts):
    routes = [("sglang", versioned("SGLang", "0.5.24.dev1") + " · DFlash2", SGLANG),
              # The pinned build rejects external DFlash2 for Qwen4. No GPU result was captured.
              (None, "vLLM 0.1.dev26393 · DFlash2", VLLM),
              ("ax", versioned("AX Engine", "0.8.3") + " · DFlash2", AX)]
    series = [(label, color) for _, label, color in routes]
    panels = []
    for gpu, receipt in receipts.items():
        data = json.loads(receipt.read_text())
        if data["gpu"] != gpu or data["concurrency_pass_order"] != [1, 4, 4, 1]:
            raise ValueError(f"mismatched engine receipt for {gpu}")
        panel = {"title": gpu, "categories": ["1 client", "4 clients"], "values": [], "missing": "No result"}
        for name, _, _ in routes:
            lane = data["routes"][name] if name is not None else None
            if lane is not None and lane["status"] == "measured":
                if not lane["decoding"].startswith("DFlash2 width 4"):
                    raise ValueError(f"expected width-four DFlash2 for {gpu}/{name}")
                panel["values"].append([lane["by_clients"][str(c)]["median_output_tok_s"] for c in (1, 4)])
            else:
                panel["values"].append([None, None])
        panels.append(panel)
    bar_chart(
        OUT / "b200-h200-qwen4-v083-cross-engine.svg",
        title="B200 and H200 · Qwen4-35B-A3B NVFP4 · DFlash2",
        subtitle="24 prompts · 128 greedy output tokens · median of two passes per client count",
        series=series, panels=panels, legend_columns=3,
        xlabel="End-to-end output tokens per second · same scale in both panels",
        note="No result for vLLM. The tested build does not support the external Qwen4 DFlash2 drafter.",
        description="DFlash2 throughput on B200 and H200. Stock SGLang and AX Engine use the same "
                    "width-four drafter. vLLM DFlash2 has no result on either GPU.",
    )


def qwen4_b200_mtp3(receipt):
    data = json.loads(receipt.read_text())
    route_styles = (("sglang", "SGLang", SGLANG), ("ax", "AX native MTP3 (dev)", AX), ("vllm", "vLLM", VLLM))
    if data["gpu"] != "B200" or data["concurrency_pass_order"] != [1, 4, 4, 1]:
        raise ValueError("expected a B200 MTP3 receipt with C1/C4 passes")
    series, throughput, ttft = [], [], []
    for route, label, color in route_styles:
        version = data["runtimes"][route]["version"].split("+")[0]
        series.append((label if route == "ax" else versioned(label, version), color))
        clients = data["routes"][route]["by_clients"]
        throughput.append([clients[str(c)]["median_output_tok_s"] for c in (1, 4)])
        ttft.append([clients[str(c)]["pooled_ttft_ms_p95"] for c in (1, 4)])
    for name, measure, values, xlabel in (
        ("throughput", "Throughput", throughput, "End-to-end output tokens per second · higher is better"),
        ("ttft", "First-token latency", ttft, "p95 time to first token (ms) · lower is better"),
    ):
        bar_chart(
            OUT / f"b200-qwen4-mtp3-{name}.svg",
            title=f"B200 · Qwen4-35B-A3B NVFP4 · native MTP3 · {measure}",
            subtitle="Same checkpoint and 24 prompts · 128 greedy output tokens · two passes per client count",
            series=series, panels=[{"title": "Single NVIDIA B200", "categories": ["1 client", "4 clients"],
                                    "values": values}], legend_columns=3,
            xlabel=xlabel,
            note="All three use the checkpoint's MTP head. The AX profile delegates to SGLang's native worker.",
            description=f"{measure} for Qwen4 native MTP3 on one B200 at one and four concurrent clients, "
                        "with SGLang, vLLM and AX Engine.",
        )


def qwen4_sm120_defaults():
    path = OUT / "sm120-qwen4-dflash2-defaults.svg"
    title = "Qwen4-35B-A3B NVFP4 · DFlash2 on two SM120 GPUs"
    subtitle = "24 short prompts per pass · 128 output tokens per request · two fresh server launches"
    series = [("Stock SGLang DFlash2", SGLANG, "o"), ("AX defaults", AX, "s"),
              ("AX short QSA requested", AX_DARK, "^")]
    # First launch and restart, by client count, from the matched SM120 launch-default report.
    panels = [
        ("RTX 5090 · four slots", [1, 2, 4], [
            [(253.5, 260.0), (425.6, 423.3), (633.4, 671.1)],
            [(257.2, 253.8), (431.7, 427.2), (678.3, 655.4)],
            [(268.8, 240.2), (437.6, 388.9), (716.4, 634.4)],
        ]),
        ("RTX PRO 6000 · eight slots", [1, 2, 4, 8], [
            [(211.3, 232.2), (386.0, 344.2), (594.4, 585.0), (906.5, 892.3)],
            [(216.4, 233.7), (375.4, 382.0), (621.8, 543.7), (936.0, 834.4)],
            [(224.0, 230.5), (373.3, 379.1), (523.8, 554.6), (936.8, 847.3)],
        ]),
    ]
    client_ticks = sorted({n for _, clients, _ in panels for n in clients})
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(WIDTH, 4.35), facecolor=BACKGROUND)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.68, bottom=0.22, wspace=0.17)
    fig.text(0.035, 0.91, title, fontsize=15, fontweight="bold", color=INK)
    fig.text(0.035, 0.85, subtitle, fontsize=9.5, color=MUTED)
    for axis, (panel_title, clients, rates) in zip(axes, panels):
        axis.set_facecolor(BACKGROUND)
        axis.set_title(panel_title, loc="left", fontsize=10.5, fontweight="bold", color=INK, pad=8)
        axis.set(xticks=client_ticks, xlabel="Concurrent clients", ylim=(0, 1000))
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.tick_params(length=0, labelsize=8.5)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        axis.spines["left"].set_color(AXIS)
        axis.spines["bottom"].set_color(AXIS)
        for offset, (label, color, marker), pairs in zip((-0.12, 0, 0.12), series, rates):
            means = [(first + restart) / 2 for first, restart in pairs]
            spread = [abs(first - restart) / 2 for first, restart in pairs]
            axis.errorbar([n + offset for n in clients], means, yerr=spread, label=label, color=color,
                          marker=marker, markersize=4.5, linewidth=1.4, capsize=3)
    axes[0].set_ylabel("End-to-end output tokens per second", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.027, 0.82), ncols=3,
               frameon=False, labelcolor=INK, fontsize=9)
    note = ("Markers show the mean and whiskers span the two observed rates. Markers are offset horizontally.\n"
            "The PRO 6000 profile used native QSA even when the shortcut was requested.")
    fig.text(0.035, 0.043, note, fontsize=8.5, color=MUTED, va="bottom")
    save_chart(fig, path, title, note)


def sglang_v1_datacenter_throughput():
    stock, ax_engine = versioned("SGLang", "1.0.0"), versioned("AX Engine", "1.0.0")
    series = [(f"{stock} · AR", SGLANG_LIGHT), (f"{stock} · DFlash2 block 8", SGLANG),
              (f"{ax_engine} · GDN replay 8", AX), (f"{ax_engine} · tree 32", AX_DARK)]
    for slug, gpu, c1, c2 in (
        ("h200", "H200", [106.41, 243.89, 233.27, 255.11], [199.14, 383.77, 397.32, 399.70]),
        ("rtx-pro-6000", "RTX PRO 6000", [71.21, 141.78, 152.15, 169.50],
         [131.79, 267.78, 288.48, 299.60]),
    ):
        bar_chart(
            OUT / f"{slug}-sglang-v1-throughput.svg",
            title=f"{gpu} · {stock} vs. {ax_engine}",
            subtitle="Qwen3.8-27B NVFP4 · ten prompts · 128 greedy output tokens · development single-server measurements",
            series=series,
            panels=[
                {"title": "1 concurrent client · median of three passes", "categories": ["All prompts"],
                 "values": [[value] for value in c1]},
                {"title": "2 concurrent clients · one 40-request pass", "categories": ["All prompts"],
                 "values": [[value] for value in c2]},
            ],
            xlabel="End-to-end output tokens per second · same scale in both panels",
            note="One server per lane. AX comparisons use stock DFlash2 block 8 as the baseline; no exact-output qualification.",
            fmt=lambda value: f"{value:.2f}", legend_columns=2,
            description=f"{stock} and {ax_engine} throughput on one {gpu} at one and two clients. "
                        "C1 is the median of three passes and C2 is one 40-request pass.",
        )


def sglang_1_0_1_throughput():
    """Stock SGLang 1.0.1 against AX Engine 1.1.0, one chart per GPU. summarize.py beside the data writes the file."""
    stock, ax_engine = versioned("SGLang", "1.0.1"), versioned("AX Engine", "1.1.0")
    # Block 16 sits between the two lighter oranges, which are hard to tell apart side by side.
    series = [(f"{stock} · AR", SGLANG_LIGHT), (f"{stock} · block 16", SGLANG_DARK), (f"{stock} · block 8", SGLANG),
              (f"{ax_engine} · --ax-auto", AX)]
    for slug, gpu in json.loads(SGLANG_1_0_1.read_text()).items():
        lanes, clients = gpu["lanes"], gpu["clients"]
        tendem = next((name for name in lanes if name.startswith("stock-tendem")), None)
        panels = []
        for title, names in (("DFlash2 drafter", ["stock-ar", "stock-dflash2-b16", "stock-dflash2-b8", "ax-dflash2"]),
                             ("Tendem drafter", ["stock-ar", None, tendem, "ax-tendem"])):
            shown = [(entry, lanes[name]) for entry, name in zip(series, names) if name in lanes]
            if len(shown) < 2 or not any(name in lanes for name in names if name and name.startswith("ax-")):
                continue
            many = gpu["tendem_clients"] if "Tendem" in title else clients
            panels.append({"title": title, "series": [entry for entry, _ in shown], "categories": ["1 client", f"{many} clients"],
                           # The AR lane ran at the DFlash2 client count only.
                           "values": [[row[size]["tok_s"] if row[size] and not (row is lanes.get("stock-ar") and size == "grouped" and many != clients)
                                       else None for size in ("one", "grouped")] for _, row in shown]})
        fast = "; ".join(f"{panel['title'].split()[0]} {lanes[lane]['one']['tok_s']:,.1f} and {lanes[lane]['grouped']['tok_s']:,.1f}"
                         for panel, lane in zip(panels, ("ax-dflash2", "ax-tendem")))
        bar_chart(
            OUT / f"{slug}-sglang-1-0-1-throughput.svg",
            title=f"{gpu['label']} · {stock} vs. {ax_engine}",
            subtitle="Qwen3.8-27B NVFP4 · greedy · one server per route in one environment · prefix cache off",
            series=series, panels=panels, legend_columns=4,
            xlabel="End-to-end output tokens per second · same scale in both panels",
            note="Stock routes run without the plugin on SGLang's own defaults."
                 + (" Stock Tendem uses the BF16 drafter, AX the NVFP4 one." if tendem and "bf16" in tendem else ""),
            fmt=lambda value: f"{value:,.1f}",
            description=f"Output tokens per second of {stock} without a drafter and with DFlash speculation, and of {ax_engine}, "
                        f"on one {gpu['label']}. AX Engine at one client and at grouped clients: {fast}.",
        )


def main():
    sglang_1_0_1_throughput()
    tendem_throughput()
    thor_tendem_throughput()
    thor_sglang_v1_throughput()
    thor_minimax_m27_throughput()
    thor_minimax_m27_w8a16_throughput()
    sglang_v1_datacenter_throughput()
    thor_qwen4_engines(thor_qwen4_rates(THOR_HC, THOR_QWEN4_ENGINES))
    thor_qwen4_hc({"Thor-01": THOR_HC / "thor-01-serving.json",
                  "Thor-02": THOR_HC / "thor-02-serving.json"})
    thor_qwen4_hc_fixed({"Thor-01": THOR_HC / "thor-01-graph.json",
                        "Thor-02": THOR_HC / "thor-02-graph.json"})
    tendem_additional_gpus()
    qwen4_35b_dflash2_throughput()
    qwen4_35b_streaming_throughput()
    qwen4_short_context()
    qwen4_rtx_5090()
    qwen4_rtx_5090_launch_safeguards()
    qwen4_rtx_5090_main_retest()
    qwen4_rtx_5090_optuna()
    qwen4_rtx_5090_moe_backend()
    qwen4_rtx_5090_prefill()
    qwen4_cross_engine()
    qwen4_sm120_defaults()
    qwen4_datacenter_dflash2({
        gpu: QWEN4_DATACENTER / f"{gpu.lower()}.json" for gpu in ("B200", "H200")
    })
    qwen4_b200_mtp3(QWEN4_B200_MTP3)
    qwen4_sm120_deterministic({
        gpu: [QWEN4_DETERMINISTIC / f"{slug}-rollouts-128{suffix}.json" for suffix in ("", "-graphs")]
        for gpu, slug in (("RTX 5090", "rtx5090"), ("RTX PRO 6000", "pro6000"))
    })
    qwen4_sm120_deterministic_cost({
        gpu: [QWEN4_DETERMINISTIC / f"{slug}-rollouts-128{suffix}.json"
              for suffix in ("-fast", "-graphs")]
        for gpu, slug in (("RTX 5090", "rtx5090"), ("RTX PRO 6000", "pro6000"))
    })
    bar_chart(
        OUT / "b300-flash-next-bf16-throughput.svg",
        title="Two B300 GPUs · Qwen3.8-Flash-Next BF16",
        subtitle="SGLang 0.5.23 · TP2 · second pass · 24 greedy prompts per workload · 256-token limit",
        series=[("Stock SGLang AR", SGLANG_LIGHT), ("Stock SGLang MTP3", SGLANG), ("AX Engine MTP7", AX_DARK)],
        panels=[
            {"title": "Concurrency 1", "categories": WORKLOADS,
             "values": [[184.9, 206.8, 207.2], [306.6, 353.9, 294.4], [390.0, 409.9, 268.0]]},
            {"title": "Concurrency 4", "categories": WORKLOADS,
             "values": [[389.6, 550.4, 534.1], [520.7, 649.4, 584.5], [615.4, 735.2, 521.1]]},
            {"title": "Concurrency 16", "categories": WORKLOADS,
             "values": [[794.5, 1258.0, 1069.6], [1199.7, 1606.1, 1272.6], [1649.8, 1708.0, 1169.6]]},
        ],
        xlabel="End-to-end output tokens per second · same scale in all panels",
        description="Stock AR, stock MTP3 and AX Engine MTP7 at concurrency 1, 4 and 16 for code, math and chat. "
                    "MTP7 leads on code and math; stock MTP3 leads on chat.",
    )

    bar_chart(
        OUT / "b200x2-flash-next-bf16-throughput.svg",
        title="Two B200 GPUs · Qwen3.8-Flash-Next BF16",
        subtitle="TP2 · PLE in pinned host memory · 24 greedy prompts per workload · 256-token limit · two passes",
        series=[("Stock SGLang AR", SGLANG_LIGHT), ("Stock vLLM AR", VLLM_LIGHT), ("Stock SGLang MTP3", SGLANG),
                ("Stock vLLM MTP3", VLLM), ("AX Engine MTP7", AX_DARK)],
        panels=[
            {"title": "Concurrency 1", "categories": WORKLOADS,
             "values": split("215.9 / 230.1 / 227.9", "220.1 / 223.6 / 223.3", "406.7 / 430.3 / 336.9",
                             "508.9 / 483.5 / 369.5", "535.9 / 506.6 / 303.8")},
            {"title": "Concurrency 4", "categories": WORKLOADS,
             "values": split("549.2 / 644.8 / 615.0", "598.6 / 622.4 / 597.8", "877.1 / 979.5 / 754.3",
                             "1,260.3 / 1,270.7 / 945.0", "943.2 / 1,029.8 / 654.3")},
            {"title": "Concurrency 16", "categories": WORKLOADS,
             "values": split("980.5 / 1,301.5 / 1,239.6", "1,233.5 / 1,383.4 / 1,278.4", "1,042.3 / 2,117.8 / 1,599.7",
                             "2,589.4 / 2,671.9 / 1,943.0", "2,078.6 / 2,230.6 / 1,443.4")},
        ],
        xlabel="End-to-end output tokens per second · same scale in all panels",
        description="Stock SGLang AR, stock vLLM AR, stock SGLang MTP3, stock vLLM MTP3 and AX Engine MTP7 at "
                    "concurrency 1, 4 and 16. Stock vLLM MTP3 leads at C4 and C16; AX MTP7 leads code and math at C1.",
    )

    bar_chart(
        OUT / "b200x2-flash-next-bf16-prefill-graph.svg",
        title="Two B200 GPUs · Qwen3.8-Flash-Next BF16 · one pod",
        subtitle="TP2 · PLE in pinned host memory · 24 greedy prompts per workload · 256-token limit · "
                 "passes pooled",
        series=[("Stock SGLang MTP3, eager prefill", SGLANG_LIGHT), ("Stock SGLang MTP3", SGLANG),
                ("Stock vLLM MTP3", VLLM), ("AX Engine MTP7", AX_DARK)],
        panels=[
            {"title": "Concurrency 1", "categories": WORKLOADS,
             "values": split("309.0 / 353.0 / 285.5", "418.2 / 409.3 / 319.2", "364.7 / 440.1 / 314.6",
                             "549.4 / 505.7 / 311.1")},
            {"title": "Concurrency 4", "categories": WORKLOADS,
             "values": split("544.3 / 705.5 / 572.6", "969.9 / 948.2 / 781.1", "884.3 / 1,126.1 / 777.3",
                             "1,073.5 / 1,090.0 / 679.0")},
            {"title": "Concurrency 16", "categories": WORKLOADS,
             "values": split("752.0 / 1,567.3 / 1,125.0", "1,932.9 / 2,127.4 / 1,565.9",
                             "2,096.2 / 2,432.1 / 1,679.6", "1,978.8 / 2,490.2 / 1,442.4")},
        ],
        xlabel="End-to-end output tokens per second · same scale in all panels",
        note="Eager prefill: the earlier launch with --disable-prefill-cuda-graph. The other SGLang lanes use "
             "SGLang's default prefill CUDA graphs.",
        description="On one pod, prefill CUDA graphs raise stock SGLang MTP3 and AX Engine MTP7 to stock vLLM "
                    "MTP3's level at four and sixteen clients; AX MTP7 leads code at one and four clients.",
    )

    bar_chart(
        OUT / "rtx-5090-27b-nvfp4-prefill-graph.svg",
        title="RTX 5090 · Qwen3.8-27B NVFP4 · one pod",
        subtitle="128 greedy output tokens per request · 8 prompts at one request, 24 at two per workload · "
                 "2-5 servers per lane · cute-dsl FP4 GEMMs",
        series=[("Stock SGLang DFlash2", SGLANG), ("Stock vLLM DFlash2", VLLM), ("AX tree 32", AX),
                ("AX GDN replay", AX_DARK)],
        panels=[
            vs_vllm({"title": "1 concurrent request", "categories": WORKLOADS,
             "values": split("352.4 / 287.2 / 172.8", "328.2 / 281.2 / 183.5", "458.8 / 372.1 / 221.2",
                             "373.2 / 305.3 / 184.0")}),
            vs_vllm({"title": "2 concurrent requests", "categories": WORKLOADS,
             "values": split("473.9 / 475.8 / 284.0", "511.3 / 483.8 / 301.5", "646.0 / 655.0 / 356.4",
                             "498.0 / 499.7 / 298.3")}),
        ],
        xlabel="End-to-end output tokens per second · labels: change against stock vLLM · same scale in both panels",
        headroom=0.34,
        note="AX tree 32: SM120 launch defaults (replay chain rounds; two requests get one tree each). "
             "First sweep of every server dropped.",
        description="On one RTX 5090 the AX tree server leads stock vLLM DFlash2 on every workload at one and "
                    "two requests (+40/+32/+21% and +26/+35/+18%).",
    )

    bar_chart(
        OUT / "rtx-pro-6000-27b-nvfp4-prefill-graph.svg",
        title="RTX PRO 6000 · Qwen3.8-27B NVFP4 · one pod",
        subtitle="128 greedy output tokens per request · 8 prompts at C1, 24 at C8 per workload · "
                 "three to eight servers per lane · cute-dsl FP4 GEMMs",
        series=[("Stock SGLang DFlash2", SGLANG), ("Stock vLLM DFlash2", VLLM), ("AX tree 32", AX),
                ("AX GDN replay", AX_DARK)],
        panels=[
            vs_vllm({"title": "1 concurrent client", "categories": WORKLOADS,
             "values": split("317.8 / 257.6 / 168.4", "293.9 / 281.8 / 170.8", "436.1 / 366.6 / 211.5",
                             "335.8 / 272.8 / 178.9")}),
            vs_vllm({"title": "8 concurrent clients", "categories": WORKLOADS,
             "values": split("1,160.4 / 1,105.6 / 666.3", "1,002.6 / 907.4 / 702.7", "1,403.7 / 1,340.6 / 826.2",
                             "1,350.0 / 1,291.3 / 802.3")}),
        ],
        xlabel="End-to-end output tokens per second · labels: change against stock vLLM · same scale in both panels",
        headroom=0.34,
        note="AX tree 32 serves its grouped requests by GDN replay chain rounds (SM120 launch default). First "
             "sweep of every server dropped (both engines).",
        description="On one RTX PRO 6000 the AX tree server leads stock vLLM DFlash2 on every workload at one "
                    "and at eight clients.",
    )

    bar_chart(
        OUT / "b200-27b-nvfp4-prefill-graph.svg",
        title="B200 · Qwen3.8-27B NVFP4 · one pod",
        subtitle="128 greedy output tokens per request · 8 prompts at C1, 24 at C8 per workload · "
                 "AX and vLLM 4-5 servers · cute-dsl FP4 GEMMs",
        series=[("Stock SGLang DFlash2", SGLANG), ("Stock vLLM DFlash2", VLLM), ("AX tree 32", AX),
                ("AX GDN replay", AX_DARK)],
        panels=[
            vs_vllm({"title": "1 concurrent client", "categories": WORKLOADS,
             "values": split("707.6 / 594.6 / 377.9", "748.2 / 624.6 / 412.3", "1,087.7 / 870.3 / 501.6",
                             "858.7 / 761.3 / 470.7")}),
            vs_vllm({"title": "8 concurrent clients", "categories": WORKLOADS,
             "values": split("2,564.3 / 2,168.9 / 1,357.6", "2,080.3 / 2,190.7 / 1,449.6",
                             "3,295.9 / 3,494.4 / 2,088.3", "3,087.0 / 3,434.8 / 2,128.8")}),
        ],
        xlabel="Output tokens per second · labels: change against stock vLLM · each panel has its own scale",
        headroom=0.34,
        note="AX lanes: SM100 launch defaults. The same vLLM build ran 9-27% faster on an earlier B200 pod. "
             "First sweep of every server dropped.",
        share_scale=False,
        description="On one B200 the AX tree server and AX GDN replay lead stock vLLM DFlash2 on every workload "
                    "at one and at eight clients.",
    )

    gdn_graph = [
        {"title": "1 concurrent client", "categories": WORKLOADS,
         "values": split("832.5 / 691.2 / 448.1", "813.8 / 722.8 / 451.2", "835.3 / 740.7 / 457.6")},
        {"title": "8 concurrent clients", "categories": WORKLOADS,
         "values": split("2,644.6 / 2,764.4 / 1,783.5", "3,088.7 / 3,192.8 / 1,961.9", "2,899.5 / 3,304.1 / 2,170.8")},
    ]
    bar_chart(
        OUT / "b200-27b-nvfp4-gdn-prefill-graph.svg",
        title="B200 · Qwen3.8-27B NVFP4 · AX GDN replay against stock vLLM",
        subtitle="128 greedy output tokens per request · 8 prompts at C1, 24 at C8 per workload · "
                 "same pod · vLLM n = 5, AX n = 3 and 6 servers",
        series=[("Stock vLLM DFlash2", VLLM), ("AX GDN replay, previous defaults", AX),
                ("AX GDN replay, new defaults", AX_DARK)],
        panels=[{**panel, "suffix": against(panel["values"], ref=0)} for panel in gdn_graph],
        xlabel="Output tokens per second · labels: change against stock vLLM · each panel has its own scale",
        legend_columns=3, headroom=0.34,
        note="New defaults: FlashInfer prefill between graph segments + one-store verify conv "
             "(AX_GDN_VERIFY_CONV). First sweep of every server dropped (both engines).",
        share_scale=False,
        description="On one B200 AX GDN replay leads stock vLLM DFlash2 on every workload at one and eight "
                    "clients with the new launch defaults.",
    )

    bar_chart(
        OUT / "b200-27b-nvfp4-serving-retest.svg",
        title="B200 · Qwen3.8-27B NVFP4",
        subtitle="128 greedy output tokens per request · two passes per route · 8 prompts at C1, 24 at C8 per workload",
        series=[("Stock AR", SGLANG_LIGHT), ("Stock DFlash2", SGLANG), ("AX tree/chain", AX), ("AX GDN replay", AX_DARK)],
        panels=[
            {"title": "1 concurrent client", "categories": WORKLOADS,
             "values": split("136.0 / 136.0 / 136.4", "448.5 / 408.1 / 281.3", "632.5 / 516.5 / 333.8",
                             "456.6 / 415.3 / 286.6")},
            {"title": "8 concurrent clients", "categories": WORKLOADS,
             "values": split("870.4 / 851.6 / 833.6", "1,438.4 / 1,172.9 / 903.2", "1,503.0 / 1,206.6 / 790.1",
                             "1,599.5 / 1,428.3 / 949.6")},
        ],
        xlabel="End-to-end output tokens per second · each panel has its own scale",
        note="A separate warmed AR check reached 953.0 tok/s on chat at 8 clients.",
        share_scale=False,
        description="End-to-end throughput at one and eight concurrent clients by workload and serving route.",
    )

    bar_chart(
        OUT / "b200-27b-nvfp4-throughput.svg",
        title="B200 · Qwen3.8-27B NVFP4 · earlier 1,024-token study",
        subtitle="64 prompts per workload · 1,024-token limit · 64 server slots · mean of two passes",
        series=[("Stock SGLang + DFlash2 block 8", SGLANG), ("SGLang + ax-engine-sglang", AX_DARK)],
        panels=[
            {"title": "Concurrency 1 · AX tree 16", "categories": WORKLOADS,
             "values": [[816, 733, 401], [1160, 971, 458]]},
            {"title": "Concurrency 16 · AX chain 8", "categories": WORKLOADS,
             "values": [[3628, 4670, 2980], [4379.5, 4989, 3110]]},
        ],
        xlabel="Output tokens per second · the panels use different scales",
        share_scale=False, fmt=lambda v: f"{v:,.1f}".removesuffix(".0"),
        description="Stock DFlash2 and the add-on on code, math and chat at concurrency one and sixteen.",
    )

    bar_chart(
        OUT / "b200-dflash2-recurrent-replay-throughput.svg",
        title="B200 · Qwen3.8-27B NVFP4 chat",
        subtitle="DFlash2 width 8 · concurrency 16 · 32 slots · 64 chat prompts",
        series=[("Stock GDN snapshots", SGLANG), ("AX recurrent GDN replay (benchmark overlay)", AX_DARK)],
        panels=[{"categories": ["Chat · C16"], "values": [[2685.6], [2957.3]]}],
        xlabel="Output tokens per second", legend_columns=2,
        description="Stock DFlash2 reached 2,685.6 output tokens per second and the recurrent GDN replay overlay "
                    "2,957.3.",
    )

    bar_chart(
        OUT / "b200-flash-next-nvfp4-serving-retest.svg",
        title="B200 · Qwen3.8-Flash-Next NVFP4",
        subtitle="128 greedy output tokens per request · two passes per route · 8 prompts at C1, 24 at C8 per workload",
        series=[("Stock AR", SGLANG_LIGHT), ("Stock MTP3", SGLANG), ("AX MTP3", AX), ("AX MTP7", AX_DARK)],
        panels=[
            {"title": "1 concurrent client", "categories": WORKLOADS,
             "values": split("136.9 / 136.4 / 130.6", "304.9 / 273.3 / 223.4", "302.8 / 270.9 / 213.3",
                             "389.7 / 297.1 / 208.9")},
            {"title": "8 concurrent clients", "categories": WORKLOADS,
             "values": split("614.7 / 717.4 / 594.2", "720.7 / 947.0 / 684.5", "745.1 / 976.8 / 715.4",
                             "1,126.9 / 978.8 / 607.5")},
        ],
        xlabel="End-to-end output tokens per second · each panel has its own scale",
        note="All routes used pinned-host FP8 PLE.",
        share_scale=False,
        description="End-to-end throughput at one and eight concurrent clients by workload and serving route.",
    )

    four_b200 = [
        {"title": "32 clients", "categories": ["Flash Next"],
         "values": [[2474.30], [1971.94], [2682.64]]},
        {"title": "64 clients", "categories": ["Flash Next"],
         "values": [[4381.39], [3292.33], [4527.86]]},
    ]
    bar_chart(
        OUT / "b200x4-flash-next-nvfp4-throughput.svg",
        title="Four B200 GPUs · Qwen3.8-Flash-Next NVFP4",
        subtitle="One server per GPU · same 64 prompts · exactly 128 greedy tokens · MTP3 · "
                 "stock and AX n = 3, vLLM n = 2",
        series=[("Stock SGLang MTP3", SGLANG), ("Stock vLLM MTP3", VLLM), ("AX MTP3", AX)],
        panels=[vs_vllm(panel) for panel in four_b200],
        xlabel="Output tokens per second · 8,192 tokens / batch wall time · labels: change against stock vLLM · "
               "same scale in both panels",
        headroom=0.34, legend_columns=3,
        note="One warmed comparison. A later four-run check put AX 3.9% behind stock at 32 clients and 0.1% ahead at 64.",
        description="On four B200s, one server each, AX MTP3 leads stock SGLang and stock vLLM on one Flash Next "
                    "prompt set at 32 and 64 clients. A later check did not repeat the lead over stock.",
    )

    bar_chart(
        OUT / "b200-flash-next-mtp-throughput.svg",
        title="B200 · Qwen3.8-Flash-Next NVFP4 · earlier MTP study",
        subtitle="Concurrency 1 · second pass · 256-token limit · SGLang 0.5.23",
        series=[("Stock SGLang AR", SGLANG_LIGHT), ("Stock SGLang MTP3", SGLANG), ("MTP7 + AX Engine QSA fix", AX_DARK)],
        panels=[{"categories": WORKLOADS,
                 "values": split("204.9 / 212.5 / 211.7", "435.2 / 432.3 / 334.4", "547.9 / 487.7 / 296.8")}],
        xlabel="Output tokens per second",
        description="MTP7 with the QSA fix leads on code and math. Stock MTP3 leads on chat.",
    )

    retest = {"subtitle": "128 greedy output tokens per request · two passes per route",
              "xlabel": "End-to-end output tokens per second · each panel has its own scale",
              "share_scale": False}
    bar_chart(
        OUT / "rtx-pro-6000-27b-bf16-retest.svg",
        title="RTX PRO 6000 · Qwen3.8-27B BF16",
        series=[("Stock AR", SGLANG_LIGHT), ("Stock DFlash2", SGLANG), ("TensorRT-LLM DFlash2", EDGE),
                ("Stock vLLM DFlash2", VLLM), ("AX tree / chain", AX_DARK)],
        panels=[
            {"title": "1 concurrent client", "categories": WORKLOADS,
             "values": split("27.1 / 27.2 / 27.2", "132.0 / 120.9 / 70.5", "133.1 / 119.3 / 73.8",
                             "135.3 / 120.6 / 73.7", "184.3 / 163.2 / 94.1")},
            {"title": "8 concurrent clients", "categories": WORKLOADS,
             "values": split("199.4 / 200.5 / 202.4", "487.5 / 567.6 / 333.7", "529.5 / 720.6 / 402.4",
                             "520.8 / 664.0 / 382.0", "510.8 / 572.0 / 335.1")},
        ],
        description="BF16 throughput at one and eight clients for stock AR, stock DFlash2, TensorRT-LLM DFlash2, "
                    "stock vLLM DFlash2 and the AX tree/chain.",
        **retest,
    )
    nvfp4 = [("1 concurrent client", "54.2 / 54.1 / 54.4", "229.3 / 188.5 / 125.2", "246.0 / 210.3 / 128.9",
              "279.8 / 266.4 / 154.5", "324.7 / 270.9 / 152.2", "235.8 / 195.2 / 128.9"),
             ("8 concurrent clients", "376.0 / 377.3 / 367.0", "819.2 / 760.5 / 505.3", "878.7 / 1,178.0 / 605.3",
              "1,002.3 / 980.1 / 704.0", "907.7 / 823.3 / 487.0", "996.8 / 898.1 / 580.8")]
    bar_chart(
        OUT / "rtx-pro-6000-27b-nvfp4-retest.svg",
        title="RTX PRO 6000 · Qwen3.8-27B NVFP4",
        series=[("Stock AR", SGLANG_LIGHT), ("Stock DFlash2", SGLANG), ("TensorRT-LLM DFlash2", EDGE),
                ("Stock vLLM DFlash2", VLLM), ("AX tree / chain", AX), ("AX GDN replay", AX_DARK)],
        panels=[{"title": t, "categories": WORKLOADS, "values": split(*cells)} for t, *cells in nvfp4],
        description="NVFP4 throughput at one and eight clients for stock AR, stock DFlash2, TensorRT-LLM DFlash2, "
                    "stock vLLM DFlash2, the AX tree/chain and AX GDN replay.",
        **retest,
    )
    bf16_c8 = split("199.4 / 200.5 / 202.4", "487.5 / 567.6 / 333.7", "529.5 / 720.6 / 402.4",
                    "520.8 / 664.0 / 382.0", "510.8 / 572.0 / 335.1")
    bar_chart(
        OUT / "rtx-pro-6000-27b-retest-throughput.svg",
        title="RTX PRO 6000 · Qwen3.8-27B at concurrency 8",
        subtitle="128 greedy output tokens per request · two passes per route",
        series=[("Stock SGLang AR", SGLANG_LIGHT), ("Stock DFlash2, width 8", SGLANG),
                ("TensorRT-LLM DFlash2, 7 draft tokens", EDGE), ("Stock vLLM DFlash2, width 8", VLLM),
                ("AX tree 32 / chain 8", AX), ("AX GDN replay, width 8", AX_DARK)],
        panels=[{"title": "BF16", "categories": WORKLOADS, "values": bf16_c8 + [[None, None, None]],
                 "missing": "not run"},
                {"title": "NVFP4", "categories": WORKLOADS, "values": split(*nvfp4[1][1:])}],
        xlabel="End-to-end output tokens per second",
        legend_columns=3,
        description="End-to-end output token throughput with eight concurrent clients.",
    )

    # H200 (SM90): BF16, FP8 and NVFP4 through Marlin W4A16; TensorRT-LLM NVFP4 needs Blackwell (SM100/SM120).
    h200 = [("Stock SGLang AR", SGLANG_LIGHT,
             ("67.4 / 67.3 / 67.3", "93.8 / 93.9 / 94.0", "102.4 / 102.4 / 102.4"),
             ("457.4 / 463.7 / 451.0", "611.8 / 612.2 / 637.4", "642.5 / 643.9 / 672.3")),
            ("Stock SGLang DFlash2", SGLANG,
             ("268.9 / 244.4 / 153.0", "311.3 / 289.6 / 189.1", "342.7 / 304.5 / 204.2"),
             ("1,029.1 / 946.3 / 619.4", "1,122.1 / 895.0 / 690.7", "1,063.8 / 873.5 / 609.4")),
            ("TensorRT-LLM DFlash2", EDGE,
             ("286.2 / 259.8 / 164.7", "350.1 / 316.4 / 198.9", None),
             ("931.7 / 1,011.1 / 702.6", "1,083.0 / 1,115.2 / 721.7", None)),
            ("Stock vLLM DFlash2", VLLM,
             ("309.1 / 285.5 / 175.9", "402.2 / 373.7 / 236.9", "465.7 / 429.9 / 282.2"),
             ("1,084.5 / 1,313.6 / 830.1", "1,160.3 / 1,359.2 / 1,018.3", "1,357.3 / 1,382.4 / 971.8")),
            ("AX tree 32 / chain 8", AX_DARK,
             ("366.2 / 325.4 / 193.3", "410.5 / 352.4 / 226.1", "409.5 / 336.3 / 221.3"),
             ("1,061.0 / 955.4 / 626.7", "1,132.4 / 938.0 / 705.0", "1,071.7 / 913.2 / 619.9"))]
    for slug, clients, col in (("c1", "1 concurrent client", 2), ("c8", "8 concurrent clients", 3)):
        bar_chart(
            OUT / f"h200-27b-{slug}-throughput.svg",
            title=f"H200 · Qwen3.8-27B · {clients}",
            subtitle="128 greedy output tokens per request · two passes per route · "
                     + ("8 prompts" if col == 2 else "24 prompts") + " per workload",
            series=[(name, color) for name, color, *_ in h200],
            panels=[{"title": precision, "categories": WORKLOADS,
                     "values": split(*[row[col][i] for row in h200]),
                     "missing": "TensorRT-LLM NVFP4 needs Blackwell"}
                    for i, precision in enumerate(("BF16", "FP8", "NVFP4 · Marlin W4A16"))],
            xlabel="End-to-end output tokens per second · same scale in all panels",
            legend_columns=3,
            description=f"Stock SGLang, TensorRT-LLM, stock vLLM and the AX tree/chain on one H200 at {clients}, "
                        "for BF16, FP8 and NVFP4.",
        )

    # README: NVFP4 only, the same-pod prefill-graph run (results/h200_prefill_graph).
    bar_chart(
        OUT / "h200-27b-nvfp4-throughput.svg",
        title="H200 · Qwen3.8-27B NVFP4 · one pod",
        subtitle="128 greedy output tokens per request · 8 prompts at C1, 24 at C8 per workload · "
                 "AX five servers, vLLM two",
        series=[("Stock SGLang DFlash2 (Marlin)", SGLANG), ("Stock vLLM DFlash2", VLLM), ("AX tree 32", AX),
                ("AX GDN replay", AX_DARK)],
        panels=[
            vs_vllm({"title": "1 concurrent client", "categories": WORKLOADS,
             "values": split("485.4 / 407.4 / 259.9", "486.3 / 431.5 / 282.8", "587.0 / 483.6 / 294.2",
                             "463.2 / 396.0 / 252.0")}),
            vs_vllm({"title": "8 concurrent clients", "categories": WORKLOADS,
             "values": split("1,514.0 / 1,387.4 / 876.1", "1,570.1 / 1,574.0 / 1,063.5",
                             "1,714.0 / 1,720.7 / 1,074.9", "1,658.4 / 1,687.0 / 1,075.7")}),
        ],
        xlabel="End-to-end output tokens per second · labels: change against stock vLLM · same scale in both panels",
        headroom=0.34,
        note="AX lanes run the NVFP4 linears on Humming and admit one DFlash prefill at a time (launch defaults). "
             "TensorRT-LLM NVFP4 needs Blackwell.",
        description="On one H200 both AX routes lead stock vLLM DFlash2 on every workload at eight clients, and "
                    "the AX tree leads at one client.",
    )

    bar_chart(
        OUT / "rtx-pro-6000-27b-fp8-verify-throughput.svg",
        title="RTX PRO 6000 · Qwen3.8-27B NVFP4",
        subtitle="DFlash2 GDN replay · 8 concurrent requests · 64 chat prompts × 512 tokens",
        series=[("Default FP8 tactics", AX), ("Candidate FP8 tactics", AX_DARK)],
        panels=[{"title": "Default first", "categories": ["Chat"], "values": [[699.74], [718.01]]},
                {"title": "Candidate first", "categories": ["Chat"], "values": [[710.20], [724.04]]}],
        xlabel="End-to-end output tokens per second",
        note="Complete greedy output matched on 57/64 prompts in each order.",
        fmt=lambda v: f"{v:,.2f}",
        description="End-to-end throughput across both launch orders for native GDN replay and replay with the same "
                    "GPU's qualified FP8 tactics.",
    )

    bar_chart(
        OUT / "rtx-27b-nvfp4-throughput.svg",
        title="RTX PRO 6000 · Qwen3.8-27B NVFP4 · earlier pooled sweep",
        subtitle="Ten frozen prompts · 128-token outputs · rates pooled across workloads · SGLang 0.5.23",
        series=[("Stock SGLang AR", SGLANG_LIGHT), ("Stock DFlash2 block 8", SGLANG), ("SGLang + AX Engine", AX_DARK)],
        panels=[{"title": "C1 · 10 requests", "categories": ["All workloads"],
                 "values": [[54.41], [124.50], [156.87]], "suffix": [[None], [None], ["tree 64"]]},
                {"title": "C8 · 40 requests", "categories": ["All workloads"],
                 "values": [[388.29], [489.86], [484.78]],
                 "suffix": [[None], [None], ["tree 32 / chain 8"]]}],
        xlabel="End-to-end output tokens per second · same scale in both panels",
        fmt=lambda v: f"{v:,.2f}", headroom=0.66,
        description="At concurrency one, AR 54.41, stock DFlash2 124.50 and AX Engine 156.87 output tokens/s. "
                    "At concurrency eight, 388.29, 489.86 and 484.78.",
    )

    bar_chart(
        OUT / "rtx-pro-6000-27b-batched-trees.svg",
        title="RTX PRO 6000 · Qwen3.8-27B NVFP4 · batched lattice trees",
        subtitle="200 prompts · 256 greedy output tokens · 8 slots · 16-node trees · fused GDN kernels",
        series=[("AX tree 16, chain rounds above one request", AX_LIGHT), ("AX batched trees (AX_BTREE=4)", AX),
                ("AX batched trees + AX_TREE_TEMP=1.55", AX_DARK)],
        panels=[{"title": "C1", "categories": ["Output"], "values": [[235.1], [235.3], [244.1]]},
                {"title": "C2", "categories": ["Output"], "values": [[336.6], [395.1], [407.7]]},
                {"title": "C4", "categories": ["Output"], "values": [[536.8], [678.8], [689.0]]}],
        xlabel="Output tokens per second · same scale across panels", legend_columns=2,
        description="Batched trees gain 17% at two requests and 26% at four over chain rounds; the tree temperature "
                    "adds about 3%.",
    )

    bar_chart(
        OUT / "rtx-pro-6000-flash-next-nvfp4-throughput.svg",
        title="RTX PRO 6000 · Qwen3.8-Flash-Next NVFP4",
        subtitle="128 greedy output tokens per request · two passes per route · 8 prompts at C1, 24 at C8 per workload",
        series=[("Stock AR", SGLANG_LIGHT), ("Stock MTP3", SGLANG), ("AX MTP3", AX), ("AX MTP7", AX_DARK)],
        panels=[
            {"title": "1 concurrent client", "categories": WORKLOADS,
             "values": split("83.1 / 83.8 / 83.7", "183.5 / 164.1 / 134.0", "182.1 / 164.8 / 135.0",
                             "218.9 / 174.0 / 114.7")},
            {"title": "8 concurrent clients", "categories": WORKLOADS,
             "values": split("414.1 / 421.5 / 399.3", "679.0 / 582.6 / 455.4", "594.2 / 572.4 / 405.5",
                             "728.0 / 542.7 / 356.5")},
        ],
        xlabel="End-to-end output tokens per second · each panel has its own scale",
        note="All routes used pinned-host FP8 PLE.",
        share_scale=False,
        description="End-to-end throughput at one and eight concurrent clients by workload and serving route.",
    )

    bar_chart(
        OUT / "rtx-5090-27b-nvfp4-throughput.svg",
        title="GeForce RTX 5090 · Qwen3.8-27B NVFP4",
        subtitle="SGLang 0.5.23 · 128 greedy output tokens per request · two passes · two GPU request slots",
        series=[("Stock SGLang AR", SGLANG_LIGHT), ("Stock DFlash2 block 8", SGLANG), ("SGLang + AX Engine", AX_DARK)],
        panels=[{"title": "C1 · 10 requests", "categories": ["All workloads"],
                 "values": [[57.64], [125.01], [135.18]], "suffix": [[None], [None], ["tree 32"]]},
                {"title": "C2 · 40 requests", "categories": ["All workloads"],
                 "values": [[101.77], [182.38], [181.36]],
                 "suffix": [[None], [None], ["tree 32 / chain 8"]]}],
        xlabel="End-to-end output tokens per second · same scale in both panels",
        fmt=lambda v: f"{v:,.2f}", headroom=0.66,
        description="Concurrency 1: stock AR 57.64, stock DFlash2 125.01, AX Engine 135.18. Concurrency 2: 101.77, "
                    "182.38 and 181.36 output tokens per second.",
    )

    bar_chart(
        OUT / "rtx-5090-27b-batched-trees.svg",
        title="GeForce RTX 5090 · Qwen3.8-27B NVFP4 · trees at low concurrency",
        subtitle="200 prompts · 256 greedy output tokens · 2 slots · AX_SSM_POSITIONS=8 · AX_TREE_TEMP=1.55",
        series=[("AX GDN replay, DFlash2 chain 16", AX_LIGHT), ("AX tree 16, chain 8 above one request", AX),
                ("AX tree 32", AX_MID), ("AX batched trees (AX_BTREE=2)", AX_DARK)],
        panels=[{"title": "C1", "categories": ["Output"],
                 "values": [[187.6], [220.4], [237.8], [220.2]]},
                {"title": "C2", "categories": ["Output"],
                 "values": [[338.5], [307.7], [310.6], [370.6]]}],
        xlabel="Output tokens per second · same scale in both panels", legend_columns=2,
        description="At one request the 32-node tree leads; at two requests batched trees lead by 9.5% over GDN "
                    "replay and 20.4% over chain rounds.",
    )

    bar_chart(
        OUT / "rtx-5090-27b-gdn-replay-throughput.svg",
        title="GeForce RTX 5090 · DFlash2 GDN replay",
        subtitle="Qwen3.8-27B NVFP4 · width-8 chain · 128 output tokens per request",
        series=[("Stock DFlash2", SGLANG), ("AX GDN replay", AX_DARK)],
        panels=[{"title": "C1 · 2 slots", "categories": ["Output"], "values": [[123.21], [124.39]]},
                {"title": "C2 · 2 slots", "categories": ["Output"], "values": [[178.67], [181.19]]},
                {"title": "C8 · 8 slots", "categories": ["Output"], "values": [[None], [389.63]],
                 "missing": "stock launch exceeded GPU memory"}],
        xlabel="Output tokens per second · same scale across panels", fmt=lambda v: f"{v:,.2f}", legend_columns=2,
        description="Concurrency 1, stock 123.21 and replay 124.39. Concurrency 2, stock 178.67 and replay 181.19. "
                    "Concurrency 8, replay 389.63. The stock launch exceeded GPU memory.",
    )

    bar_chart(
        OUT / "rtx-5090-27b-fp8-verify-throughput.svg",
        title="GeForce RTX 5090 · Qwen3.8-27B NVFP4",
        subtitle="DFlash2 GDN replay · 8 concurrent requests · 64 chat prompts × 512 tokens",
        series=[("Default FP8 tactics", AX), ("Candidate FP8 tactics", AX_DARK)],
        panels=[{"title": "Default first", "categories": ["Chat"], "values": [[802.33], [824.01]]},
                {"title": "Candidate first", "categories": ["Chat"], "values": [[807.25], [824.02]]}],
        xlabel="End-to-end output tokens per second",
        note="Complete greedy output matched on 10/64 prompts in each order.",
        fmt=lambda v: f"{v:,.2f}",
        description="End-to-end throughput across both launch orders for native GDN replay and replay with the same "
                    "GPU's qualified FP8 tactics.",
    )

    # NVFP4: the chain 16, tree 32 and both Edge-LLM DFlash2 rows are the same-day rerun of
    # results/thor_batched_trees; AR, MTP3 and vLLM are the earlier runs. The NVFP4 tree runs Triton attention,
    # the SM110 launch default since 0.6.5 (three servers); BF16 keeps FlashInfer attention.
    thor = [("Stock SGLang AR", SGLANG_LIGHT, "13.4 / 13.5 / 13.5", "4.6 / 4.6 / 4.6"),
            ("Edge-LLM AR", EDGE_LIGHT, "13.3 / 13.3 / 13.3", "4.7 / 4.7 / 4.7"),
            ("Stock SGLang MTP3", SGLANG, "36.2 / 35.2 / 27.0", "13.5 / 12.9 / 9.9"),
            ("Edge-LLM MTP3", EDGE, "39.1 / 37.3 / 28.4", "13.8 / 12.9 / 10.2"),
            ("Edge-LLM DFlash2 chain 8", EDGE_MID, "71.3 / 62.8 / 35.1", "30.1 / 25.1 / 14.0"),
            ("Edge-LLM DDTree 32", EDGE_DARK, "70.6 / 68.7 / 43.7", "30.1 / 28.8 / 18.2"),
            ("Stock vLLM DFlash2 chain 8", VLLM, "65.9 / 57.6 / 33.1", "28.7 / 24.4 / 13.6"),
            ("Stock SGLang DFlash2 chain 16", SGLANG_DARK, "93.7 / 73.5 / 30.8", "43.1 / 29.6 / 12.5"),
            ("AX Engine tree 32", AX_DARK, "113.2 / 94.7 / 47.5", "47.5 / 37.6 / 18.3")]
    bar_chart(
        OUT / "jetson-thor-27b-throughput.svg",
        title="Jetson Thor · Qwen3.8-27B",
        subtitle="Concurrency 1 · arm64 · SGLang 0.5.23, vLLM 0.34.0rc1 and TensorRT Edge-LLM 0.12.0 · same checkpoint, drafter, prompts",
        series=[(name, color) for name, color, *_ in thor],
        panels=[{"title": "BF16 · 8 prompts · 384-token limit", "categories": WORKLOADS,
                 "values": split(*[row[3] for row in thor])},
                {"title": "NVFP4 · 12 prompts · 512-token limit", "categories": WORKLOADS,
                 "values": split(*[row[2] for row in thor])}],
        xlabel="Output tokens per second · each precision has its own scale", share_scale=False,
        description="Stock SGLang, stock vLLM, TensorRT Edge-LLM and the add-on, grouped by BF16 or NVFP4 and workload.",
    )

    bar_chart(
        OUT / "jetson-thor-27b-nvfp4-throughput.svg",
        title="Jetson Thor · Qwen3.8-27B NVFP4",
        subtitle="Concurrency 1 · arm64 · SGLang 0.5.23, vLLM 0.34.0rc1 and TensorRT Edge-LLM 0.12.0 · "
                 "12 prompts · 512-token limit",
        series=[(name, color) for name, color, *_ in thor],
        panels=[{"title": "NVFP4", "categories": WORKLOADS, "values": split(*[row[2] for row in thor])}],
        xlabel="Output tokens per second",
        description="Stock SGLang, stock vLLM, TensorRT Edge-LLM and the add-on on one Jetson Thor for NVFP4. "
                    "The AX tree leads Edge-LLM DDTree 32 by 60% on code, 38% on math and 9% on chat.",
    )

    # results/thor_batched_trees: eight slots on Thor-02, vLLM and stock SGLang two servers, AX one and three.
    bar_chart(
        OUT / "jetson-thor-27b-nvfp4-serving-retest.svg",
        title="Jetson Thor · Qwen3.8-27B NVFP4 · one to eight clients",
        subtitle="128 greedy output tokens per request · 8 slots · 8 prompts at C1, 24 otherwise per workload · "
                 "same host",
        series=[("Stock SGLang DFlash2", SGLANG), ("Stock vLLM DFlash2", VLLM), ("AX tree 32, 0.6.3 default", AX),
                ("AX tree 32, batched trees", AX_DARK)],
        panels=[
            vs_vllm({"title": "1 concurrent client", "categories": WORKLOADS,
             "values": split("58.9 / 50.6 / 31.5", "58.2 / 48.2 / 30.1", "89.4 / 75.8 / 41.8",
                             "90.6 / 76.6 / 42.4")}),
            vs_vllm({"title": "2 concurrent clients", "categories": WORKLOADS,
             "values": split("87.1 / 86.7 / 53.9", "85.4 / 86.6 / 49.6", "98.5 / 89.9 / 51.5",
                             "124.3 / 122.0 / 65.5")}),
            vs_vllm({"title": "4 concurrent clients", "categories": WORKLOADS,
             "values": split("131.6 / 145.6 / 87.7", "138.4 / 156.1 / 88.0", "141.2 / 145.8 / 86.6",
                             "214.3 / 200.8 / 104.1")}),
            vs_vllm({"title": "8 concurrent clients", "categories": WORKLOADS,
             "values": split("185.8 / 200.9 / 124.1", "191.5 / 238.5 / 146.3", "203.7 / 215.5 / 128.8",
                             "313.5 / 313.6 / 161.8")}),
        ],
        xlabel="End-to-end output tokens per second · labels: change against stock vLLM · each panel has its own scale",
        share_scale=False, headroom=1.0,
        note="Batched trees: replay chain rounds and one 32-node tree per request for two to eight grouped requests "
             "(the 0.6.4 defaults, FlashInfer attention).",
        description="On one Jetson Thor the AX tree server with batched trees leads stock vLLM DFlash2 and stock "
                    "SGLang DFlash2 on every workload from one to eight clients.",
    )

    bar_chart(
        OUT / "thor-01-fp8-projection-time.svg",
        title="Thor-01 · FP8 projection time reduction",
        subtitle="Synthetic CUDA graph benchmark vs. default cuBLAS · bit-exact BF16",
        series=[("GDN QKVZ", AX), ("Attention QKV", AX_DARK)],
        panels=[{"title": "48 rows", "categories": ["Reduction"], "values": [[4.65], [4.55]]},
                {"title": "64 rows", "categories": ["Reduction"], "values": [[4.49], [5.88]]},
                {"title": "96 rows", "categories": ["Reduction"], "values": [[0.62], [1.70]]},
                {"title": "128 rows", "categories": ["Reduction"], "values": [[0.84], [1.07]]}],
        xlabel="Projection time reduction (%) · same scale across panels",
        fmt=lambda v: f"{v:.2f}%", legend_columns=2, tick_suffix="%",
        description="Bit-exact projection times on synthetic CUDA inputs at 48, 64, 96 and 128 rows, relative to "
                    "default cuBLAS.",
    )

    bar_chart(
        OUT / "dflash-draft-vocab-retest.svg",
        title="Qwen3.8-27B NVFP4 · DFlash2 draft vocabulary subset",
        subtitle="Throughput change with the subset enabled, by launch order · fixed-code retest",
        series=[("Full head first", AX), ("Subset first", AX_DARK)],
        panels=[{"title": "Thor-01", "categories": ["C1", "C2"],
                 "values": [[2.19, 2.33], [-0.29, 0.05]]},
                {"title": "B200", "categories": ["C1", "C8"],
                 "values": [[-1.07, -0.34], [-2.47, -1.47]]}],
        xlabel="Change in output tokens per second vs. the full draft head (%)", fmt=percent, legend_columns=2, tick_suffix="%",
        left_headroom=0.33,
        note="Thor-01 full-first gains came from a slow first server. B200 lanes are untimed; servers varied by up to 2.6%.",
        description="Throughput change from the draft vocabulary subset on Thor-01 and B200 in both launch orders.",
    )

    single = [("Edge-LLM 0.12.0 MTP3", EDGE, "37.2 / 34.7 / 26.4", "89.8 / 90.3 / 67.0"),
              ("Stock SGLang MTP3", SGLANG, "42.3 / 38.8 / 28.9", "96.2 / 92.2 / 65.4"),
              ("Stock vLLM MTP3", VLLM, "42.4 / 41.2 / 31.3", "101.0 / 101.5 / 75.8"),
              ("AX SGLang adaptive MTP + 64K draft vocabulary", AX, "59.8 / 49.1 / 33.6", "123.3 / 103.1 / 70.5"),
              ("AX vLLM adaptive MTP + NVFP4 draft head", AX_DARK, "62.4 / 53.3 / 36.9", "131.4 / 117.2 / 82.7")]
    bar_chart(
        OUT / "jetson-thor-single-flash-next-adaptive-mtp.svg",
        title="One Jetson Thor · Qwen3.8-Flash-Next NVFP4",
        subtitle="Greedy serving · 48 prompts per workload · 256-token limit · PLE table on local NVMe",
        series=[(name, color) for name, color, *_ in single],
        panels=[{"title": "1 concurrent request", "categories": WORKLOADS, "values": split(*[r[2] for r in single])},
                {"title": "4 concurrent requests", "categories": WORKLOADS, "values": split(*[r[3] for r in single])}],
        xlabel="End-to-end output tokens per second · same scale in both panels", legend_columns=2,
        description="Stock MTP on SGLang, vLLM and TensorRT Edge-LLM, and adaptive MTP with the add-ons.",
    )

    bar_chart(
        OUT / "jetson-thor-flash-next-mtp-throughput.svg",
        title="Two Jetson Thor hosts · Qwen3.8-Flash-Next NVFP4",
        subtitle="Concurrency 1 · 24 prompts per workload · 256-token cap · two pipeline stages over 2.5 GbE",
        series=[("Stock SGLang AR", SGLANG_LIGHT), ("Stock SGLang MTP3", SGLANG), ("MTP3 + AX QSA fix", AX),
                ("MTP7 + AX QSA fix", AX_DARK)],
        panels=[{"categories": WORKLOADS,
                 "values": split("18.3 / 19.0 / 19.2", "32.0 / 32.4 / 24.8", "33.3 / 32.5 / 25.7",
                                 "43.1 / 37.5 / 22.8")}],
        xlabel="Output tokens per second",
        description="MTP7 with the QSA fix leads on code and math. MTP3 with the fix leads on chat.",
    )

    bar_chart(
        OUT / "thor-01-dflash-draft-vocab.svg",
        title="Thor-01 · DFlash2 draft vocabulary",
        subtitle="Qwen3.8-27B NVFP4 weight projection and top-k on synthetic inputs",
        series=[("Full · 248,320 rows", AX), ("Subset · 148,736 rows", AX_DARK)],
        panels=[{"categories": ["7", "14", "56"],
                 "values": [[3.738, 2.898, 3.340], [2.224, 1.744, 1.999]]}],
        xlabel="Median CUDA graph time (ms) · draft rows",
        fmt=lambda v: f"{v:.3f}", legend_columns=2,
        description="Median CUDA graph time for the full and reduced draft vocabulary projection and top-k at 7, 14 "
                    "and 56 draft rows.",
    )

    bar_chart(
        OUT / "dflash-draft-vocab-serving.svg",
        title="Qwen3.8-27B NVFP4 · DFlash2 draft vocabulary",
        subtitle="Throughput change with the subset enabled, by launch order",
        series=[("Full head first", AX), ("Subset first", AX_DARK)],
        panels=[
            {"title": "Slot refill · 16 requests",
             "categories": ["Thor-01 · C1", "Thor-01 · C2", "RTX PRO 6000 · C1", "RTX PRO 6000 · C8",
                            "B200 · C1", "B200 · C8"],
             "values": [[0.86, -0.02, 0.43, 0.99, 6.52, 2.46], [0.14, -0.10, 1.75, -0.71, 0.47, -14.03]]},
            {"title": "Fixed groups · 80 requests", "categories": ["B200 · C8"],
             "values": [[-0.38], [-0.09]]},
        ],
        xlabel="Change in output tokens per second vs. the full draft head (%)",
        fmt=percent, legend_columns=2, tick_suffix="%",
        left_headroom=0.33,
        description="Throughput change from the draft vocabulary subset on Thor-01, RTX PRO 6000 and B200 in both "
                    "launch orders, plus the fixed-group B200 retest.",
    )


if __name__ == "__main__":
    main()
