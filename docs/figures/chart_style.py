"""Deterministic benchmark SVGs with selectable text and accessible titles."""
import math
import os
import re
from html import escape
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

BACKGROUND = "#f5f8fc"
INK = "#14243b"
MUTED = "#485971"
GRID = "#d6dfec"
AXIS = "#8191a3"
AX_LIGHT = "#91d7b7"
AX = "#37b67c"
AX_MID = "#1f8a56"
AX_DARK = "#0b5d36"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "svg.fonttype": "none",
    "svg.hashsalt": "ax-engine-charts",
    "axes.edgecolor": AXIS,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
})

def versioned(name, version):
    """Engine label with a v-prefixed release, such as SGLang v1.0.0."""
    text = str(version)
    if not text.lower().startswith("v"):
        text = f"v{text}"
    return f"{name} {text}"


WIDTH = 10.5        # inches
BAR = 0.19          # bar thickness, inches
GAP = 0.20          # space between categories, inches


def number(value, digits=1):
    return f"{value:,.{digits}f}"


def percent(value, digits=2):
    return f"{value:+.{digits}f}%".replace("-", "−")


def bar_chart(path, *, title, subtitle, series, panels, xlabel, note=None, description=None,
              fmt=number, share_scale=True, xmax=None, legend_columns=4, tick_suffix="",
              headroom=0.16, left_headroom=0.12, xticks=None):
    """series: [(label, color)]; panels: [{"title", "categories", "values": [[per series]], "suffix"}].

    values[s][c] is the value of series s in category c, or None when the route did not run.
    A panel may select its own ordered subset of the legend's series, with values in that order.
    "missing" gives the text shown for a None bar, "suffix" an optional text appended to each label
    (same shape as values). Headroom is padding past the extreme bars as a fraction of the axis span.
    """
    n_series = max(len(p.get("series", series)) for p in panels)
    n_cat = max(len(p["categories"]) for p in panels)
    group = n_series * BAR + GAP
    plot_h = n_cat * group
    legend_rows = math.ceil(len(series) / legend_columns)
    top = 0.95 + 0.26 * legend_rows + 0.35          # title, subtitle, legend, panel titles
    bottom = 0.72 + (0.28 if note else 0)
    height = top + plot_h + bottom
    fig = plt.figure(figsize=(WIDTH, height), facecolor=BACKGROUND)

    left_label = 1.25 if max(len(c) for p in panels for c in p["categories"]) > 6 else 0.75
    panel_gap = 0.35
    usable = WIDTH - 0.35 - len(panels) * left_label - (len(panels) - 1) * panel_gap - 0.25
    panel_w = usable / len(panels)

    values = [v for p in panels for row in p["values"] for v in row if v is not None]
    lo = min(0.0, min(values))
    hi = xmax if xmax is not None else max(values)
    span = (hi - lo) or 1.0

    fig.text(0.35 / WIDTH, 1 - 0.38 / height, title, fontsize=15, fontweight="bold", color=INK)
    fig.text(0.35 / WIDTH, 1 - 0.65 / height, subtitle, fontsize=9.5, color=MUTED)
    for i, (label, color) in enumerate(series):
        row, col = divmod(i, legend_columns)
        x = 0.35 + col * (WIDTH - 0.7) / legend_columns
        y = 0.98 + 0.26 * row
        fig.patches.append(plt.Rectangle((x / WIDTH, 1 - (y + 0.06) / height), 0.22 / WIDTH, 0.12 / height,
                                         transform=fig.transFigure, color=color))
        fig.text((x + 0.3) / WIDTH, 1 - (y + 0.01) / height, label, fontsize=9, color=INK, va="center")

    x0 = 0.35
    for p in panels:
        x0 += left_label
        ax = fig.add_axes([x0 / WIDTH, bottom / height, panel_w / WIDTH, plot_h / height])
        x0 += panel_w + panel_gap
        ax.set_facecolor(BACKGROUND)
        pv = [v for row in p["values"] for v in row if v is not None]
        p_lo = lo if share_scale else min(0.0, min(pv))
        p_hi = hi if share_scale else max(pv)
        p_span = (p_hi - p_lo) or 1.0
        ax.set_xlim(p_lo - (left_headroom * p_span if p_lo < 0 else 0), p_hi + headroom * p_span)
        ax.set_ylim(plot_h, 0)
        cats = p["categories"]
        panel_series = p.get("series", series)
        group_padding = (group - len(panel_series) * BAR) / 2
        for c, cat in enumerate(cats):
            for s, (label, color) in enumerate(panel_series):
                v = p["values"][s][c]
                y = c * group + group_padding + s * BAR + BAR / 2
                if v is None:
                    text = p.get("missing")
                    if text:
                        ax.text(0, y, " " + text, fontsize=7.7, color=MUTED, va="center", style="italic")
                    continue
                ax.barh(y, v, height=BAR * 0.86, color=color, zorder=2)
                label_text = fmt(v)
                suffix = p.get("suffix")
                if suffix and suffix[s][c]:
                    label_text += f" · {suffix[s][c]}"
                pad = 0.008 * (ax.get_xlim()[1] - ax.get_xlim()[0])
                ax.text(v + (pad if v >= 0 else -pad), y, label_text, fontsize=7.7, color=INK, va="center",
                        ha="left" if v >= 0 else "right", zorder=3)
        ax.set_yticks([c * group + GAP / 2 + n_series * BAR / 2 for c in range(len(cats))])
        ax.set_yticklabels(cats, fontsize=9)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", labelsize=8.5, length=0)
        if xticks is not None:
            ax.set_xticks(xticks)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v:,.12g}{tick_suffix}".replace("-", "−")))
        ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
        for side in ("top", "right", "bottom"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color(AXIS)
        if p_lo < 0:
            ax.axvline(0, color=AXIS, linewidth=0.8, zorder=1)
        if p.get("title"):
            ax.set_title(p["title"], loc="left", fontsize=10.5, fontweight="bold", color=INK, pad=8)
    fig.text(0.5, (bottom - 0.5) / height, xlabel, fontsize=9, color=MUTED, ha="center")
    if note:
        fig.text(0.35 / WIDTH, 0.12 / height, note, fontsize=8.5, color=MUTED)
    save_chart(fig, path, title, description or subtitle)


def dot_chart(path, *, title, subtitle, series, panels, xlabel, note=None, description=None,
              fmt=number, share_scale=True):
    """Draw measured values as rings, using the same panel data as bar_chart."""
    margin, panel_gap = 20, 24
    top = 89
    row_height = 20
    category_count = max(len(p["categories"]) for p in panels)
    group_heading = 23 if category_count > 1 else 0
    group_height = group_heading + row_height * max(len(p.get("series", series)) for p in panels)
    plot_height = category_count * group_height
    bottom = top + plot_height
    height = bottom + (76 if note else 59)
    paper, grid = "#ffffff", "#d9e4ec"
    green, highlight = "#006348", "#e2f5eb"
    label_size = 10.5
    fig = plt.figure(facecolor=paper)

    def label(x, y, value, **kwargs):
        return fig.text(x / width, 1 - y / height, value, va="center", **kwargs)

    def value_label(panel, s, c, v):
        if v is None:
            return panel.get("missing", "No result")
        suffix = panel.get("suffix")
        return f"{fmt(v)} · {suffix[s][c]}" if suffix and suffix[s][c] else fmt(v)

    def extent(values):
        low, high = min(0, min(values, default=0)), max(0, max(values, default=0))
        pad = (high - low or 1) * 0.04
        return low - pad if low < 0 else 0, high + pad

    panel_values = [[v for row in p["values"] for v in row if v is not None] for p in panels]
    shared_extent = extent([v for values in panel_values for v in values])
    renderer = fig.canvas.get_renderer()

    def text_width(value, size=label_size, weight="bold"):
        font = matplotlib.font_manager.FontProperties(size=size, weight=weight)
        pixels, _, _ = renderer.get_text_width_height_descent(value, font, ismath=False)
        return pixels * 72 / fig.dpi

    left = 18 + max(text_width(name) for p in panels for name, _ in p.get("series", series))
    right = 18 + max(
        text_width(value_label(p, s, c, v))
        for p in panels for s, row in enumerate(p["values"]) for c, v in enumerate(row)
    )
    gutters = 2 * margin + (len(panels) - 1) * panel_gap
    # Keep room for scale labels on plots with long route names or comparison values.
    width = math.ceil(max(
        840, gutters + len(panels) * (left + 122 + right),
        2 * margin + max(text_width(title, 21), text_width(subtitle, 11, "normal"),
                         text_width(xlabel, 10, "normal"), text_width(note or "", 10, "normal")),
    ))
    panel_width = (width - gutters) / len(panels)
    fig.set_size_inches(width / 72, height / 72)
    label(margin, 29, title, color=INK, fontsize=21, fontweight="bold")
    label(margin, 52, subtitle, color=MUTED, fontsize=11)
    for i, (panel, values) in enumerate(zip(panels, panel_values, strict=True)):
        start = margin + i * (panel_width + panel_gap)
        end = start + panel_width
        categories = panel["categories"]
        routes = panel.get("series", series)
        label(start, 76, panel.get("title", ""), color=INK, fontsize=14, fontweight="bold")
        if len(categories) == 1:
            label(end - 7, 76, categories[0], color=MUTED, fontsize=10, ha="right")

        axis = fig.add_axes([(start + left) / width, 1 - bottom / height,
                             (panel_width - left - right) / width, plot_height / height],
                            facecolor="none")
        locator = matplotlib.ticker.MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10])
        ticks = locator.tick_values(*(shared_extent if share_scale else extent(values)))
        axis.set(xlim=(ticks[0], ticks[-1]), ylim=(plot_height, 0), xticks=ticks, yticks=[])
        axis.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.6g}"))
        axis.tick_params(axis="x", length=0, pad=5, labelsize=9)
        axis.set_axisbelow(True)
        axis.grid(axis="x", color=grid, linewidth=0.7)
        axis.spines[:].set_visible(False)

        for c, category in enumerate(categories):
            y = c * group_height
            if len(categories) > 1:
                label(start + 7, top + y + group_heading / 2, category.replace("\n", " · "),
                      color=MUTED, fontsize=label_size, fontweight="bold")
                y += group_heading
            for s, (name, color) in enumerate(routes):
                v = panel["values"][s][c]
                is_ax = color in (AX_LIGHT, AX, AX_MID, AX_DARK)
                text_color = green if is_ax else INK
                if is_ax:
                    fig.patches.append(FancyBboxPatch(
                        (start / width, 1 - (top + y + row_height - 1) / height),
                        panel_width / width, (row_height - 2) / height,
                        boxstyle="round,pad=0,rounding_size=4",
                        mutation_aspect=width / height, mutation_scale=1 / width,
                        transform=fig.transFigure, facecolor=highlight, edgecolor="none", zorder=-1,
                    ))
                center = y + row_height / 2
                label(start + 7, top + center, name, color=text_color, fontsize=label_size,
                      fontweight="bold" if is_ax else "normal")
                label(end - 7, top + center, value_label(panel, s, c, v), ha="right",
                      color=text_color if v is not None else MUTED, fontsize=label_size,
                      fontweight="bold" if v is not None else "normal")
                if v is not None:
                    axis.plot(v, center, marker="o", markersize=6.5, markeredgewidth=1.7,
                              markerfacecolor=highlight if is_ax else paper,
                              markeredgecolor=green if is_ax else "#526b80", clip_on=False)
                y += row_height

    rule_y = 1 - (bottom + 26) / height
    fig.add_artist(plt.Line2D([margin / width, 1 - margin / width], [rule_y, rule_y],
                             transform=fig.transFigure, color=grid, linewidth=0.8))
    label(margin, bottom + 42, xlabel, color=MUTED, fontsize=10)
    if note:
        label(margin, bottom + 60, note, color=MUTED, fontsize=10)
    save_chart(fig, path, title, description or subtitle)


def save_chart(fig, path, title, description):
    fig.savefig(path, facecolor=fig.get_facecolor(), metadata={"Title": title, "Description": description,
                                                       "Date": None, "Creator": None})
    preview = os.environ.get("CHART_PREVIEW")
    if preview:
        fig.savefig(os.path.join(preview, os.path.basename(str(path)).replace(".svg", ".png")), dpi=90,
                    facecolor=fig.get_facecolor())
    plt.close(fig)
    path = Path(path)
    svg = path.read_text(encoding="utf-8")
    svg = re.sub(
        r"<svg\b[^>]*>",
        lambda match: match[0][:-1] + ' role="img" aria-labelledby="chart-title" aria-describedby="chart-desc">\n'
        + f' <title id="chart-title">{escape(title)}</title>\n'
        + f' <desc id="chart-desc">{escape(description)}</desc>',
        svg,
        count=1,
    )
    # Preserve a sans-serif fallback when the viewer has no DejaVu Sans installation.
    svg = svg.replace("font-family: 'DejaVu Sans'",
                      "font-family: 'DejaVu Sans', 'Helvetica Neue', Helvetica, Arial, sans-serif")
    path.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n", encoding="utf-8")
