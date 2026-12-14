"""Turn results/*.csv into the figures used in the report and slides.

    python benchmarks/plot_results.py   ->  results/figures/*.png
"""
from __future__ import annotations

import csv
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common import RESULTS, SCENARIOS  # noqa: E402

FIG = os.path.join(RESULTS, "figures")
SURFACE = "#fbfaf6"
INK = "#2b2f33"
MUTED = "#6b7076"
GRID = "#e4e1d8"
# validated categorical palette (fixed order; colour follows the scheduler)
COLOR = {"adaptive": "#008a7e", "continuous": "#c96a45", "chunked": "#3f78b5",
         "static": "#b8862b", "dynamic": "#9a5f9e"}
MARK = {"adaptive": "o", "continuous": "s", "chunked": "^", "static": "D", "dynamic": "v"}
NAME = {"adaptive": "Adaptive (ours)", "continuous": "Continuous (vLLM-style)",
        "chunked": "Chunked, fixed 512", "static": "Static", "dynamic": "Dynamic"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.titlelocation": "left", "legend.frameon": False,
})


def load(name):
    with open(os.path.join(RESULTS, name)) as f:
        return list(csv.DictReader(f))


def f(r, k):
    return float(r[k])


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def line_by_scheduler(rows, metric, ylabel, title, fname, logy=False, scale=1.0, ref=None,
                      order=("static", "dynamic", "continuous", "chunked", "adaptive")):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    by = defaultdict(list)
    for r in rows:
        by[r["label"]].append((f(r, "rate"), f(r, metric) * scale))
    for name in order:
        if name not in by:
            continue
        pts = sorted(by[name])
        x, y = zip(*pts)
        lw = 2.6 if name == "adaptive" else 2.0
        ax.plot(x, y, color=COLOR[name], lw=lw, marker=MARK[name], ms=7,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=NAME[name], zorder=3)
    if ref is not None:
        ax.axhline(ref[0], color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.text(ax.get_xlim()[0] if False else min(x for x, _ in by["adaptive"]), ref[0],
                f" {ref[1]}", color=MUTED, va="bottom", fontsize=9)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel("Request rate (requests / second)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="best", fontsize=9.5)
    save(fig, fname)


def fig_load():
    rows = load("e1_load_sweep.csv")
    line_by_scheduler(rows, "slo_attainment", "Requests meeting SLO (%)",
                      "SLO attainment as load grows", "fig_slo_vs_rate.png", scale=100,
                      ref=(90, "90% target"))
    line_by_scheduler([r for r in rows if r["label"] not in ("static", "dynamic")],
                      "ttft_p99", "p99 time to first token (s, log)",
                      "Tail time-to-first-token", "fig_ttft_p99.png", logy=True,
                      ref=(2.0, "TTFT SLO = 2 s"))
    line_by_scheduler([r for r in rows if r["label"] not in ("static", "dynamic")],
                      "throughput_tok_s", "Output tokens / second",
                      "Throughput", "fig_throughput.png")
    # ITL bars at a high-load point
    rate = 4.5
    sel = {r["label"]: r for r in rows if f(r, "rate") == rate}
    names = [n for n in ("continuous", "chunked", "adaptive") if n in sel]
    vals = [f(sel[n], "itl_p99") * 1000 for n in names]
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    bars = ax.barh([NAME[n] for n in names], vals, color=[COLOR[n] for n in names],
                   height=0.55, edgecolor=SURFACE, linewidth=2)
    for b, v in zip(bars, vals):
        ax.text(v + 4, b.get_y() + b.get_height() / 2, f"{v:.0f} ms", va="center",
                color=INK, fontsize=11)
    ax.set_xlabel("p99 gap between consecutive tokens (ms)")
    ax.set_title(f"Generation stalls at {rate} req/s")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(vals) * 1.25)
    save(fig, "fig_itl_stall.png")


def fig_budget():
    rows = load("e2_budget.csv")
    scs = list(SCENARIOS)
    fig, axes = plt.subplots(1, len(scs), figsize=(12.5, 3.9), sharey=True)
    for ax, sc in zip(axes, scs):
        rs = [r for r in rows if r["scenario"] == sc]
        fixed = sorted([r for r in rs if r["label"].startswith("fixed")], key=lambda r: f(r, "budget"))
        ada = [r for r in rs if r["label"] == "adaptive"][0]
        labels = [r["label"].replace("fixed ", "") for r in fixed] + ["ours"]
        vals = [f(r, "slo_attainment") * 100 for r in fixed] + [f(ada, "slo_attainment") * 100]
        cols = [COLOR["chunked"]] * len(fixed) + [COLOR["adaptive"]]
        bars = ax.bar(labels, vals, color=cols, width=0.68, edgecolor=SURFACE, linewidth=2)
        best = int(np.argmax(vals[:-1]))
        for i, (b, v) in enumerate(zip(bars, vals)):
            if i == best or i == len(vals) - 1:
                ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.0f}%", ha="center",
                        fontsize=9.5, color=INK)
        spec = SCENARIOS[sc]
        ax.set_title(f"{spec['label'].split(',')[0]}\n{spec['label'].split(', ')[1]} · {spec['high']:g} req/s",
                     fontsize=10.5)
        ax.set_xlabel("fixed token budget  ·  ours = adaptive")
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, 112)
    axes[0].set_ylabel("Requests meeting SLO (%)")
    fig.suptitle("The best fixed budget changes with hardware and workload; adaptive tracks it",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK, y=1.04)
    save(fig, "fig_budget_robustness.png")


def fig_ablation():
    rows = load("e4_ablation.csv")
    by = defaultdict(list)
    order = []
    for r in rows:
        if r["label"] not in by:
            order.append(r["label"])
        by[r["label"]].append((f(r, "slo_attainment") * 100, f(r, "preemptions")))
    labels = order[::-1]
    slo = [np.mean([a for a, _ in by[k]]) for k in labels]
    pre = [np.mean([b for _, b in by[k]]) for k in labels]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True,
                             gridspec_kw={"width_ratios": [1.4, 1]})
    cols = [COLOR["adaptive"] if k == "adaptive (full)" else "#a9b4b2" for k in labels]
    for ax, vals, title, fmt in [(axes[0], slo, "Requests meeting SLO (%)", "{:.1f}%"),
                                 (axes[1], pre, "Preemptions per run", "{:.0f}")]:
        bars = ax.barh(labels, vals, color=cols, height=0.6, edgecolor=SURFACE, linewidth=2)
        for b, v in zip(bars, vals):
            ax.text(v + max(vals) * 0.015, b.get_y() + b.get_height() / 2, fmt.format(v),
                    va="center", fontsize=9.5, color=INK)
        ax.set_title(title, fontsize=11.5)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(vals) * 1.2)
    fig.suptitle("Ablation at 5 req/s (A100 + Llama-2-7B, mean of 3 seeds)", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", color=INK, y=1.03)
    save(fig, "fig_ablation.png")


def fig_burst():
    rows = load("e3_burst.csv")
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    names = ["continuous", "chunked", "adaptive"]
    cvs = sorted({f(r, "burstiness") for r in rows})
    w = 0.26
    for i, n in enumerate(names):
        vals = [f(r, "slo_attainment") * 100 for cv in cvs for r in rows
                if r["label"] == n and f(r, "burstiness") == cv]
        ax.bar(np.arange(len(cvs)) + (i - 1) * w, vals, width=w, color=COLOR[n],
               edgecolor=SURFACE, linewidth=2, label=NAME[n].replace("fixed 512", "fixed 256"))
    ax.set_xticks(range(len(cvs)), [f"CV = {c:g}" for c in cvs])
    ax.set_ylabel("Requests meeting SLO (%)")
    ax.set_xlabel("Burstiness of arrivals (1 = Poisson)")
    ax.set_title("Bursty traffic at 4 req/s")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=9.5, loc="upper right")
    save(fig, "fig_burst.png")


def fig_timeline():
    rows = load("e5_timeline.csv")
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.4), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1]})
    for n in ["continuous", "chunked", "adaptive"]:
        rs = [r for r in rows if r["scheduler"] == n]
        t = np.array([f(r, "t") for r in rs])
        q = np.array([f(r, "waiting") for r in rs])
        axes[1].plot(t, q, color=COLOR[n], lw=1.8,
                     label=NAME[n].replace("fixed 512", "fixed 256"))
        if n == "adaptive":
            b = np.array([f(r, "budget") for r in rs])
            k = max(1, len(b) // 900)
            tb = t[: len(b) // k * k].reshape(-1, k).mean(1)
            bb = b[: len(b) // k * k].reshape(-1, k).mean(1)
            axes[0].plot(tb, bb, color=COLOR[n], lw=1.6)
    axes[0].axhline(256, color=COLOR["chunked"], lw=1.2, ls=(0, (4, 3)))
    axes[0].text(2, 256, " fixed budget 256", color=COLOR["chunked"], va="bottom", fontsize=9)
    for ax in axes:
        ax.axvspan(60, 90, color="#efe8da", zorder=0)
    axes[0].text(75, axes[0].get_ylim()[1] * 0.92, "burst: 8 req/s", ha="center",
                 color=MUTED, fontsize=9.5)
    axes[0].set_ylabel("tokens / step")
    axes[0].set_title("Adaptive token budget per step")
    axes[1].set_ylabel("requests waiting")
    axes[1].set_title("Queue length")
    axes[1].set_xlabel("time (s)")
    axes[1].legend(fontsize=9, loc="upper right")
    save(fig, "fig_timeline.png")


def fig_roofline():
    """Why a knee exists: step time as prefill tokens are added to a decode batch."""
    cost = SCENARIOS["a100_llama7b_chat"]["cost"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    p = np.arange(0, 1601, 16)
    shades = ["#9fcfc9", "#4fa89f", "#008a7e"]
    for (n, ctx), c in zip([(16, 600), (48, 800), (96, 900)], shades):
        dec = [(1, ctx)] * n
        t = [cost.step_time(dec + ([(int(x), 0)] if x else [])) * 1000 for x in p]
        ax.plot(p, t, color=c, lw=2.2, label=f"{n} decoding requests")
        _, comp, mem = cost.breakdown(dec)
        knee = next(int(x) for x in p if cost.breakdown(dec + [(int(x), 0)])[1] >
                    cost.breakdown(dec + [(int(x), 0)])[2])
        tk = cost.step_time(dec + [(knee, 0)]) * 1000
        ax.plot([knee], [tk], marker="o", ms=8, color=c, markeredgecolor=SURFACE, markeredgewidth=1.5)
        ax.annotate(f"knee ≈ {knee}", (knee, tk), xytext=(8, -16), textcoords="offset points",
                    fontsize=9, color=INK)
    ax.set_xlabel("Prompt (prefill) tokens added to the step")
    ax.set_ylabel("Step time (ms)")
    ax.set_title("Prefill rides free until the knee")
    ax.legend(fontsize=9.5, loc="upper left")
    save(fig, "fig_roofline.png")


if __name__ == "__main__":
    fig_roofline()
    fig_load()
    fig_budget()
    fig_ablation()
    fig_burst()
    fig_timeline()
