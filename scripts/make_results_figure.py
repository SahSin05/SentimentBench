"""Render docs/benchmark.png from training_report.json.

Usage:  python scripts/make_results_figure.py
Needs:  matplotlib (already in requirements.txt)
Every number in the figure is read from the report; nothing is hard-coded.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "training_report.json"
OUT = ROOT / "docs" / "benchmark.png"

BG, PANEL, TEXT, MUTED, GRID = "#0B0F17", "#0F131B", "#E8ECF4", "#98A2B8", "#222A3A"
COLORS = {"Naive Bayes": "#F2B84B", "BERT": "#4DB6FF", "FinBERT": "#E07CFF", "Ensemble": "#E8ECF4"}
MODELS = list(COLORS)

rep = json.loads(REPORT.read_text(encoding="utf-8"))
m, src = rep["models"], rep["by_source"]
n_test = rep["dataset"]["splits"][2]

plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(1, 3, figsize=(15, 4.9), facecolor=BG, gridspec_kw={"width_ratios": [1.5, 1, 1]})


def style(ax, title, sub):
    ax.set_facecolor(PANEL)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_title(title, loc="left", color=TEXT, fontsize=12.5, fontweight="bold", pad=24)
    ax.text(0, 1.035, sub, transform=ax.transAxes, color=MUTED, fontsize=9.2, va="bottom")


# 1 - headline metrics
ax = axes[0]
metrics = [("acc", "Accuracy"), ("f1", "Macro-F1"), ("auc", "ROC-AUC"), ("mcc", "MCC")]
x = np.arange(len(metrics))
w = 0.2
for i, name in enumerate(MODELS):
    vals = [m[name][k] for k, _ in metrics]
    bars = ax.bar(x + (i - 1.5) * w, vals, w * 0.92, color=COLORS[name], label=name)
    if name in ("Naive Bayes", "FinBERT"):
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", fontsize=7.6, color=MUTED)
ax.set_xticks(x, [l for _, l in metrics])
ax.set_ylim(0, 1.08)
style(ax, "Held-out test performance", f"n = {n_test:,} sentences, higher is better")
ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=9, labelcolor=TEXT,
          handlelength=1, columnspacing=1.2)

# 2 - calibration
ax = axes[1]
x = np.arange(len(MODELS))
raw = [m[n]["ece_raw"] for n in MODELS]
cal = [m[n]["ece"] for n in MODELS]
ax.bar(x - 0.19, raw, 0.34, color="#3A4458", label="Raw")
ax.bar(x + 0.19, cal, 0.34, color=[COLORS[n] for n in MODELS], label="Temperature-scaled")
for xi, (r, c) in enumerate(zip(raw, cal)):
    ax.text(xi - 0.19, r + 0.002, f"{r:.3f}", ha="center", fontsize=7.6, color=MUTED)
    ax.text(xi + 0.19, c + 0.002, f"{c:.3f}", ha="center", fontsize=7.6, color=TEXT)
ax.set_xticks(x, ["NB", "BERT", "FinBERT", "Ensemble"])
ax.set_ylim(0, max(raw + cal) * 1.2)
style(ax, "Calibration (ECE)", "expected calibration error, lower is better")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#3A4458", label="Raw"), Patch(color="#98A2B8", label="Temperature-scaled (model colour)")],
          frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=8.6, labelcolor=TEXT,
          handlelength=1, columnspacing=1.0)

# 3 - by source
ax = axes[2]
sources = [("financial_phrasebank", "Financial\nPhraseBank"), ("twitter_financial_news", "Twitter\nfinance news")]
x = np.arange(len(sources))
for i, name in enumerate(MODELS):
    vals = [src[name][k]["f1"] for k, _ in sources]
    ax.bar(x + (i - 1.5) * w, vals, w * 0.92, color=COLORS[name])
    if name in ("Naive Bayes", "FinBERT"):
        for xi, v in zip(x + (i - 1.5) * w, vals):
            ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=7.6, color=MUTED)
ax.set_xticks(x, [l for _, l in sources])
ax.set_ylim(0, 1.08)
ns = [src["FinBERT"][k]["n"] for k, _ in sources]
style(ax, "Macro-F1 by data source", f"test rows: {ns[0]:,} PhraseBank / {ns[1]:,} Twitter")

fig.subplots_adjust(left=0.04, right=0.99, top=0.82, bottom=0.17, wspace=0.22)
OUT.parent.mkdir(exist_ok=True)
fig.savefig(OUT, dpi=170, facecolor=BG)
print("wrote", OUT)
