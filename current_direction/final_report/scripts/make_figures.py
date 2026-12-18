"""Figures for the December 18 final report (vector PDF, text kept as text).

fig_rq1_size.pdf   RQ1: within-cell AUC against judge size, first 8 vs last 8 steps, gpt-oss-120b beside.
fig_rq2_steps.pdf  RQ2: within-cell AUC against the steps shown (first 25/50/75/100 of every 100), two judges, floor.
                   Points are offset 3 units left/right on x so the two judges do not overlap.

Inputs (read only):
  current_direction/exploration/results/rq1_results.json        (RQ1, 95% task-bootstrap ranges, 2,000 resamples)
  current_direction/final_report/results/finish_signal_check.json (RQ2 gate numbers, 20,000 resamples;
                                                                   reproduces the gate_R*.json files exactly)
Usage: python current_direction/final_report/scripts/make_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "current_direction/final_report/figures"
OUT.mkdir(parents=True, exist_ok=True)

# Reference palette (dataviz skill): slots 1-2, already validated on a white surface.
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#ececec"

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,          # TrueType: labels stay selectable text
    "font.family": "DejaVu Sans", "font.size": 7.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
})
SIZE = (3.2, 2.2)


def errbar(ax, x, y, lo, hi, color, marker, filled=True, z=3):
    ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="none", ecolor=color, elinewidth=1.0, capsize=2.2,
                capthick=1.0, zorder=z)
    ax.plot(x, y, marker=marker, ms=5.2, mew=1.2, color=color, mfc=color if filled else "white",
            linestyle="none", zorder=z + 1)


# ---------------------------------------------------------------- RQ1
r1 = json.load(open(ROOT / "current_direction/exploration/results/rq1_results.json"))
sizes = ["0.6b", "1.7b", "4b", "8b", "14b", "32b"]
xs = np.log2([0.6, 1.7, 4, 8, 14, 32])
x_oss = xs[-1] + 1.55
series = [("primary_step8_q1", "step8_q1_vs_32b", BLUE, "o"),
          ("end_of_run_q1", "end_q1_vs_32b", ORANGE, "s")]

fig, ax = plt.subplots(figsize=SIZE)
ax.axhline(0.5, color=INK2, lw=0.8, ls=(0, (2, 2)), zorder=1)
ax.text((xs[0] + xs[1]) / 2, 0.503, "chance", color=INK2, fontsize=6.5, ha="center", va="bottom")
for key, oss_key, col, mk in series:
    s = r1[key]["sizes"]
    y = np.array([s[k]["auc"] for k in sizes])
    lo = np.array([s[k]["tasks95"][0] for k in sizes])
    hi = np.array([s[k]["tasks95"][1] for k in sizes])
    ax.plot(xs, y, color=col, lw=1.6, zorder=2)
    for i in range(len(xs)):
        errbar(ax, xs[i], y[i], lo[i], hi[i], col, mk)
    o = r1["gpt_oss_120b"]["direct"][oss_key]
    errbar(ax, x_oss, o["a"], o["a_tasks95"][0], o["a_tasks95"][1], col, mk)
ax.axvline(xs[-1] + 0.78, color=GRID, lw=1.0, zorder=0)
n8, nend = r1["primary_step8_q1"]["n_cells"], r1["end_of_run_q1"]["n_cells"]
ax.text(xs[1], 0.712, f"Last 8 steps of a run\n(n = {nend} cells)", color=INK, fontsize=6.8, ha="center", va="bottom")
ax.text(xs[2] + 0.3, 0.452, f"First 8 steps of a run (n = {n8} cells)", color=INK, fontsize=6.8, ha="center", va="top")
ax.set_xticks(list(xs) + [x_oss])
ax.set_xticklabels(["0.6B", "1.7B", "4B", "8B", "14B", "32B", "gpt-oss\n120b"])
ax.set_xlim(xs[0] - 0.45, x_oss + 0.6)
ax.set_ylim(0.42, 0.75)
ax.set_xlabel("Judge: Qwen3 size (log scale), then gpt-oss-120b", labelpad=2)
ax.set_ylabel("Within-cell AUC")
ax.yaxis.grid(True, color=GRID, lw=0.5)
ax.set_axisbelow(True)
fig.tight_layout(pad=0.3)
fig.savefig(OUT / "fig_rq1_size.pdf", metadata={"CreationDate": None})
plt.close(fig)

# ---------------------------------------------------------------- RQ2
r2 = json.load(open(ROOT / "current_direction/final_report/results/finish_signal_check.json"))["all_runs"]
fl = r2["floor"]
shares = [25, 50, 75, 100]
judges = [("qwen3.8-27b", "Qwen3.8-27B", BLUE, "o", -3.0), ("haiku-4.5", "Claude Haiku 4.5", ORANGE, "s", 3.0)]

fig, ax = plt.subplots(figsize=SIZE)
ax.axhspan(fl["range95"][0], fl["range95"][1], color=BAND, zorder=0, lw=0)
ax.axhline(fl["auc"], color=INK2, lw=0.9, zorder=1)
ax.text(104.0, fl["auc"] + 0.004, "step count\nalone (floor)", color=INK2, fontsize=6.3, ha="left", va="bottom",
        linespacing=0.95)
ax.axhline(0.5, color=INK2, lw=0.8, ls=(0, (2, 2)), zorder=1)
ax.text(104.0, 0.497, "chance", color=INK2, fontsize=6.3, ha="left", va="top")
handles = []
for key, label, col, mk, dx in judges:
    pts = [(sh, r2.get(f"{key}_steps_1_{sh}")) for sh in shares]
    pts = [(sh, p) for sh, p in pts if p]
    x = np.array([sh + dx for sh, _ in pts])
    y = np.array([p["auc"] for _, p in pts])
    ax.plot(x, y, color=col, lw=1.6, zorder=2)
    for (sh, p), xi in zip(pts, x):
        errbar(ax, xi, p["auc"], p["range95"][0], p["range95"][1], col, mk, filled=p["above_floor"])
    handles.append(plt.Line2D([], [], color=col, marker=mk, lw=1.6, ms=5.2, label=label))
n_cells = fl["cells"]; n_tasks = fl["tasks"]
ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=6.8, handlelength=2.0,
          title=f"n = {n_cells} cells, {n_tasks} tasks (each point)", title_fontsize=6.3)
ax.set_xticks(shares)
ax.set_xticklabels(["25%", "50%", "75%", "100%"])
ax.set_xlim(14, 115)
ax.set_ylim(0.45, 0.78)
ax.set_xlabel("Share of the run's steps shown to the judge (first X%)", labelpad=2)
ax.set_ylabel("Within-cell AUC")
ax.yaxis.grid(True, color=GRID, lw=0.5)
ax.set_axisbelow(True)
fig.tight_layout(pad=0.3)
fig.savefig(OUT / "fig_rq2_steps.pdf", metadata={"CreationDate": None})
plt.close(fig)
print("wrote", OUT / "fig_rq1_size.pdf", OUT / "fig_rq2_steps.pdf")
