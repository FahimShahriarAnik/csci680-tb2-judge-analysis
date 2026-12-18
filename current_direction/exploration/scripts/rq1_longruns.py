"""Follow-up to RQ1: does the step-8 judge beat chance on runs that last at least 16 steps?

Usage: python -I rq1_longruns.py            (writes results/rq1_longruns_step8.{json,png})

Runs: block-B TB2 runs with a trajectory and >= 16 agent steps, in cells mixed over all tries;
cells are then kept if still mixed among those runs (2,361 runs, 544 cells, 71 tasks). These are the
runs a halfway cut at >= step 8 would use. Scores are the existing step-8 q1 scores (judge_run5*.py).
Within-cell AUC, 95% ranges from 2,000 cell and task bootstrap resamples. Bars start at 0.5 (chance).
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
D = ROOT / "datasets/derived/tb2"
OUT = ROOT / "current_direction/exploration/results"
KEY = ["m", "task", "harness"]
JUDGES = [("qwen3-0.6b-q4_K_M", "0.6B"), ("qwen3-1.7b-q4_K_M", "1.7B"), ("qwen3-4b-q4_K_M", "4B"),
          ("qwen3-8b-q4_K_M", "8B"), ("qwen3-14b-q4_K_M", "14B"), ("qwen3-32b-q4_K_M", "32B"),
          ("gpt-oss-120b_direct", "no\nreasoning"), ("gpt-oss-120b_reason", "low\nreasoning")]
B, rng = 2000, np.random.default_rng(0)

m = pd.read_parquet(D / "tb2_matched.parquet").merge(pd.read_parquet(D / "endings.parquet"), on="trial_name")
b = m[m.block_b & m.has_steps & m.agent_steps.notna()]
cp = m[m.block_b].groupby(KEY).pass_.mean()
a = b[(b.agent_steps >= 16) & b.set_index(KEY).index.isin(set(cp[(cp > 0) & (cp < 1)].index))]
g = a.groupby(KEY).pass_.mean()
runs = a[a.set_index(KEY).index.isin(set(g[(g > 0) & (g < 1)].index))]
lab = pd.read_csv(D / "judge_v3/labels.csv").query("K == 8")
lab = lab[lab.trial_name.isin(runs.trial_name)]

res = {"runs": len(lab), "cells": int(lab.groupby(KEY).ngroups), "tasks": int(lab.task.nunique()), "judges": {}}
for tag, _ in JUDGES:
    s = pd.read_json(D / f"judge_v4/scores_{tag}_main.jsonl", lines=True)
    d = lab.merge(s[s.variant == "q1"][["id", "success"]].dropna(), on="id")
    ca = pd.Series({c: roc_auc_score(x.pass_, x.success) for c, x in d.groupby(KEY) if x.pass_.nunique() == 2})
    v = ca.values
    cb = v[rng.integers(0, len(v), (B, len(v)))].mean(1)
    codes, u = pd.factorize(pd.Index([c[1] for c in ca.index]))
    W = np.stack([np.bincount(p, minlength=len(u)) for p in rng.integers(0, len(u), (B, len(u)))])[:, codes]
    tb = (W @ v) / W.sum(1)
    res["judges"][tag] = {"auc": round(float(v.mean()), 4), "cells": len(v),
                          "cells95": [round(float(q), 4) for q in np.percentile(cb, [2.5, 97.5])],
                          "tasks95": [round(float(q), 4) for q in np.percentile(tb, [2.5, 97.5])]}
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "rq1_longruns_step8.json").write_text(json.dumps(res, indent=1))

# Figure: one series (step-8 q1 on long runs), bars from chance, whiskers = 95% cell range.
INK, INK2, GRID, BLUE = "#191919", "#666666", "#e6e6e6", "#257de0"
xs = [0, 1, 2, 3, 4, 5, 7.0, 8.5]
fig, ax = plt.subplots(figsize=(5.0, 2.5), dpi=300)
for x, (tag, name) in zip(xs, JUDGES):
    r = res["judges"][tag]
    lo, hi = r["cells95"]
    ax.bar(x, r["auc"] - 0.5, bottom=0.5, width=0.62, color=BLUE, linewidth=0)
    ax.errorbar(x, r["auc"], yerr=[[r["auc"] - lo], [hi - r["auc"]]], color=INK, elinewidth=1, capsize=2.5, capthick=1)
    ax.annotate(f"{r['auc']:.3f}", (x, hi), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7, color=INK)
ax.axhline(0.5, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
ax.annotate("chance", (6.08, 0.5), xytext=(0, 3), textcoords="offset points", ha="left", fontsize=7, color=INK2)
ax.axvline(6.0, color=GRID, linewidth=1)
ax.set_xticks(xs)
ax.set_xticklabels([n for _, n in JUDGES], fontsize=7.5, color=INK2)
ax.text(2.5, -0.27, "Qwen3 (thinking off)", transform=ax.get_xaxis_transform(), ha="center", fontsize=8, color=INK)
ax.text(7.75, -0.27, "gpt-oss-120b", transform=ax.get_xaxis_transform(), ha="center", fontsize=8, color=INK)
ax.set_xlim(-0.6, 9.3)
ax.set_ylim(0.43, 0.565)
ax.set_ylabel("Within-cell AUC, step 8", fontsize=8, color=INK)
ax.tick_params(axis="y", labelsize=7.5, colors=INK2, length=0)
ax.tick_params(axis="x", length=0)
ax.grid(axis="y", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
for side in ("top", "right", "left", "bottom"):
    ax.spines[side].set_visible(False)
ax.set_title(f"Runs with at least 16 steps: n = {res['cells']} cells ({res['runs']:,} runs) per bar; whiskers: 95% range",
             fontsize=7, color=INK2, loc="left")
fig.tight_layout()
fig.savefig(OUT / "rq1_longruns_step8.png", facecolor="white")
print(json.dumps(res, indent=1))
