"""Paired change in within-cell AUC between two Haiku 4.5 prefix ranges on the same cells (default: steps 1-50 minus 1-75).
Same cells, AUC and task bootstrap as rq4_gate.py (20,000 resamples, numpy default_rng(0)).
Writes datasets/derived/tb2/judge_rq4/haiku/paired_R50_vs_R75.json. Usage: python -I paired_prefix_rq4.py [A B]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir
import rq4_gate as G  # noqa: E402

A, B = (int(x) for x in sys.argv[1:3]) if len(sys.argv) == 3 else (50, 75)
D = G.D


def load(p):
    s = pd.DataFrame([json.loads(l) for l in open(p) if l.strip()])
    return s[s.parse_ok == True].drop_duplicates("id", keep="last")[["id", "score"]]


lab = pd.read_csv(D / "labels.csv")
c = {s: G.cells(lab[lab.share == s].merge(load(D / f"haiku/R{s}/scores_haiku.jsonl"), on="id")) for s in (A, B)}
b = c[A].join(c[B], lsuffix="_a", rsuffix="_b", how="inner")
v = (b.auc_a - b.auc_b).to_numpy()
t = b.index.str.split("|").str[1].to_numpy()
tasks = np.unique(t)
idx = [np.where(t == k)[0] for k in tasks]
rng = np.random.default_rng(0)
m = [v[np.concatenate([idx[k] for k in rng.integers(0, len(tasks), len(tasks))])].mean() for _ in range(20000)]
out = {"what": f"within-cell AUC, Haiku 4.5, steps 1-{A} minus steps 1-{B}, paired on the same cells",
       "diff": round(float(v.mean()), 4), "range95": [round(float(x), 4) for x in np.percentile(m, [2.5, 97.5])],
       "cells": len(b), "tasks": len(tasks), "bootstrap": "20,000 task resamples, numpy default_rng(0)"}
(D / f"haiku/paired_R{A}_vs_R{B}.json").write_text(json.dumps(out, indent=1))
print(out)
