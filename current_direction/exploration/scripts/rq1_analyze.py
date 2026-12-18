"""RQ1 analysis: within-cell AUC of the Qwen3 judge against size (judge_run5.py outputs).

Usage: python -I rq1_analyze.py            (writes results/rq1_results.{json,md})

Order fixed before the runs (plan v2):
1. Primary: slope of within-cell AUC (q1, step 8) per doubling of judge size, with 95% ranges
   from a cell bootstrap and a task bootstrap (sizes resampled together, so the slope is paired).
2. Secondary: the same at the end of the run (last 8 steps, runs that ended by submitting);
   per-size AUC with ranges; 32B - 0.6B and 32B - 8B paired differences.
3. Checks: 8B repeat on another GPU type (agreement, pass-fail pairs that swap order, AUC change);
   Q8_0 vs Q4_K_M at 0.6B/1.7B/4B (flag if the paired range excludes 0); other wordings
   (q2, q3, rev, num); yes-rate and censored answers per size; new vs old prompt at 8B.
4. Exploratory: per-harness AUC per size.
Cell = (agent model, task, harness) with >= 1 pass and >= 1 fail among the scored runs.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
V3 = ROOT / "datasets/derived/tb2/judge_v3"
V4 = ROOT / "datasets/derived/tb2/judge_v4"
OUT = ROOT / "current_direction/exploration/results"
SIZES = [("0.6b", 0.6), ("1.7b", 1.7), ("4b", 4.0), ("8b", 8.0), ("14b", 14.0), ("32b", 32.0)]
B = 2000
rng = np.random.default_rng(0)

lab = {"main": pd.read_csv(V3 / "labels.csv").query("K == 8"), "end": pd.read_csv(V3 / "labels_end.csv")}
for d in lab.values():
    d["cell"] = d.m + "|" + d.task + "|" + d.harness


def rows(tag, s):
    p = V4 / f"scores_{tag}_{s}.jsonl"
    return pd.read_json(p, lines=True) if p.exists() else None


def scored(tag, s, variant="q1"):
    d = rows(tag, s)
    if d is None or "variant" not in d:
        return None
    d = d[d.variant == variant].dropna(subset=["success"])
    return lab[s].merge(d[["id", "success"]], on="id")


def cell_aucs(d):
    out = {}
    for cell, c in d.groupby("cell"):
        if c.pass_.nunique() == 2:
            out[cell] = roc_auc_score(c.pass_, c.success)
    return pd.Series(out, dtype=float)


def complete(tag, s, variant="q1"):
    """Every labeled run has a row for this question (scored or not). Unscored rows (no yes/no in
    the top 20, no 0-100 parse) are dropped from that size; cells are then kept only if they are
    mixed at every size compared, so all sizes are ranked on the same cells."""
    d = rows(tag, s)
    if d is None or "variant" not in d:
        return False
    return set(lab[s].id) <= set(d[d.variant == variant].id)


def unscored(tag, s, variant="q1"):
    d = rows(tag, s)
    d = d[(d.variant == variant) & d.id.isin(lab[s].id)]
    return int(d.success.isna().sum())


def boot(M, cells):
    """Cell and task bootstrap means of the columns of M (cells x k), resampled together."""
    n = len(M)
    cm = M[rng.integers(0, n, (B, n))].mean(axis=1)
    tasks = pd.Index(cells.str.split("|").str[1])
    codes, uniq = pd.factorize(tasks)
    T = len(uniq)
    picks = rng.integers(0, T, (B, T))
    counts = np.stack([np.bincount(p, minlength=T) for p in picks])
    W = counts[:, codes].astype(float)
    tm = (W @ M) / W.sum(axis=1, keepdims=True)
    return cm, tm


def rng95(x):
    return [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)]


def slope(Y, x):
    xc = x - x.mean()
    return ((Y - Y.mean(axis=-1, keepdims=True)) @ xc) / (xc ** 2).sum()


def ladder(s, variant="q1"):
    tags = [(f"qwen3-{k}-q4_K_M", k, p) for k, p in SIZES if complete(f"qwen3-{k}-q4_K_M", s, variant)]
    if not tags:
        return None
    A = pd.concat({k: cell_aucs(scored(t, s, variant)) for t, k, _ in tags}, axis=1).dropna()
    M, x = A.values, np.log2([p for _, _, p in tags])
    cm, tm = boot(M, A.index.to_series())
    res = {"n_cells": len(A), "n_tasks": int(A.index.str.split("|").str[1].nunique()), "sizes": {}}
    for j, (_, k, _) in enumerate(tags):
        res["sizes"][k] = {"auc": round(float(M[:, j].mean()), 4), "cells95": rng95(cm[:, j]),
                           "tasks95": rng95(tm[:, j]), "unscored_runs": unscored(tags[j][0], s, variant)}
    if len(tags) >= 3:
        res["slope_per_doubling"] = {"est": round(float(slope(M.mean(0), x)), 4),
                                     "cells95": rng95(slope(cm, x)), "tasks95": rng95(slope(tm, x))}
    ks = [k for _, k, _ in tags]
    for a, b in (("32b", "0.6b"), ("32b", "8b")):
        if a in ks and b in ks:
            i, j = ks.index(a), ks.index(b)
            res[f"diff_{a}_minus_{b}"] = {"est": round(float(M[:, i].mean() - M[:, j].mean()), 4),
                                          "cells95": rng95(cm[:, i] - cm[:, j]),
                                          "tasks95": rng95(tm[:, i] - tm[:, j])}
    return res


def paired(tag_a, tag_b, s="main", variant="q1"):
    """AUC(a) - AUC(b) on the same cells, with cell and task ranges."""
    if not (complete(tag_a, s, variant) and complete(tag_b, s, variant)):
        return None
    da, db = scored(tag_a, s, variant), scored(tag_b, s, variant)
    A = pd.concat({"a": cell_aucs(da), "b": cell_aucs(db)}, axis=1).dropna()
    cm, tm = boot(A.values, A.index.to_series())
    return {"a": round(float(A.a.mean()), 4), "b": round(float(A.b.mean()), 4),
            "diff": round(float(A.a.mean() - A.b.mean()), 4),
            "cells95": rng95(cm[:, 0] - cm[:, 1]), "tasks95": rng95(tm[:, 0] - tm[:, 1]), "n_cells": len(A),
            "a_cells95": rng95(cm[:, 0]), "a_tasks95": rng95(tm[:, 0])}


def retest(tag_a, tag_b, s="main"):
    if not (complete(tag_a, s) and complete(tag_b, s)):
        return None
    da, db = scored(tag_a, s), scored(tag_b, s)
    m = da.merge(db[["id", "success"]], on="id", suffixes=("_a", "_b"))
    flips = pairs = 0
    for _, c in m.groupby("cell"):
        p, f = c[c.pass_ == 1], c[c.pass_ == 0]
        if len(p) and len(f):
            sa = np.sign(p.success_a.values[:, None] - f.success_a.values[None, :])
            sb = np.sign(p.success_b.values[:, None] - f.success_b.values[None, :])
            flips += int((sa != sb).sum())
            pairs += sa.size
    d = (m.success_a - m.success_b).abs()
    return {"spearman": round(float(spearmanr(m.success_a, m.success_b)[0]), 4),
            "identical_share": round(float((d < 1e-6).mean()), 4),
            "median_abs_logodds_diff": round(float(d.median()), 4),
            "pair_order_changed_share": round(flips / max(pairs, 1), 4), "pairs": pairs,
            "auc_paired": paired(tag_a, tag_b, s)}


def flags(tag, s):
    d = rows(tag, s)
    if d is None:
        return None
    q1 = d[d.variant == "q1"]
    f = d.flag.fillna("")
    return {"rows": len(d), "q1_yes_rate": round(float((q1.logodds_yes > 0).mean()), 4),
            "q1_median_logodds": round(float(q1.logodds_yes.median()), 3),
            "censored_share": round(float(f.str.contains("unlisted").mean()), 4),
            "no_answer_share": round(float(f.str.contains("no_answer|no_score").mean()), 4),
            "errors": int(f.str.contains("error").sum()), "ctx_full": int(f.str.contains("ctx_full").sum())}


def per_harness(tag, s="main"):
    if not complete(tag, s):
        return None
    a = cell_aucs(scored(tag, s))
    h = a.index.str.split("|").str[2]
    return {k: {"auc": round(float(v.mean()), 4), "n_cells": int(len(v))} for k, v in a.groupby(h)}


res = {"primary_step8_q1": ladder("main"), "end_of_run_q1": ladder("end"),
       "wordings_step8": {v: ladder("main", v) for v in ("q2", "q3", "rev", "num")},
       "end_of_run_num": ladder("end", "num"),
       "retest_8b_other_gpu": retest("qwen3-8b-q4_K_M", "qwen3-8b-q4_K_M_rep2"),
       "q8_minus_q4": {k: paired(f"qwen3-{k}-q8_0", f"qwen3-{k}-q4_K_M") for k in ("0.6b", "1.7b", "4b")},
       "flags": {k: {s: flags(f"qwen3-{k}-q4_K_M", s) for s in ("main", "end")} for k, _ in SIZES},
       "per_harness_step8_q1": {k: per_harness(f"qwen3-{k}-q4_K_M") for k, _ in SIZES}}
# Open frontier-class judge (judge_run5_oss.py), shown apart from the size line: gpt-oss-120b is a
# mixture of experts (117B total, ~5B active). direct = no reasoning (comparable); reason = think low.
res["gpt_oss_120b"] = {mode: {"step8_q1_vs_32b": paired(f"gpt-oss-120b_{mode}", "qwen3-32b-q4_K_M", "main"),
                              "end_q1_vs_32b": paired(f"gpt-oss-120b_{mode}", "qwen3-32b-q4_K_M", "end"),
                              "flags": {s: flags(f"gpt-oss-120b_{mode}", s) for s in ("main", "end")}}
                       for mode in ("direct", "reason")}
res["gpt_oss_120b"]["direct"]["step8_num_vs_32b"] = paired("gpt-oss-120b_direct", "qwen3-32b-q4_K_M", "main", "num")
# New prompt vs old prompt (judge_run4 header) at 8B, same rendering and cells.
old = pd.read_json(V3 / "scores_qwen3-8b_main.jsonl", lines=True)
old = lab["main"].merge(old[old.variant == "q1"][["id", "success"]].dropna(), on="id")
new = scored("qwen3-8b-q4_K_M", "main") if complete("qwen3-8b-q4_K_M", "main") else None
if new is not None:
    A = pd.concat({"new": cell_aucs(new), "old": cell_aucs(old)}, axis=1).dropna()
    cm, tm = boot(A.values, A.index.to_series())
    res["prompt_new_minus_old_8b"] = {"new": round(float(A.new.mean()), 4), "old": round(float(A.old.mean()), 4),
                                      "cells95": rng95(cm[:, 0] - cm[:, 1]), "tasks95": rng95(tm[:, 0] - tm[:, 1])}

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "rq1_results.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
