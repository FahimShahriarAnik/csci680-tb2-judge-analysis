"""Robustness check for RQ2 (old RQ4): the step-range gate without the runs that ended without a finish signal.

RQ1 left these runs out of its last-8-steps set, because a run's ending can show that it failed. The RQ2 sets keep
them (577 of 3,828 runs). This check re-runs the RQ2 gate on the runs that ended with a finish signal only.

Same method as rq4_gate.py and the floor in build_prompts_rq4.py: within-cell AUC (mean over cells of the share of
pass-fail pairs where the passing run scores higher, ties half), cells kept when still mixed, 95% task bootstrap with
20,000 resamples and numpy default_rng(0). Floor = step count alone (fewer steps = pass) on the same runs.
Ending = endings.parquet (tb2_deep_dive/scripts/endings.py): "submitted" = finish signal, "cut_off" = last step is a
tool call with no finish (time limit, step limit or crash).

Also: Finding 11's pooled AUC (all-pass and all-fail cells added) with and without these runs, point estimate and a
2,000-resample task range (smaller than the gate's 20,000, to keep the run short).

Usage: python finish_signal_check.py      (writes ../results/finish_signal_check.json)
"""
import json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[3]
D = ROOT / "datasets/derived/tb2/judge_rq4"
OUT = ROOT / "current_direction/final_report/results/finish_signal_check.json"
ENDS = pd.read_parquet(ROOT / "datasets/derived/tb2/endings.parquet")[["trial_name", "ending"]]


def load_scores(paths):
    rows = [json.loads(l) for p in paths for l in open(p) if l.strip()]
    s = pd.DataFrame(rows)
    return s[s.parse_ok == True].drop_duplicates("id")[["id", "score"]]  # noqa: E712 (as rq4_gate.py)


def cells(d, col):
    out = {}
    for c, g in d.groupby("cell"):
        p, f = g[col][g.pass_ == 1].to_numpy(), g[col][g.pass_ == 0].to_numpy()
        if len(p) and len(f):
            z = p[:, None] - f[None, :]
            out[c] = ((z > 0).sum() + .5 * (z == 0).sum()) / z.size
    return pd.Series(out, dtype=float)


def task_range(c, n=20000):
    t = c.index.str.split("|").str[1].to_numpy()
    tasks = np.unique(t); idx = [np.where(t == k)[0] for k in tasks]
    rng, v = np.random.default_rng(0), c.to_numpy()
    m = [v[np.concatenate([idx[k] for k in rng.integers(0, len(tasks), len(tasks))])].mean() for _ in range(n)]
    lo, hi = np.percentile(m, [2.5, 97.5])
    return {"auc": round(float(v.mean()), 4), "range95": [round(float(lo), 4), round(float(hi), 4)],
            "cells": int(len(c)), "tasks": int(len(tasks))}


def pooled_auc(y, s):
    r = pd.Series(s).rank(method="average").to_numpy(); n1 = y.sum(); n0 = len(y) - n1  # = scipy rankdata
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def pooled_range(d, n=2000):
    tasks = d.task.unique(); grp = {t: np.where(d.task.to_numpy() == t)[0] for t in tasks}
    y, s, rng = d.pass_.to_numpy(), d.score.to_numpy(float), np.random.default_rng(0)
    m = []
    for _ in range(n):
        i = np.concatenate([grp[t] for t in rng.choice(tasks, len(tasks))])
        m.append(pooled_auc(y[i], s[i]))
    lo, hi = np.percentile(m, [2.5, 97.5])
    return {"auc": round(float(pooled_auc(y, s)), 4), "range95": [round(float(lo), 4), round(float(hi), 4)],
            "runs": int(len(d)), "resamples": n}


def main():
    lab = pd.read_csv(D / "labels.csv").merge(ENDS, on="trial_name", how="left")
    assert lab.ending.notna().all()
    res = {"method": __doc__.split("\n\n")[2].replace("\n", " ")}
    for subset, keep in [("all_runs", lambda x: x), ("finish_signal_only", lambda x: x[x.ending == "submitted"])]:
        base = keep(lab[lab.share == 100]).assign(neg=lambda x: -x.n_steps)
        floor = task_range(cells(base, "neg"))
        r = {"runs": int(len(base)), "floor": floor}
        for judge, sub, shares in [("qwen3.8-27b", "full", (100, 75, 50, 25)), ("haiku-4.5", "haiku", (100, 75, 50))]:
            for share in shares:
                s = load_scores(sorted((D / sub / f"R{share}").glob("scores_*.jsonl")))
                d = keep(lab[lab.share == share]).merge(s, on="id")
                g = task_range(cells(d, "score"))
                g["above_floor"] = bool(g["range95"][0] > floor["auc"])
                r[f"{judge}_steps_1_{share}"] = g
        res[subset] = r
        print(subset, json.dumps(r), flush=True)

    # Finding 11: pooled AUC over mixed + all-pass/all-fail runs, steps 1-100, Haiku 4.5.
    mx = pd.read_csv(D / "labels.csv").query("share == 100").merge(
        load_scores([D / "haiku/R100/scores_haiku.jsonl"]), on="id")
    un = pd.read_csv(D / "labels_u100.csv").merge(load_scores([D / "haiku/U100/scores_haiku.jsonl"]), on="id")
    allr = pd.concat([mx, un], ignore_index=True)[["trial_name", "task", "pass_", "score"]].merge(
        ENDS, on="trial_name", how="left")
    res["finding11_pooled_steps_1_100_haiku"] = {
        "all_runs": pooled_range(allr),
        "finish_signal_only": pooled_range(allr[allr.ending == "submitted"]),
        "runs_without_finish_signal": int((allr.ending == "cut_off").sum()),
        "runs_unmatched_ending": int(allr.ending.isna().sum())}
    print(json.dumps(res["finding11_pooled_steps_1_100_haiku"]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
