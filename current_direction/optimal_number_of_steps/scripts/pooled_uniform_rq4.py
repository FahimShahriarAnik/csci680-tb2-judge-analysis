"""Pooled AUC with the all-pass and all-fail cells added back, the set published pooled AUROCs use (AgentLens, Automata
from Agent Traces). Claude Haiku 4.5, same prompts and settings as before, at two cuts:
  steps 1-100: mixed runs (R100, 3,828) + all-pass/all-fail runs (U100, build_uniform_rq4.py)
  steps 60-75: mixed runs (W61_75) + all-pass/all-fail runs (U61_75)
Haiku-agent cells are dropped from both parts. Pooled AUC = one AUC over every scored run, ignoring task, agent and
harness. 95% range: task bootstrap as in pooled_auc_rq4.py (20,000 resamples, numpy default_rng(0)). Reference: step
count alone (fewer = pass) on the same runs. Paired: steps 60-75 minus steps 1-100 on runs scored at both cuts.
Usage (tb2dl venv): python -I pooled_uniform_rq4.py   -> datasets/derived/tb2/judge_rq4/haiku/pooled_uniform.json
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata

D = Path(__file__).resolve().parents[3] / "datasets/derived/tb2/judge_rq4"
COLS = ["trial_name", "task", "harness", "cell", "pass_", "n_steps"]


def auc(y, s):
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def boot(d, cols):
    """Point AUC and 95% task range for each column; the same task draws for every column (paired)."""
    tasks = d.task.unique(); grp = {t: np.where(d.task.to_numpy() == t)[0] for t in tasks}
    y, rng = d.pass_.to_numpy(), np.random.default_rng(0)
    S = {c: d[c].to_numpy(float) for c in cols}
    m = {c: [] for c in cols}
    for _ in range(20000):
        i = np.concatenate([grp[t] for t in rng.choice(tasks, len(tasks))])
        for c in cols:
            m[c].append(auc(y[i], S[c][i]))
    out = {}
    for c in cols:
        lo, hi = np.percentile(m[c], [2.5, 97.5])
        out[c] = {"auc": round(float(auc(y, S[c])), 4), "range95": [round(float(lo), 4), round(float(hi), 4)], "m": m[c]}
    return out


def scores(tag):
    s = pd.DataFrame([json.loads(l) for l in open(D / f"haiku/{tag}/scores_haiku.jsonl") if l.strip()])
    return s[s.parse_ok == True].drop_duplicates("id", keep="last")[["id", "score"]]  # noqa: E712


def part(labels, tag, query=None):
    lab = pd.read_csv(D / labels)
    if query:
        lab = lab.query(query)
    return lab.merge(scores(tag), on="id")[COLS + ["score"]]


def main():
    cut = {"1_100": (part("labels.csv", "R100", "share == 100"), part("labels_u100.csv", "U100")),
           "60_75": (part("labels_w61_75.csv", "W61_75"), part("labels_u61_75.csv", "U61_75"))}
    res = {"judge": "claude-haiku-4-5", "set": "mixed cells + all-pass/all-fail cells, Haiku-agent cells dropped"}
    wide = None
    for k, (mx, un) in cut.items():
        d = pd.concat([mx.assign(part="mixed"), un.assign(part="uniform")], ignore_index=True)
        d["neg_steps"] = -d.n_steps
        b = boot(d, ["score", "neg_steps"])
        bu = boot(d[d.part == "uniform"], ["score"])["score"]
        bm = boot(d[d.part == "mixed"], ["score"])["score"]
        res[k] = {"runs": int(len(d)), "runs_mixed": int(len(mx)), "runs_uniform": int(len(un)),
                  "tasks": int(d.task.nunique()), "pass_rate": round(float(d.pass_.mean()), 4),
                  "pooled_all": {x: b["score"][x] for x in ("auc", "range95")},
                  "step_count_all": {x: b["neg_steps"][x] for x in ("auc", "range95")},
                  "pooled_uniform_only": {x: bu[x] for x in ("auc", "range95")},
                  "pooled_mixed_only": {x: bm[x] for x in ("auc", "range95")},
                  "uniform_cells": {"all_pass": int(un[un.pass_ == 1].cell.nunique()),
                                    "all_fail": int(un[un.pass_ == 0].cell.nunique())}}
        print(k, json.dumps({x: res[k][x] for x in ("runs", "tasks", "pass_rate", "pooled_all", "step_count_all",
                                                    "pooled_uniform_only", "pooled_mixed_only")}), flush=True)
        s = d[["trial_name", "task", "pass_", "score"]].rename(columns={"score": f"s{k}"})
        wide = s if wide is None else wide.merge(s.drop(columns=["task", "pass_"]), on="trial_name")
    b = boot(wide, ["s1_100", "s60_75"])
    diff = np.array(b["s60_75"]["m"]) - np.array(b["s1_100"]["m"])
    res["paired_60_75_minus_1_100"] = {
        "runs_both": int(len(wide)), "auc_1_100": b["s1_100"]["auc"], "auc_60_75": b["s60_75"]["auc"],
        "diff": round(b["s60_75"]["auc"] - b["s1_100"]["auc"], 4),
        "range95": [round(float(x), 4) for x in np.percentile(diff, [2.5, 97.5])]}
    print("paired", json.dumps(res["paired_60_75_minus_1_100"]))
    json.dump(res, open(D / "haiku/pooled_uniform.json", "w"), indent=1)


if __name__ == "__main__":
    main()
