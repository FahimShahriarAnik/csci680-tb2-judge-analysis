"""Across-cell (pooled) AUC for the RQ4 judges, the metric AgentLens and Automata from Agent Traces report (see
research_notes/Agent trajectory failure detection/coding_agent_failure_analyses.md): one AUC over all judged runs,
ignoring which task, agent and harness a run belongs to. Same 3,828 runs (788 mixed cells) as the gate; 95% range
from the same task bootstrap (20,000 resamples, numpy default_rng(0)). Baseline: step count alone (fewer = pass).
Usage: python -I pooled_auc_rq4.py   -> datasets/derived/tb2/judge_rq4/pooled_auc.json
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata

D = Path(__file__).resolve().parents[3] / "datasets/derived/tb2/judge_rq4"


def auc(y, s):
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def boot(d, col):
    tasks = d.task.unique(); grp = {t: np.where(d.task.to_numpy() == t)[0] for t in tasks}
    y, s, rng = d.pass_.to_numpy(), d[col].to_numpy(float), np.random.default_rng(0)
    m = []
    for _ in range(20000):
        i = np.concatenate([grp[t] for t in rng.choice(tasks, len(tasks))])
        m.append(auc(y[i], s[i]))
    lo, hi = np.percentile(m, [2.5, 97.5])
    return {"auc": round(float(auc(y, s)), 4), "range95": [round(float(lo), 4), round(float(hi), 4)], "runs": int(len(d))}


def scores(sub, share):
    rows = []
    for p in (D / f"{sub}/R{share}").glob("scores_*.jsonl"):
        rows += [json.loads(l) for l in open(p) if l.strip()]
    s = pd.DataFrame(rows)
    return s[s.parse_ok == True].drop_duplicates("id")[["id", "score"]]  # noqa: E712


def main():
    lab = pd.read_csv(D / "labels.csv")
    base = lab[lab.share == 100].assign(neg_steps=lambda x: -x.n_steps)
    out = {"step_count": boot(base, "neg_steps")}
    for judge, sub in (("qwen38", "full"), ("haiku45", "haiku")):
        for share in (100, 75, 50, 25):
            if (D / f"{sub}/gate_R{share}.json").exists():
                d = lab[lab.share == share].merge(scores(sub, share), on="id")
                out[f"{judge}_R{share}"] = boot(d, "score")
                print(judge, share, out[f"{judge}_R{share}"], flush=True)
    print("step_count", out["step_count"])
    json.dump(out, open(D / "pooled_auc.json", "w"), indent=1)


if __name__ == "__main__":
    main()
