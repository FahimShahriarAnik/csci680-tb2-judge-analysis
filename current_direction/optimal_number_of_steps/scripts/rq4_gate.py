"""RQ4 gate for one step range: within-cell AUC of the Qwen scores, 95% task range, pass/fail against the floor.

Pass = the 95% task-range lower bound is above floor.json's floor_auc (bar fixed 2026-12-11, before any result).
Mean over cells (equal weight) of the pass-vs-fail AUC inside each cell; ties count half; task bootstrap,
20,000 resamples, seed 0 (same as the floor). Also reports the size-weighted AUC and the pooled AUC.
Usage: python -I rq4_gate.py <share> [--live] [--dir full|haiku]   (--live: progress only, no gate file)
Writes judge_rq4/<dir>/gate_R<share>.json (not with --live) and prints it. <dir>: full = Qwen run (default), haiku = Haiku 4.5.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

D = Path(__file__).resolve().parents[3] / "datasets/derived/tb2/judge_rq4"


SUB = sys.argv[sys.argv.index("--dir") + 1] if "--dir" in sys.argv else "full"


def scores(share):
    rows = []
    for p in (D / f"{SUB}/R{share}").glob("scores_*.jsonl"):
        rows += [json.loads(l) for l in open(p) if l.strip()]
    s = pd.DataFrame(rows)
    if s.empty:
        return s, 0
    tried = s.id.nunique()
    return s[s.parse_ok == True].drop_duplicates("id"), tried  # noqa: E712


def cells(d):
    out = {}
    for c, g in d.groupby("cell"):
        p, f = g.score[g.pass_ == 1].to_numpy(), g.score[g.pass_ == 0].to_numpy()
        if len(p) and len(f):
            z = p[:, None] - f[None, :]
            out[c] = (((z > 0).sum() + .5 * (z == 0).sum()) / z.size, z.size)
    return pd.DataFrame(out, index=["auc", "pairs"]).T


def main():
    share, live = int(sys.argv[1]), "--live" in sys.argv
    lab = pd.read_csv(D / "labels.csv").query("share == @share")
    floor = json.load(open(D / "floor.json"))["floor_auc"]
    s, tried = scores(share)
    res = {"share": share, "runs_total": int(len(lab)), "runs_tried": int(tried), "runs_scored": int(len(s))}
    if len(s):
        d = lab.merge(s[["id", "score"]], on="id")
        c = cells(d)
        if c.empty:
            print(json.dumps(res)); return
        res.update(cells=int(len(c)), auc=round(float(c.auc.mean()), 4),
                   auc_size_weighted=round(float(np.average(c.auc, weights=c.pairs)), 4),
                   auc_pooled=round(float(roc_auc_score(d.pass_, d.score)), 4))
        if not live:
            t = c.index.str.split("|").str[1].to_numpy()
            tasks = np.unique(t); idx = [np.where(t == k)[0] for k in tasks]
            rng, v = np.random.default_rng(0), c.auc.to_numpy()
            m = [v[np.concatenate([idx[k] for k in rng.integers(0, len(tasks), len(tasks))])].mean()
                 for _ in range(20000)]
            lo, hi = np.percentile(m, [2.5, 97.5])
            res.update(range95=[round(float(lo), 4), round(float(hi), 4)], floor=floor,
                       passed=bool(lo > floor), complete=tried == len(lab),
                       unscored=int(len(lab) - len(s)))
            json.dump(res, open(D / f"{SUB}/gate_R{share}.json", "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
