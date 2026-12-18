"""Do RQ4 runs show the outcome? (Finding 5 in key_findings.md) Scan each step's OUTPUT, clipped as the judge would see it
(fixed caps 800/600/1600, head 40% + tail 60%), for test-runner results the agent saw.
Within-cell AUC of a rule that reads only the last such result (pass=1, fail=0, none=0.5)."""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "current_direction/exploration/scripts"))
import build_prompts_v3 as B

lab = (pd.read_csv(ROOT / "datasets/derived/tb2/judge_rq4/labels.csv")   # final RQ4 set: 788 cells, 3,828 runs
       .query("share == 100")[["trial_name", "m", "task", "harness", "pass_", "n_raw"]].reset_index(drop=True))
traj, _ = B.load_raw(ROOT / "datasets/tb2_trajectories_raw", set(lab.trial_name))

# Test-runner results (pytest, unittest, generic "N tests passed").
PASS = re.compile(r"\b\d+ passed\b|\ball (?:\d+ )?tests? (?:passed|pass)\b|\bRan \d+ tests?\b.{0,40}\bOK\b"
                  r"|\b\d+/\d+ tests? passed\b|\btests? passed\b", re.I)
FAIL = re.compile(r"\b[1-9]\d* failed\b|\b[1-9]\d* errors? in\b|\bFAILED\b|\b[Tt]ests? failed\b|\bFAIL:|\bAssertionError\b"
                  r"|\bFAILED \(failures=")   # case-sensitive: uppercase FAILED as test runners print it
OFFICIAL = re.compile(r"/tests/test_outputs\.py|tests/test_outputs\.py")

def clip(v, cap=1600):
    v = str(v or "").replace("\r", " ").replace("\n", " ")
    if len(v) <= cap:
        return v
    h = int(cap * .4)
    return v[:h] + " … " + v[-(cap - h):]

rows = []
for r in lab.itertuples():
    steps = traj[r.trial_name]
    n = len(steps)
    last_kind, last_pos, any_test, official = None, None, False, False
    for i, s in enumerate(steps):
        o = clip(s.get("obs"))
        official |= bool(OFFICIAL.search(o))
        p, f = bool(PASS.search(o)), bool(FAIL.search(o))
        if p or f:
            any_test = True
            last_kind, last_pos = ("fail" if f else "pass"), i
    rows.append(dict(trial_name=r.trial_name, cell=f"{r.m}|{r.task}|{r.harness}", harness=r.harness,
                     pass_=r.pass_, n=n, any_test=any_test, last_kind=last_kind,
                     from_end=(n - 1 - last_pos) if last_pos is not None else None, official=official))
d = pd.DataFrame(rows)

def wauc(score):
    out = []
    for _, g in d.assign(s=score).groupby("cell"):
        p, f = g.s[g.pass_ == 1].to_numpy(), g.s[g.pass_ == 0].to_numpy()
        if len(p) and len(f):
            x = p[:, None] - f[None, :]
            out.append(((x > 0).sum() + .5 * (x == 0).sum()) / x.size)
    return np.mean(out)

N = len(d)
print(f"runs {N}, cells {d.cell.nunique()}, pass rate {d.pass_.mean():.3f}")
print(f"any test result shown: {d.any_test.mean():.1%}  | mentions TB2's own test file: {d.official.mean():.1%}")
for k in ("pass", "fail"):
    s = d[d.last_kind == k]
    print(f"last result = {k}: {len(s)/N:.1%} of runs; true pass rate {s.pass_.mean():.3f}")
print(f"no test result: {(d.last_kind.isna()).mean():.1%}; true pass rate {d[d.last_kind.isna()].pass_.mean():.3f}")
t = d[d.any_test]
for k in (0, 1, 2, 4, 9):
    print(f"last result within final {k+1} step(s): {(t.from_end <= k).mean():.1%} of runs with a result")
score = d.last_kind.map({"pass": 1.0, "fail": 0.0}).fillna(0.5)
print(f"rule 'last test result' within-cell AUC {wauc(score):.3f}")
for drop in (1, 2, 5, 10):
    sc = np.where(d.from_end.fillna(-1) >= drop, score, 0.5)   # result no longer visible if it was in the dropped steps
    print(f"  same rule, final {drop} step(s) hidden: {wauc(pd.Series(sc)):.3f}  (runs still showing a result {(d.from_end >= drop).mean():.1%})")
print(d.groupby("harness").agg(any_test=("any_test", "mean"), last_pass=("last_kind", lambda x: (x == "pass").mean())).round(3))
