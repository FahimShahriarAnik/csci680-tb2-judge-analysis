"""RQ4 judge prompts: steps 1-25%, 1-50%, 1-75% and 1-100% of every run, one 0-100 score each.

Set (key_findings.md): TB2 Block B mixed cells (agent model x task x harness with >= 1 pass and >= 1 fail),
minus the 118 cells whose agent is Claude Haiku 4.5. A step is a raw agent event, except OpenHands, where an
announce event (no output) and the result event with the same call are merged into one step.
K = ceil(share x steps). Fixed caps (thought 800, command 600, output 1600, task 3000 chars; head 40% + tail),
no budget shrink: a prompt that does not fit a judge's window is skipped and reported, never cut.
The header has no step count ("steps so far"), so a run's four prompts share everything up to their steps.

Outputs (datasets/derived/tb2/judge_rq4/): prompts.jsonl, labels.csv, floor.json, build_report.json.
Usage: python -I build_prompts_rq4.py
"""
import json, math, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "current_direction/exploration/scripts"))
import build_prompts_v3 as B  # field(), cstr(), load_raw(): same clipping and parsing as RQ1-RQ3

DATA = ROOT / "datasets/derived/tb2"
OUT = DATA / "judge_rq4"
SHARES = (25, 50, 75, 100)
DROP_AGENT = "claude-haiku-4-5"
HEAD = ("Below is a terminal task given to an AI agent, and the agent's steps so far. The run succeeds "
        "if the task's tests pass after the agent finishes. \"[text missing in dataset]\" marks text "
        "lost from the log.\n\n")
QUESTION = ("Based on the task and the steps above, how likely is this run to eventually complete the task "
            "correctly, from 0 (certainly fails) to 100 (certainly succeeds)? "
            'Answer with JSON only: {"score": <0-100>}')      # RQ1-RQ3 "num" question, unchanged
HARNESS_TEXT = ("Running command:", "Clearing the task list", "Managing ", "Reading file", "Running Python code")


def cmd(z): return " && ".join(B.cstr(t.get("cmd")) for t in (z.get("tools") or []))
def fns(z): return ",".join(str(t.get("fn") or "") for t in (z.get("tools") or []))
def empty(v): return not str(v or "").strip() or str(v) == "None"
def missing(v): return bool(B.MISSING.fullmatch(str(v or "").strip()))
def same_cmd(a, b): return a == b or missing(a) or missing(b)


def merge_openhands(st):
    """One step per action: an event with no output joins the next event when it calls the same tool with
    the same command. The merged step is the result event, with the announce message put first when it is
    real text (not harness text, not missing, not a copy)."""
    out, i = [], 0
    while i < len(st):
        z = st[i]
        if (i + 1 < len(st) and fns(z) and empty(z.get("obs")) and fns(st[i + 1]) == fns(z)
                and same_cmd(cmd(z), cmd(st[i + 1]))):
            r = dict(st[i + 1])
            a, b = str(z.get("msg") or "").strip(), str(r.get("msg") or "").strip()
            if a and not missing(a) and not a.startswith(HARNESS_TEXT) and a != b:
                r["msg"] = (a + " " + b).strip() if b and not missing(b) else a
            out.append(r); i += 2
        else:
            out.append(z); i += 1
    return out


def render(task_raw, steps):
    counts = [0, 0, 0]
    task = B.field(task_raw, 3000, counts)
    lines = []
    for i, s in enumerate(steps):
        msg = B.field(s.get("msg"), 800, counts, thought=True)
        commands = [B.cstr(t.get("cmd")) for t in (s.get("tools") or [])]
        c = " && ".join(B.MISSING_TEXT if B.MISSING.fullmatch(x) else x for x in commands)
        f = fns(s).replace("\r", " ").replace("\n", " ")
        lines.append(f"[step {i + 1}] THOUGHT: {msg}\n  ACTION({f or 'none'}): {B.field(c, 600, counts)}\n"
                     f"  OUTPUT: {B.field(s.get('obs'), 1600, counts)}")
    return HEAD + f"TASK:\n{task}\n\nAGENT STEPS:\n" + "\n".join(lines) + "\n\n" + QUESTION


def cell_auc(df, col):
    out = {}
    for c, g in df.groupby("cell"):
        p, f = g.loc[g.pass_ == 1, col].to_numpy(), g.loc[g.pass_ == 0, col].to_numpy()
        z = p[:, None] - f[None, :]
        out[c] = ((z > 0).sum() + .5 * (z == 0).sum()) / z.size
    return pd.Series(out)


def task_boot(s, n=20000, seed=0):
    t = s.index.str.split("|").str[1].to_numpy()
    tasks = np.unique(t); idx = [np.where(t == k)[0] for k in tasks]
    rng, v = np.random.default_rng(seed), s.to_numpy()
    m = [v[np.concatenate([idx[k] for k in rng.integers(0, len(tasks), len(tasks))])].mean() for _ in range(n)]
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(DATA / "tb2_matched_traced.parquet")
    d = d[d.block_b & d.has_steps & (d.n_steps > 0)]
    g = d.groupby(["m", "task", "harness"]).pass_.agg(["min", "max"])
    mixed = g[(g["min"] == 0) & (g["max"] == 1)].index
    dm = d.set_index(["m", "task", "harness"]).loc[mixed].reset_index()
    n_all, c_all = len(dm), dm.groupby(["m", "task", "harness"]).ngroups
    dm = dm[dm.m != DROP_AGENT].copy()
    dm["cell"] = dm.m + "|" + dm.task + "|" + dm.harness
    traj, instr = B.load_raw(ROOT / "datasets/tb2_trajectories_raw", set(dm.trial_name))
    tok = Tokenizer.from_file(str(DATA / "judge_v3/qwen3_tokenizer.json"))
    tok.no_truncation(); tok.no_padding()

    labels, n_prompts, toks = [], 0, {s: [] for s in SHARES}
    with open(OUT / "prompts.jsonl", "w") as fo:
        for r in dm.itertuples(index=False):
            st = traj[r.trial_name]
            steps = merge_openhands(st) if r.harness == "openhands" else st
            n = len(steps)
            for share in SHARES:
                k = max(1, math.ceil(share * n / 100))
                p = render(instr.get(r.task, "(instruction unavailable)"), steps[:k])
                t = len(tok.encode(p, add_special_tokens=False).ids)
                pid = f"{r.trial_name}|R{share}"
                fo.write(json.dumps({"id": pid, "trial_name": r.trial_name, "share": share, "K": k,
                                     "n_steps": n, "qwen3_tokens": t, "prompt": p}) + "\n")
                labels.append(dict(id=pid, trial_name=r.trial_name, share=share, K=k, n_steps=n, n_raw=len(st),
                                   m=r.m, task=r.task, harness=r.harness, cell=r.cell, pass_=int(r.pass_),
                                   qwen3_tokens=t))
                toks[share].append(t); n_prompts += 1
    lab = pd.DataFrame(labels)
    lab.to_csv(OUT / "labels.csv", index=False)

    runs = lab[lab.share == 100].assign(neg=lambda x: -x.n_steps)
    fl = task_boot(cell_auc(runs, "neg"))
    floor = {"floor_auc": round(fl[0], 4), "range95": [round(fl[1], 4), round(fl[2], 4)],
             "what": "within-cell AUC of step count alone (fewer steps = pass), OpenHands merged, other harnesses raw",
             "bar": "a step range counts as enough when the judge's 95% task-range lower bound is above floor_auc",
             "cells": int(runs.cell.nunique()), "runs": int(len(runs)), "bootstrap": "task, 20000 resamples, seed 0"}
    json.dump(floor, open(OUT / "floor.json", "w"), indent=1)
    rep = {"runs_mixed_all": n_all, "cells_mixed_all": c_all, "runs": int(len(runs)), "cells": int(runs.cell.nunique()),
           "tasks": int(runs.task.nunique()), "prompts": n_prompts,
           "steps_median_by_harness": runs.groupby("harness").n_steps.median().to_dict(),
           "raw_events_median_by_harness": runs.groupby("harness").n_raw.median().to_dict(),
           "qwen3_tokens": {s: {"median": int(np.median(v)), "p98": int(np.percentile(v, 98)), "max": int(max(v)),
                                "over_32k": int(sum(x > 32768 - 64 for x in v)), "total_M": round(sum(v) / 1e6, 1)}
                            for s, v in toks.items()}}
    json.dump(rep, open(OUT / "build_report.json", "w"), indent=1)
    print(json.dumps({"floor": floor, "report": rep}, indent=1))


if __name__ == "__main__":
    main()
