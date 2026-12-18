"""Prompts for the all-pass / all-fail sample (report question 2): TB2 Block B cells where every try passed or every try
failed (agent model x task x harness), minus cells whose agent is Claude Haiku 4.5, as for the mixed cells.

Two cuts, each the same as for the mixed cells, so the mixed runs' existing scores can be pooled with these:
  U100    : steps 1-100 (the whole run), as build_prompts_rq4.py share 100 (main header).
  U61_75  : steps 60-75 (drop the first 60%), as build_window_rq4.py LO=60 (window header, original step numbers;
            step K75 alone when the window is empty).
The judge is told nothing about the cell. Same merge (OpenHands), clipping and question.

Outputs (datasets/derived/tb2/judge_rq4/): prompts_u100.jsonl, labels_u100.csv, prompts_u61_75.jsonl, labels_u61_75.csv.
Usage: python -I build_uniform_rq4.py
"""
import json, math, sys
from pathlib import Path
import pandas as pd
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_prompts_rq4 as P     # noqa: E402
import build_window_rq4 as BW     # noqa: E402
B = P.B


def main():
    d = pd.read_parquet(P.DATA / "tb2_matched_traced.parquet")
    d = d[d.block_b & d.has_steps & (d.n_steps > 0)]
    g = d.groupby(["m", "task", "harness"]).pass_.agg(["min", "max"])
    uni = g[g["min"] == g["max"]].index
    du = d.set_index(["m", "task", "harness"]).loc[uni].reset_index()
    du = du[du.m != P.DROP_AGENT].copy()
    du["cell"] = du.m + "|" + du.task + "|" + du.harness
    traj, instr = B.load_raw(BW.ROOT_RAW, set(du.trial_name))
    tok = Tokenizer.from_file(str(P.DATA / "judge_v3/qwen3_tokenizer.json"))
    tok.no_truncation(); tok.no_padding()

    rows = {"U100": [], "U61_75": []}
    files = {t: open(P.OUT / f"prompts_{t.lower()}.jsonl", "w") for t in rows}
    forced = 0
    for r in du.itertuples(index=False):
        st = traj[r.trial_name]
        steps = P.merge_openhands(st) if r.harness == "openhands" else st
        n = len(steps)
        task_raw = instr.get(r.task, "(instruction unavailable)")
        k_lo, k_hi = max(1, math.ceil(60 * n / 100)), max(1, math.ceil(75 * n / 100))
        first = k_lo + 1
        if first > k_hi:
            first, forced = k_hi, forced + 1
        task = B.field(task_raw, 3000, [0, 0, 0])
        cuts = {"U100": (1, n, P.render(task_raw, steps)),
                "U61_75": (first, k_hi, BW.HEAD_W + f"TASK:\n{task}\n\nAGENT STEPS:\n"
                           + BW.step_lines(steps[first - 1:k_hi], first) + "\n\n" + P.QUESTION)}
        for tag, (f0, k, p) in cuts.items():
            t = len(tok.encode(p, add_special_tokens=False).ids)
            pid = f"{r.trial_name}|{tag}"
            files[tag].write(json.dumps({"id": pid, "trial_name": r.trial_name, "window": tag, "first": f0, "K": k,
                                         "n_steps": n, "qwen3_tokens": t, "prompt": p}) + "\n")
            rows[tag].append(dict(id=pid, trial_name=r.trial_name, window=tag, first=f0, K=k, n_steps=n, m=r.m,
                                  task=r.task, harness=r.harness, cell=r.cell, pass_=int(r.pass_), qwen3_tokens=t))
    for f in files.values():
        f.close()
    for tag, rs in rows.items():
        w = pd.DataFrame(rs)
        w.to_csv(P.OUT / f"labels_{tag.lower()}.csv", index=False)
        print(json.dumps({"tag": tag, "runs": len(w), "cells": int(w.cell.nunique()), "tasks": int(w.task.nunique()),
                          "all_pass_runs": int(w.pass_.sum()), "all_fail_runs": int((w.pass_ == 0).sum()),
                          "qwen3_tokens_M": round(w.qwen3_tokens.sum() / 1e6, 2)}))
    print(json.dumps({"forced_single_step_U61_75": forced}))


if __name__ == "__main__":
    main()
