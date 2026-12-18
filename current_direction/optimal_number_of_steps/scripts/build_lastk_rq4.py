"""RQ4 checkpoint prompts: at an absolute step t, the judge sees only the last K steps (t-K+1 .. t), as a live monitor would.

Runs: those still running after step t (n_steps > t), in cells that still have a running pass and a running fail
(other cells can't give a within-cell AUC). Same steps, merge, clipping and question as build_prompts_rq4.py.
Steps keep their original numbers; when steps before the window exist, the header says the earliest steps are left
out (the window header of build_window_rq4.py), otherwise it is the main header.
Check: every window's step lines appear verbatim in the same run's steps 1-100 prompt.

Outputs (datasets/derived/tb2/judge_rq4/): prompts_t<t>_k<K>.jsonl, labels_t<t>_k<K>.csv.
Usage: python -I build_lastk_rq4.py K t [t ...]
"""
import json, sys
from pathlib import Path
import pandas as pd
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_prompts_rq4 as P   # noqa: E402
import build_window_rq4 as W    # noqa: E402  (step_lines, HEAD_W)
B = P.B


def main():
    K, ts = int(sys.argv[1]), [int(a) for a in sys.argv[2:]]
    D = P.OUT
    lab = pd.read_csv(D / "labels.csv").query("share == 100").set_index("trial_name")
    p100 = {r["trial_name"]: r["prompt"] for r in map(json.loads, open(D / "prompts.jsonl")) if r["share"] == 100}
    traj, instr = B.load_raw(W.ROOT_RAW, set(lab.index))
    tok = Tokenizer.from_file(str(P.DATA / "judge_v3/qwen3_tokenizer.json"))
    tok.no_truncation(); tok.no_padding()
    for t in ts:
        a = lab[lab.n_steps > t]
        g = a.groupby("cell").pass_.agg(["min", "max"])
        keep = a[a.cell.isin(g[(g["min"] == 0) & (g["max"] == 1)].index)]
        tag, rows, mismatch = f"T{t}_K{K}", [], 0
        with open(D / f"prompts_{tag.lower()}.jsonl", "w") as fo:
            for tn, r in keep.iterrows():
                st = traj[tn]
                steps = P.merge_openhands(st) if r.harness == "openhands" else st
                assert len(steps) == r.n_steps, tn
                first = max(1, t - K + 1)
                body = W.step_lines(steps[first - 1:t], first)
                if body not in p100[tn]:
                    mismatch += 1
                task = B.field(instr.get(r.task, "(instruction unavailable)"), 3000, [0, 0, 0])
                p = (W.HEAD_W if first > 1 else P.HEAD) + f"TASK:\n{task}\n\nAGENT STEPS:\n" + body + "\n\n" + P.QUESTION
                n_tok = len(tok.encode(p, add_special_tokens=False).ids)
                pid = f"{tn}|{tag}"
                fo.write(json.dumps({"id": pid, "trial_name": tn, "window": tag, "first": first, "K": t,
                                     "n_steps": int(r.n_steps), "qwen3_tokens": n_tok, "prompt": p}) + "\n")
                rows.append(dict(id=pid, trial_name=tn, window=tag, first=first, K=t, n_steps=int(r.n_steps), m=r.m,
                                 task=r.task, harness=r.harness, cell=r.cell, pass_=int(r.pass_), qwen3_tokens=n_tok))
        w = pd.DataFrame(rows)
        w.to_csv(D / f"labels_{tag.lower()}.csv", index=False)
        print(json.dumps({"window": tag, "prompts": len(w), "cells": int(w.cell.nunique()), "tasks": int(w.task.nunique()),
                          "not_found_in_1_100_prompt": mismatch, "qwen3_tokens_total_M": round(w.qwen3_tokens.sum() / 1e6, 2)}))


if __name__ == "__main__":
    main()
