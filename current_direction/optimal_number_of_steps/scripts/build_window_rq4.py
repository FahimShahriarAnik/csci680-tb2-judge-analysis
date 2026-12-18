"""RQ4 window prompts: drop the first LO% of every run's steps and keep the rest up to 75%, i.e. the steps in the
1-75 prompt that are not in the 1-LO prompt. LO = 25 gives steps 26-75 (tag W26_75); LO = 30 gives W31_75, and so on.

Same runs, steps, clipping and question as build_prompts_rq4.py. Steps K25+1 .. K75, where K = max(1, ceil(share * n / 100));
if that is empty (very short runs) the window is step K75 alone. Steps keep their original numbers, and the header
says the earliest steps are left out (otherwise identical to the main header).
Check: every window's step lines appear verbatim in the same run's 1-75 prompt.

Outputs (datasets/derived/tb2/judge_rq4/, or --out DIR): prompts_w<LO+1>_75.jsonl, labels_w<LO+1>_75.csv.
Usage: python -I build_window_rq4.py LO [LO ...] [--out DIR]   (raw data is read once for all LOs)
"""
import json, math, sys
from pathlib import Path
import pandas as pd
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_prompts_rq4 as P   # noqa: E402  (same merge, clipping and question)
B = P.B

HI = 75
HEAD_W = ("Below is a terminal task given to an AI agent, and part of the agent's steps so far: the earliest steps "
          "are left out, and the steps shown keep their original numbers. The run succeeds "
          "if the task's tests pass after the agent finishes. \"[text missing in dataset]\" marks text "
          "lost from the log.\n\n")


def step_lines(steps, first):
    counts, lines = [0, 0, 0], []
    for i, s in enumerate(steps):
        msg = B.field(s.get("msg"), 800, counts, thought=True)
        commands = [B.cstr(t.get("cmd")) for t in (s.get("tools") or [])]
        c = " && ".join(B.MISSING_TEXT if B.MISSING.fullmatch(x) else x for x in commands)
        f = P.fns(s).replace("\r", " ").replace("\n", " ")
        lines.append(f"[step {first + i}] THOUGHT: {msg}\n  ACTION({f or 'none'}): {B.field(c, 600, counts)}\n"
                     f"  OUTPUT: {B.field(s.get('obs'), 1600, counts)}")
    return "\n".join(lines)


def main():
    args = sys.argv[1:]
    out = Path(args[args.index("--out") + 1]) if "--out" in args else P.OUT
    los = [int(a) for a in args if a.isdigit()]
    D = P.OUT
    lab = pd.read_csv(D / "labels.csv")
    l75 = lab[lab.share == HI].set_index("trial_name")
    p75 = {r["trial_name"]: r["prompt"] for r in map(json.loads, open(D / "prompts.jsonl")) if r["share"] == HI}
    traj, instr = B.load_raw(ROOT_RAW, set(l75.index))
    tok = Tokenizer.from_file(str(P.DATA / "judge_v3/qwen3_tokenizer.json"))
    tok.no_truncation(); tok.no_padding()

    for lo in los:
        build(D, out, lo, l75, p75, traj, instr, tok)


def build(D, out, LO, l75, p75, traj, instr, tok):
    TAG = f"W{LO + 1}_{HI}"
    rows, forced, mismatch = [], 0, 0
    with open(out / f"prompts_{TAG.lower()}.jsonl", "w") as fo:
        for tn, r in l75.iterrows():
            st = traj[tn]
            steps = P.merge_openhands(st) if r.harness == "openhands" else st
            n = len(steps)
            assert n == r.n_steps, tn
            k_lo, k_hi = max(1, math.ceil(LO * n / 100)), max(1, math.ceil(HI * n / 100))
            first = k_lo + 1
            if first > k_hi:
                first, forced = k_hi, forced + 1
            body = step_lines(steps[first - 1:k_hi], first)
            if body not in p75[tn]:
                mismatch += 1
            task = B.field(instr.get(r.task, "(instruction unavailable)"), 3000, [0, 0, 0])
            p = HEAD_W + f"TASK:\n{task}\n\nAGENT STEPS:\n" + body + "\n\n" + P.QUESTION
            t = len(tok.encode(p, add_special_tokens=False).ids)
            pid = f"{tn}|{TAG}"
            fo.write(json.dumps({"id": pid, "trial_name": tn, "window": TAG, "first": first, "K": k_hi,
                                 "n_steps": n, "qwen3_tokens": t, "prompt": p}) + "\n")
            rows.append(dict(id=pid, trial_name=tn, window=TAG, first=first, K=k_hi, n_steps=n, m=r.m, task=r.task,
                             harness=r.harness, cell=r.cell, pass_=int(r.pass_), qwen3_tokens=t))
    w = pd.DataFrame(rows)
    w.to_csv(out / f"labels_{TAG.lower()}.csv", index=False)
    shown = w.K - w.first + 1
    print(json.dumps({"window": TAG, "prompts": len(w), "forced_single_step": forced, "not_found_in_1_75_prompt": mismatch,
                      "steps_shown_median": float(shown.median()), "share_of_run_median": float((shown / w.n_steps).median()),
                      "qwen3_tokens_total_M": round(w.qwen3_tokens.sum() / 1e6, 2)}, indent=1))


ROOT_RAW = P.ROOT / "datasets/tb2_trajectories_raw"

if __name__ == "__main__":
    main()
