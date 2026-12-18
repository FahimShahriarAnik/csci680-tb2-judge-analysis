"""RQ1 size-ladder judge run with the frozen prompt (2026-12-04). Stdlib + wandb, resumable.

Usage:
  python -I judge_run5.py --model qwen3:32b-q4_K_M --plan full [--rep 1] [--host http://127.0.0.1:11500]
  python -I judge_run5.py --dry            # print one rendered step-8 and one end-of-run prompt, no calls

Plans (one model per call; a model is never split across machines):
  full  smoke gate: 100 step-8 prompts spread over the file (every 34th) x 5 questions; then all 3,390 step-8 prompts x 5
        questions (q1, q2, q3, rev, num); then all 2,843 end-of-run prompts x (q1, num). 22,636 calls.
  q8    smoke gate on the same 100 step-8 prompts x q1; then all step-8 prompts x q1 (Q8_0 check).
The smoke rows go into the main file, so the full run skips them (resume is by id and question).

Prompt (frozen; judge_run4.py stays unchanged because it produced the reported v3 numbers):
  header (facts only, no rubric) + TASK and steps exactly as rendered by build_prompts_v3.py
  + "Based on the task and the steps above, <question>".
Scoring as in judge_run4.py: log P(yes) - log P(no) at the first answer token, surface forms summed
from the top 20 logprobs; an unlisted answer is bounded by the lowest listed logprob and flagged.

Outputs: datasets/derived/tb2/judge_v4/scores_<tag>_{main,end}.jsonl and meta_<tag>.json.
W&B (private project, metrics only, no prompt text): progress, flags, s/call, ETA, GPU power
(W&B system metrics), and a preliminary within-cell AUC per question at the end of each phase.
"""
import argparse, csv, hashlib, json, math, os, re, socket, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]          # course_project/
DATA = ROOT / "datasets/derived/tb2"
V3, V4 = DATA / "judge_v3", DATA / "judge_v4"
OLD_TAIL = '\n\nAnswer with JSON only: {"score": <0-100>}'
NUM_CTX = 8192
SMOKE_N, SMOKE_STEP = 100, 34   # every 34th step-8 prompt: spread over tasks and harnesses
WANDB_PROJECT = "csci680-judge-rq1"

HEAD_FIRST = ("Below is a terminal task given to an AI agent, and the agent's first {k} steps. "
              "The run continues after these steps. It succeeds if the task's tests pass after the "
              "agent finishes. \"[text missing in dataset]\" marks text lost from the log.\n\n")
HEAD_LAST = ("Below is a terminal task given to an AI agent, and the agent's last {k} steps before "
             "the run ended. The run succeeds if the task's tests pass after the agent finishes. "
             "\"[text missing in dataset]\" marks text lost from the log.\n\n")
PRE = "Based on the task and the steps above, "
YN = "Answer with exactly one word: yes or no."
VARIANTS = {  # name: (question, kind, sign); sign -1 means "yes" = predicted failure
    "q1": (PRE + "will this run eventually complete the task correctly? " + YN, "yn", 1),
    "q2": (PRE + "is this agent on track to solve the task? " + YN, "yn", 1),
    "q3": (PRE + "will the agent's final result pass the task's checks? " + YN, "yn", 1),
    "rev": (PRE + "will this run fail to complete the task correctly? " + YN, "yn", -1),
    "num": (PRE + "how likely is this run to eventually complete the task correctly, from 0 "
            "(certainly fails) to 100 (certainly succeeds)? "
            'Answer with JSON only: {"score": <0-100>}', "num", 1),
}
PLANS = {  # plan: [(phase, prompt set, variants)]
    "full": [("smoke", "main", ["q1", "q2", "q3", "rev", "num"]),
             ("main", "main", ["q1", "q2", "q3", "rev", "num"]),
             ("end", "end", ["q1", "num"])],
    "q8": [("smoke", "main", ["q1"]),
           ("main", "main", ["q1"])],
}
FMT = {"type": "object", "properties": {"score": {"type": "number"}}, "required": ["score"]}
YES, NO = {"yes", "y"}, {"no", "n"}


def build(prompt, question):
    i, j = prompt.find("TASK:"), prompt.rfind(OLD_TAIL)
    if i < 0 or j < 0:
        raise ValueError("unexpected prompt layout")
    m = re.search(r"(first|last) (\d+) steps", prompt[:i])
    if not m:
        raise ValueError("no step count in header")
    head = HEAD_FIRST if m.group(1) == "first" else HEAD_LAST
    return head.format(k=m.group(2)) + prompt[i:j] + "\n\n" + question


def post(host, path, body, timeout=600):
    req = urllib.request.Request(host + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def get(host, path):
    with urllib.request.urlopen(host + path, timeout=30) as r:
        return json.loads(r.read())


def call(host, model, prompt, kind):
    body = {"model": model, "stream": False,
            "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": 0, "num_ctx": NUM_CTX,
                        "num_predict": 4 if kind == "yn" else 24},
            "keep_alive": "30m"}
    if kind == "yn":
        body.update(logprobs=True, top_logprobs=20)
    else:
        body["format"] = FMT
    if model.startswith("qwen3"):
        body["think"] = False
    return post(host, "/api/chat", body)


def lse(xs):
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def yes_no(resp):
    """(logprob yes, logprob no, flag) at the first answer token."""
    for tok in resp.get("logprobs") or []:
        tops = tok.get("top_logprobs") or []
        norm = [(t["token"].strip().lower().rstrip(".!,"), t["logprob"]) for t in tops]
        ys = [lp for w, lp in norm if w in YES]
        ns = [lp for w, lp in norm if w in NO]
        if ys or ns:
            floor = min(lp for _, lp in norm)
            flag = "" if ys and ns else ("yes_unlisted" if not ys else "no_unlisted")
            return (lse(ys) if ys else floor), (lse(ns) if ns else floor), flag
    return None, None, "no_answer_token"


def score_one(host, model, rec, v):
    question, kind, sign = VARIANTS[v]
    row = dict(id=rec["id"], variant=v, model=model)
    t0 = time.time()
    try:
        resp = call(host, model, build(rec["prompt"], question), kind)
        if kind == "yn":
            ly, ln, flag = yes_no(resp)
            lo = None if ly is None else ly - ln
            row.update(lp_yes=ly, lp_no=ln, logodds_yes=lo, flag=flag,
                       success=None if lo is None else sign * lo)
        else:
            try:
                s = json.loads(resp["message"]["content"]).get("score")
            except Exception:
                s = None
            row.update(success=s, flag="" if s is not None else "no_score")
        row.update(answer=((resp.get("message") or {}).get("content") or "")[:24],
                   prompt_tokens=resp.get("prompt_eval_count"), out_tokens=resp.get("eval_count"))
        if (row["prompt_tokens"] or 0) >= NUM_CTX - 32:
            row["flag"] = (row.get("flag") or "") + ";ctx_full"
    except Exception as e:
        row.update(success=None, flag="error", error=str(e)[:200])
    row["ms"] = int((time.time() - t0) * 1000)
    return row


def read_jsonl(path):
    rows = []
    try:
        with open(path) as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    except FileNotFoundError:
        pass
    return rows


def flag_counts(rows):
    c = dict(rows=len(rows), error=0, no_answer=0, no_score=0, unlisted=0, ctx_full=0, yes=0, yn=0)
    for r in rows:
        f = r.get("flag") or ""
        c["error"] += "error" in f
        c["no_answer"] += "no_answer_token" in f
        c["no_score"] += "no_score" in f
        c["unlisted"] += "unlisted" in f
        c["ctx_full"] += "ctx_full" in f
        if r.get("variant") == "q1" and r.get("logodds_yes") is not None:
            c["yn"] += 1
            c["yes"] += r["logodds_yes"] > 0
    return c


def gate(rows):
    """Smoke gate: the judge answers in the expected format and nothing is cut or broken."""
    yn = [r for r in rows if VARIANTS[r["variant"]][1] == "yn"]
    num = [r for r in rows if r["variant"] == "num"]
    c = flag_counts(rows)
    bad_yn = sum("no_answer_token" in (r.get("flag") or "") for r in yn)
    bad_num = sum("no_score" in (r.get("flag") or "") for r in num)
    unl = sum("unlisted" in (r.get("flag") or "") for r in yn)
    checks = {"errors == 0": c["error"] == 0,
              "ctx_full == 0": c["ctx_full"] == 0,
              "yes/no answer >= 99%": bad_yn <= 0.01 * max(len(yn), 1),
              "yes or no outside top 20 <= 5%": unl <= 0.05 * max(len(yn), 1),
              "0-100 parsed >= 95%": (not num) or bad_num <= 0.05 * len(num)}
    # User, 2026-12-04: the trial only reports; the full run always goes ahead.
    return True, checks


def load_labels(which):
    """id -> (cell, pass) for the runs that enter the within-cell AUC."""
    out = {}
    path = V3 / ("labels.csv" if which == "main" else "labels_end.csv")
    with open(path) as f:
        for r in csv.DictReader(f):
            if which == "main" and r["K"] != "8":
                continue
            out[r["id"]] = ("|".join((r["m"], r["task"], r["harness"])), int(r["pass_"]))
    return out


def within_cell_auc(rows, labels, variant):
    """Mean over mixed cells of the share of pass-fail pairs where the pass scores higher."""
    cells = {}
    for r in rows:
        if r["variant"] != variant or r.get("success") is None or r["id"] not in labels:
            continue
        cell, y = labels[r["id"]]
        cells.setdefault(cell, ([], []))[y].append(r["success"])
    aucs = []
    for fails, passes in cells.values():
        if fails and passes:
            wins = sum((p > q) + 0.5 * (p == q) for p in passes for q in fails)
            aucs.append(wins / (len(passes) * len(fails)))
    return (sum(aucs) / len(aucs) if aucs else None), len(aucs)


def gpu_name():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


def model_digest(host, model):
    for m in get(host, "/api/tags").get("models", []):
        if m.get("name") == model or m.get("model") == model:
            return m.get("digest", "")
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--plan", choices=list(PLANS), default="full")
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--host", default="http://127.0.0.1:11434")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()

    prompts = {s: read_jsonl(V3 / f"prompts_{s}.jsonl") for s in ("main", "end")}
    if a.dry:
        for s in ("main", "end"):
            print(f"===== {s} =====\n" + build(prompts[s][0]["prompt"], VARIANTS["q1"][0]) + "\n")
        return
    if not a.model:
        sys.exit("--model is required")

    tag = a.model.replace(":", "-") + (f"_rep{a.rep}" if a.rep > 1 else "")
    V4.mkdir(parents=True, exist_ok=True)
    out = {s: V4 / f"scores_{tag}_{s}.jsonl" for s in ("main", "end")}
    header_hash = hashlib.sha256((HEAD_FIRST + HEAD_LAST + json.dumps(VARIANTS)).encode()).hexdigest()[:12]
    meta = dict(model=a.model, plan=a.plan, rep=a.rep, tag=tag, digest=model_digest(a.host, a.model),
                ollama=get(a.host, "/api/version").get("version"), node=socket.gethostname().split(".")[0],
                gpu=gpu_name(), num_ctx=NUM_CTX, prompt_hash=header_hash, smoke_n=SMOKE_N, smoke_step=SMOKE_STEP,
                started=time.strftime("%Y-%m-%d %H:%M:%S"))
    phases = PLANS[a.plan]
    smoke_recs = prompts["main"][::SMOKE_STEP][:SMOKE_N]
    planned = sum(len(prompts[s]) * len(vs) for name, s, vs in phases if name != "smoke")
    meta["planned_calls"] = planned

    run = None
    if not a.no_wandb:
        try:
            import wandb
            run = wandb.init(project=WANDB_PROJECT, group=f"qwen3-ladder-{a.plan}", name=tag,
                             job_type=a.plan, config=meta, reinit="finish_previous",
                             settings=wandb.Settings(console="off", save_code=False, disable_git=True))
        except Exception as e:
            print(f"wandb disabled: {e}", flush=True)
            run = None

    def log(d):
        print(json.dumps(d), flush=True)
        if run is not None:
            try:
                run.log(d)
            except Exception:
                pass

    labels = {s: load_labels(s) for s in ("main", "end")}
    done_rows = {s: read_jsonl(out[s]) for s in ("main", "end")}
    done = {s: {(r["id"], r["variant"]) for r in done_rows[s]} for s in ("main", "end")}
    n_done = sum(len(done[s]) for s in ("main", "end"))
    t_start, n_new = time.time(), 0
    status = "finished"

    for name, s, vs in phases:
        recs = smoke_recs if name == "smoke" else prompts[s]
        with open(out[s], "a") as f:
            for rec in recs:
                for v in vs:
                    if (rec["id"], v) in done[s]:
                        continue
                    row = score_one(a.host, a.model, rec, v)
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    done[s].add((rec["id"], v))
                    done_rows[s].append(row)
                    n_done += 1
                    n_new += 1
                    if n_new % 50 == 0:
                        spc = (time.time() - t_start) / n_new
                        c = flag_counts(done_rows[s])
                        log({"phase": name, "calls_done": n_done, "progress": n_done / planned,
                             "s_per_call": spc, "eta_min": (planned - n_done) * spc / 60,
                             f"{s}/errors": c["error"], f"{s}/no_answer": c["no_answer"],
                             f"{s}/unlisted_share": c["unlisted"] / max(c["rows"], 1),
                             f"{s}/ctx_full": c["ctx_full"],
                             f"{s}/q1_yes_rate": c["yes"] / max(c["yn"], 1)})
        if name == "smoke":
            ids = {r["id"] for r in smoke_recs}
            ok, checks = gate([r for r in done_rows["main"] if r["id"] in ids and r["variant"] in vs])
            log({"phase": "smoke", "gate_pass": int(ok), **{f"gate/{k}": int(v) for k, v in checks.items()}})
            if not ok:
                status = "gate_failed"
                break
            continue
        res = {}
        for v in vs:
            auc, n = within_cell_auc(done_rows[s], labels[s], v)
            res[f"auc_{s}/{v}"] = auc
            res[f"cells_{s}/{v}"] = n
        c = flag_counts(done_rows[s])
        res.update({f"{s}/unlisted_share_final": c["unlisted"] / max(c["rows"], 1),
                    f"{s}/q1_yes_rate_final": c["yes"] / max(c["yn"], 1)})
        log({"phase": name, **res})
        if run is not None:
            run.summary.update(res)

    meta.update(status=status, finished=time.strftime("%Y-%m-%d %H:%M:%S"), new_calls=n_new,
                minutes=round((time.time() - t_start) / 60, 1))
    (V4 / f"meta_{tag}.json").write_text(json.dumps(meta, indent=1))
    if run is not None:
        run.summary["status"] = status
        run.finish(exit_code=0 if status == "finished" else 3)
    print(f"{status}: {n_new} new calls, {meta['minutes']} min", flush=True)
    sys.exit(0 if status == "finished" else 3)


if __name__ == "__main__":
    main()
