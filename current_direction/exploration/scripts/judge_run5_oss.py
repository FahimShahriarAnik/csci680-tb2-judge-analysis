"""RQ1 open frontier-class judge: gpt-oss-120b (OpenAI open weights, Aug 2025, before TB2). Resumable.

Usage:
  python -I judge_run5_oss.py --model gpt-oss:120b --mode direct --plan full [--host http://127.0.0.1:11500]
  python -I judge_run5_oss.py --model gpt-oss:120b --mode reason --plan q1

Prompts, questions, scoring, label files, W&B project and output folder are judge_run5.py's (imported,
unchanged; the queued Qwen jobs keep running that file). gpt-oss always reasons in its chat template, so:
  direct  /api/generate with the raw harmony prompt and the assistant turn opened on the final channel:
          the reasoning step is skipped and the answer token comes first. num_ctx 8192 as in the
          Qwen ladder. Primary, comparable to the ladder.
  reason  /api/chat with think="low"; the score is read at the answer token right after
          <|channel|>final<|message|>. num_ctx 16384, num_predict 512. Secondary. Yes/no questions only.
Plans: full (as judge_run5 full: 22,636 calls), q1 (smoke, step 8 and end of run, q1 only: 6,233 calls).
Outputs: judge_v4/scores_<model>_<mode>_{main,end}.jsonl and meta_<model>_<mode>.json.
"""
import argparse, hashlib, json, socket, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge_run5 as J

SYS = ("<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\n"
       "Knowledge cutoff: 2024-06\nCurrent date: 2026-12-04\n\nReasoning: low\n\n"
       "# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>")
FINAL = "<|start|>assistant<|channel|>final<|message|>"
CTX = {"direct": 8192, "reason": 16384}
PLANS = {"full": J.PLANS["full"],
         "q1": [("smoke", "main", ["q1"]), ("main", "main", ["q1"]), ("end", "end", ["q1"])]}


def call(host, model, prompt, kind, mode):
    opts = {"temperature": 0, "num_ctx": CTX[mode],
            "num_predict": (4 if kind == "yn" else 24) if mode == "direct" else 512}
    if mode == "direct":
        path, body = "/api/generate", {"prompt": SYS + "<|start|>user<|message|>" + prompt + "<|end|>" + FINAL,
                                       "raw": True}
    else:
        path, body = "/api/chat", {"messages": [{"role": "user", "content": prompt}], "think": "low"}
    body.update(model=model, stream=False, options=opts, keep_alive="30m")
    if kind == "yn":
        body.update(logprobs=True, top_logprobs=20)
    else:
        body["format"] = J.FMT
    return J.post(host, path, body)


def answer_part(resp, mode):
    """The logprobs from the answer token on: all of them (direct), or those after the final-channel marker."""
    lp = resp.get("logprobs") or []
    if mode == "reason":
        toks, start = [t.get("token") for t in lp], None
        for i in range(2, len(toks)):
            if toks[i - 2:i + 1] == ["<|channel|>", "final", "<|message|>"]:
                start = i + 1
        lp = lp[start:] if start is not None else []
    return {"logprobs": lp}


def score_one(host, model, rec, v, mode):
    question, kind, sign = J.VARIANTS[v]
    row = dict(id=rec["id"], variant=v, model=model, mode=mode)
    t0 = time.time()
    try:
        resp = call(host, model, J.build(rec["prompt"], question), kind, mode)
        text = resp.get("response") if mode == "direct" else (resp.get("message") or {}).get("content")
        text = text or ""
        if kind == "yn":
            ly, ln, flag = J.yes_no(answer_part(resp, mode))
            lo = None if ly is None else ly - ln
            row.update(lp_yes=ly, lp_no=ln, logodds_yes=lo, flag=flag,
                       success=None if lo is None else sign * lo)
        else:
            try:
                s = json.loads(text).get("score")
            except Exception:
                s = None
            row.update(success=s, flag="" if s is not None else "no_score")
        row.update(answer=text[:24], prompt_tokens=resp.get("prompt_eval_count"),
                   out_tokens=resp.get("eval_count"), done_reason=resp.get("done_reason"))
        if (row["prompt_tokens"] or 0) >= CTX[mode] - 32:
            row["flag"] = (row.get("flag") or "") + ";ctx_full"
    except Exception as e:
        row.update(success=None, flag="error", error=str(e)[:200])
    row["ms"] = int((time.time() - t0) * 1000)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=list(CTX), required=True)
    ap.add_argument("--plan", choices=list(PLANS), default="full")
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--host", default="http://127.0.0.1:11434")
    ap.add_argument("--no-wandb", action="store_true")
    a = ap.parse_args()
    phases = PLANS[a.plan]
    if a.mode == "reason" and any(J.VARIANTS[v][1] != "yn" for _, _, vs in phases for v in vs):
        sys.exit("reason mode takes yes/no questions only: use --plan q1")

    prompts = {s: J.read_jsonl(J.V3 / f"prompts_{s}.jsonl") for s in ("main", "end")}
    tag = a.model.replace(":", "-") + f"_{a.mode}" + (f"_rep{a.rep}" if a.rep > 1 else "")
    out = {s: J.V4 / f"scores_{tag}_{s}.jsonl" for s in ("main", "end")}
    header_hash = hashlib.sha256((J.HEAD_FIRST + J.HEAD_LAST + json.dumps(J.VARIANTS)).encode()).hexdigest()[:12]
    meta = dict(model=a.model, mode=a.mode, plan=a.plan, rep=a.rep, tag=tag, digest=J.model_digest(a.host, a.model),
                ollama=J.get(a.host, "/api/version").get("version"), node=socket.gethostname().split(".")[0],
                gpu=J.gpu_name(), num_ctx=CTX[a.mode], prompt_hash=header_hash,
                system_hash=hashlib.sha256(SYS.encode()).hexdigest()[:12],
                smoke_n=J.SMOKE_N, smoke_step=J.SMOKE_STEP, started=time.strftime("%Y-%m-%d %H:%M:%S"))
    smoke_recs = prompts["main"][::J.SMOKE_STEP][:J.SMOKE_N]
    planned = sum(len(prompts[s]) * len(vs) for name, s, vs in phases if name != "smoke")
    meta["planned_calls"] = planned

    run = None
    if not a.no_wandb:
        try:
            import wandb
            run = wandb.init(project=J.WANDB_PROJECT, group="open-frontier", name=tag, job_type=a.plan,
                             config=meta, reinit="finish_previous",
                             settings=wandb.Settings(console="off", save_code=False, disable_git=True))
        except Exception as e:
            print(f"wandb disabled: {e}", flush=True)

    def log(d):
        print(json.dumps(d), flush=True)
        if run is not None:
            try:
                run.log(d)
            except Exception:
                pass

    labels = {s: J.load_labels(s) for s in ("main", "end")}
    done_rows = {s: J.read_jsonl(out[s]) for s in ("main", "end")}
    done = {s: {(r["id"], r["variant"]) for r in done_rows[s]} for s in ("main", "end")}
    n_done = sum(len(done[s]) for s in ("main", "end"))
    t_start, n_new = time.time(), 0
    for name, s, vs in phases:
        recs = smoke_recs if name == "smoke" else prompts[s]
        with open(out[s], "a") as f:
            for rec in recs:
                for v in vs:
                    if (rec["id"], v) in done[s]:
                        continue
                    row = score_one(a.host, a.model, rec, v, a.mode)
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    done[s].add((rec["id"], v))
                    done_rows[s].append(row)
                    n_done += 1
                    n_new += 1
                    if n_new % 50 == 0:
                        spc = (time.time() - t_start) / n_new
                        c = J.flag_counts(done_rows[s])
                        log({"phase": name, "calls_done": n_done, "progress": n_done / planned,
                             "s_per_call": spc, "eta_min": (planned - n_done) * spc / 60,
                             f"{s}/errors": c["error"], f"{s}/no_answer": c["no_answer"],
                             f"{s}/unlisted_share": c["unlisted"] / max(c["rows"], 1),
                             f"{s}/ctx_full": c["ctx_full"], f"{s}/q1_yes_rate": c["yes"] / max(c["yn"], 1)})
        if name == "smoke":   # report only (user, 2026-12-04)
            ids = {r["id"] for r in smoke_recs}
            _, checks = J.gate([r for r in done_rows["main"] if r["id"] in ids and r["variant"] in vs])
            log({"phase": "smoke", **{f"gate/{k}": int(v) for k, v in checks.items()}})
            continue
        res = {}
        for v in vs:
            auc, n = J.within_cell_auc(done_rows[s], labels[s], v)
            res[f"auc_{s}/{v}"], res[f"cells_{s}/{v}"] = auc, n
        c = J.flag_counts(done_rows[s])
        res.update({f"{s}/unlisted_share_final": c["unlisted"] / max(c["rows"], 1),
                    f"{s}/q1_yes_rate_final": c["yes"] / max(c["yn"], 1)})
        log({"phase": name, **res})
        if run is not None:
            run.summary.update(res)

    meta.update(status="finished", finished=time.strftime("%Y-%m-%d %H:%M:%S"), new_calls=n_new,
                minutes=round((time.time() - t_start) / 60, 1))
    (J.V4 / f"meta_{tag}.json").write_text(json.dumps(meta, indent=1))
    if run is not None:
        run.summary["status"] = "finished"
        run.finish()
    print(f"finished: {n_new} new calls, {meta['minutes']} min", flush=True)


if __name__ == "__main__":
    main()
