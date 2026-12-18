"""RQ4 smoke test for the Qwen judge (plumbing only, not a result). Runs on this machine's GPU.

Phase 1  server with 1 slot, num_ctx 32768: 20 runs (5 per harness, all 4 ranges of a run sent in order
         steps 1-25 -> 1-100), 80 calls. Checks: thinking off, JSON score parses, nothing cut, scores spread,
         speed, and whether a run's later prompts reuse the shared start of the earlier one.
Phase L  same server, num_ctx 196608: 4 prompts longer than 32K tokens, including the longest.
Phase 2  server with 4 slots, num_ctx 32768: 16 new prompts (4 runs x 4 ranges) sent 4 at a time
         (throughput), then 8 phase-1 prompts again (same score as with 1 slot?).
Outputs: datasets/derived/tb2/judge_rq4/smoke/calls.jsonl, summary.json. No prompt text is logged.
Usage: python -I smoke_rq4.py
"""
import json, re, subprocess, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[3]
D = ROOT / "datasets/derived/tb2/judge_rq4"
S = D / "smoke"
SH = Path(__file__).resolve().parent / "ollama_rq4.sh"
MODEL = "qwen3.8:27b"
FMT = {"type": "object", "properties": {"score": {"type": "number"}}, "required": ["score"]}
P1, P4 = 11600, 11601
rng = np.random.default_rng(0)


def post(port, body, timeout=1800):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def call(port, rec, phase, num_ctx):
    body = {"model": MODEL, "stream": False, "think": False, "format": FMT, "keep_alive": "10m",
            "messages": [{"role": "user", "content": rec["prompt"]}],
            "options": {"temperature": 0, "num_ctx": num_ctx, "num_predict": 24}}
    row = {k: rec[k] for k in ("id", "trial_name", "share", "K", "qwen3_tokens")}
    row.update(phase=phase, num_ctx=num_ctx)
    t0 = time.time()
    try:
        r = post(port, body)
        msg = r.get("message") or {}
        content = (msg.get("content") or "").strip()
        try:
            score = float(json.loads(content)["score"]); ok = 0 <= score <= 100
        except (ValueError, KeyError, TypeError):
            score, ok = None, False
        row.update(score=score, parse_ok=ok, content=content[:60], thinking_chars=len(msg.get("thinking") or ""),
                   prompt_eval_count=r.get("prompt_eval_count"), eval_count=r.get("eval_count"),
                   prompt_eval_s=(r.get("prompt_eval_duration") or 0) / 1e9, total_s=(r.get("total_duration") or 0) / 1e9,
                   load_s=(r.get("load_duration") or 0) / 1e9, done_reason=r.get("done_reason"), error=None)
    except Exception as e:  # noqa: BLE001 - every failure is recorded, none stops the test
        row.update(score=None, parse_ok=False, error=repr(e)[:200])
    row["wall_s"] = round(time.time() - t0, 3)
    with open(S / "calls.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    return row


class GpuPeak(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True); self.peak, self.stop = 0, False
    def run(self):
        while not self.stop:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True).stdout.split()
            if out:
                self.peak = max(self.peak, int(out[0]))
            time.sleep(2)


def server(action, port, slots=1):
    args = ["bash", str(SH), action, str(port)] + ([str(slots)] if action == "start" else [])
    print(subprocess.run(args, capture_output=True, text=True).stdout.strip(), flush=True)


def main():
    S.mkdir(parents=True, exist_ok=True)
    (S / "calls.jsonl").unlink(missing_ok=True)
    lab = pd.read_csv(D / "labels.csv")
    full = lab[lab.share == 100]
    fit = full[full.qwen3_tokens <= 30000]
    pick = pd.concat([fit[fit.harness == h].sample(5, random_state=0) for h in sorted(fit.harness.unique())])
    rest = fit[~fit.trial_name.isin(pick.trial_name)]
    par = pd.concat([rest[rest.harness == h].sample(1, random_state=1) for h in sorted(rest.harness.unique())])
    long_ = full[full.qwen3_tokens > 32704].sort_values("qwen3_tokens")
    long_ids = list(long_.id.iloc[np.linspace(0, len(long_) - 1, 4).round().astype(int)])
    want_runs = set(pick.trial_name) | set(par.trial_name)
    recs = {}
    for line in open(D / "prompts.jsonl"):
        r = json.loads(line)
        if r["trial_name"] in want_runs or r["id"] in long_ids:
            recs[r["id"]] = r
    order = lambda runs: [recs[f"{t}|R{s}"] for t in runs for s in (25, 50, 75, 100)]

    gpu = GpuPeak(); gpu.start()
    t = time.time(); ph1 = [call(P1, r, "p1_seq", 32768) for r in order(pick.trial_name)]
    wall1 = time.time() - t
    phl = [call(P1, recs[i], "long", 196608) for i in long_ids]
    peak_long = gpu.peak
    server("stop", P1); time.sleep(3); server("start", P4, 4)
    call(P4, order(par.trial_name)[0], "warmup", 32768)            # load the model before timing
    t = time.time()
    with ThreadPoolExecutor(4) as ex:                                  # one run per worker, ranges in order
        ph2 = [x for xs in ex.map(lambda tr: [call(P4, r, "p2_par", 32768) for r in order([tr])], par.trial_name) for x in xs]
    wall2 = time.time() - t
    again = [r for r in order(pick.trial_name) if r["share"] in (50, 100)][:8]
    with ThreadPoolExecutor(4) as ex:
        rep = list(ex.map(lambda r: call(P4, r, "p2_repeat", 32768), again))
    server("stop", P4); gpu.stop = True

    c = pd.DataFrame(ph1 + phl + ph2 + rep)
    first = c[(c.phase == "p1_seq") & (c.share == 25)]
    tok_ratio = float((first.prompt_eval_count / first.qwen3_tokens).median())
    later = c[(c.phase == "p1_seq") & (c.share > 25)]
    reuse = float((later.prompt_eval_count / (later.qwen3_tokens * tok_ratio)).median())
    p1, p2 = c[c.phase == "p1_seq"], c[c.phase == "p2_par"]
    s1 = dict(zip(p1.id, p1.score)); same = [s1[r["id"]] == r["score"] for r in rep]
    log = "".join(open(f).read() for f in S.glob("logs/ollama_*_p*.log"))
    lab_all = lab.assign(tok=lab.qwen3_tokens * tok_ratio)
    summary = {
        "calls": int(len(c)), "errors": int(c.error.notna().sum()),
        "parse_ok": float(c.parse_ok.mean()), "done_reason": c.done_reason.value_counts().to_dict(),
        "thinking_chars_total": int(c.thinking_chars.fillna(0).sum()), "eval_count_max": int(c.eval_count.fillna(0).max()),
        "truncation_warnings_in_server_log": len(re.findall(r"truncat", log, re.I)),
        "scores": {"distinct": int(c.score.nunique()), "top_value_share": float(c.score.value_counts(normalize=True).iloc[0]),
                   "mean_by_range": c[c.phase == "p1_seq"].groupby("share").score.mean().round(1).to_dict(),
                   "values": c.score.value_counts().head(8).to_dict()},
        "qwen38_tokens_per_qwen3_token": round(tok_ratio, 3),
        "prefix_reuse_evaluated_share_median": round(reuse, 3),
        "speed_seq_prompt_tok_per_s": round(float(p1.prompt_eval_count.sum() / p1.prompt_eval_s.sum()), 1),
        "speed_seq_wall_per_call_s": round(wall1 / len(p1), 2),
        "throughput_seq_tok_per_s_wall": round(float(p1.prompt_eval_count.sum() / wall1), 1),
        "throughput_4slots_tok_per_s_wall": round(float(p2.prompt_eval_count.sum() / wall2), 1),
        "same_score_4slots_vs_1slot": f"{sum(same)}/{len(same)}",
        "long": c[c.phase == "long"][["qwen3_tokens", "prompt_eval_count", "score", "done_reason", "total_s", "error"]].to_dict("records"),
        "gpu_peak_mib": gpu.peak, "gpu_peak_mib_through_long": peak_long,
        "full_run_tokens_M_est": round(float(lab_all.tok.sum() / 1e6), 1),
        "full_run_tokens_M_est_by_range": (lab_all.groupby("share").tok.sum() / 1e6).round(1).to_dict(),
    }
    json.dump(summary, open(S / "summary.json", "w"), indent=1, default=str)
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
