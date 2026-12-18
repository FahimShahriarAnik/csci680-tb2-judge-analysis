"""RQ4 full run with Claude Haiku 4.5 as the judge, on the Batch API (half price), with a hard spending cap.

Same prompts, cells, settings and gate as the Qwen run (settings in haiku_rq4.py). Order: steps 1-100, then 1-75,
1-50, 1-25, one batch per range; after each range the gate (rq4_gate.py --dir haiku) must pass before the next.
Requests that error, expire or don't parse are sent once more in a small follow-up batch (as the Qwen worker retried once).
Plumbing halt: more than 1% of a range still unscored after that.

Cost cap: ledger.json keeps every charge (the smoke test, each batch). Before any batch is submitted, its worst
case (exact input tokens from token_counts.jsonl + 24 output tokens per request, at batch prices) is added to what
is already spent or committed; if that total would pass CAP_USD the batch is not submitted and the run stops.
The cap covers this script only, not other uses of the API key.

Usage (claude_api venv; runs for hours, start with nohup): python -I haiku_batch_rq4.py
State is kept in datasets/derived/tb2/judge_rq4/haiku/, so a restart picks up where it stopped. No prompt text is saved.
"""
import json, subprocess, sys, time
from datetime import datetime
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import haiku_rq4 as HR

CAP_USD = 100.0
BATCH = {"in": 0.50, "out": 2.50}        # USD per million tokens, Batch API (pricing page, 2026-12-11)
MAX_OUT = 24
ORDER = (100, 75, 50, 25)
H = HR.H
LEDGER = H / "ledger.json"
GATE = [str(Path(__file__).resolve().parent / "rq4_gate.py")]
TB2PY = sys.executable


def log(msg):
    line = f"{datetime.now().isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with open(H / "logs/driver.log", "a") as f:
        f.write(line + "\n")


def ledger():
    if LEDGER.exists():
        return json.load(open(LEDGER))
    smoke = [json.loads(l) for l in open(H / "smoke_calls.jsonl")]
    usd = sum(r.get("input_tokens", 0) for r in smoke) / 1e6 * 1.0 + sum(r.get("output_tokens", 0) for r in smoke) / 1e6 * 5.0
    return {"cap_usd": CAP_USD, "entries": [{"what": "smoke test, 20 calls, standard API", "usd": round(usd, 4), "final": True}]}


def committed(led):
    return sum(e["usd"] for e in led["entries"])          # final = actual cost; otherwise worst case


def save(led):
    json.dump(led, open(LEDGER, "w"), indent=1)


def tokens():
    return {json.loads(l)["id"]: json.loads(l)["claude_tokens"] for l in open(H / "token_counts.jsonl")}


def submit(c, share, ids, recs, tag):
    """Submit one batch for these prompt ids, after the cap check. Returns batch id, or None if the cap stops it."""
    led = ledger()
    for e in led["entries"]:                    # already submitted before a crash: reuse it, never pay twice
        if e["what"] == f"batch R{share} {tag}" and (H / f"R{share}/custom_ids_{tag}.json").exists():
            log(f"R{share} {tag} was already submitted as {e['batch_id']}: reusing it")
            return e["batch_id"]
    tok = tokens()
    worst = sum(tok[i] for i in ids) * BATCH["in"] / 1e6 + len(ids) * MAX_OUT * BATCH["out"] / 1e6
    led = ledger()
    if committed(led) + worst > CAP_USD:
        log(f"CAP: R{share} {tag} needs up to ${worst:.2f}; spent or committed ${committed(led):.2f}; cap ${CAP_USD:.0f}. Not submitted.")
        return None
    reqs, cmap = [], {}
    for k, i in enumerate(ids):
        cid = f"r{share}_{tag}_{k:05d}"
        cmap[cid] = i
        reqs.append({"custom_id": cid, "params": {
            "model": HR.MODEL, "max_tokens": MAX_OUT, "temperature": 0, "output_config": HR.FMT,
            "messages": [{"role": "user", "content": recs[i]["prompt"]}]}})
    json.dump(cmap, open(H / f"R{share}/custom_ids_{tag}.json", "w"))
    b = c.messages.batches.create(requests=reqs)
    led["entries"].append({"what": f"batch R{share} {tag}", "batch_id": b.id, "requests": len(ids),
                           "usd": round(worst, 4), "worst_case_usd": round(worst, 4), "final": False})
    save(led)
    log(f"submitted R{share} {tag}: {len(ids)} requests, batch {b.id}, worst case ${worst:.2f}, "
        f"spent or committed now ${committed(led):.2f} of ${CAP_USD:.0f}")
    return b.id


def wait(c, bid):
    last = None
    while True:
        b = c.messages.batches.retrieve(bid)
        rc = b.request_counts
        now = (b.processing_status, rc.processing, rc.succeeded, rc.errored, rc.expired, rc.canceled)
        if now != last:
            log(f"batch {bid}: {b.processing_status} processing={rc.processing} succeeded={rc.succeeded} "
                f"errored={rc.errored} expired={rc.expired} canceled={rc.canceled}")
            last = now
        if b.processing_status == "ended":
            return
        time.sleep(60)


def collect(c, share, bid, tag, attempt):
    """Write one row per request (failures included), settle the ledger with the actual cost. Returns failed ids."""
    cmap = json.load(open(H / f"R{share}/custom_ids_{tag}.json"))
    tin = tout = 0
    failed = []
    with open(H / f"R{share}/scores_haiku.jsonl", "a") as f:
        for e in c.messages.batches.results(bid):
            row = {"id": cmap[e.custom_id], "attempt": attempt, "batch_id": bid, "result_type": e.result.type,
                   "score": None, "parse_ok": False}
            if e.result.type == "succeeded":
                m = e.result.message
                text = "".join(b.text for b in m.content if b.type == "text")
                tin += m.usage.input_tokens; tout += m.usage.output_tokens
                try:
                    s = float(json.loads(text)["score"]); ok = 0 <= s <= 100
                except Exception:
                    s, ok = None, False
                row.update(score=s, parse_ok=ok, stop_reason=m.stop_reason, input_tokens=m.usage.input_tokens,
                           output_tokens=m.usage.output_tokens, raw=None if ok else text[:80])
            else:
                row["error"] = str(getattr(e.result, "error", ""))[:200]
            if not row["parse_ok"]:
                failed.append(row["id"])
            f.write(json.dumps(row) + "\n")
    usd = tin * BATCH["in"] / 1e6 + tout * BATCH["out"] / 1e6
    led = ledger()
    for x in led["entries"]:
        if x.get("batch_id") == bid:
            x.update(usd=round(usd, 4), final=True, input_tokens=tin, output_tokens=tout)
    save(led)
    log(f"collected R{share} {tag}: actual ${usd:.2f} ({tin} in, {tout} out); not scored: {len(failed)}; "
        f"spent or committed ${committed(led):.2f} of ${CAP_USD:.0f}")
    return failed


def gate(share):
    out = subprocess.run([TB2PY, "-I"] + GATE + [str(share), "--dir", "haiku"], capture_output=True, text=True)
    if out.returncode:
        log(f"gate error R{share}: {out.stderr[-300:]}")
        return None
    return json.loads(out.stdout.strip().splitlines()[-1])


def main():
    (H / "logs").mkdir(parents=True, exist_ok=True)
    c = HR.client()
    save(ledger())
    st_path = H / "state.json"
    st = json.load(open(st_path)) if st_path.exists() else {}
    for share in ORDER:
        g = H / f"gate_R{share}.json"
        if g.exists():
            r = json.load(open(g))
            if not r["passed"]:
                log(f"R{share} did not pass earlier: stop"); return
            continue
        (H / f"R{share}").mkdir(exist_ok=True)
        recs = {r["id"]: r for r in HR.prompts() if r["share"] == share}
        s = st.setdefault(f"R{share}", {})
        # 1st attempt
        if "main" not in s:
            bid = submit(c, share, sorted(recs), recs, "main")
            if bid is None:
                return
            s["main"] = {"batch_id": bid, "collected": False}; json.dump(st, open(st_path, "w"), indent=1)
        if not s["main"]["collected"]:
            wait(c, s["main"]["batch_id"])
            s["main"]["failed"] = collect(c, share, s["main"]["batch_id"], "main", 1)
            s["main"]["collected"] = True; json.dump(st, open(st_path, "w"), indent=1)
        # one retry for anything not scored
        if s["main"]["failed"] and "retry" not in s:
            bid = submit(c, share, s["main"]["failed"], recs, "retry")
            if bid is None:
                return
            s["retry"] = {"batch_id": bid, "collected": False}; json.dump(st, open(st_path, "w"), indent=1)
        if "retry" in s and not s["retry"]["collected"]:
            wait(c, s["retry"]["batch_id"])
            s["retry"]["failed"] = collect(c, share, s["retry"]["batch_id"], "retry", 2)
            s["retry"]["collected"] = True; json.dump(st, open(st_path, "w"), indent=1)
        left = s["retry"]["failed"] if "retry" in s else s["main"]["failed"]
        if len(left) > 0.01 * len(recs):
            log(f"HALT: R{share} has {len(left)} of {len(recs)} requests unscored after one retry"); return
        r = gate(share)
        if r is None:
            return
        log(f"gate R{share}: AUC {r['auc']} range {r['range95']} floor {r['floor']} passed={r['passed']} unscored={r['unscored']}")
        if not r["passed"]:
            log("stop: range did not pass"); return
    log("all four ranges done")


if __name__ == "__main__":
    main()
