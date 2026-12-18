"""RQ4 window runs with Claude Haiku 4.5: windows that drop the first part of steps 1-75 (prompts from build_window_rq4.py,
tags W26_75, W31_75, ...), same settings, Batch API, same $100 cap and ledger as haiku_batch_rq4.py. Also runs the
all-pass/all-fail prompts of build_uniform_rq4.py (tags U100, U61_75); those are analyzed by pooled_uniform_rq4.py.

  count W...   : exact Claude tokens of every window prompt (free count_tokens endpoint) and the worst-case batch cost.
  run W...     : one process: cap check and submit every window's batch (they run in parallel at Anthropic), then
                 wait, collect, one retry batch per window for anything not scored, then analyze each window.
  analyze W    : (a) gate: within-cell AUC, 95% task range, lower bound above the floor?
                 (b) drop vs steps 1-75: per-cell AUC(window) - AUC(1-75) on the same cells, 95% task range.
  analyze T    : checkpoint windows (T<t>_K<k>, build_lastk_rq4.py): within-cell AUC, 95% task range, passes if the lower
                 bound is above 0.5 (user, 2026-12-12: a live monitor can't know the run's length at step t). Step count
                 alone (final length, fewer = pass) on the same cells is reported for reference only.
  search       : the trim rule (user, 2026-12-12): in the order W26_75, W31_75, W41_75, W51_75, W61_75 each window's
                 within-cell AUC must be higher than the previous window's (any amount); stop at the first that is not.
Bootstrap everywhere: the gate's (20,000 task resamples, numpy default_rng(0)).
Usage (claude_api venv for count/run; analyze and search run under tb2dl): python -I haiku_window_rq4.py <cmd> [W...]
Outputs: datasets/derived/tb2/judge_rq4/haiku/<W>/, haiku/gate_<W>.json, haiku/window_search.json. No prompt text saved.
"""
import json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

TB2PY = sys.executable
ORDER = ("W26_75", "W31_75", "W41_75", "W51_75", "W61_75")


def paths(w):
    import haiku_rq4 as HR
    return HR, HR.D / f"prompts_{w.lower()}.jsonl", HR.H / w


def recs(w):
    _, P, _ = paths(w)
    return {r["id"]: r for r in map(json.loads, open(P))}


def tokens(w):
    _, _, W = paths(w)
    return {json.loads(l)["id"]: json.loads(l)["claude_tokens"] for l in open(W / "token_counts.jsonl")}


def count(ws):
    import anthropic, haiku_batch_rq4 as HB
    total = 0
    for w in ws:
        HR, _, W = paths(w)
        W.mkdir(parents=True, exist_ok=True)
        c, out = HR.client(), W / "token_counts.jsonl"
        done = {json.loads(l)["id"] for l in open(out)} if out.exists() else set()
        todo = [r for r in recs(w).values() if r["id"] not in done]

        def one(r):
            try:
                n = c.messages.count_tokens(model=HR.MODEL, messages=[{"role": "user", "content": r["prompt"]}],
                                            output_config=HR.FMT).input_tokens
                return {"id": r["id"], "claude_tokens": n}
            except anthropic.APIStatusError as e:
                return {"id": r["id"], "claude_tokens": None, "error": f"{e.status_code} {str(e.message)[:200]}"}

        with open(out, "a") as f, ThreadPoolExecutor(8) as ex:
            for row in ex.map(one, todo):
                f.write(json.dumps(row) + "\n")
        rows = [json.loads(l) for l in open(out)]
        ok = [r["claude_tokens"] for r in rows if r.get("claude_tokens")]
        worst = sum(ok) / 1e6 * HB.BATCH["in"] + len(ok) * HB.MAX_OUT / 1e6 * HB.BATCH["out"]
        total += worst
        print(json.dumps({"window": w, "prompts": len(rows), "errors": len(rows) - len(ok),
                          "over_window": sum(x > HR.WINDOW for x in ok), "claude_tokens": sum(ok),
                          "worst_case_usd_batch": round(worst, 2)}), flush=True)
    led = HB.ledger()
    print(json.dumps({"worst_case_total_usd": round(total, 2), "spent_usd": round(HB.committed(led), 2),
                      "after_usd": round(HB.committed(led) + total, 2), "cap_usd": HB.CAP_USD}))


def submit(c, w, ids, R, tag):
    import haiku_batch_rq4 as HB
    HR, _, W = paths(w)
    led = HB.ledger()
    what = f"batch {w} {tag}"
    for e in led["entries"]:
        if e["what"] == what and (W / f"custom_ids_{tag}.json").exists():
            HB.log(f"{w} {tag} was already submitted as {e['batch_id']}: reusing it")
            return e["batch_id"]
    tok = tokens(w)
    worst = sum(tok[i] for i in ids) * HB.BATCH["in"] / 1e6 + len(ids) * HB.MAX_OUT * HB.BATCH["out"] / 1e6
    if HB.committed(led) + worst > HB.CAP_USD:
        HB.log(f"CAP: {w} {tag} needs up to ${worst:.2f}; spent or committed ${HB.committed(led):.2f}; "
               f"cap ${HB.CAP_USD:.0f}. Not submitted.")
        return None
    reqs, cmap = [], {}
    for k, i in enumerate(ids):
        cid = f"{w.lower().replace('_', '')}_{tag}_{k:05d}"
        cmap[cid] = i
        reqs.append({"custom_id": cid, "params": {
            "model": HR.MODEL, "max_tokens": HB.MAX_OUT, "temperature": 0, "output_config": HR.FMT,
            "messages": [{"role": "user", "content": R[i]["prompt"]}]}})
    json.dump(cmap, open(W / f"custom_ids_{tag}.json", "w"))
    b = c.messages.batches.create(requests=reqs)
    led["entries"].append({"what": what, "batch_id": b.id, "requests": len(ids), "usd": round(worst, 4),
                           "worst_case_usd": round(worst, 4), "final": False})
    HB.save(led)
    HB.log(f"submitted {w} {tag}: {len(ids)} requests, batch {b.id}, worst case ${worst:.2f}, "
           f"spent or committed now ${HB.committed(led):.2f} of ${HB.CAP_USD:.0f}")
    return b.id


def collect(c, w, bid, tag, attempt):
    import haiku_batch_rq4 as HB
    _, _, W = paths(w)
    cmap = json.load(open(W / f"custom_ids_{tag}.json"))
    tin = tout = 0
    failed = []
    with open(W / "scores_haiku.jsonl", "a") as f:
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
    usd = tin * HB.BATCH["in"] / 1e6 + tout * HB.BATCH["out"] / 1e6
    led = HB.ledger()
    for x in led["entries"]:
        if x.get("batch_id") == bid:
            x.update(usd=round(usd, 4), final=True, input_tokens=tin, output_tokens=tout)
    HB.save(led)
    HB.log(f"collected {w} {tag}: actual ${usd:.2f} ({tin} in, {tout} out); not scored: {len(failed)}; "
           f"spent or committed ${HB.committed(led):.2f} of ${HB.CAP_USD:.0f}")
    return failed


def run(ws):
    """Submits every window first (one process, so the ledger and the cap check stay consistent), then collects."""
    import haiku_batch_rq4 as HB, haiku_rq4 as HR
    c = HR.client()
    R = {w: recs(w) for w in ws}
    st = {}
    for w in ws:
        sp = paths(w)[2] / "state.json"
        st[w] = json.load(open(sp)) if sp.exists() else {}

    def save(w):
        json.dump(st[w], open(paths(w)[2] / "state.json", "w"), indent=1)

    for tag, attempt in (("main", 1), ("retry", 2)):
        for w in ws:                                    # submit all
            ids = sorted(R[w]) if tag == "main" else st[w]["main"]["failed"]
            if not ids or tag in st[w]:
                continue
            bid = submit(c, w, ids, R[w], tag)
            if bid is None:
                return
            st[w][tag] = {"batch_id": bid, "collected": False}; save(w)
        for w in ws:                                    # then wait and collect each
            if tag in st[w] and not st[w][tag]["collected"]:
                HB.wait(c, st[w][tag]["batch_id"])
                st[w][tag]["failed"] = collect(c, w, st[w][tag]["batch_id"], tag, attempt)
                st[w][tag]["collected"] = True; save(w)
    for w in ws:
        left = st[w]["retry"]["failed"] if "retry" in st[w] else st[w]["main"]["failed"]
        if len(left) > 0.01 * len(R[w]):
            HB.log(f"HALT: {w} has {len(left)} of {len(R[w])} requests unscored after one retry"); continue
        if w.startswith("U"):       # all-pass/all-fail cells (build_uniform_rq4.py): no within-cell AUC; pooled_uniform_rq4.py
            HB.log(f"{w}: {len(R[w]) - len(left)} of {len(R[w])} scored; analyze with pooled_uniform_rq4.py"); continue
        out = subprocess.run([TB2PY, "-I", str(Path(__file__).resolve()), "analyze", w], capture_output=True, text=True)
        HB.log(f"analyze {w}: {out.stdout.strip().splitlines()[-1] if out.stdout.strip() else out.stderr[-300:]}")
    if not any(w.startswith("W") for w in ws):
        return
    out = subprocess.run([TB2PY, "-I", str(Path(__file__).resolve()), "search"], capture_output=True, text=True)
    HB.log(f"search: {out.stdout.strip().splitlines()[-1] if out.stdout.strip() else out.stderr[-300:]}")


def _load(p):
    import pandas as pd
    s = pd.DataFrame([json.loads(l) for l in open(p) if l.strip()])
    return s[s.parse_ok == True].drop_duplicates("id", keep="last")[["id", "score"]]  # noqa: E712


def _cells(w):
    import pandas as pd, rq4_gate as G
    if w == "R75":
        d = pd.read_csv(G.D / "labels.csv").query("share == 75").merge(_load(G.D / "haiku/R75/scores_haiku.jsonl"), on="id")
    else:
        d = pd.read_csv(G.D / f"labels_{w.lower()}.csv").merge(_load(G.D / f"haiku/{w}/scores_haiku.jsonl"), on="id")
    return d, G.cells(d)


def _boot(*vs, index):
    import numpy as np
    t = index.str.split("|").str[1].to_numpy()
    tasks = np.unique(t); idx = [np.where(t == k)[0] for k in tasks]
    rng, ms = np.random.default_rng(0), [[] for _ in vs]
    for _ in range(20000):
        i = np.concatenate([idx[k] for k in rng.integers(0, len(tasks), len(tasks))])
        for m, v in zip(ms, vs):
            m.append(v[i].mean())
    return [[round(float(x), 4) for x in np.percentile(m, [2.5, 97.5])] for m in ms]


def analyze_t(w):
    import numpy as np, pandas as pd
    from sklearn.metrics import roc_auc_score
    import rq4_gate as G
    d = pd.read_csv(G.D / f"labels_{w.lower()}.csv").merge(_load(G.D / f"haiku/{w}/scores_haiku.jsonl"), on="id")
    c = G.cells(d)
    f = G.cells(d.assign(score=-d.n_steps.astype(float)))
    r, rf = _boot(c.auc.to_numpy(), index=c.index)[0], _boot(f.auc.to_numpy(), index=f.index)[0]
    res = {"window": w, "runs_total": int(sum(1 for _ in open(G.D / f"labels_{w.lower()}.csv")) - 1),
           "runs_scored": int(len(d)), "cells": int(len(c)), "tasks": int(d.task.nunique()),
           "gate": {"auc": round(float(c.auc.mean()), 4), "range95": r, "bar": 0.5, "passed": bool(r[0] > 0.5)},
           "step_count_reference": {"auc": round(float(f.auc.mean()), 4), "range95": rf,
                                    "note": "final run length; unknown to a live monitor at step t"},
           "auc_size_weighted": round(float(np.average(c.auc, weights=c.pairs)), 4),
           "auc_pooled": round(float(roc_auc_score(d.pass_, d.score)), 4),
           "by_harness": c.assign(h=c.index.str.split("|").str[2]).groupby("h").auc.mean().round(3).to_dict()}
    json.dump(res, open(G.D / f"haiku/gate_{w}.json", "w"), indent=1)
    print(json.dumps(res))


def analyze(w):
    if w.startswith("T"):
        return analyze_t(w)
    import numpy as np
    from sklearn.metrics import roc_auc_score
    import rq4_gate as G
    floor = json.load(open(G.D / "floor.json"))["floor_auc"]
    dw, cw = _cells(w)
    _, c75 = _cells("R75")
    both = cw.join(c75, lsuffix="_w", rsuffix="_75", how="inner")
    vw, vd = both.auc_w.to_numpy(), (both.auc_w - both.auc_75).to_numpy()
    rw, rd = _boot(vw, vd, index=both.index)
    res = {"window": w, "runs_total": int(sum(1 for _ in open(G.D / f"labels_{w.lower()}.csv")) - 1),
           "runs_scored": int(len(dw)), "cells": int(len(cw)),
           "a_gate": {"auc": round(float(cw.auc.mean()), 4), "range95": rw, "floor": floor, "passed": bool(rw[0] > floor)},
           "b_drop_vs_1_75": {"auc_1_75_same_cells": round(float(both.auc_75.mean()), 4),
                              "diff": round(float(vd.mean()), 4), "range95": rd},
           "auc_size_weighted": round(float(np.average(cw.auc, weights=cw.pairs)), 4),
           "auc_pooled": round(float(roc_auc_score(dw.pass_, dw.score)), 4),
           "by_harness": cw.assign(h=cw.index.str.split("|").str[2]).groupby("h").auc.mean().round(3).to_dict()}
    json.dump(res, open(G.D / f"haiku/gate_{w}.json", "w"), indent=1)
    print(json.dumps(res))


def search():
    import rq4_gate as G
    steps, prev, prev_c, best = [], None, None, None
    for w in ORDER:
        if not (G.D / f"haiku/gate_{w}.json").exists():
            steps.append({"window": w, "status": "no result"}); break
        _, c = _cells(w)
        auc = round(float(c.auc.mean()), 4)
        row = {"window": w, "auc": auc}
        if prev is not None:
            b = c.join(prev_c, lsuffix="_w", rsuffix="_p", how="inner")
            v = (b.auc_w - b.auc_p).to_numpy()
            row.update(vs_previous=round(float(v.mean()), 4), vs_previous_range95=_boot(v, index=b.index)[0],
                       improved=bool(auc > prev))
        steps.append(row)
        if prev is not None and not row["improved"]:
            break
        prev, prev_c, best = auc, c, w
    res = {"rule": "each window's within-cell AUC must be higher than the previous window's (any amount); "
                   "order " + " -> ".join(ORDER) + "; stop at the first that is not",
           "steps": steps, "last_window_that_improved_or_start": best}
    json.dump(res, open(G.D / "haiku/window_search.json", "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    cmd, ws = sys.argv[1], sys.argv[2:]
    if cmd == "count":
        count(ws)
    elif cmd == "run":
        run(ws)
    elif cmd == "analyze":
        analyze(ws[0])
    elif cmd == "search":
        search()
