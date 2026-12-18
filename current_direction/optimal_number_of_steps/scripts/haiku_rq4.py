"""RQ4 with Claude Haiku 4.5 as the judge: same prompts, cells and gate as the Qwen run.

  count : exact Claude token count of every prompt (free count_tokens endpoint), then the cost per step range.
  smoke : 20 prompts (the Qwen smoke test's steps 1-100 prompts, 5 per harness) through the normal API,
          to check that answers parse, nothing is cut, and what a call really costs.

Settings match the Qwen run: temperature 0, no thinking, JSON answer {"score": number}, at most 24 output tokens.
API version 2023-06-01 (SDK 0.125.0), the version that still accepts temperature 0 on Haiku 4.5.
Key: ~/.anthropic_api_key (never printed or logged).
Outputs: datasets/derived/tb2/judge_rq4/haiku/ (no prompt text).
Usage: python -I haiku_rq4.py count|smoke
"""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import anthropic

ROOT = Path(__file__).resolve().parents[3]
D = ROOT / "datasets/derived/tb2/judge_rq4"
H = D / "haiku"
MODEL = "claude-haiku-4-5"
FMT = {"format": {"type": "json_schema", "schema": {
    "type": "object", "properties": {"score": {"type": "number"}}, "required": ["score"], "additionalProperties": False}}}
PRICE = {"in": 1.0, "out": 5.0}          # USD per million tokens, standard; Batch API is half (pricing page, 2026-12-11)
WINDOW = 200_000


def client():
    key = (Path.home() / ".anthropic_api_key").read_text().strip()
    return anthropic.Anthropic(api_key=key, max_retries=8)


def prompts(ids=None):
    with open(D / "prompts.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if ids is None or r["id"] in ids:
                yield r


def count():
    c, out = client(), H / "token_counts.jsonl"
    H.mkdir(exist_ok=True)
    done = {json.loads(l)["id"] for l in open(out)} if out.exists() else set()
    todo = [r for r in prompts() if r["id"] not in done]

    def one(r):
        try:
            n = c.messages.count_tokens(model=MODEL, messages=[{"role": "user", "content": r["prompt"]}],
                                        output_config=FMT).input_tokens
            return {"id": r["id"], "share": r["share"], "qwen3_tokens": r["qwen3_tokens"], "claude_tokens": n}
        except anthropic.APIStatusError as e:
            return {"id": r["id"], "share": r["share"], "qwen3_tokens": r["qwen3_tokens"], "claude_tokens": None,
                    "error": f"{e.status_code} {str(e.message)[:200]}"}

    t0 = time.time()
    with open(out, "a") as f, ThreadPoolExecutor(8) as ex:
        for i, row in enumerate(ex.map(one, todo), 1):
            f.write(json.dumps(row) + "\n")
            if i % 1000 == 0:
                f.flush(); print(f"{i}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    summary()


def summary():
    rows = [json.loads(l) for l in open(H / "token_counts.jsonl")]
    res, ok = {}, [r for r in rows if r["claude_tokens"] is not None]
    for s in (100, 75, 50, 25):
        g = [r for r in ok if r["share"] == s]
        fit = [r for r in g if r["claude_tokens"] <= WINDOW - 24]
        tok = sum(r["claude_tokens"] for r in fit)
        res[f"R{s}"] = {"prompts": len(g), "over_window": len(g) - len(fit), "claude_tokens": tok,
                        "per_qwen3_token": round(tok / sum(r["qwen3_tokens"] for r in fit), 3),
                        "input_usd_standard": round(tok * PRICE["in"] / 1e6, 2),
                        "input_usd_batch": round(tok * PRICE["in"] / 2e6, 2)}
    res["all"] = {k: sum(v[k] for v in res.values()) for k in ("prompts", "over_window", "claude_tokens")}
    res["all"].update(input_usd_standard=round(res["all"]["claude_tokens"] / 1e6, 2),
                      input_usd_batch=round(res["all"]["claude_tokens"] / 2e6, 2),
                      errors=len(rows) - len(ok), rows=len(rows))
    json.dump(res, open(H / "token_summary.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


def smoke():
    c = client()
    ref = [json.loads(l) for l in open(D / "smoke/calls.jsonl")]
    ref = {r["id"]: r["score"] for r in ref if r["phase"] == "p1_seq" and r["id"].endswith("|R100")}
    H.mkdir(exist_ok=True)
    rows = []
    for r in prompts(set(ref)):
        t0 = time.time()
        row = {"id": r["id"], "qwen_score": ref[r["id"]], "qwen3_tokens": r["qwen3_tokens"]}
        try:
            m = c.messages.create(model=MODEL, max_tokens=24, temperature=0, output_config=FMT,
                                  messages=[{"role": "user", "content": r["prompt"]}])
            text = "".join(b.text for b in m.content if b.type == "text")
            try:
                score = float(json.loads(text)["score"]); ok = 0 <= score <= 100
            except Exception:
                score, ok = None, False
            row.update(score=score, parse_ok=ok, stop_reason=m.stop_reason, input_tokens=m.usage.input_tokens,
                       output_tokens=m.usage.output_tokens, raw=text[:80], wall_s=round(time.time() - t0, 2))
        except anthropic.APIStatusError as e:
            row.update(score=None, parse_ok=False, error=f"{e.status_code} {str(e.message)[:200]}")
        rows.append(row); print(json.dumps(row), flush=True)
    with open(H / "smoke_calls.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    ok = [r for r in rows if r.get("parse_ok")]
    tin, tout = sum(r.get("input_tokens", 0) for r in rows), sum(r.get("output_tokens", 0) for r in rows)
    print(json.dumps({"calls": len(rows), "parsed": len(ok), "stop_reasons": sorted({r.get("stop_reason") for r in rows}, key=str),
                      "input_tokens": tin, "output_tokens": tout, "max_output_tokens": max((r.get("output_tokens", 0) for r in rows), default=0),
                      "cost_usd": round(tin * PRICE["in"] / 1e6 + tout * PRICE["out"] / 1e6, 4),
                      "haiku_scores": [r["score"] for r in rows], "qwen_scores": [r["qwen_score"] for r in rows]}))


if __name__ == "__main__":
    {"count": count, "smoke": smoke, "summary": summary}[sys.argv[1]]()
