"""Cross-GPU check (plumbing, not a result): re-score the first 40 smoke-test prompts (scored on an RTX PRO 5000,
1 slot) on this machine's GPU with the full-run settings (4 slots), and compare the scores. Stdlib only.
Usage: python -I gpu_check_rq4.py <port>   Output: judge_rq4/smoke/gpu_check_<host>.json
"""
import json, socket, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rq4_worker as W

S = W.D / "smoke"
port = int(sys.argv[1])
ref = [json.loads(l) for l in open(S / "calls.jsonl")]
ref = [r for r in ref if r["phase"] == "p1_seq"][:40]
want = {r["id"] for r in ref}
recs = {}
for line in open(W.D / "prompts.jsonl"):
    if any(f'"{i}"' in line[:200] for i in want):
        r = json.loads(line); recs[r["id"]] = r
w = W.Worker.__new__(W.Worker); w.port, w.long = port, False
def one(r):
    body = {"model": W.MODEL, "stream": False, "think": False, "format": W.FMT, "keep_alive": "5m",
            "messages": [{"role": "user", "content": recs[r["id"]]["prompt"]}],
            "options": {"temperature": 0, "num_ctx": W.NORMAL_CTX, "num_predict": 24}}
    out = w.post(body)
    return float(json.loads(out["message"]["content"])["score"])
w.post({"model": W.MODEL, "messages": [], "keep_alive": "5m"})           # load the model before timing
t0 = time.time()
with ThreadPoolExecutor(4) as ex:
    new = list(ex.map(one, ref))
old = [r["score"] for r in ref]
diff = [abs(a - b) for a, b in zip(old, new)]
res = {"host": socket.gethostname().split(".")[0], "n": len(ref), "identical": sum(d == 0 for d in diff),
       "max_abs_diff": max(diff), "mean_abs_diff": round(sum(diff) / len(diff), 2), "seconds": round(time.time() - t0, 1),
       "pairs_that_differ": [(a, b) for a, b in zip(old, new) if a != b]}
json.dump(res, open(S / f"gpu_check_{res['host']}.json", "w"), indent=1)
print(json.dumps(res))
