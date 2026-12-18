"""RQ4 full run, one GPU: score every run's prompt for one step range with the Qwen judge. Stdlib only.

Work is shared through the file system: runs are shuffled (seed 0) into chunks of 40, and a worker claims a
chunk by creating its directory (atomic on NFS). Prompts too long for the 32K window are left to the one
--long worker (num_ctx 196608), which does them first and then helps with ordinary chunks.
Settings from the smoke test (judge_rq4/smoke/summary.json): 4 slots, temperature 0, thinking off, JSON score.
Halt rule: if more than 1% of this worker's calls fail (after >= 100 calls), it writes full/HALT and every
worker stops at its next chunk.

Usage: python -I rq4_worker.py --share 100 --port 11620 [--long]
Output: datasets/derived/tb2/judge_rq4/full/R<share>/scores_<host>_<port>.jsonl (no prompt text)
"""
import argparse, json, os, random, socket, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

D = Path(__file__).resolve().parents[3] / "datasets/derived/tb2/judge_rq4"
FULL = D / "full"
MODEL = "qwen3.8:27b"
FMT = {"type": "object", "properties": {"score": {"type": "number"}}, "required": ["score"]}
CHUNK, SLOTS, STALE_S = 40, 4, 1800
RATIO, LIMIT = 1.02, 31500           # Qwen3.8 tokens per Qwen3 token (smoke); room left in a 32768 window
NORMAL_CTX, LONG_CTX = 32768, 196608


def is_long(r):
    return r["qwen3_tokens"] * RATIO > LIMIT


def load(share):
    recs = {}
    with open(D / "prompts.jsonl") as f:
        for line in f:
            if f'"share": {share},' in line:
                r = json.loads(line)
                if r["share"] == share:
                    recs[r["trial_name"]] = r
    runs = sorted(recs)
    random.Random(0).shuffle(runs)
    return recs, [runs[i:i + CHUNK] for i in range(0, len(runs), CHUNK)]


def done_ids(out_dir):
    ok = set()
    for p in out_dir.glob("scores_*.jsonl"):
        with open(p) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("parse_ok"):
                    ok.add(r["id"])
    return ok


class Worker:
    def __init__(self, share, port, long_):
        self.share, self.port, self.long = share, port, long_
        self.dir = FULL / f"R{share}"
        (self.dir / "claims").mkdir(parents=True, exist_ok=True)
        self.out = self.dir / f"scores_{socket.gethostname().split('.')[0]}_{port}.jsonl"
        self.lock, self.n, self.fail = threading.Lock(), 0, 0

    def post(self, body):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=1800) as r:
            return json.loads(r.read())

    def score(self, rec):
        body = {"model": MODEL, "stream": False, "think": False, "format": FMT, "keep_alive": "30m",
                "messages": [{"role": "user", "content": rec["prompt"]}],
                "options": {"temperature": 0, "num_ctx": LONG_CTX if self.long else NORMAL_CTX, "num_predict": 24}}
        row = {"id": rec["id"], "share": rec["share"], "host": socket.gethostname().split(".")[0], "port": self.port}
        for attempt in (1, 2):                      # one retry on a failed call or an unreadable answer
            t0 = time.time()
            try:
                r = self.post(body)
                content = ((r.get("message") or {}).get("content") or "").strip()
                try:
                    s = float(json.loads(content)["score"]); ok = 0 <= s <= 100
                except (ValueError, KeyError, TypeError):
                    s, ok = None, False
                row.update(score=s, parse_ok=ok, done_reason=r.get("done_reason"),
                           prompt_eval_count=r.get("prompt_eval_count"), eval_count=r.get("eval_count"),
                           thinking_chars=len((r.get("message") or {}).get("thinking") or ""), error=None)
            except Exception as e:  # noqa: BLE001
                row.update(score=None, parse_ok=False, error=repr(e)[:200])
            row.update(attempt=attempt, wall_s=round(time.time() - t0, 3))
            ok = row["parse_ok"] and row.get("done_reason") == "stop" and not row.get("thinking_chars")
            if ok:
                break
        with self.lock:
            self.n += 1; self.fail += not ok
            with open(self.out, "a") as f:
                f.write(json.dumps(row) + "\n")

    def run_items(self, items):
        with ThreadPoolExecutor(SLOTS) as ex:
            list(ex.map(self.score, items))
        if self.n >= 100 and self.fail / self.n > 0.01:
            (FULL / "HALT").write_text(f"{self.out.name}: {self.fail}/{self.n} calls failed\n")

    def claim(self, i):
        c = self.dir / "claims" / f"c{i:04d}"
        try:
            c.mkdir(); return True
        except FileExistsError:
            if (c / "done").exists() or time.time() - c.stat().st_mtime < STALE_S:
                return False
            try:                                     # stale claim (worker died): take it over once
                c.rename(c.with_name(f"{c.name}.stale{int(time.time())}")); c.mkdir(); return True
            except OSError:
                return False

    def main(self):
        recs, chunks = load(self.share)
        have = done_ids(self.dir)
        if self.long:
            self.run_items([r for r in recs.values() if is_long(r) and r["id"] not in have])
        while True:                                  # repeat until every chunk is done (takes over stale claims)
            for i, runs in enumerate(chunks):
                if (FULL / "HALT").exists():
                    return
                if (self.dir / "claims" / f"c{i:04d}" / "done").exists():
                    continue
                if self.claim(i):
                    have = done_ids(self.dir)
                    self.run_items([recs[t] for t in runs if recs[t]["id"] not in have
                                    and (self.long or not is_long(recs[t]))])
                    (self.dir / "claims" / f"c{i:04d}" / "done").touch()
            if all((self.dir / "claims" / f"c{i:04d}" / "done").exists() for i in range(len(chunks))):
                return
            time.sleep(60)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", type=int, required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--long", action="store_true")
    a = ap.parse_args()
    Worker(a.share, a.port, a.long).main()
