"""Classify how each run ended, from its step list.

Usage: python -I endings.py <raw_parquet_dir> <tb2_matched.parquet> <out.parquet>

ending:
  submitted  - agent sent the harness's finish signal (terminus-2 mark_task_complete,
               mini-swe-agent COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT, openhands finish)
               or, for native CLIs, the last agent step is a plain message with no tool call
  cut_off    - the last agent step is a tool call with no finish (time/step limit or crash)
  no_trace   - no steps recorded
gave_up flags a final message that says the agent could not finish.
"""
import sys, os, json, glob, re
import pyarrow.parquet as pq, pandas as pd

FINISH = {"mark_task_complete", "finish"}
GIVE_UP = re.compile(r"\b(unable to (complete|finish|solve)|cannot (complete|finish)|could not (complete|finish)|i am stuck|i'm stuck|give up|giving up)\b", re.I)
keep = set(pd.read_parquet(sys.argv[2], columns=["trial_name"]).trial_name)
rows = []
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*.parquet"))):
    pf = pq.ParquetFile(f)
    for rg in range(pf.metadata.num_row_groups):
        for r in pf.read_row_group(rg, columns=["trial_name", "steps"]).to_pylist():
            if r["trial_name"] not in keep: continue
            st = json.loads(r["steps"]) if r["steps"] else None
            if not st:
                rows.append(dict(trial_name=r["trial_name"], ending="no_trace", agent_steps=0, gave_up=False)); continue
            ag = [s for s in st if s.get("src") == "agent"]
            if not ag:
                rows.append(dict(trial_name=r["trial_name"], ending="no_trace", agent_steps=0, gave_up=False)); continue
            last = ag[-1]
            tools = last.get("tools") or []
            fns = {t.get("fn") for t in tools}
            cmds = " ".join(str(t.get("cmd") or "") for t in tools)
            if fns & FINISH or "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in cmds or not tools:
                ending = "submitted"
            else:
                ending = "cut_off"
            msg = last.get("msg") or ""
            rows.append(dict(trial_name=r["trial_name"], ending=ending, agent_steps=len(ag), gave_up=bool(GIVE_UP.search(msg))))
out = pd.DataFrame(rows)
out.to_parquet(sys.argv[3])
print(len(out), "of", len(keep)); print(out.ending.value_counts())
