"""Dataset counts for the December 18 final report (the dataset table).

Usage: python dataset_counts.py        (writes ../results/dataset_counts.json)

Source: TB2 Block B = 8 agent models x 4 harnesses x 89 tasks, about 5 tries each
(tb2_deep_dive/scripts/build.py). A cell is one (agent model, task, harness); it is mixed when it
has at least one passing and one failing run in the set being counted.
RQ1 sets: judge_v3 labels. First 8 steps: runs with more than 8 steps (labels K == 8). Last 8 steps:
those runs that ended with a finish signal (labels_end, from endings.parquet). Cells are kept when mixed
among these runs (rq1_analyze.py).
RQ2 set: build_prompts_rq4.py. Runs with a trajectory, mixed cells, then the cells whose agent is
Claude Haiku 4.5 dropped. OpenHands announce/result event pairs merged into one step.
"""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
D = ROOT / "datasets/derived/tb2"
OUT = ROOT / "current_direction/final_report/results/dataset_counts.json"
KEY = ["m", "task", "harness"]


def mixed(df):
    g = df.groupby(KEY).pass_.agg(["min", "max"])
    keep = g[(g["min"] == 0) & (g["max"] == 1)].index
    return df.set_index(KEY).loc[keep].reset_index()


def summary(df):
    return {"cells": int(df.groupby(KEY).ngroups), "runs": int(len(df)), "tasks": int(df.task.nunique()),
            "agent_models": int(df.m.nunique()), "harnesses": int(df.harness.nunique()),
            "pass_rate": round(float(df.pass_.mean()), 4)}


def main():
    out = {}
    bb = pd.read_parquet(D / "tb2_matched.parquet").query("block_b")
    out["block_b"] = summary(bb) | {"runs_with_trajectory_flag": int(bb.has_steps.sum()),
                                    "models": sorted(bb.m.unique()), "harness_names": sorted(bb.harness.unique())}
    out["block_b_mixed_all_runs"] = summary(mixed(bb))

    ends = pd.read_parquet(D / "endings.parquet")[["trial_name", "ending", "agent_steps"]]

    # RQ1
    lab = pd.read_csv(D / "judge_v3/labels.csv").query("K == 8")
    lab_end = pd.read_csv(D / "judge_v3/labels_end.csv")
    for name, l in [("rq1_first8", lab), ("rq1_last8", lab_end)]:
        s = mixed(l).merge(ends, on="trial_name", how="left")
        out[name] = summary(s) | {"median_raw_steps": float(s.agent_steps.median()),
                                  "by_harness": {h: summary(g) | {"median_raw_steps": float(g.agent_steps.median())}
                                                 for h, g in s.groupby("harness")}}
    out["rq1_first8_candidate_runs"] = int(len(lab))
    out["rq1_last8_candidate_runs"] = int(len(lab_end))

    # RQ2
    tr = pd.read_parquet(D / "tb2_matched_traced.parquet")
    tr = tr[tr.block_b & tr.has_steps & (tr.n_steps > 0)]
    out["block_b_runs_with_trajectory"] = summary(tr)
    base = mixed(tr)
    out["rq2_mixed_before_drop"] = summary(base)
    haiku = base[base.m == "claude-haiku-4-5"]
    out["rq2_dropped_haiku_agent"] = summary(haiku)
    r100 = pd.read_csv(D / "judge_rq4/labels.csv").query("share == 100").merge(ends[["trial_name", "ending"]],
                                                                               on="trial_name", how="left")
    out["rq2_set"] = summary(r100) | {
        "median_steps_merged": float(r100.n_steps.median()), "median_raw_events": float(r100.n_raw.median()),
        "ended_with_finish_signal": int((r100.ending == "submitted").sum()),
        "ended_without_finish_signal": int((r100.ending == "cut_off").sum()),
        "pass_rate_without_finish_signal": round(float(r100.loc[r100.ending == "cut_off", "pass_"].mean()), 4),
        "by_harness": {h: summary(g) | {"median_steps_merged": float(g.n_steps.median()),
                                        "median_raw_events": float(g.n_raw.median())}
                       for h, g in r100.groupby("harness")}}
    m = pd.read_parquet(D / "tb2_matched_traced.parquet")[["trial_name", "duration_seconds", "agent_timeout"]]
    nf = r100[r100.ending == "cut_off"].merge(m, on="trial_name", how="left")
    out["rq2_set"]["without_finish_signal_at_time_limit"] = int((nf.duration_seconds >= 0.95 * nf.agent_timeout).sum())
    out["rq2_set"]["time_limit_rule"] = "duration_seconds >= 0.95 x agent_timeout"

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
