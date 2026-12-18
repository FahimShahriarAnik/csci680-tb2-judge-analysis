"""Collect every number the December 18 final report uses into one JSON, each with its source file.

Nothing is re-estimated here except one check: the Spearman rank agreement between the two RQ2 judges
on the same runs (steps 1-100), computed from their score files. Everything else is copied.

Output: current_direction/final_report/results/report_numbers.json
Usage:  python current_direction/final_report/scripts/report_numbers.py
"""
import glob
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
FR = ROOT / "current_direction/final_report/results"
RQ1 = ROOT / "current_direction/exploration/results"
V4 = ROOT / "datasets/derived/tb2/judge_v4"
RQ2 = ROOT / "datasets/derived/tb2/judge_rq4"
MAN = ROOT / "current_direction/optimal_number_of_steps/results"


def load(p):
    return json.load(open(p))


def rel(p):
    return str(Path(p).relative_to(ROOT))


out = {"_sources": {}}


def put(key, value, src):
    out[key] = value
    out["_sources"][key] = rel(src) if isinstance(src, Path) else src


# ---------------------------------------------------------------- dataset
put("dataset", load(FR / "dataset_counts.json"), FR / "dataset_counts.json")

# ---------------------------------------------------------------- RQ1
r1 = load(RQ1 / "rq1_results.json")
keep = {k: r1[k] for k in ["primary_step8_q1", "end_of_run_q1", "retest_8b_other_gpu", "q8_minus_q4",
                           "per_harness_step8_q1", "gpt_oss_120b", "end_of_run_num"]}
keep["wording_slopes_step8"] = {q: r1["wordings_step8"][q]["slope_per_doubling"] for q in r1["wordings_step8"]}
keep["yes_rate_and_censored"] = {s: {"step8_yes": f["main"]["q1_yes_rate"], "step8_censored": f["main"]["censored_share"],
                                     "end_yes": f["end"]["q1_yes_rate"]} for s, f in r1["flags"].items()}
put("rq1", keep, RQ1 / "rq1_results.json")
put("rq1_long_runs_step8", load(RQ1 / "rq1_longruns_step8.json"), RQ1 / "rq1_longruns_step8.json")

cost = {}
for f in sorted(V4.glob("meta_*.json")):
    m = load(f)
    cost[m["tag"]] = {"calls": m.get("new_calls"), "planned_calls": m.get("planned_calls"), "minutes": m.get("minutes"),
                      "gpu": m.get("gpu"), "ollama": m.get("ollama"), "num_ctx": m.get("num_ctx")}
ladder = [f"qwen3-{s}-q4_K_M" for s in ["0.6b", "1.7b", "4b", "8b", "14b", "32b"]]
cost["_ladder_minutes_total"] = round(sum(cost[t]["minutes"] for t in ladder), 1)
cost["_ladder_gpu_hours"] = round(cost["_ladder_minutes_total"] / 60, 1)
put("rq1_compute", cost, V4 / "meta_*.json")

# ---------------------------------------------------------------- RQ2
put("rq2_gates_and_finish_check", load(FR / "finish_signal_check.json"), FR / "finish_signal_check.json")
put("rq2_floor", load(RQ2 / "floor.json"), RQ2 / "floor.json")
put("rq2_pooled_mixed", load(RQ2 / "pooled_auc.json"), RQ2 / "pooled_auc.json")
put("rq2_pooled_all_cells", load(RQ2 / "haiku/pooled_uniform.json"), RQ2 / "haiku/pooled_uniform.json")
put("rq2_paired_1_50_vs_1_75", load(RQ2 / "haiku/paired_R50_vs_R75.json"), RQ2 / "haiku/paired_R50_vs_R75.json")
put("rq2_window_search", load(RQ2 / "haiku/window_search.json"), RQ2 / "haiku/window_search.json")
put("rq2_windows", {w: load(RQ2 / f"haiku/gate_{w}.json") for w in ["W26_75", "W31_75", "W41_75", "W51_75", "W61_75"]},
    RQ2 / "haiku/gate_W*.json")
put("rq2_live_checkpoints", {t: load(RQ2 / f"haiku/gate_{t}.json") for t in ["T5_K5", "T10_K5", "T15_K5", "T20_K5", "T30_K5"]},
    RQ2 / "haiku/gate_T*_K5.json")
br = load(RQ2 / "build_report.json")
put("rq2_build_report", br, RQ2 / "build_report.json")

qm = load(MAN / "rq4_qwen38_manifest.json")
qt = {}
for r, v in qm["ranges"].items():
    t = v.get("timing", {})
    if t:
        a, b = pd.Timestamp(t["first_start"]), pd.Timestamp(t["last_end"])
        qt[r] = {"wall_minutes_on_4_gpus": round((b - a).total_seconds() / 60, 1),
                 "qwen3_prompt_tokens_M": br["qwen3_tokens"][r[1:]]["total_M"]}
put("rq2_qwen_compute", qt, MAN / "rq4_qwen38_manifest.json")
hm = load(MAN / "rq4_haiku45_manifest.json")
put("rq2_haiku_cost", {"ledger": [{k: e.get(k) for k in ("what", "requests", "usd", "input_tokens", "output_tokens")}
                                  for e in hm["cost"]["ledger"]], "total_usd": hm["cost"]["total_usd"],
                       "price_per_MTok_batch": hm["cost"]["usd_per_million_tokens"]["batch"]},
    MAN / "rq4_haiku45_manifest.json")

# Spearman between the two judges on the same runs, steps 1-100 (check of key_findings Finding 6: 0.78).
q = pd.concat([pd.read_json(f, lines=True) for f in glob.glob(str(RQ2 / "full/R100/scores_*.jsonl"))])
h = pd.read_json(RQ2 / "haiku/R100/scores_haiku.jsonl", lines=True)
q = q.sort_values("attempt").drop_duplicates("id", keep="last")[["id", "score"]]
h = h.sort_values("attempt").drop_duplicates("id", keep="last")[["id", "score"]]
m = q.merge(h, on="id", suffixes=("_qwen", "_haiku"))
put("rq2_judge_agreement_R100", {"runs": len(m), "spearman": round(m.score_qwen.rank().corr(m.score_haiku.rank()), 3)},
    "computed here from full/R100/scores_*.jsonl and haiku/R100/scores_haiku.jsonl")

FR.mkdir(parents=True, exist_ok=True)
json.dump(out, open(FR / "report_numbers.json", "w"), indent=1)
print("wrote", rel(FR / "report_numbers.json"))
print("RQ1 ladder GPU-hours", cost["_ladder_gpu_hours"], "| Qwen RQ2", qt, "| agreement", out["rq2_judge_agreement_R100"])
