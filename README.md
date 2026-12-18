# Can a Zero-Shot LLM Judge Tell Passing from Failing Agent Runs? Evidence from Terminal-Bench 2.0

Code and judge scores behind our CSCI 680 (AI for Software Engineering, William & Mary, Fall 2026) final report.
On public Terminal-Bench 2.0 runs we ask a zero-shot LLM judge to rank passing above failing tries of the same
task, agent model and harness (within-cell AUC, 95% task-bootstrap ranges).

- **RQ1 (judge size):** Qwen3 0.6B to 32B and gpt-oss-120b, shown the first or the last 8 steps of a run.
- **RQ2 (steps needed):** Qwen3.8-27B and Claude Haiku 4.5, shown the first 25 to 100% of a run's steps,
  then (Haiku 4.5) windows that end at 75% but skip the start.

## Reproduce the report's numbers (no GPU, no API key)

```bash
git clone <this repo> && cd <this repo>
python3 -m venv .venv && source .venv/bin/activate      # Python 3.12
pip install -r requirements.txt
bash reproduce.sh                                        # 2-5 minutes
git status                                               # empty: every output matches the committed one
```

`reproduce.sh` recomputes every AUC, bootstrap range and test from the saved judge scores and labels in
`datasets/derived/tb2/`, then writes `current_direction/final_report/results/report_numbers.json` (every number
the report cites, each with its source file) and the two result figures. All outputs are committed and the
bootstraps are seeded, so a clean run changes no file. (On another system the PDF and PNG figures may differ
in bytes but not in what they show; every JSON number matches exactly.)

## Where each report result comes from

| Report item | Script (run by `reproduce.sh`) | Output |
|---|---|---|
| Table 2, run sets | `current_direction/final_report/scripts/dataset_counts.py` | `current_direction/final_report/results/dataset_counts.json` |
| Table 3, Figure 2 (RQ1) | `current_direction/exploration/scripts/rq1_analyze.py`, `make_figures.py` | `current_direction/exploration/results/rq1_results.json`, `final_report/figures/fig_rq1_size.pdf` |
| RQ1 checks (runs of 16+ steps) | `current_direction/exploration/scripts/rq1_longruns.py` | `current_direction/exploration/results/rq1_longruns_step8.json` |
| Figure 3 (RQ2, first s% of steps) | `current_direction/optimal_number_of_steps/scripts/rq4_gate.py`, `make_figures.py` | `datasets/derived/tb2/judge_rq4/{full,haiku}/gate_R*.json`, `final_report/figures/fig_rq2_steps.pdf` |
| First 50% vs first 75%, pooled AUC | `paired_prefix_rq4.py`, `pooled_auc_rq4.py`, `pooled_uniform_rq4.py` | `judge_rq4/haiku/paired_R50_vs_R75.json`, `judge_rq4/pooled_auc.json`, `judge_rq4/haiku/pooled_uniform.json` |
| Table 4 (windows) and the search rule | `haiku_window_rq4.py analyze W...`, `haiku_window_rq4.py search` | `judge_rq4/haiku/gate_W*.json`, `judge_rq4/haiku/window_search.json` |
| Live-monitor check (Section 6) | `haiku_window_rq4.py analyze T...` | `judge_rq4/haiku/gate_T*_K5.json` |
| Costs (GPU-hours, US dollars) | `current_direction/final_report/scripts/report_numbers.py` | `report_numbers.json` (from `judge_v4/meta_*.json` and the two manifests) |

The step-count floor (0.532) is in `datasets/derived/tb2/judge_rq4/floor.json`; it was computed when the RQ2
prompts were built.

## What is in `datasets/derived/tb2/`

| Path | What |
|---|---|
| `tb2_matched.parquet`, `tb2_matched_traced.parquet`, `endings.parquet` | one row per run: agent model, task, harness, pass/fail, step count, duration, tokens, how the run ended |
| `judge_v3/labels*.csv` | RQ1 run sets (first 8 steps; last 8 steps of finished runs) with pass/fail |
| `judge_v4/scores_*.jsonl`, `meta_*.json` | RQ1 judge scores (log P(yes) - log P(no)) per run and question wording; run settings and GPU minutes |
| `judge_rq4/labels*.csv` | RQ2 run sets for each cut, window and checkpoint |
| `judge_rq4/full/R*/scores_*.jsonl` | RQ2 Qwen3.8-27B 0-100 scores (one file per GPU machine) |
| `judge_rq4/haiku/*/scores_haiku.jsonl` | RQ2 Claude Haiku 4.5 0-100 scores |

No prompt or trajectory text is included; only ids, labels and scores.

## Scripts that are not run by `reproduce.sh`

These produced the inputs above. They need the raw dataset, GPUs or an Anthropic API key, and are here so every
step can be read and rerun.

- **Data:** `current_direction/tb2_deep_dive/scripts/` (`audit.py` per-run table, `taskmeta.py`, `build.py` matched
  table, `drop_no_trace.py`, `endings.py`). Raw data: Hugging Face `yoonholee/terminalbench-trajectories`.
- **RQ1 judges:** `current_direction/exploration/scripts/build_prompts_v3.py` (prompts), `judge_run5.py` and
  `judge_run5_oss.py` (Ollama, 4-bit, temperature 0), `run_rq1_node.sh`, `run_oss_node.sh`.
- **RQ2 judges:** `current_direction/optimal_number_of_steps/scripts/build_prompts_rq4.py`, `build_window_rq4.py`,
  `build_lastk_rq4.py`, `build_uniform_rq4.py` (prompts); `rq4_worker.py`, `run_rq4_node.sh`, `launch_rq4.sh`
  (Qwen3.8-27B in Ollama); `haiku_rq4.py`, `haiku_batch_rq4.py`, `haiku_window_rq4.py run` (Claude Message Batches
  API); `outcome_signals_rq4.py` (the last-test-result check, needs raw data).

Compute used: about 23 GPU-hours and $79 of Claude API calls (details in `report_numbers.json`).

## Data source and license

The runs come from the Terminal-Bench 2.0 trajectories on Hugging Face
(`yoonholee/terminalbench-trajectories`, Apache-2.0); see `NOTICE`.
