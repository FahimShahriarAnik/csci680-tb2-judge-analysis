#!/usr/bin/env bash
# Recompute every number and both result figures of the final report from the judge scores in datasets/.
# No GPU, no API key, no raw data. About 2-5 minutes on a laptop.
# Usage: bash reproduce.sh            (uses `python` on PATH; set PY=... to choose another)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
S1=current_direction/exploration/scripts            # RQ1: judge size
S2=current_direction/optimal_number_of_steps/scripts # RQ2: steps needed
SR=current_direction/final_report/scripts            # report tables and figures
run() { echo "+ $*"; "$PY" "$@" > /dev/null; }

run $SR/dataset_counts.py                     # Table 2 (run sets)
run $S1/rq1_analyze.py                        # Table 3, Figure 2 (RQ1)
run $S1/rq1_longruns.py                       # RQ1 check: runs of 16+ steps
for s in 100 75 50 25; do run $S2/rq4_gate.py $s; done             # RQ2, Qwen3.8-27B, first s% of steps
for s in 100 75 50;    do run $S2/rq4_gate.py $s --dir haiku; done # RQ2, Claude Haiku 4.5
run $S2/paired_prefix_rq4.py                  # first 50% vs first 75%, paired
run $S2/pooled_auc_rq4.py                     # pooled AUC on mixed cells
run $S2/pooled_uniform_rq4.py                 # pooled AUC with all-pass and all-fail cells
for w in W26_75 W31_75 W41_75 W51_75 W61_75 T5_K5 T10_K5 T15_K5 T20_K5 T30_K5; do
  run $S2/haiku_window_rq4.py analyze $w      # Table 4 (windows) and the live-monitor check
done
run $S2/haiku_window_rq4.py search            # the window search rule
run $SR/finish_signal_check.py                # RQ2 gates recomputed together, finished-runs check
run $SR/report_numbers.py                     # every report number in one file
run $SR/make_figures.py                       # Figures 2 and 3
echo "Done. Every output is committed, so 'git status' lists any file whose numbers changed."
