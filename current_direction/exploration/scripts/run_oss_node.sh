#!/usr/bin/env bash
# Run judge_run5_oss.py jobs (open frontier-class judge) one after another on THIS machine's GPU,
# with a private Ollama server. Same layout as run_rq1_node.sh, which stays unchanged.
#
# Usage (on a GPU node): nohup bash run_oss_node.sh <port> <job> [<job> ...] > /dev/null 2>&1 &
#   job = <model>@<plan>@<mode>, e.g. gpt-oss:120b@full@direct  or  gpt-oss:120b@q1@reason
# Logs are oss_node_<host>.log etc., not node_*: the Qwen waiter counts node_*.log files.
set -u
PORT=$1; shift
ROOT=${ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}
SCRIPT=$ROOT/current_direction/exploration/scripts/judge_run5_oss.py
PY=${PY:-python}
H=$(hostname -s)
LOGDIR=$ROOT/datasets/derived/tb2/judge_v4/logs
mkdir -p "$LOGDIR" /scratch/$USER/ollama /scratch/$USER/wandb
export WANDB_DIR=/scratch/$USER/wandb
NODELOG=$LOGDIR/oss_node_$H.log

export OLLAMA_HOST=127.0.0.1:$PORT OLLAMA_MODELS=/scratch/$USER/ollama
export OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1
/usr/local/bin/ollama serve > "$LOGDIR/ollama_oss_$H.log" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null; echo "$(date -Is) server stopped" >> "$NODELOG"' EXIT
for i in $(seq 60); do
  curl -s "http://$OLLAMA_HOST/api/version" > /dev/null && break
  sleep 2
done
echo "$(date -Is) server up on $OLLAMA_HOST, jobs: $*" >> "$NODELOG"

for job in "$@"; do
  IFS=@ read -r model plan mode <<< "$job"
  name=${model//:/-}_${plan}_${mode}
  echo "$(date -Is) pull $model" >> "$NODELOG"
  if ! /usr/local/bin/ollama pull "$model" > "$LOGDIR/pull_oss_$name.log" 2>&1; then
    echo "$(date -Is) PULL FAILED $model" >> "$NODELOG"; continue
  fi
  echo "$(date -Is) start $name" >> "$NODELOG"
  timeout 14h "$PY" -I "$SCRIPT" --model "$model" --plan "$plan" --mode "$mode" \
    --host "http://$OLLAMA_HOST" < /dev/null > "$LOGDIR/judge_oss_$name.log" 2>&1
  echo "$(date -Is) end $name exit=$?" >> "$NODELOG"
  curl -s "http://$OLLAMA_HOST/api/generate" -d "{\"model\":\"$model\",\"keep_alive\":0}" > /dev/null
done
echo "$(date -Is) node done" >> "$NODELOG"
