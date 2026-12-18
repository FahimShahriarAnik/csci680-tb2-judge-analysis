#!/usr/bin/env bash
# Run judge_run5.py jobs one after another on THIS machine's GPU, with a private Ollama server.
# A model is never split across machines; a machine runs 1-3 models in sequence.
#
# Usage (on a GPU node): nohup bash run_rq1_node.sh <port> <job> [<job> ...] > /dev/null 2>&1 &
#   job = <model>@<plan>[@<rep>], e.g. qwen3:32b-q4_K_M@full  or  qwen3:8b-q4_K_M@full@2
# Models are pulled into node-local /scratch/$USER/ollama (not the shared home).
# Private server settings: one request at a time (no batching, which can shift logprobs).
set -u
PORT=$1; shift
ROOT=${ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}
SCRIPT=$ROOT/current_direction/exploration/scripts/judge_run5.py
PY=${PY:-python}
H=$(hostname -s)
LOGDIR=$ROOT/datasets/derived/tb2/judge_v4/logs
mkdir -p "$LOGDIR" /scratch/$USER/ollama /scratch/$USER/wandb
export WANDB_DIR=/scratch/$USER/wandb   # W&B run files stay node-local
NODELOG=$LOGDIR/node_$H.log

export OLLAMA_HOST=127.0.0.1:$PORT OLLAMA_MODELS=/scratch/$USER/ollama
export OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1
/usr/local/bin/ollama serve > "$LOGDIR/ollama_$H.log" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null; echo "$(date -Is) server stopped" >> "$NODELOG"' EXIT
for i in $(seq 60); do
  curl -s "http://$OLLAMA_HOST/api/version" > /dev/null && break
  sleep 2
done
echo "$(date -Is) server up on $OLLAMA_HOST, jobs: $*" >> "$NODELOG"

for job in "$@"; do
  IFS=@ read -r model plan rep <<< "$job"
  rep=${rep:-1}
  name=${model//:/-}_${plan}_rep$rep
  echo "$(date -Is) pull $model" >> "$NODELOG"
  if ! /usr/local/bin/ollama pull "$model" > "$LOGDIR/pull_$name.log" 2>&1; then
    echo "$(date -Is) PULL FAILED $model" >> "$NODELOG"; continue
  fi
  echo "$(date -Is) start $name" >> "$NODELOG"
  timeout 14h "$PY" -I "$SCRIPT" --model "$model" --plan "$plan" --rep "$rep" \
    --host "http://$OLLAMA_HOST" < /dev/null > "$LOGDIR/judge_$name.log" 2>&1
  echo "$(date -Is) end $name exit=$?" >> "$NODELOG"
  curl -s "http://$OLLAMA_HOST/api/generate" -d "{\"model\":\"$model\",\"keep_alive\":0}" > /dev/null
done
echo "$(date -Is) node done" >> "$NODELOG"
