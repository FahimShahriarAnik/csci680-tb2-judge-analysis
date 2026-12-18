#!/usr/bin/env bash
# RQ4 full run on ONE GPU: private Ollama 0.40.22 server (4 slots), then steps 1-100, 1-75, 1-50, 1-25 in that
# order. Before each shorter range it waits for the previous range's gate file and stops if that range failed.
# The server stops when the worker ends, so no GPU is held idle afterwards.
# Usage (on the GPU node): nohup bash run_rq4_node.sh <gpu_index> <port> [long] > /dev/null 2>&1 &
set -u
GPU=$1; PORT=$2; LONG=${3:-}
ROOT=${ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}
S=$ROOT/current_direction/optimal_number_of_steps/scripts
FULL=$ROOT/datasets/derived/tb2/judge_rq4/full
PY=${PY:-python}
H=$(hostname -s); LOG=$FULL/logs; mkdir -p "$LOG"
NODELOG=$LOG/node_${H}_$PORT.log

export CUDA_VISIBLE_DEVICES=$GPU OLLAMA_HOST=127.0.0.1:$PORT OLLAMA_MODELS=${OLLAMA_MODELS:-$HOME/ollama_models}
export OLLAMA_NUM_PARALLEL=4 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=30m
[ -n "$LONG" ] && export OLLAMA_NUM_PARALLEL=2
${OLLAMA_BIN:-ollama} serve > "$LOG/ollama_${H}_$PORT.log" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null; echo "$(date -Is) server stopped" >> "$NODELOG"' EXIT
for i in $(seq 60); do curl -s "http://$OLLAMA_HOST/api/version" > /dev/null && break; sleep 2; done
echo "$(date -Is) server up gpu=$GPU port=$PORT long=${LONG:-no}" >> "$NODELOG"

PREV=""
for SHARE in 100 75 50 25; do
  if [ -n "$PREV" ]; then
    while [ ! -f "$FULL/gate_R$PREV.json" ] && [ ! -f "$FULL/HALT" ]; do sleep 20; done
    [ -f "$FULL/HALT" ] && { echo "$(date -Is) HALT" >> "$NODELOG"; break; }
    if ! grep -q '"passed": true' "$FULL/gate_R$PREV.json"; then
      echo "$(date -Is) R$PREV did not pass: stop" >> "$NODELOG"; break
    fi
  fi
  echo "$(date -Is) start R$SHARE" >> "$NODELOG"
  timeout 6h "$PY" -I "$S/rq4_worker.py" --share "$SHARE" --port "$PORT" ${LONG:+--long} \
    < /dev/null >> "$LOG/worker_${H}_$PORT.log" 2>&1
  echo "$(date -Is) end R$SHARE exit=$?" >> "$NODELOG"
  [ -f "$FULL/HALT" ] && break
  PREV=$SHARE
done
echo "$(date -Is) node done" >> "$NODELOG"
