#!/usr/bin/env bash
# Start a private Ollama 0.40.22 server on this machine's GPU (models in the shared home), or stop it.
# Usage: bash ollama_rq4.sh start <port> <num_parallel> | stop <port>
set -u
BIN=${OLLAMA_BIN:-ollama}
LOG=$(cd "$(dirname "$0")/../../.." && pwd)/datasets/derived/tb2/judge_rq4/smoke/logs
if [ "$1" = start ]; then
  export OLLAMA_HOST=127.0.0.1:$2 OLLAMA_MODELS=${OLLAMA_MODELS:-$HOME/ollama_models}
  export OLLAMA_NUM_PARALLEL=$3 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=10m
  nohup "$BIN" serve > "$LOG/ollama_$(hostname -s)_p$3.log" 2>&1 < /dev/null &
  echo $! > "$LOG/ollama_$2.pid"
  for i in $(seq 60); do curl -s "http://127.0.0.1:$2/api/version" && echo && exit 0; sleep 1; done
  echo "server did not start"; exit 1
else
  kill "$(cat "$LOG/ollama_$2.pid")" 2>/dev/null && echo stopped
fi
