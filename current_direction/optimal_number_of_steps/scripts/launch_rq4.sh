#!/usr/bin/env bash
# Start the RQ4 full run: one node job per GPU (over ssh, nohup), plus the live W&B monitor on this machine.
# Usage: bash launch_rq4.sh host:gpu[:long] ...   e.g. isc2357-09:0 bg14:3 bg13:1:long
# Ports: 11620 + gpu index. Check free GPUs with find-gpu first.
set -u
S=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$S/../../.." && pwd)
mkdir -p $ROOT/datasets/derived/tb2/judge_rq4/full/logs
for spec in "$@"; do
  IFS=: read -r host gpu long <<< "$spec"
  port=$((11620 + gpu))
  ssh -o BatchMode=yes "$host.cs.wm.edu" "nohup bash $S/run_rq4_node.sh $gpu $port $long > /dev/null 2>&1 < /dev/null &" \
    && echo "started $host gpu $gpu port $port ${long:-}"
done
nohup ${PY:-python} -I "$S/rq4_live.py" \
  > $ROOT/datasets/derived/tb2/judge_rq4/full/logs/live.log 2>&1 < /dev/null &
echo "live monitor pid $!"
