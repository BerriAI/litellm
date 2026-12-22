#!/bin/bash
# Proxy restart: stop the second instance of each leg, boot it again on the same database and Redis, then send traffic to it.
RIG=$HOME/rigs/lit11195/stamp/qa2/rig
PY=$SCRATCH/qa2x/clientvenv/bin/python
cd "$RIG" || exit 1
echo "$(date +%T) stopping r-base-2 and r-head-2"
python3 stop.py r-base-2 r-head-2
echo "$(date +%T) booting them again"
QA_CB_LIGHT=1 bash bootmany.sh "r-base-2 base R 28212 28201 base_r" "r-head-2 head R 28213 28202 head_r" 2>&1 | grep -E "ready on|exited|not ready|INCOMPLETE"
for p in 28212 28213; do
  until [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' localhost:$p/health/readiness)" = 200 ]; do sleep 5; done
done
echo "$(date +%T) both restarted instances ready; 1 rps per leg for 20 s, half no-log"
export RUNS_JSON='{"28210": "r-base", "28212": "r-base-2", "28211": "r-head", "28213": "r-head-2"}'
LEGS_JSON='{"base": [28212], "head": [28213]}' "$PY" stress.py restart1 load 20 1
