#!/bin/bash
# Proxy restart: stop the second instance of each leg, boot it again on the same database and Redis, then send traffic to it.
RIG=$HOME/rigs/lit11195/stamp/qa3/rig
PY=$SCRATCH/qa3r/clientvenv/bin/python
cd "$RIG" || exit 1
echo "$(date +%T) stopping r-base-2 and r-head-2"
python3 stop.py r-base-2 r-head-2
echo "$(date +%T) booting them again"
QA_CB_LIGHT=1 bash bootmany.sh "r-base-2 base R 29312 29401 base_r" "r-head-2 head R 29313 29402 head_r" 2>&1 | grep -E "ready on|exited|not ready|INCOMPLETE"
for p in 29312 29313; do
  until [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' localhost:$p/health/readiness)" = 200 ]; do sleep 5; done
done
echo "$(date +%T) both restarted instances ready; 1 rps per leg for 20 s, half no-log"
export RUNS_JSON='{"29310": "r-base", "29312": "r-base-2", "29311": "r-head", "29313": "r-head-2"}'
LEGS_JSON='{"base": [29312], "head": [29313]}' "$PY" stress.py restart1 load 20 1
