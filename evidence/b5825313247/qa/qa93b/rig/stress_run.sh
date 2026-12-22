#!/usr/bin/env bash
# stress_run.sh LEG PORTS JAEGER -- load (120 s at 4 RPS), spike (80 at once), chaos (collector down, worker killed)
set -u
LEG=$1 PORTS=$2 J=$3
R=~/rig-qa93b
MK=$(cat $R/mk)
P1=${PORTS%%,*}
export VK=$(curl -s http://127.0.0.1:$P1/key/generate -H "Authorization: Bearer $MK" -H 'content-type: application/json' -d '{"metadata": {"spend_logs_metadata": {"key_tag": "from-key"}}}' | jq -r .key)
PY=/tmp/qa93b-venv/bin/python
run() { printf '$ %s\n' "$1"; eval "$1"; }
run "$PY $R/stress.py load $LEG $PORTS $J $R/stress-$LEG-load.json --seconds 120 --rps 4"
sleep 10
run "$PY $R/stress.py spike $LEG $PORTS $J $R/stress-$LEG-spike.json --burst 80"
sleep 10
run "$PY $R/stress.py load $LEG $PORTS $J $R/stress-$LEG-chaos.json --seconds 75 --rps 4 --chaos"
