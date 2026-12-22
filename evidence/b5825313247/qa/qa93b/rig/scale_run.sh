#!/usr/bin/env bash
# scale_run.sh LEG PA PB J -- 60 s at 4 RPS alternating two instances, then the key_tag change across instances
set -u
LEG=$1 PA=$2 PB=$3 J=$4
R=~/rig-qa93b; MK=$(cat $R/mk); PY=/tmp/qa93b-venv/bin/python
run() { printf '$ %s\n' "$1"; eval "$1"; }
export VK=$(curl -s http://127.0.0.1:$PA/key/generate -H "Authorization: Bearer $MK" -H 'content-type: application/json' -d '{"metadata": {"spend_logs_metadata": {"key_tag": "from-key"}}}' | jq -r .key)
sleep 3
run "$PY $R/stress.py load $LEG $PA,$PB $J $R/scale-$LEG-load.json --seconds 60 --rps 4"
bash $R/scale_key.sh $LEG $PA $PB
