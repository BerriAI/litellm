#!/usr/bin/env bash
# spike_seq.sh ROUND -- spikes run one leg at a time, alternating order, so the legs never share OpenAI capacity
set -u
R=~/rig-qa93b; MK=$(cat $R/mk); PY=/tmp/qa93b-venv/bin/python
run() { printf '$ %s\n' "$1"; eval "$1"; }
for leg in ${ORDER:-head base head base}; do
  port=$([ $leg = base ] && echo 24630 || echo 24640); j=$([ $leg = base ] && echo 24611 || echo 24621)
  export VK=$(curl -s http://127.0.0.1:$port/key/generate -H "Authorization: Bearer $MK" -H 'content-type: application/json' -d '{"metadata": {"spend_logs_metadata": {"key_tag": "from-key"}}}' | jq -r .key)
  sleep 5
  run "$PY $R/stress.py spike $leg $port $j $R/spike-$1-$leg-\$RANDOM.json --burst 80"
done
