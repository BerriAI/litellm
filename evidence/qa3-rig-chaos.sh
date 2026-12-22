#!/bin/bash
# Chaos leg: mixed no-log and plain traffic on both legs at once (two instances each), with the same faults at the same
# times on both legs: a killed worker, a provider cut, a Redis outage, and a Postgres pause.
RIG=$HOME/rigs/lit11195/stamp/qa3/rig
RUN=$SCRATCH/qa3r/run
PY=$SCRATCH/qa3r/clientvenv/bin/python
LABEL=${1:-chaos1}
T0=$(date +%s)
log() { printf '%4ss %s\n' "$(( $(date +%s) - T0 ))" "$*"; }
at() { while [ $(( $(date +%s) - T0 )) -lt "$1" ]; do sleep 0.5; done; }
start_fwd() { "$PY" "$RIG/forwarder.py" > "$RUN/forwarder.log" 2>&1 & echo $! > "$RUN/forwarder.pid"; }
start_fwd
sleep 2
export LEGS_JSON='{"base": [29310, 29312], "head": [29311, 29313]}'
export RUNS_JSON='{"29310": "r-base", "29312": "r-base-2", "29311": "r-head", "29313": "r-head-2"}'
"$PY" "$RIG/stress.py" "$LABEL" load 150 3 chaos > "$RIG/out/stress-$LABEL.log" 2>&1 &
STRESS=$!
log "traffic started (3 rps per leg for 150 s, plus 1 rps no-log through the provider front)"
at 20
for leg in r-base r-head; do
  parent=$(cat "$RUN/$leg/pid")
  worker=$(pgrep -P "$parent" -f "multiprocessing" | head -1)
  [ -z "$worker" ] && worker=$(pgrep -P "$parent" | head -1)
  kill -9 "$worker" && log "$leg: SIGKILL worker pid $worker (parent $parent)"
done
at 45
kill "$(cat "$RUN/forwarder.pid")" && log "provider front stopped (gpt-mini-fwd cut)"
at 65
start_fwd && log "provider front started again"
at 85
docker stop -t 1 qa3x58679-redis-base qa3x58679-redis-head >/dev/null && log "both legs' Redis stopped"
at 100
docker start qa3x58679-redis-base qa3x58679-redis-head >/dev/null && log "both legs' Redis started"
at 115
docker pause qa3x58679-pg >/dev/null && log "Postgres paused (both legs)"
at 130
docker unpause qa3x58679-pg >/dev/null && log "Postgres unpaused"
wait $STRESS
log "traffic done, accounting read"
cat "$RIG/out/stress-$LABEL.log"
for leg in r-base r-head; do
  parent=$(cat "$RUN/$leg/pid")
  log "$leg workers after the run: $(pgrep -P "$parent" | tr '\n' ' ')"
done
kill "$(cat "$RUN/forwarder.pid")" 2>/dev/null
