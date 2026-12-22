#!/bin/bash
# Postgres-only chaos on the shadow path: 120 s of /v1/responses traffic to resp-primary (shadow resp-shadow), half
# no-log, on both legs at once, with the shared Postgres paused from 40 to 85 s, long enough for both legs' DB health
# watchdogs to try a reconnect while it is paused.
# Usage: schaos-pg.sh <label>
cd $HOME/rigs/lit11195/stamp/qa4/rig || exit 1
PYC=$SCRATCH/qa3r/clientvenv/bin/python
label=$1
log() { printf '%s +%ss %s\n' "$(date +%H:%M:%S)" "$(( $(date +%s) - T0 ))" "$*"; }
export LEGS_JSON='{"base": [25310], "head": [25311]}' RUNS_JSON='{"25310": "r-base", "25311": "r-head"}'
T0=$(date +%s)
perl -e 'alarm 600; exec @ARGV' $PYC -I sstress.py $label load 120 2 responses > out/sstress-$label.log 2>&1 &
drv=$!
sleep 43
log "pause postgres"; docker pause qa4x58679-pg >/dev/null
sleep 45
log "unpause postgres"; docker unpause qa4x58679-pg >/dev/null
wait $drv
log "driver exit $?"
cat out/sstress-$label.log
