#!/bin/bash
# Chaos: 150 s of the sstress5.py mix on both legs at once, with the same faults at the same second on both legs: one
# proxy worker killed at 20 s, the shared Postgres paused from 50 to 70 s, both legs' Redis stopped from 95 to 110 s.
# Usage: schaos5.sh <label>
cd /Users/yucheng/rigs/lit11195/stamp/qa5/rig || exit 1
PYC=/private/tmp/claude-501/-Users-yucheng/48f7546b-b4b2-44fa-aa5b-9de4487efbcf/scratchpad/qa3r/clientvenv/bin/python
RUN=/private/tmp/claude-501/-Users-yucheng/48f7546b-b4b2-44fa-aa5b-9de4487efbcf/scratchpad/qa5r/run
label=$1
log() { printf '%s +%ss %s\n' "$(date +%H:%M:%S)" "$(( $(date +%s) - T0 ))" "$*"; }
export LEGS_JSON='{"base": [25410], "head": [25411]}' RUNS_JSON='{"25410": "r-base", "25411": "r-head"}'
T0=$(date +%s)
perl -e 'alarm 700; exec @ARGV' $PYC -I sstress5.py $label load 150 2 > out/sstress5-$label.log 2>&1 &
drv=$!
sleep 30   # the driver reads the router state over 24 connections per leg, mints keys and waits 3 s first
for leg in r-base r-head; do
  master=$(cat $RUN/$leg/pid)
  w=$(pgrep -P "$master" -f spawn_main | head -1)
  log "kill one worker of $leg: pid $w (workers of $master: $(pgrep -P "$master" -f spawn_main | tr '\n' ' '))"
  kill -9 "$w"
done
sleep 30
log "pause postgres"; docker pause qa5x58679-pg >/dev/null
sleep 20
log "unpause postgres"; docker unpause qa5x58679-pg >/dev/null
sleep 25
log "stop redis (both legs)"; docker stop -t 1 qa5x58679-redis-base qa5x58679-redis-head >/dev/null
sleep 15
log "start redis (both legs)"; docker start qa5x58679-redis-base qa5x58679-redis-head >/dev/null
for leg in r-base r-head; do log "$leg workers after: $(pgrep -P "$(cat $RUN/$leg/pid)" -f spawn_main | tr '\n' ' ')"; done
wait $drv
log "driver exit $?"
cat out/sstress5-$label.log
