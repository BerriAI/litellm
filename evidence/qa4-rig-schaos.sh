#!/bin/bash
# Chaos on the shadow path: 150 s of /v1/responses traffic to resp-primary (shadow resp-shadow), half no-log, on both
# legs at once, with the same faults at the same second on both legs: one proxy worker killed at 20 s, the shared
# Postgres paused from 50 to 70 s, and both legs' Redis stopped from 95 to 110 s.
# Usage: schaos.sh <label>
cd $HOME/rigs/lit11195/stamp/qa4/rig || exit 1
PYC=$SCRATCH/qa3r/clientvenv/bin/python
RUN=$SCRATCH/qa4r/run
label=$1
log() { printf '%s +%ss %s\n' "$(date +%H:%M:%S)" "$(( $(date +%s) - T0 ))" "$*"; }
export LEGS_JSON='{"base": [25310], "head": [25311]}' RUNS_JSON='{"25310": "r-base", "25311": "r-head"}'
T0=$(date +%s)
perl -e 'alarm 600; exec @ARGV' $PYC -I sstress.py $label load 150 2 responses > out/sstress-$label.log 2>&1 &
drv=$!
sleep 23   # the driver mints keys and waits 3 s before traffic starts
for leg in r-base r-head; do
  master=$(cat $RUN/$leg/pid)
  w=$(pgrep -P "$master" -f spawn_main | head -1)
  log "kill one worker of $leg: pid $w (workers of $master: $(pgrep -P "$master" -f spawn_main | tr '\n' ' '))"
  kill -9 "$w"
done
sleep 30
log "pause postgres"; docker pause qa4x58679-pg >/dev/null
sleep 20
log "unpause postgres"; docker unpause qa4x58679-pg >/dev/null
sleep 25
log "stop redis (both legs)"; docker stop -t 1 qa4x58679-redis-base qa4x58679-redis-head >/dev/null
sleep 15
log "start redis (both legs)"; docker start qa4x58679-redis-base qa4x58679-redis-head >/dev/null
for leg in r-base r-head; do log "$leg workers after: $(pgrep -P "$(cat $RUN/$leg/pid)" -f spawn_main | tr '\n' ' ')"; done
wait $drv
log "driver exit $?"
cat out/sstress-$label.log
