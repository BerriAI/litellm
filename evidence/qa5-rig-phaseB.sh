#!/bin/bash
# Phase B on one leg: the chat case suite (groups R and N) and the silent model shadow suite, rerun at this round's pins.
# Usage: phaseB.sh <run name> <port>
cd /Users/yucheng/rigs/lit11195/stamp/qa5/rig || exit 1
PYC=/private/tmp/claude-501/-Users-yucheng/48f7546b-b4b2-44fa-aa5b-9de4487efbcf/scratchpad/qa3r/clientvenv/bin/python
NAME=$1 PORT=$2
log() { printf '%s %s %s\n' "$(date +%H:%M:%S)" "$NAME" "$*"; }
log start
QA_TAG=5 perl -e 'alarm 900; exec @ARGV' $PYC -I shadow.py $NAME $PORT > out/shadow-$NAME.log 2>&1 &
s=$!
QA_TAG=5 perl -e 'alarm 900; exec @ARGV' $PYC -I cases.py $NAME $PORT R > out/cases-$NAME-R.log 2>&1 &
r=$!
QA_TAG=5 perl -e 'alarm 900; exec @ARGV' $PYC -I cases.py $NAME $PORT N > out/cases-$NAME-N.log 2>&1 &
n=$!
wait $s; log "shadow exit $?"
wait $r; log "cases R exit $?"
wait $n; log "cases N exit $?"
log done
