#!/bin/bash
# Phase A on one leg: the cases e1b491a9e87 changes (silent model shadow + x-litellm-disable-callbacks, adaptive router
# conversation, hidden_params twins) and the User Flow headline, in that order. Usage: phaseA.sh <run name> <port>
cd /Users/yucheng/rigs/lit11195/stamp/qa5/rig || exit 1
PYC=/private/tmp/claude-501/-Users-yucheng/48f7546b-b4b2-44fa-aa5b-9de4487efbcf/scratchpad/qa3r/clientvenv/bin/python
NAME=$1 PORT=$2
log() { printf '%s %s %s\n' "$(date +%H:%M:%S)" "$NAME" "$*"; }
log start
perl -e 'alarm 400; exec @ARGV' bash shadis.sh $PORT $NAME responses > out/shadis-responses-$NAME.txt 2>&1; log "shadis responses exit $?"
perl -e 'alarm 300; exec @ARGV' $PYC -I adaptive.py $NAME $PORT > out/adaptive-$NAME.txt 2>&1; log "adaptive exit $?"
perl -e 'alarm 300; exec @ARGV' bash hp.sh $PORT $NAME > out/hp-$NAME.txt 2>&1; log "hp exit $?"
perl -e 'alarm 300; exec @ARGV' bash shadis.sh $PORT $NAME messages > out/shadis-messages-$NAME.txt 2>&1; log "shadis messages exit $?"
perl -e 'alarm 300; exec @ARGV' bash headline.sh $PORT $NAME > out/headline-$NAME.txt 2>&1; log "headline exit $?"
log done
