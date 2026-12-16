#!/bin/bash
# run10.sh <phase main|ft> [legs...]: what each `cvm run` executes (from the head tree, with the AWS session, QA_MASTER
# and QA_PG_PASSWORD in its env file): launch the legs, run and collect the phase's cells, then stop every rig
# process on any exit, so no proxy holding the session outlives the run.
set -u
PHASE=$1; shift
RIG=$HOME/rigs/lit11969-qa10
mkdir -p "$RIG/logs" "$RIG/cases"
trap 'bash "$RIG/down10.sh" "$PHASE"' EXIT
trap 'exit 130' INT TERM HUP
bash "$RIG/up10.sh" "$PHASE" "$@"
bash "$RIG/cells-run10.sh" "$PHASE" "$@"
