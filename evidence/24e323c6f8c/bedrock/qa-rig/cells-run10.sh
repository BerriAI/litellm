#!/bin/bash
# cells-run10.sh <phase> [legs...]: the phase's cells on every leg at once. Needs QA_MASTER (and the legs up).
set -u
PHASE=$1; shift
RIG=$HOME/rigs/lit11969-qa10
declare -A PORT=([b-env]=17500 [b-cfg]=17510 [b-unset]=17520 [a-env]=17530 [a-cfg]=17540 [a-unset]=17550)
LEGS=("$@"); [ ${#LEGS[@]} -eq 0 ] && LEGS=(b-env b-cfg b-unset a-env a-cfg a-unset)
pids=()
for leg in "${LEGS[@]}"; do
  timeout 900 "$RIG/rvenv/bin/python" -I "$RIG/cells10.py" "$leg" "${PORT[$leg]}" "$PHASE" > "$RIG/logs/cells-$PHASE-$leg.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; echo "cells pid $p exit=$?"; done
