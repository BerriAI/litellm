#!/bin/bash
# cells-run6.sh: cells on every leg at once, then the bursts. Needs QA_MASTER (and the legs up).
set -u
RIG=$HOME/rigs/lit11969-qa7
declare -A PORT=([b-env]=16500 [b-cfg]=16510 [b-unset]=16520 [a-env]=16530 [a-cfg]=16540 [a-unset]=16550)
mkdir -p "$RIG/cases" "$RIG/logs"
pids=()
for leg in b-env b-cfg b-unset a-env a-cfg a-unset; do
  timeout 900 "$RIG/rvenv/bin/python" -I "$RIG/cells7.py" "$leg" "${PORT[$leg]}" > "$RIG/logs/cells-$leg.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; echo "cells pid $p exit=$?"; done
for leg in ${BURST_LEGS:-a-cfg b-cfg a-env}; do
  timeout 600 "$RIG/rvenv/bin/python" -I "$RIG/burst7.py" "$leg" "${PORT[$leg]}" "${BURST_N:-60}" > "$RIG/logs/burst-$leg.log" 2>&1
  echo "burst $leg exit=$?"
done
