#!/bin/bash
# cells-run9.sh: cells on every leg at once, then the /plugin-proxy bursts (BURST_LEGS, BURST_N; BURST_LEGS=" " skips them). Needs QA_MASTER (and the legs up).
set -u
RIG=$HOME/rigs/lit11969-qa9
declare -A PORT=([b-env]=17300 [b-cfg]=17310 [b-unset]=17320 [a-env]=17330 [a-cfg]=17340 [a-unset]=17350)
mkdir -p "$RIG/cases" "$RIG/logs"
pids=()
for leg in b-env b-cfg b-unset a-env a-cfg a-unset; do
  timeout 900 "$RIG/rvenv/bin/python" -I "$RIG/cells9.py" "$leg" "${PORT[$leg]}" > "$RIG/logs/cells-$leg.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; echo "cells pid $p exit=$?"; done
for leg in ${BURST_LEGS:-a-cfg a-env b-cfg a-unset}; do
  timeout 600 "$RIG/rvenv/bin/python" -I "$RIG/burst9.py" "$leg" "${PORT[$leg]}" "${BURST_N:-30}" > "$RIG/logs/burst-$leg.log" 2>&1
  echo "burst $leg exit=$?"
done
