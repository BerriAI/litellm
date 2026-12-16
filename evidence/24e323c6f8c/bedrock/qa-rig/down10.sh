#!/bin/bash
# down10.sh [phase]: stop every process the rig started (from legs/<phase>/<leg>/pids, all phases by default) by PID and
# child PID: SIGTERM, up to 30 s to exit, then SIGKILL. Never matches processes by name.
set -u
RIG=$HOME/rigs/lit11969-qa10
pids=()
for f in "$RIG"/legs/${1:-*}/*/pids; do
  [ -f "$f" ] || continue
  while read -r name pid; do
    kill -0 "$pid" 2>/dev/null || continue
    pids+=("$pid" $(pgrep -P "$pid" 2>/dev/null))
  done < "$f"
done
[ ${#pids[@]} -eq 0 ] && { echo "down: nothing running"; exit 0; }
kill -TERM "${pids[@]}" 2>/dev/null
for i in $(seq 1 30); do
  alive=(); for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && alive+=("$p"); done
  [ ${#alive[@]} -eq 0 ] && break
  sleep 1
done
alive=(); for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && alive+=("$p" $(pgrep -P "$p" 2>/dev/null)); done
[ ${#alive[@]} -gt 0 ] && { echo "down: SIGKILL ${alive[*]}"; kill -KILL "${alive[@]}" 2>/dev/null; }
echo "down: stopped ${#pids[@]} processes"
