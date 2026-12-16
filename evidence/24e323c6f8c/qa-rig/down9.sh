#!/bin/bash
# down9.sh [legs...]: stop the legs' process groups by the PIDs in legs/<leg>/pids (each leg was started under setsid):
# SIGTERM to each group, up to 30 s to exit, then SIGKILL to any group still alive.
set -u
RIG=$HOME/rigs/lit11969-qa9
LEGS=("$@"); [ ${#LEGS[@]} -eq 0 ] && LEGS=(b-env b-cfg b-unset a-env a-cfg a-unset)
groups=()
for leg in "${LEGS[@]}"; do
  f=$RIG/legs/$leg/pids
  [ -f "$f" ] || continue
  while read -r name pid; do
    pgid=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')
    [ -n "$pgid" ] && groups+=("$pgid")
  done < "$f"
done
groups=($(printf '%s\n' "${groups[@]}" | sort -u))
for g in "${groups[@]}"; do kill -TERM -- "-$g" 2>/dev/null; done
for i in $(seq 1 30); do
  alive=0
  for g in "${groups[@]}"; do pgrep -g "$g" >/dev/null 2>&1 && alive=1; done
  [ $alive = 0 ] && break
  sleep 1
done
for g in "${groups[@]}"; do pgrep -g "$g" >/dev/null 2>&1 && { echo "SIGKILL group $g"; kill -KILL -- "-$g" 2>/dev/null; }; done
sleep 1
ps -eo pid,pgid,args | grep -E '[w]t-lit11969-qa9|[r]igs/lit11969-qa9' | grep -v down9.sh
echo "down done"
