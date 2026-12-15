#!/bin/bash
# down6.sh [legs...]: stop the legs' process groups by the PIDs in legs/<leg>/pids (each was started under setsid).
set -u
RIG=$HOME/rigs/lit11969-qa7
LEGS=("$@"); [ ${#LEGS[@]} -eq 0 ] && LEGS=(b-env b-cfg b-unset a-env a-cfg a-unset)
for leg in "${LEGS[@]}"; do
  f=$RIG/legs/$leg/pids
  [ -f "$f" ] || continue
  while read -r name pid; do
    pgid=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')
    if [ -n "$pgid" ]; then kill -TERM -- "-$pgid" 2>/dev/null; else kill -TERM "$pid" 2>/dev/null; fi
  done < "$f"
done
sleep 5
ps -eo pid,pgid,args | grep -E '[w]t-lit11969-qa7|[r]igs/lit11969-qa7' | grep -v down6.sh
echo "down done"
