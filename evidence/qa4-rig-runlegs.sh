#!/bin/bash
# Run one driver against several proxies at once and wait for all of them.
# Usage: runlegs.sh <tag> <driver.py> <alarm seconds> "<name> <port> [args...]" ...
cd $HOME/rigs/lit11195/stamp/qa4/rig || exit 1
PYC=$SCRATCH/qa3r/clientvenv/bin/python
tag=$1 driver=$2 limit=$3
shift 3
pids=()
for spec in "$@"; do
  read -r -a parts <<< "$spec"
  QA_TAG=$tag perl -e "alarm $limit; exec @ARGV" $PYC -I $driver "${parts[@]}" > "out/${driver%.py}-${parts[0]}-$tag.log" 2>&1 &
  pids+=($!)
done
wait "${pids[@]}"
for spec in "$@"; do
  read -r -a parts <<< "$spec"
  echo "== ${parts[0]}"
  grep -E "status=" "out/${driver%.py}-${parts[0]}-$tag.log"
  grep -E "Traceback|Error" "out/${driver%.py}-${parts[0]}-$tag.log" | head -3
done
