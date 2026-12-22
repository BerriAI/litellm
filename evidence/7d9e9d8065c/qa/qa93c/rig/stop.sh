#!/usr/bin/env bash
# stop.sh DIR... -- stop proxies this rig started, by their recorded pid (and the pid's process group).
for d in "$@"; do
  f=~/rig-qa93c/$d/pid; [ -f $f ] || continue
  p=$(cat $f); kill -- -$p 2>/dev/null || kill $p 2>/dev/null
  sleep 2; kill -9 -- -$p 2>/dev/null; rm -f $f; echo "stopped $d ($p)"
done
