#!/bin/bash
# usage: stop.sh <label>...   Stops one QA proxy's process group, its sink, scripted upstream, and Redis by their PID
# files, and drops its Postgres database. Leaves the output dir.
for L in "$@"; do
  D=$HOME/rigs/lit11195/qa/r7/mac/q-$L
  [ -f $D/proxy.pid ] && kill -TERM -$(cat $D/proxy.pid) 2>/dev/null
  for f in sink upstream; do [ -f $D/$f.pid ] && kill -TERM $(cat $D/$f.pid) 2>/dev/null; done
  [ -f $D/redis.pid ] && kill -TERM $(cat $D/redis.pid) 2>/dev/null
  sleep 3
  [ -f $D/proxy.pid ] && kill -KILL -$(cat $D/proxy.pid) 2>/dev/null
  docker exec lit11195-qa8-pg psql -U lt -d postgres -c "DROP DATABASE IF EXISTS qa8_${L//-/_} WITH (FORCE)" 2>&1 | tail -1
  echo "stopped $L"
done
