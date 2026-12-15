#!/bin/bash
# usage: run.sh <label> <port> <driver>...   Runs each driver against one QA proxy, in order, each with a time limit,
# writing <driver>.out and <driver>.json under the proxy's dir, then touches <dir>/done-<first driver>.
LABEL=$1; PORT=$2; shift 2
D=/tmp/lit11195-qa-$LABEL; TAG=$1
cd $D || exit 1
for drv in "$@"; do
  echo "##### $drv start $(date -u +%T)"
  printf '$ %s\n' "python -I /tmp/lit11195-qa-$drv.py $PORT $LABEL $D/$drv.json"
  timeout 1500 /tmp/lit11195-qa-venv/bin/python -I -u /tmp/lit11195-qa-$drv.py $PORT $LABEL $D/$drv.json > $D/$drv.out 2>&1
  echo "##### $drv exit=$? $(date -u +%T)"
done
touch $D/done-$TAG
