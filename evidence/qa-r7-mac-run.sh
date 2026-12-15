#!/bin/bash
timeout() { perl -e '$t = shift @ARGV; alarm $t; exec @ARGV or die' "$@"; }
# usage: run.sh <label> <port> <driver>...   Runs each driver against one QA proxy, in order, each with a time limit,
# writing <driver>.out and <driver>.json under the proxy's dir, then touches <dir>/done-<first driver>.
LABEL=$1; PORT=$2; shift 2
D=$HOME/rigs/lit11195/qa/r7/mac/q-$LABEL; TAG=$1
cd $D || exit 1
for drv in "$@"; do
  echo "##### $drv start $(date -u +%T)"
  printf '$ %s\n' "python -I $HOME/rigs/lit11195/qa/r7/mac/q-$drv.py $PORT $LABEL $D/$drv.json"
  timeout 1500 $HOME/rigs/lit11195/qa/r7/mac/q-venv/bin/python -I -u $HOME/rigs/lit11195/qa/r7/mac/q-$drv.py $PORT $LABEL $D/$drv.json > $D/$drv.out 2>&1
  echo "##### $drv exit=$? $(date -u +%T)"
done
touch $D/done-$TAG
