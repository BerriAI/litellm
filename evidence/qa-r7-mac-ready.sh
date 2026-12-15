#!/bin/bash
# usage: ready.sh <label> <port>   Waits up to 10 minutes for a booted QA proxy, then prints its readiness and processes.
LABEL=$1; PORT=$2; OUT=$HOME/rigs/lit11195/qa/r7/mac/q-$LABEL
for i in $(seq 1 225); do kill -0 $(cat $OUT/proxy.pid) 2>/dev/null || break; curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$PORT/health/readiness | grep -q 200 && break; sleep 4; done
echo "=== $LABEL port $PORT"
curl -s http://127.0.0.1:$PORT/health/readiness | cut -c1-300; echo
curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:$PORT/health/readiness | grep -q 200 || { echo "PROXY NOT READY"; tail -20 $OUT/proxy.log | cut -c1-300; exit 1; }
echo "proxy pid $(cat $OUT/proxy.pid) sink pid $(cat $OUT/sink.pid) redis pid $(cat $OUT/redis.pid)"
for c in $(pgrep -P $(cat $OUT/proxy.pid)); do ps -o pid=,command= -p $c | cut -c1-160; done | head -5
echo "TIMEOUT_WORKER_HEALTHCHECK in proxy env: $(ps eww -o command= -p $(cat $OUT/proxy.pid) | grep -o TIMEOUT_WORKER_HEALTHCHECK | wc -l | tr -d ' ')"
curl -s -o /dev/null -w "ui %{http_code}\n" http://127.0.0.1:$PORT/ui/
