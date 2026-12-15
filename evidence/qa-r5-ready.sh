#!/bin/bash
# usage: ready.sh <label> <port>   Waits up to 10 minutes for a booted QA proxy, then prints its readiness and processes.
LABEL=$1; PORT=$2; OUT=/tmp/lit11195-qa-$LABEL
for i in $(seq 1 150); do kill -0 $(cat $OUT/proxy.pid) 2>/dev/null || break; curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$PORT/health/readiness | grep -q 200 && break; sleep 4; done
echo "=== $LABEL port $PORT"
curl -s http://127.0.0.1:$PORT/health/readiness | cut -c1-300; echo
curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:$PORT/health/readiness | grep -q 200 || { echo "PROXY NOT READY"; tail -20 $OUT/proxy.log | cut -c1-300; exit 1; }
echo "proxy pid $(cat $OUT/proxy.pid) sink pid $(cat $OUT/sink.pid) redis pid $(cat $OUT/redis.pid)"
ps -o pid,args --ppid $(cat $OUT/proxy.pid) | cut -c1-160 | head -5
echo "TIMEOUT_WORKER_HEALTHCHECK in proxy env: $(tr '\0' '\n' < /proc/$(cat $OUT/proxy.pid)/environ | grep -c TIMEOUT_WORKER_HEALTHCHECK)"
curl -s -o /dev/null -w "ui %{http_code}\n" http://127.0.0.1:$PORT/ui/
