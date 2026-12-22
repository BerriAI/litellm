#!/bin/bash
# Starts this QA round's own containers (Mac run, colima): one Postgres (a database per proxy), one Redis per leg
# (base, head, prev), Jaeger, and a Langfuse v3 stack. Every container name starts with qa5x58679-. The containers
# publish 253xx inside the colima VM, and one dedicated ssh tunnel maps them to 254xx on the Mac.
S=/private/tmp/claude-501/-Users-yucheng/48f7546b-b4b2-44fa-aa5b-9de4487efbcf/scratchpad/qa5r
R=/Users/yucheng/rigs/lit11195/stamp/qa5/rig
log() { printf '%s %s\n' "$(date +%H:%M:%S)" "$*"; }
LOGOPT=(--log-opt max-size=20m --log-opt max-file=2)
docker run -d --name qa5x58679-pg --memory 900m "${LOGOPT[@]}" -e POSTGRES_USER=qa -e POSTGRES_PASSWORD="$(cat $S/sec/pgpw)" -e POSTGRES_DB=postgres \
  -p 127.0.0.1:25300:5432 public.ecr.aws/docker/library/postgres:16 -c max_connections=500 >/dev/null || exit 10
for leg_port in base:25301 head:25302 prev:25308; do
  docker run -d --name qa5x58679-redis-${leg_port%%:*} --memory 128m "${LOGOPT[@]}" -p 127.0.0.1:${leg_port##*:}:6379 public.ecr.aws/docker/library/redis:7 >/dev/null || exit 10
done
docker run -d --name qa5x58679-jaeger --memory 900m "${LOGOPT[@]}" -e COLLECTOR_OTLP_ENABLED=true -e MEMORY_MAX_TRACES=50000 \
  -p 127.0.0.1:25303:4318 -p 127.0.0.1:25304:16686 quay.io/jaegertracing/all-in-one:1.62.0 >/dev/null || exit 10
(cd $R && docker compose -f lf-compose.yml -p qa5x58679-lf --env-file $S/sec/lf.env up -d >/dev/null 2>&1) || exit 11
log "containers started"
python3 - "$S/run" <<'PY'
import os, subprocess, sys
run = sys.argv[1]
fwd = []
for vm in (25300, 25301, 25302, 25303, 25304, 25305, 25308):
    fwd += ["-L", f"127.0.0.1:{vm + 100}:127.0.0.1:{vm}"]
cmd = ["ssh", "-F", os.path.expanduser("~/.colima/_lima/colima/ssh.config"), "-o", "ControlMaster=no",
       "-o", "ControlPath=none", "-o", "ServerAliveInterval=15", "-o", "ExitOnForwardFailure=yes", "-N", *fwd,
       "lima-colima"]
log = open(os.path.join(run, "tunnel.log"), "w")
p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
open(os.path.join(run, "tunnel.pid"), "w").write(str(p.pid))
print("tunnel pid", p.pid)
PY
sleep 3
for i in $(seq 1 120); do c=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:25405/api/public/health); [ "$c" = 200 ] && break; sleep 3; done
log "langfuse health $c after $i"
[ "$c" = 200 ] || exit 12
docker cp $R/mkbucket.js qa5x58679-lf-web:/tmp/mkbucket.js
for i in $(seq 1 40); do mb=$(docker exec -w /app qa5x58679-lf-web node /tmp/mkbucket.js 2>&1); echo "$mb" | grep -qE "bucket created|BucketAlreadyOwnedByYou" && break; sleep 3; done
log "langfuse mkbucket: $mb"
(cd $R && docker compose -f lf-compose.yml -p qa5x58679-lf --env-file $S/sec/lf.env restart langfuse-web langfuse-worker >/dev/null 2>&1)
for i in $(seq 1 120); do c=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:25405/api/public/health); [ "$c" = 200 ] && break; sleep 3; done
log "langfuse after restart health $c"
for db in base_r head_r prev_r; do
  docker exec qa5x58679-pg psql -U qa -d postgres -qc "create database $db" || exit 13
done
log "databases created"
