#!/bin/bash
# Starts this QA round's own containers: Postgres, one Redis per leg (base, head, and the previous head h3), Jaeger,
# a MinIO for the legacy s3 callback, and a Langfuse v3 stack. Every container name starts with qa4x58679-. The
# containers publish 251xx inside the colima VM, and one dedicated ssh tunnel maps them to 252xx on the Mac, since
# colima's own port forwards can drop mid-run.
S=$SCRATCH/qa4r
R=$HOME/rigs/lit11195/stamp/qa4/rig
log() { printf '%s %s\n' "$(date +%H:%M:%S)" "$*"; }
LOGOPT=(--log-opt max-size=20m --log-opt max-file=2)
docker run -d --name qa4x58679-pg --memory 900m "${LOGOPT[@]}" -e POSTGRES_USER=qa -e POSTGRES_PASSWORD="$(cat $S/sec/pgpw)" -e POSTGRES_DB=postgres \
  -p 127.0.0.1:25100:5432 public.ecr.aws/docker/library/postgres:16 -c max_connections=500 >/dev/null || exit 10
docker run -d --name qa4x58679-redis-base --memory 128m "${LOGOPT[@]}" -p 127.0.0.1:25101:6379 public.ecr.aws/docker/library/redis:7 >/dev/null || exit 10
docker run -d --name qa4x58679-redis-head --memory 128m "${LOGOPT[@]}" -p 127.0.0.1:25102:6379 public.ecr.aws/docker/library/redis:7 >/dev/null || exit 10
docker run -d --name qa4x58679-redis-h3 --memory 128m "${LOGOPT[@]}" -p 127.0.0.1:25108:6379 public.ecr.aws/docker/library/redis:7 >/dev/null || exit 10
docker run -d --name qa4x58679-jaeger --memory 900m "${LOGOPT[@]}" -e COLLECTOR_OTLP_ENABLED=true -e MEMORY_MAX_TRACES=50000 \
  -p 127.0.0.1:25103:4318 -p 127.0.0.1:25104:16686 quay.io/jaegertracing/all-in-one:1.62.0 >/dev/null || exit 10
docker run -d --name qa4x58679-s3 --memory 300m "${LOGOPT[@]}" -e MINIO_ROOT_USER=qa4x58679 -e MINIO_ROOT_PASSWORD="$(cat $S/sec/s3pw)" \
  -p 127.0.0.1:25106:9000 cgr.dev/chainguard/minio:latest server --address :9000 /data >/dev/null || exit 10
(cd $R && docker compose -f lf-compose.yml -p qa4x58679-lf --env-file $S/sec/lf.env up -d >/dev/null 2>&1) || exit 11
log "containers started"
# The dedicated tunnel: Mac 127.0.0.1:252xx -> colima VM 127.0.0.1:251xx.
python3 - "$S/run" <<'PY'
import os, subprocess, sys
run = sys.argv[1]
fwd = []
for vm, mac in ((25100, 25200), (25101, 25201), (25102, 25202), (25103, 25203), (25104, 25204), (25105, 25205),
                (25106, 25206), (25108, 25208)):
    fwd += ["-L", f"127.0.0.1:{mac}:127.0.0.1:{vm}"]
cmd = ["ssh", "-F", os.path.expanduser("~/.colima/_lima/colima/ssh.config"), "-o", "ControlMaster=no",
       "-o", "ControlPath=none", "-o", "ServerAliveInterval=15", "-o", "ExitOnForwardFailure=yes", "-N", *fwd,
       "lima-colima"]
log = open(os.path.join(run, "tunnel.log"), "w")
p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
open(os.path.join(run, "tunnel.pid"), "w").write(str(p.pid))
print("tunnel pid", p.pid)
PY
sleep 3
for i in $(seq 1 120); do c=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:25205/api/public/health); [ "$c" = 200 ] && break; sleep 3; done
log "langfuse health $c after $i"
[ "$c" = 200 ] || exit 12
docker cp $R/mkbucket.js qa4x58679-lf-web:/tmp/mkbucket.js
for i in $(seq 1 40); do mb=$(docker exec -w /app qa4x58679-lf-web node /tmp/mkbucket.js 2>&1); echo "$mb" | grep -qE "bucket created|BucketAlreadyOwnedByYou" && break; sleep 3; done
log "langfuse mkbucket: $mb"
(cd $R && docker compose -f lf-compose.yml -p qa4x58679-lf --env-file $S/sec/lf.env restart langfuse-web langfuse-worker >/dev/null 2>&1)
for i in $(seq 1 120); do c=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:25205/api/public/health); [ "$c" = 200 ] && break; sleep 3; done
log "langfuse after restart health $c"
$SCRATCH/qa3r/clientvenv/bin/python -I -c "
import boto3, sys
s3 = boto3.client('s3', endpoint_url='http://127.0.0.1:25206', aws_access_key_id='qa4x58679',
                  aws_secret_access_key=open(sys.argv[1]).read().strip(), region_name='us-east-1')
s3.create_bucket(Bucket='qa4x58679-logs'); print('s3 bucket ok')" $S/sec/s3pw || exit 14
for db in base_r head_r h3_r base_l head_l h3_l base_u head_u base_s head_s; do
  docker exec qa4x58679-pg psql -U qa -d postgres -qc "create database $db" || exit 13
done
log "databases created"
