#!/bin/bash
# Starts this QA round's own containers: Postgres, two Redis (one per leg), Jaeger, a MinIO for the S3 loggers,
# and a Langfuse v3 stack. Every container name starts with qa3x58679-, every port is 293xx on 127.0.0.1.
S=$SCRATCH/qa3r
R=$HOME/rigs/lit11195/stamp/qa3/rig
log() { printf '%s %s\n' "$(date +%H:%M:%S)" "$*"; }
LOGOPT=(--log-opt max-size=20m --log-opt max-file=2)
docker run -d --name qa3x58679-pg --memory 900m "${LOGOPT[@]}" -e POSTGRES_USER=qa -e POSTGRES_PASSWORD="$(cat $S/sec/pgpw)" -e POSTGRES_DB=postgres \
  -p 127.0.0.1:29300:5432 public.ecr.aws/docker/library/postgres:16 -c max_connections=500 >/dev/null || exit 10
docker run -d --name qa3x58679-redis-base --memory 128m "${LOGOPT[@]}" -p 127.0.0.1:29301:6379 public.ecr.aws/docker/library/redis:7 >/dev/null || exit 10
docker run -d --name qa3x58679-redis-head --memory 128m "${LOGOPT[@]}" -p 127.0.0.1:29302:6379 public.ecr.aws/docker/library/redis:7 >/dev/null || exit 10
docker run -d --name qa3x58679-jaeger --memory 700m "${LOGOPT[@]}" -e COLLECTOR_OTLP_ENABLED=true -e MEMORY_MAX_TRACES=50000 \
  -p 127.0.0.1:29303:4318 -p 127.0.0.1:29304:16686 quay.io/jaegertracing/all-in-one:1.62.0 >/dev/null || exit 10
docker run -d --name qa3x58679-s3 --memory 300m "${LOGOPT[@]}" -e MINIO_ROOT_USER=qa3x58679 -e MINIO_ROOT_PASSWORD="$(cat $S/sec/s3pw)" \
  -p 127.0.0.1:29330:9000 cgr.dev/chainguard/minio:latest server --address :9000 /data >/dev/null || exit 10
(cd $R && docker compose -f lf-compose.yml -p qa3x58679-lf --env-file $S/sec/lf.env up -d >/dev/null 2>&1) || exit 11
for i in $(seq 1 100); do c=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:29305/api/public/health); [ "$c" = 200 ] && break; sleep 3; done
log "langfuse health $c after $i"
[ "$c" = 200 ] || exit 12
docker cp $R/mkbucket.js qa3x58679-lf-web:/tmp/mkbucket.js
for i in $(seq 1 40); do mb=$(docker exec -w /app qa3x58679-lf-web node /tmp/mkbucket.js 2>&1); echo "$mb" | grep -qE "bucket created|BucketAlreadyOwnedByYou" && break; sleep 3; done
log "langfuse mkbucket: $mb"
(cd $R && docker compose -f lf-compose.yml -p qa3x58679-lf --env-file $S/sec/lf.env restart langfuse-web langfuse-worker >/dev/null 2>&1)
for i in $(seq 1 100); do c=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:29305/api/public/health); [ "$c" = 200 ] && break; sleep 3; done
log "langfuse after restart health $c"
$S/clientvenv/bin/python -I -c "
import boto3, sys
s3 = boto3.client('s3', endpoint_url='http://127.0.0.1:29330', aws_access_key_id='qa3x58679',
                  aws_secret_access_key=open(sys.argv[1]).read().strip(), region_name='us-east-1')
s3.create_bucket(Bucket='qa3x58679-logs'); print('s3 bucket ok')" $S/sec/s3pw || exit 14
for db in base_r head_r base_u head_u base_l head_l base_g head_g base_e head_e base_x head_x base_c head_c; do
  docker exec qa3x58679-pg psql -U qa -d postgres -qc "create database $db" || exit 13
done
log "databases created"
# After setup, colima's own port forwards dropped (its ssh master restarted mid-run), so the proxies and drivers
# reach these containers through one dedicated ssh tunnel into the colima VM instead, on host ports 294xx:
#   ssh -F ~/.colima/_lima/colima/ssh.config -o ControlMaster=no -o ControlPath=none -o ServerAliveInterval=15 \
#     -o ExitOnForwardFailure=yes -N -L 127.0.0.1:29400:127.0.0.1:29300 -L 127.0.0.1:29401:127.0.0.1:29301 \
#     -L 127.0.0.1:29402:127.0.0.1:29302 -L 127.0.0.1:29403:127.0.0.1:29303 -L 127.0.0.1:29404:127.0.0.1:29304 \
#     -L 127.0.0.1:29405:127.0.0.1:29305 -L 127.0.0.1:29430:127.0.0.1:29330 lima-colima
