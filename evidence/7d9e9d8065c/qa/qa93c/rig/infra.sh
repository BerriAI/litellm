#!/usr/bin/env bash
# infra.sh up|down -- qa93c rig infra on the VM: Postgres, Redis x2, Jaeger x2, OTel Collector x2 (-> Jaeger + MLflow), MLflow x2, MCP server.
set -u
R=~/rig-qa93c
cd $R || exit 1
if [ "${1:-up}" = down ]; then
  for c in qa93c-pg qa93c-redis-base qa93c-redis-head qa93c-jaeger-base qa93c-jaeger-head qa93c-col-base qa93c-col-head; do docker rm -f $c >/dev/null 2>&1; done
  for p in mcp mlflow-base mlflow-head; do [ -f $R/$p.pid ] && kill $(cat $R/$p.pid) 2>/dev/null; done
  pgrep -f "mlflow-venv/bin/[m]lflow server .*--port 246[67]0" | xargs -r kill 2>/dev/null
  echo down; exit 0
fi
[ -f $R/pgpw ] || openssl rand -hex 12 > $R/pgpw
docker run -d --name qa93c-pg -p 127.0.0.1:24600:5432 -e POSTGRES_PASSWORD=$(cat $R/pgpw) postgres:16 >/dev/null
docker run -d --name qa93c-redis-base -p 127.0.0.1:24601:6379 redis:7-alpine >/dev/null
docker run -d --name qa93c-redis-head -p 127.0.0.1:24602:6379 redis:7-alpine >/dev/null
docker run -d --name qa93c-jaeger-base -p 127.0.0.1:24611:16686 -p 127.0.0.1:24612:4317 -e COLLECTOR_OTLP_ENABLED=true jaegertracing/all-in-one:1.62.0 >/dev/null
docker run -d --name qa93c-jaeger-head -p 127.0.0.1:24621:16686 -p 127.0.0.1:24622:4317 -e COLLECTOR_OTLP_ENABLED=true jaegertracing/all-in-one:1.62.0 >/dev/null
for leg in base head; do
  OTLP=$([ $leg = base ] && echo 24610 || echo 24620); JG=$([ $leg = base ] && echo 24612 || echo 24622); ML=$([ $leg = base ] && echo 24660 || echo 24670)
  cat > $R/collector-$leg.yaml <<YAML
receivers:
  otlp:
    protocols:
      http:
        endpoint: 127.0.0.1:$OTLP
processors:
  batch:
    timeout: 1s
exporters:
  otlp/jaeger:
    endpoint: 127.0.0.1:$JG
    tls:
      insecure: true
  otlphttp/mlflow:
    traces_endpoint: http://127.0.0.1:$ML/v1/traces
    headers:
      x-mlflow-experiment-id: "0"
    compression: none
service:
  telemetry:
    metrics:
      level: none
  pipelines:
    traces:
      receivers: [otlp]
      processors: [batch]
      exporters: [otlp/jaeger, otlphttp/mlflow]
YAML
  docker run -d --name qa93c-col-$leg --network host -v $R/collector-$leg.yaml:/etc/otelcol-contrib/config.yaml:ro otel/opentelemetry-collector-contrib:0.115.1 >/dev/null
  mkdir -p $R/mlflow-$leg
  setsid nohup $R/mlflow-venv/bin/mlflow server --host 127.0.0.1 --port $ML --workers 2 --backend-store-uri sqlite:///$R/mlflow-$leg/mlflow.db --default-artifact-root $R/mlflow-$leg/artifacts < /dev/null > $R/mlflow-$leg/server.log 2>&1 &
  echo $! > $R/mlflow-$leg.pid
done
setsid nohup $R/client-venv/bin/python $R/mcp_server.py 24650 < /dev/null > $R/mcp.log 2>&1 &
echo $! > $R/mcp.pid
for i in $(seq 1 30); do docker exec qa93c-pg pg_isready -U postgres >/dev/null 2>&1 && break; sleep 1; done
for db in qa93c_base qa93c_head; do docker exec qa93c-pg psql -U postgres -c "create database $db" >/dev/null; done
sleep 8
docker ps --format '{{.Names}} {{.Status}}' | grep qa93c
for p in 24660 24670; do echo "mlflow :$p $(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$p/health)"; done
echo "mcp :24650 $(curl -s -o /dev/null -w '%{http_code}' -X POST http://127.0.0.1:24650/mcp -H 'content-type: application/json' -H 'accept: application/json, text/event-stream' -d '{"jsonrpc":"2.0","id":1,"method":"ping"}')"
