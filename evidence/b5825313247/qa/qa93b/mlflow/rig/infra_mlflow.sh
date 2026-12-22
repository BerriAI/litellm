#!/usr/bin/env bash
# Owned infra for the MLflow leg (namespace qa93b): Postgres, two Redis, two MLflow servers, two OTel Collectors.
set -u
R=~/rig-qa93b
mkdir -p $R
PGPW=$(cat $R/pgpw 2>/dev/null || (openssl rand -hex 12 | tee $R/pgpw))
docker rm -f qa93b-pg >/dev/null 2>&1
docker run -d --name qa93b-pg -p 127.0.0.1:24600:5432 -e POSTGRES_PASSWORD=$PGPW postgres:16 >/dev/null
for p in 24601 24602; do
  redis-server --port $p --bind 127.0.0.1 --save '' --appendonly no --daemonize yes --pidfile $R/redis-$p.pid --logfile $R/redis-$p.log
done
[ -x $R/mlflow-venv/bin/mlflow ] || { uv venv -q $R/mlflow-venv --python 3.12 && VIRTUAL_ENV=$R/mlflow-venv uv pip install -q mlflow playwright >/dev/null 2>&1; }
$R/mlflow-venv/bin/python -c "import mlflow; print('mlflow', mlflow.__version__)"
for leg in base head; do
  MP=$([ $leg = base ] && echo 24660 || echo 24670); CP=$([ $leg = base ] && echo 24661 || echo 24671)
  mkdir -p $R/mlflow-$leg/artifacts
  (cd $R/mlflow-$leg && setsid nohup $R/mlflow-venv/bin/mlflow server --host 127.0.0.1 --port $MP \
     --backend-store-uri sqlite:///$R/mlflow-$leg/mlflow.db --default-artifact-root $R/mlflow-$leg/artifacts \
     < /dev/null > $R/mlflow-$leg/server.log 2>&1 & echo $! > $R/mlflow-$leg/pid)
  cat > $R/collector-mlflow-$leg.yaml <<YAML
receivers:
  otlp:
    protocols:
      http:
        endpoint: 127.0.0.1:$CP
processors:
  batch:
    timeout: 1s
exporters:
  otlphttp/mlflow:
    endpoint: http://127.0.0.1:$MP
    headers:
      x-mlflow-experiment-id: "0"
    tls:
      insecure: true
  debug:
    verbosity: basic
service:
  pipelines:
    traces:
      receivers: [otlp]
      processors: [batch]
      exporters: [otlphttp/mlflow, debug]
YAML
  docker rm -f qa93b-col-mlflow-$leg >/dev/null 2>&1
  docker run -d --name qa93b-col-mlflow-$leg --network host -v $R/collector-mlflow-$leg.yaml:/etc/otelcol-contrib/config.yaml:ro \
    otel/opentelemetry-collector-contrib:0.115.1 >/dev/null
done
for i in $(seq 1 30); do docker exec qa93b-pg pg_isready -U postgres >/dev/null 2>&1 && break; sleep 1; done
for db in qa93b_base qa93b_head; do docker exec qa93b-pg psql -U postgres -qc "CREATE DATABASE $db" 2>&1; done
for i in $(seq 1 60); do
  a=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:24660/health); b=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:24670/health)
  [ "$a$b" = 200200 ] && break; sleep 2
done
echo "mlflow health base=$a head=$b"
docker ps --filter name=qa93b --format '{{.Names}} {{.Status}}'
redis-cli -p 24601 ping; redis-cli -p 24602 ping
