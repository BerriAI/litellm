#!/bin/bash
# starts MLflow 3.18.1 on 15802 and the OTel Collector contrib 0.115.1 on 15801 (OTLP HTTP), both tagged qa
set -u
R=$HOME/rig-lit11970/qa276col; mkdir -p $R
cd $R
if [ ! -x $R/mlflow/bin/mlflow ]; then
  uv venv -q --python 3.12 $R/mlflow && VIRTUAL_ENV=$R/mlflow uv pip install -q mlflow==3.18.1 > $R/mlflow-install.log 2>&1 || { tail -20 $R/mlflow-install.log; exit 1; }
fi
echo "mlflow $($R/mlflow/bin/python -c 'import mlflow; print(mlflow.__version__)')"
setsid nohup $R/mlflow/bin/mlflow server --host 127.0.0.1 --port 15802 --backend-store-uri sqlite:///$R/mlflow.db > $R/mlflow.log 2>&1 < /dev/null &
echo $! > $R/mlflow.pid
docker rm -f lit11970-qa-otelcol >/dev/null 2>&1
docker run -d --name lit11970-qa-otelcol --network host -v $R/otelcol.yaml:/etc/otelcol.yaml:ro otel/opentelemetry-collector-contrib:0.115.1 --config /etc/otelcol.yaml >/dev/null
for i in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:15802/health && break; sleep 1; done
echo "mlflow health $(curl -s http://127.0.0.1:15802/health) after ${i}s pid=$(cat $R/mlflow.pid)"
echo "collector $(docker ps --filter name=lit11970-qa-otelcol --format '{{.Image}} {{.Status}}')"
