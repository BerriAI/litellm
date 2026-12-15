#!/bin/bash
# usage (inside a synced VM tree): col-leg.sh <side> <proxy port>
# proxy -> OTel Collector contrib 0.115.1 (127.0.0.1:15801) -> MLflow 3.18.1 (127.0.0.1:15802), experiment 0
set -u
SIDE=$1; PORT=$2; TREE=$PWD; R=$HOME/rig-lit11970/qa276col; RUN=$R/run-$SIDE
probe() { .venv/bin/python -c 'import litellm, dotenv, litellm.rust_bridge._rust'; }
probe 2>/dev/null || { rm -f litellm/rust_bridge/_rust*.so; cp $HOME/rig-lit11970/_rust.abi3.so litellm/rust_bridge/; probe; } || { echo "PRELUDE FAILED"; exit 1; }
echo "tree=$TREE side=$SIDE server_span_metadata_keys-in-config.py=$(grep -c server_span_metadata_keys litellm/integrations/otel/model/config.py) auth-gate=$(grep -c 'REQUEST_AUTH.get() is not None' litellm/integrations/otel/logger.py)"
rm -rf $RUN; mkdir -p $RUN; cp $R/col_gr.py $RUN/
cat > $RUN/config.yaml <<'YAML'
model_list:
  - model_name: gpt-4o-mini
    litellm_params:
      model: openai/gpt-4o-mini
      api_key: os.environ/OPENAI_API_KEY
general_settings:
  master_key: os.environ/LITELLM_MASTER_KEY
litellm_settings:
  callbacks: ["otel"]
callback_settings:
  otel:
    exporter: otlp_http
    endpoint: http://127.0.0.1:15801
    server_span_metadata_keys:
      - spend_logs_metadata.caller_tag
      - spend_logs_metadata.gr_decision
guardrails:
  - guardrail_name: col-decision
    litellm_params:
      guardrail: col_gr.DecisionGuardrail
      mode: pre_call
      default_on: true
YAML
export LITELLM_MASTER_KEY=sk-qa276col-$(openssl rand -hex 12)
cd $RUN
env -u LITELLM_OTEL_SERVER_SPAN_METADATA_KEYS -u DATABASE_URL LITELLM_OTEL_V2=true OTEL_SERVICE_NAME=qa-col-$SIDE \
  setsid $TREE/.venv/bin/litellm --config config.yaml --port $PORT --num_workers 2 > $RUN/proxy.log 2>&1 &
PROXY=$!
for i in $(seq 1 150); do curl -sf -o /dev/null http://127.0.0.1:$PORT/health/readiness && break; sleep 2; done
echo "proxy ready=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$PORT/health/readiness) procs=$(pgrep -g $PROXY | wc -l)"
T1=$(openssl rand -hex 16); T2=$(openssl rand -hex 16); T3=$(openssl rand -hex 16); S=$(openssl rand -hex 8)
TAG=$(openssl rand -hex 3)
set -x
curl -sS http://127.0.0.1:$PORT/v1/chat/completions -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H 'Content-Type: application/json' -H "traceparent: 00-$T1-$S-01" -d "{\"model\": \"gpt-4o-mini\", \"messages\": [{\"role\": \"user\", \"content\": \"say hi\"}], \"max_tokens\": 5, \"metadata\": {\"spend_logs_metadata\": {\"caller_tag\": \"col-$TAG\"}}}" -w '\nHTTP %{http_code}\n'
curl -sS http://127.0.0.1:$PORT/v1/chat/completions -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H 'Content-Type: application/json' -H "traceparent: 00-$T2-$S-01" -d "{\"model\": \"gpt-4o-mini\", \"messages\": [{\"role\": \"user\", \"content\": \"say hi\"}], \"max_tokens\": 5, \"metadata\": {\"spend_logs_metadata\": {\"caller_tag\": \"block-$TAG\"}}}" -w '\nHTTP %{http_code}\n'
curl -sS http://127.0.0.1:$PORT/v1/chat/completions -H 'Authorization: Bearer sk-not-a-real-key' -H 'Content-Type: application/json' -H "traceparent: 00-$T3-$S-01" -d "{\"model\": \"gpt-4o-mini\", \"messages\": [{\"role\": \"user\", \"content\": \"say hi\"}], \"max_tokens\": 5, \"metadata\": {\"spend_logs_metadata\": {\"caller_tag\": \"badkey-$TAG\", \"gr_decision\": \"allow:forged\"}}}" -w '\nHTTP %{http_code}\n'
sleep 10
$R/mlflow/bin/python $R/read_mlflow.py $T1 $T2 $T3
set +x
kill -TERM -$PROXY 2>/dev/null; sleep 5; kill -KILL -$PROXY 2>/dev/null
echo "proxy tracebacks=$(grep -c Traceback $RUN/proxy.log)"
