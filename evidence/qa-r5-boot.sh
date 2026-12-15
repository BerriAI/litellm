#!/bin/bash
# usage: boot.sh <label> <port> <redact|unset> <main|v2|raw> <base|head>
# Run from the synced tree root on the VM through cvm run. Boots one QA proxy with 2 workers, its own Postgres database
# and Redis cache, and leaves it running detached. Redis is on port+1, the generic_api sink on port+2.
#   main: callbacks prometheus, generic_api (local sink), otel (default logger, to Jaeger), and the admin's custom_cb
#   v2:   callbacks prometheus, generic_api, custom_cb, and the admin's CustomLoggerV2 with honors_no_log=True
#   raw:  same callbacks as main, plus litellm_settings.log_raw_request_response: true
set -u
LABEL=$1; PORT=$2; MODE=$3; VARIANT=$4; LEG=$5; REDISPORT=$((PORT+1)); SINKPORT=$((PORT+2))
OUT=/tmp/lit11195-qa-$LABEL; rm -rf $OUT; mkdir -p $OUT/prom
echo "=== boot $LABEL port $PORT mode $MODE variant $VARIANT leg $LEG $(date -u +%T)"
[ -f ~/rig-lit11195/_rust.abi3.so ] && cp ~/rig-lit11195/_rust.abi3.so litellm/rust_bridge/_rust.abi3.so
.venv/bin/python -c '
import inspect, sys, litellm, litellm.proxy.utils as u, litellm.proxy.proxy_server as ps
has_pr = hasattr(litellm, "no_log_mode")
has_r5 = "is_redacted_no_log_call" in inspect.getsource(u) and hasattr(ps, "_NO_LOG_MODE")
print("tree", litellm.__file__, "has_pr_code", has_pr, "has_round5_code", has_r5)
sys.exit(0 if (has_pr and has_r5) == (sys.argv[1] == "head") and has_pr == has_r5 else 3)' $LEG || { echo "TREE DOES NOT MATCH LEG $LEG"; exit 1; }
for p in $PORT $SINKPORT $REDISPORT; do ss -tln | grep -q ":$p " && { echo "PORT $p IN USE"; exit 1; }; done
DB=qa5_${LABEL//-/_}
docker exec lit11195-pg psql -U lt -d postgres -c "DROP DATABASE IF EXISTS $DB" -c "CREATE DATABASE $DB" 2>&1 | tail -1
redis-server --port $REDISPORT --bind 127.0.0.1 --save '' --appendonly no --daemonize yes --pidfile $OUT/redis.pid --logfile $OUT/redis.log
setsid nohup /tmp/lit11195-qa-venv/bin/python -I /tmp/lit11195-qa-sink.py $SINKPORT $OUT/sink.jsonl > $OUT/sink.log 2>&1 < /dev/null &
echo $! > $OUT/sink.pid
[ -d /tmp/lit11195-qa-ui/out ] && cp -a /tmp/lit11195-qa-ui/out $OUT/ui
cp /tmp/lit11195-qa-custom_cb.py $OUT/custom_cb.py; cp /tmp/lit11195-qa-v2cb.py $OUT/v2cb.py
EXTRA=""
[ "$MODE" = redact ] && EXTRA="  no_log_mode: redact"
[ "$VARIANT" = raw ] && EXTRA="$EXTRA
  log_raw_request_response: true"
case $VARIANT in v2) CALLBACKS='["prometheus", "generic_api", "custom_cb.handler", "v2cb.handler"]';; *) CALLBACKS='["prometheus", "generic_api", "otel", "custom_cb.handler"]';; esac
cat > $OUT/config.yaml <<YAML
model_list:
  - model_name: gpt-mini
    litellm_params: {model: openai/gpt-5.4-mini, api_key: os.environ/OPENAI_API_KEY}
  - model_name: gpt-mini-chat
    litellm_params: {model: custom_openai/gpt-5.4-mini, api_base: "https://api.openai.com/v1", api_key: os.environ/OPENAI_API_KEY}
  - model_name: gpt-bad
    litellm_params: {model: openai/gpt-5.4-mini, api_key: os.environ/OPENAI_API_KEY, temperature: 99}
  - model_name: omni-mod
    litellm_params: {model: openai/omni-moderation-latest, api_key: os.environ/OPENAI_API_KEY}
  - model_name: img
    litellm_params: {model: openai/gpt-image-2, api_key: os.environ/OPENAI_API_KEY}
litellm_settings:
  callbacks: $CALLBACKS
  DEFAULT_FLUSH_INTERVAL_SECONDS: 1
  cache: true
  cache_params: {type: redis, host: 127.0.0.1, port: $REDISPORT}
$EXTRA
general_settings:
  master_key: <redacted>
  store_prompts_in_spend_logs: true
  proxy_batch_write_at: 2
YAML
echo "--- config.yaml"; cat $OUT/config.yaml
env -u LITELLM_OTEL_V2 -u TIMEOUT_WORKER_HEALTHCHECK QA_CB_FILE=$OUT/custom_cb.jsonl QA_V2_FILE=$OUT/v2cb.jsonl DATABASE_URL=postgresql://lt:fakepw@127.0.0.1:21195/$DB \
  LITELLM_UI_PATH=$OUT/ui PROMETHEUS_MULTIPROC_DIR=$OUT/prom \
  GENERIC_LOGGER_ENDPOINT=http://127.0.0.1:$SINKPORT OTEL_EXPORTER=otlp_http OTEL_ENDPOINT=http://127.0.0.1:21197 OTEL_SERVICE_NAME=lit11195-qa-$LABEL \
  setsid nohup .venv/bin/litellm --config $OUT/config.yaml --port $PORT --num_workers 2 > $OUT/proxy.log 2>&1 < /dev/null &
echo $! > $OUT/proxy.pid
echo "$ litellm --config $OUT/config.yaml --port $PORT --num_workers 2"
