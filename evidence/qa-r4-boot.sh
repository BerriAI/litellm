#!/bin/bash
# usage: boot.sh <label> <port> <redact|unset> <main|v2>
# Run from the synced tree root on the VM through cvm run. Boots one QA proxy with 2 workers, its own Postgres database
# and Redis cache, and leaves it running detached.
#   main: callbacks prometheus, generic_api (local sink), otel (default logger, to Jaeger), and the admin's custom_cb
#   v2:   callbacks prometheus, generic_api, custom_cb, and the admin's CustomLoggerV2 with honors_no_log=True
set -u
LABEL=$1; PORT=$2; MODE=$3; VARIANT=$4; SINKPORT=$((PORT+10)); REDISPORT=$((PORT+5))
OUT=/tmp/lit11195-qa-$LABEL; rm -rf $OUT; mkdir -p $OUT/prom
[ -f ~/rig-lit11195/_rust.abi3.so ] && cp ~/rig-lit11195/_rust.abi3.so litellm/rust_bridge/_rust.abi3.so
.venv/bin/python -c 'import litellm.rust_bridge._rust, litellm, inspect, litellm.proxy.litellm_pre_call_utils as m; print("imports ok", litellm.__file__, "has_pr_code", "is_redacted_no_log_call" in inspect.getsource(m))' || exit 1
.venv/bin/python -c 'import inspect, litellm.litellm_core_utils.redact_messages as r; print("has_r4_callback_redaction", hasattr(r, "_no_log_request_redactions"))'
for p in $PORT $SINKPORT $REDISPORT; do ss -tln | grep -q ":$p " && { echo "PORT $p IN USE"; exit 1; }; done
.venv/bin/prisma generate --schema litellm/proxy/schema.prisma > $OUT/prisma.log 2>&1; echo "prisma exit=$?"
DB=qa_${LABEL//-/_}
docker exec lit11195-pg psql -U lt -d postgres -c "DROP DATABASE IF EXISTS $DB" -c "CREATE DATABASE $DB" 2>&1 | tail -1
redis-server --port $REDISPORT --bind 127.0.0.1 --save '' --appendonly no --daemonize yes --pidfile $OUT/redis.pid --logfile $OUT/redis.log
setsid nohup /tmp/lit11195-qa-venv/bin/python /tmp/lit11195-qa-sink.py $SINKPORT $OUT/sink.jsonl > $OUT/sink.log 2>&1 < /dev/null &
echo $! > $OUT/sink.pid
[ -d /tmp/lit11195-qa-ui/out ] && cp -a /tmp/lit11195-qa-ui/out $OUT/ui
cp /tmp/lit11195-qa-custom_cb.py $OUT/custom_cb.py; cp /tmp/lit11195-qa-v2cb.py $OUT/v2cb.py
case $MODE in redact) EXTRA="  no_log_mode: redact";; *) EXTRA="";; esac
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
  master_key: sk-<rig master key>
  store_prompts_in_spend_logs: true
  proxy_batch_write_at: 2
YAML
echo "--- config.yaml"; cat $OUT/config.yaml
env -u LITELLM_OTEL_V2 QA_CB_FILE=$OUT/custom_cb.jsonl QA_V2_FILE=$OUT/v2cb.jsonl DATABASE_URL=postgresql://lt:fakepw@127.0.0.1:21195/$DB \
  LITELLM_UI_PATH=$OUT/ui PROMETHEUS_MULTIPROC_DIR=$OUT/prom \
  GENERIC_LOGGER_ENDPOINT=http://127.0.0.1:$SINKPORT OTEL_EXPORTER=otlp_http OTEL_ENDPOINT=http://127.0.0.1:21197 OTEL_SERVICE_NAME=lit11195-qa-$LABEL \
  setsid nohup .venv/bin/litellm --config $OUT/config.yaml --port $PORT --num_workers 2 > $OUT/proxy.log 2>&1 < /dev/null &
echo $! > $OUT/proxy.pid
echo "$ litellm --config $OUT/config.yaml --port $PORT --num_workers 2"
for i in $(seq 1 150); do kill -0 $(cat $OUT/proxy.pid) 2>/dev/null || break; curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$PORT/health/readiness | grep -q 200 && break; sleep 4; done
curl -s http://127.0.0.1:$PORT/health/readiness | cut -c1-300; echo
curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:$PORT/health/readiness | grep -q 200 || { echo "PROXY NOT READY"; tail -20 $OUT/proxy.log | cut -c1-300; exit 1; }
echo "proxy pid $(cat $OUT/proxy.pid) sink pid $(cat $OUT/sink.pid) redis pid $(cat $OUT/redis.pid)"
ps -o pid,args --ppid $(cat $OUT/proxy.pid) | head -5
grep -c TIMEOUT_WORKER_HEALTHCHECK /proc/$(cat $OUT/proxy.pid)/environ
curl -s -o /dev/null -w "ui %{http_code}\n" http://127.0.0.1:$PORT/ui/
