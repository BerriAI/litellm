#!/bin/bash
# usage: boot.sh <label> <port> <redact|unset> <main|v2|raw|extra> <base|head>
# Mac copy: run from the tree root (head or base worktree); imports come from that tree through PYTHONPATH and the
# shared Mac venv $VENV. LEG extranl is the extra variant with general_settings.use_spend_logs_ledger: false.
# Run from the tree root. Boots one QA proxy with 2 workers, its own Postgres database
# and Redis cache, and leaves it running detached. Redis is on port+1, the generic_api sink on port+2.
#   main: callbacks prometheus, generic_api (local sink), otel (default logger, to Jaeger), and the admin's custom_cb
#   v2:   callbacks prometheus, generic_api, custom_cb, and the admin's CustomLoggerV2 with honors_no_log=True
#   raw:  same callbacks as main, plus litellm_settings.log_raw_request_response: true
#   extra: same callbacks as main, plus ScaleDown summarize and compress and Mistral OCR models served by the scripted
#          upstream fake_upstream.py on port+3 (no real ScaleDown or Mistral keys are available)
set -u
LABEL=$1; PORT=$2; MODE=$3; VARIANT=$4; LEG=$5; LEDGER_OFF=0; [ "$VARIANT" = extranl ] && { VARIANT=extra; LEDGER_OFF=1; }
VENV=$HOME/venvs/lit11195-mac; export PYTHONPATH=$PWD:$PWD/litellm/enterprise:$PWD/litellm/proxy-extras; REDISPORT=$((PORT+1)); SINKPORT=$((PORT+2))
OUT=$HOME/rigs/lit11195/qa/r7/mac/q-$LABEL; rm -rf $OUT; mkdir -p $OUT/prom
echo "=== boot $LABEL port $PORT mode $MODE variant $VARIANT leg $LEG $(date -u +%T)"
$VENV/bin/python -c '
import inspect, sys, litellm, litellm.proxy.utils as u, litellm.proxy.proxy_server as ps, litellm.litellm_core_utils.redact_messages as rm
has_pr = hasattr(litellm, "no_log_mode")
has_r5 = "is_redacted_no_log_call" in inspect.getsource(u) and hasattr(ps, "_NO_LOG_MODE")
has_r7 = hasattr(rm, "_redact_hidden_params_content")
has_r8 = hasattr(rm, "_redact_raw_provider_payloads_in_hidden_params") and getattr(rm, "_REQUEST_BODY_FIELDS_REDACTED_FOR_NO_LOG", None) == ("document", "contents", "systemInstruction", "system_instruction") and hasattr(rm, "litellm_params_with_redacted_request_body")
print("tree", litellm.__file__, "has_pr_code", has_pr, "has_round5_code", has_r5, "has_42328b3db15_code", has_r7, "has_3715f97a819_code", has_r8)
sys.exit(0 if (has_pr and has_r5 and has_r7 and has_r8) == (sys.argv[1] == "head") and has_pr == has_r5 == has_r7 == has_r8 else 3)' $LEG || { echo "TREE DOES NOT MATCH LEG $LEG"; exit 1; }
UPPORT=$((PORT+3)); PORTS="$PORT $SINKPORT $REDISPORT"; [ "$VARIANT" = extra ] && PORTS="$PORTS $UPPORT"
for p in $PORTS; do lsof -nP -iTCP:$p -sTCP:LISTEN > /dev/null && { echo "PORT $p IN USE"; exit 1; }; done
DB=qa8_${LABEL//-/_}
docker exec lit11195-qa8-pg psql -U lt -d postgres -c "DROP DATABASE IF EXISTS $DB" -c "CREATE DATABASE $DB" 2>&1 | tail -1
redis-server --port $REDISPORT --bind 127.0.0.1 --save '' --appendonly no --daemonize yes --pidfile $OUT/redis.pid --logfile $OUT/redis.log
$HOME/rigs/lit11195/qa/r7/mac/q-setsid nohup $HOME/rigs/lit11195/qa/r7/mac/q-venv/bin/python -I $HOME/rigs/lit11195/qa/r7/mac/q-sink.py $SINKPORT $OUT/sink.jsonl > $OUT/sink.log 2>&1 < /dev/null &
echo $! > $OUT/sink.pid
if [ "$VARIANT" = extra ]; then
  $HOME/rigs/lit11195/qa/r7/mac/q-setsid nohup $HOME/rigs/lit11195/qa/r7/mac/q-venv/bin/python -I $HOME/rigs/lit11195/qa/r7/mac/q-fake_upstream.py $UPPORT $OUT > $OUT/upstream.log 2>&1 < /dev/null &
  echo $! > $OUT/upstream.pid
fi
[ -d $HOME/rigs/lit11195/qa/r7/mac/ui-out ] && cp -a $HOME/rigs/lit11195/qa/r7/mac/ui-out $OUT/ui
cp $HOME/rigs/lit11195/qa/r7/mac/q-custom_cb.py $OUT/custom_cb.py; cp $HOME/rigs/lit11195/qa/r7/mac/q-v2cb.py $OUT/v2cb.py
EXTRA=""
[ "$MODE" = redact ] && EXTRA="  no_log_mode: redact"
[ "$VARIANT" = raw ] && EXTRA="$EXTRA
  log_raw_request_response: true"
MODELS_EXTRA=""
[ "$VARIANT" = extra ] && MODELS_EXTRA="  - model_name: sd-sum
    litellm_params: {model: scaledown/summarize, api_base: http://127.0.0.1:$UPPORT, api_key: <redacted>
  - model_name: sd-comp
    litellm_params: {model: scaledown/compress, api_base: http://127.0.0.1:$UPPORT, api_key: <redacted>
  - model_name: ocr
    litellm_params: {model: mistral/mistral-ocr-latest, api_base: http://127.0.0.1:$UPPORT, api_key: <redacted>
  - model_name: gem-flash
    litellm_params: {model: gemini/gemini-2.5-flash-lite, api_key: os.environ/GEMINI_API_KEY}
  - model_name: gem-badkey-nolog
    litellm_params: {model: gemini/gemini-2.5-flash-lite, api_key: <redacted>
  - model_name: gem-badkey-plain
    litellm_params: {model: gemini/gemini-2.5-flash-lite, api_key: <redacted>
  - model_name: gem-badkey-header
    litellm_params: {model: gemini/gemini-2.5-flash-lite, api_key: <redacted>"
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
  - model_name: gpt-tc
    litellm_params: {model: text-completion-openai/gpt-4o-mini, api_key: os.environ/OPENAI_API_KEY}
$MODELS_EXTRA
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
$([ $LEDGER_OFF = 1 ] && echo '  use_spend_logs_ledger: false')
YAML
echo "--- config.yaml"; cat $OUT/config.yaml
env -u LITELLM_OTEL_V2 -u TIMEOUT_WORKER_HEALTHCHECK QA_CB_FILE=$OUT/custom_cb.jsonl QA_HOOK_FILE=$OUT/hook_cb.jsonl QA_V2_FILE=$OUT/v2cb.jsonl DATABASE_URL=postgresql://lt:fakepw@127.0.0.1:21690/$DB \
  LITELLM_UI_PATH=$OUT/ui PROMETHEUS_MULTIPROC_DIR=$OUT/prom \
  GENERIC_LOGGER_ENDPOINT=http://127.0.0.1:$SINKPORT OTEL_EXPORTER=otlp_http OTEL_ENDPOINT=http://127.0.0.1:21697 OTEL_SERVICE_NAME=lit11195-qa-$LABEL \
  $HOME/rigs/lit11195/qa/r7/mac/q-setsid nohup $VENV/bin/litellm --config $OUT/config.yaml --port $PORT --num_workers 2 > $OUT/proxy.log 2>&1 < /dev/null &
echo $! > $OUT/proxy.pid
echo "$ litellm --config $OUT/config.yaml --port $PORT --num_workers 2"
