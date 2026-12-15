#!/bin/bash
# usage (inside a synced tree on the VM): qa.sh <side> <label:port:mode:redisport>...   modes: listed | unset | envvar | chaos
set -u
RIG=$HOME/rig-lit11970/qa276; TREE=$PWD; OUT=$RIG/out; mkdir -p $OUT
SIDE=$1; shift
JAPI=http://127.0.0.1:15796; OTLP=http://127.0.0.1:15797
echo "tree=$TREE side=$SIDE"
probe() { .venv/bin/python -c 'import litellm, dotenv, litellm.rust_bridge._rust'; }
probe 2>/dev/null || { rm -f litellm/rust_bridge/_rust*.so; cp $HOME/rig-lit11970/_rust.abi3.so litellm/rust_bridge/; probe; } || { echo "PRELUDE FAILED"; exit 1; }
echo "python=$(.venv/bin/python -V 2>&1) litellm=$(.venv/bin/python -c 'import litellm; print(litellm.__file__)')"
grep -c "server_span_metadata_keys" litellm/integrations/otel/model/config.py | sed 's/^/fix-marker-count=/'
grep -c "REQUEST_AUTH.get() is not None" litellm/integrations/otel/logger.py | sed 's/^/auth-gate-count=/'
PATH=$TREE/.venv/bin:$PATH .venv/bin/prisma generate --schema litellm/proxy/schema.prisma > $OUT/$SIDE-prisma.log 2>&1 || { echo "PRISMA FAILED"; tail -20 $OUT/$SIDE-prisma.log; exit 1; }
for LEG in "$@"; do
  IFS=: read -r LABEL PORT MODE RPORT <<< "$LEG"
  echo "=== leg $LABEL port=$PORT mode=$MODE redis=$RPORT $(date -u +%T)"
  cd $TREE
  DB=qa276_$(echo $LABEL | tr -c 'a-z0-9\n' '_')
  docker exec lit11970-qa-pg psql -U lt -d postgres -c "DROP DATABASE IF EXISTS $DB WITH (FORCE)" -c "CREATE DATABASE $DB" >/dev/null
  docker exec lit11970-qa-redis-$SIDE redis-cli FLUSHALL >/dev/null
  rm -rf $RIG/run-$LABEL; mkdir -p $RIG/run-$LABEL; cd $RIG/run-$LABEL; cp $RIG/live_gr.py .
  KEYS='["spend_logs_metadata.caller_tag", "spend_logs_metadata.gr_decision", "spend_logs_metadata.gr_detail.rule", "spend_logs_metadata.post_decision", "spend_logs_metadata.team_tag", "spend_logs_metadata.key_tag", "spend_logs_metadata.caller_detail.rule"]'
  ENDPOINT=$OTLP; [ "$MODE" = chaos ] && ENDPOINT=http://127.0.0.1:9
  LIST=""; { [ "$MODE" = listed ] || [ "$MODE" = chaos ]; } && LIST="    server_span_metadata_keys: $KEYS"
  cat > cfg.yaml <<YAML
model_list:
  - model_name: gpt-real
    litellm_params: {model: openai/gpt-4o-mini, api_key: os.environ/OPENAI_API_KEY}
  - model_name: msg-gemini
    litellm_params: {model: gemini/gemini-3.8-flash, api_key: os.environ/GEMINI_API_KEY}
  - model_name: msg-gpt
    litellm_params: {model: openai/gpt-5.4-mini, api_key: os.environ/OPENAI_API_KEY}
  - model_name: embed-real
    litellm_params: {model: openai/text-embedding-3-small, api_key: os.environ/OPENAI_API_KEY}
  - model_name: gpt-broken
    litellm_params: {model: openai/gpt-4o-mini, api_key: <any invalid key>}
  - model_name: gpt-broken-fb
    litellm_params: {model: openai/gpt-4o-mini, api_key: <any invalid key>}
litellm_settings:
  callbacks: ["otel"]
  num_retries: 0
  cache: false
  fallbacks: [{"gpt-broken-fb": ["gpt-real"]}]
router_settings:
  redis_host: 127.0.0.1
  redis_port: $RPORT
  disable_cooldowns: true
general_settings:
  master_key: os.environ/LITELLM_MASTER_KEY
callback_settings:
  otel:
    exporter: otlp_http
    endpoint: $ENDPOINT
$LIST
guardrails:
  - guardrail_name: decision-guardrail
    litellm_params: {guardrail: live_gr.DecisionGuardrail, mode: pre_call, default_on: true}
  - guardrail_name: post-call-decision-guardrail
    litellm_params: {guardrail: live_gr.PostCallDecisionGuardrail, mode: post_call}
YAML
  cp cfg.yaml $OUT/$LABEL.cfg.yaml
  export LITELLM_MASTER_KEY=sk-qa276-$(openssl rand -hex 12)
  export DATABASE_URL=postgresql://lt:qapw@127.0.0.1:15800/$DB LITELLM_OTEL_V2=true OTEL_SERVICE_NAME=qa-$LABEL
  unset LITELLM_OTEL_SERVER_SPAN_METADATA_KEYS
  [ "$MODE" = envvar ] && export LITELLM_OTEL_SERVER_SPAN_METADATA_KEYS=" spend_logs_metadata.caller_tag , caller_tag,requester_metadata.x,spend_logs_metadata,spend_logs_metadata.gr_detail,,spend_logs_metadata.gr_decision"
  setsid $TREE/.venv/bin/litellm --config cfg.yaml --port $PORT --num_workers 2 > $OUT/$LABEL.proxy.log 2>&1 &
  PROXY=$!
  for i in $(seq 1 200); do curl -sf -o /dev/null http://127.0.0.1:$PORT/health/readiness && break; sleep 2; done
  if curl -sf -o /dev/null http://127.0.0.1:$PORT/health/readiness; then
    echo "proxy ready pid=$PROXY procs=$(pgrep -g $PROXY | wc -l) env-list-set=$(tr '\0' '\n' < /proc/$PROXY/environ | grep -c '^LITELLM_OTEL_SERVER_SPAN_METADATA_KEYS=')"
    if [ "$MODE" != chaos ]; then
      bash $RIG/headline.sh $PORT $JAPI > $OUT/$LABEL.headline.log 2>&1
      bash $RIG/fixcases.sh $PORT $JAPI > $OUT/$LABEL.fixcases.log 2>&1
    fi
    timeout 1800 $TREE/.venv/bin/python $RIG/qa_drive.py http://127.0.0.1:$PORT $JAPI qa-$LABEL $MODE $SIDE > $OUT/$LABEL.json 2> $OUT/$LABEL.drive.log
    echo "drive exit=$?"; grep -E "^(burst|chaos burst|spend-log)" $OUT/$LABEL.drive.log | head -20; grep -c "BURST MISMATCH" $OUT/$LABEL.drive.log | sed 's/^/burst-mismatch-lines=/'
    grep -c "Traceback" $OUT/$LABEL.proxy.log | sed 's/^/proxy-log tracebacks=/'
  else echo "PROXY NOT READY"; tail -40 $OUT/$LABEL.proxy.log; fi
  kill -TERM -$PROXY 2>/dev/null; sleep 5; kill -KILL -$PROXY 2>/dev/null
  docker exec lit11970-qa-pg psql -U lt -d postgres -c "DROP DATABASE IF EXISTS $DB WITH (FORCE)" >/dev/null
done
echo "=== done $(date -u +%T)"
