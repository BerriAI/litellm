#!/bin/bash
# launch10.sh <leg> <vm tree> <proxy port> <flag value|UNSET|CONFIG> <phase main|ft>   (runs on the VM, inside run10.sh)
# Ports: proxy P, Mixpanel OTLP sink P+1, recording HTTPS proxy (mitmdump + wire_addon.py) P+2. Postgres 17580, Jaeger
# OTLP 17581. CONFIG: OTEL_IGNORE_CONTEXT_PROPAGATION unset in the environment and "true" only in config.yaml
# environment_variables. Phase ft adds litellm_settings.forward_traceparent_to_llm_provider: true. The second deployment,
# named with the Bedrock model ID, lets /bedrock/model/<model id>/converse take the router-model pass-through (a model ID
# that is not a deployment is refused with 400 "Invalid model name passed" on both trees).
# The proxy reaches Bedrock through the recording proxy (HTTPS_PROXY), trusting the rig's mitm CA via SSL_CERT_FILE.
# Needs QA_MASTER, QA_PG_PASSWORD and the AWS session (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_SESSION_TOKEN,
# AWS_REGION_NAME) in the environment, from cvm's env file; nothing here writes them to disk. Processes stay in the
# caller's process group, so they end with the cvm run.
set -u
LEG=$1; TREE=$2; PORT=$3; FLAG=$4; PHASE=$5
MIX=$((PORT + 1)); MITM=$((PORT + 2))
RIG=$HOME/rigs/lit11969-qa10
D=$RIG/legs/$PHASE/$LEG
mkdir -p "$D"
cd "$D" || exit 1
: > pids
"$RIG/rvenv/bin/python" -I "$RIG/mix_recorder.py" "$MIX" "$D/mixpanel.jsonl" > mix.log 2>&1 < /dev/null &
echo "mixpanel $!" >> pids
QA_WIRE_LOG="$D/wire.jsonl" "$RIG/mvenv/bin/mitmdump" --listen-host 127.0.0.1 -p "$MITM" --set confdir="$RIG/mitm" \
  --set termlog_verbosity=warn --set flow_detail=0 -q -s "$RIG/wire_addon.py" > mitm.log 2>&1 < /dev/null &
echo "mitm $!" >> pids
DB=qa10_${LEG//-/_}
cat > config.yaml <<EOF
$( [ "$FLAG" = CONFIG ] && printf 'environment_variables:\n  OTEL_IGNORE_CONTEXT_PROPAGATION: "true"\n' )
model_list:
  - model_name: bedrock-haiku
    litellm_params:
      model: bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0
      aws_region_name: os.environ/AWS_REGION_NAME
  - model_name: us.anthropic.claude-haiku-4-5-20251001-v1:0
    litellm_params:
      model: bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0
      aws_region_name: os.environ/AWS_REGION_NAME
litellm_settings:
  callbacks: ["otel", "mixpanel"]
$( [ "$PHASE" = ft ] && printf '  forward_traceparent_to_llm_provider: true\n' )
general_settings:
  master_key: os.environ/LITELLM_MASTER_KEY
EOF
export LITELLM_MASTER_KEY="${QA_MASTER:?}"
export DATABASE_URL="postgresql://qa:${QA_PG_PASSWORD:?set QA_PG_PASSWORD}@127.0.0.1:17580/$DB"
export OTEL_EXPORTER=otlp_http OTEL_ENDPOINT="http://127.0.0.1:17581" OTEL_SERVICE_NAME="qa10-$LEG"
export LITELLM_OTEL_V2=true LITELLM_LOCAL_MODEL_COST_MAP=True
export MIXPANEL_PROJECT_TOKEN=qa-dummy-mixpanel-token MIXPANEL_ENDPOINT="http://127.0.0.1:$MIX/v1/ai/otel/traces"
export HTTPS_PROXY="http://127.0.0.1:$MITM" https_proxy="http://127.0.0.1:$MITM" NO_PROXY="127.0.0.1,localhost" no_proxy="127.0.0.1,localhost"
export SSL_CERT_FILE="$RIG/ca-bundle.pem" REQUESTS_CA_BUNDLE="$RIG/ca-bundle.pem" AWS_CA_BUNDLE="$RIG/ca-bundle.pem"
unset HTTP_PROXY http_proxy
if [ "$FLAG" = UNSET ] || [ "$FLAG" = CONFIG ]; then unset OTEL_IGNORE_CONTEXT_PROPAGATION; else export OTEL_IGNORE_CONTEXT_PROPAGATION="$FLAG"; fi
unset LITELLM_UI_PATH TIMEOUT_WORKER_HEALTHCHECK
export PATH="$TREE/.venv/bin:$PATH"
"$TREE/.venv/bin/litellm" --config config.yaml --port "$PORT" --num_workers 2 > proxy.log 2>&1 < /dev/null &
echo "proxy $!" >> pids
echo "launched $PHASE/$LEG on $PORT from $(basename "$TREE") flag=$FLAG db=$DB"
