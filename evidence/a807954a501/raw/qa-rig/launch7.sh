#!/bin/bash
# launch7.sh <leg> <vm tree> <proxy port> <flag value|UNSET|CONFIG>   (runs on the VM)
# Ports: proxy P, recorder P+1, MCP extra_headers upstream P+2. Postgres 16580, Jaeger OTLP 16581.
# CONFIG: OTEL_IGNORE_CONTEXT_PROPAGATION unset in the environment and "true" only in config.yaml environment_variables.
# Needs QA_MASTER, OPENAI_API_KEY and LITELLM_LICENSE in the environment (never written to disk here).
set -u
LEG=$1; TREE=$2; PORT=$3; FLAG=$4
REC=$((PORT + 1)); MCPX=$((PORT + 2))
RIG=$HOME/rigs/lit11969-qa7
T_EQ="00-5eb9c0de5eb9c0de5eb9c0de5eb9c0de-00f067aa0ba902b7-01"
S_EQ="vendor=caller"
B_EQ="route.eq=qa-equal-baggage"
T_D="00-d1ffd1ffd1ffd1ffd1ffd1ffd1ffd1ff-d1ffd1ffd1ffd1ff-01"
S_D="route=cfg"
B_D="route.cfg=qa-route-baggage"
D=$RIG/legs/$LEG
mkdir -p "$D"
cd "$D" || exit 1
: > pids
"$RIG/rvenv/bin/python" -I "$RIG/recorder.py" "$REC" "$D/upstream.jsonl" > recorder.log 2>&1 &
echo "recorder $!" >> pids
"$RIG/rvenv/bin/python" -I "$RIG/mcp_upstream.py" "$MCPX" "$D/mcp_xh.jsonl" > mcp_xh.log 2>&1 &
echo "mcpxh $!" >> pids
DB=qa7_${LEG//-/_}
AUTH='        Authorization: "Bearer os.environ/OPENAI_API_KEY"'
TGT="http://127.0.0.1:$REC/o/v1/chat/completions"
cat > config.yaml <<EOF
$( [ "$FLAG" = CONFIG ] && printf 'environment_variables:\n  OTEL_IGNORE_CONTEXT_PROPAGATION: "true"\n' )
model_list:
  - model_name: live-nano
    litellm_params:
      model: openai/gpt-5.4-nano
      api_key: os.environ/OPENAI_API_KEY
      api_base: http://127.0.0.1:$REC/o/v1
litellm_settings:
  callbacks: ["otel"]
general_settings:
  master_key: os.environ/LITELLM_MASTER_KEY
  pass_through_endpoints:
    - path: /relay/forward
      target: $TGT
      headers:
$AUTH
      forward_headers: true
      auth: true
    - path: /relay/plain
      target: $TGT
      headers:
$AUTH
      auth: true
    - path: /relay/preserve
      target: $TGT
      headers:
$AUTH
      forward_headers: true
      preserve_trace_context: true
      auth: true
    - path: /relay/eq
      target: $TGT
      headers:
$AUTH
        traceparent: "$T_EQ"
        tracestate: "$S_EQ"
        baggage: "$B_EQ"
      forward_headers: true
      auth: true
    - path: /relay/eq-plain
      target: $TGT
      headers:
$AUTH
        traceparent: "$T_EQ"
        tracestate: "$S_EQ"
        baggage: "$B_EQ"
      forward_headers: false
      auth: true
    - path: /relay/difftp
      target: $TGT
      headers:
$AUTH
        traceparent: "$T_D"
        tracestate: "$S_D"
        baggage: "$B_D"
      forward_headers: true
      auth: true
    - path: /relay/difftp-plain
      target: $TGT
      headers:
$AUTH
        traceparent: "$T_D"
        tracestate: "$S_D"
        baggage: "$B_D"
      forward_headers: false
      auth: true
    - path: /relay/difftp-nots
      target: $TGT
      headers:
$AUTH
        traceparent: "$T_D"
      forward_headers: true
      auth: true
mcp_servers:
  qa_math_xh:
    url: http://127.0.0.1:$MCPX/mcp
    transport: http
    extra_headers: ["traceparent", "baggage"]
EOF
export LITELLM_MASTER_KEY="$QA_MASTER"
export DATABASE_URL="postgresql://qa:${QA_PG_PASSWORD}@127.0.0.1:16580/$DB"
export OPENAI_API_BASE="http://127.0.0.1:$REC/o/"
export OTEL_EXPORTER=otlp_http OTEL_ENDPOINT="http://127.0.0.1:16581" OTEL_SERVICE_NAME="qa7-$LEG"
export LITELLM_OTEL_V2=true
export ANTHROPIC_API_BASE="http://127.0.0.1:$REC/a" ANTHROPIC_API_KEY="${QA_ANTHROPIC_PLACEHOLDER}"
if [ "$FLAG" = UNSET ] || [ "$FLAG" = CONFIG ]; then unset OTEL_IGNORE_CONTEXT_PROPAGATION; else export OTEL_IGNORE_CONTEXT_PROPAGATION="$FLAG"; fi
unset LITELLM_UI_PATH TIMEOUT_WORKER_HEALTHCHECK
export PATH="$TREE/.venv/bin:$PATH"
"$TREE/.venv/bin/litellm" --config config.yaml --port "$PORT" --num_workers 2 > proxy.log 2>&1 &
echo "proxy $!" >> pids
echo "launched $LEG on $PORT from $TREE flag=$FLAG db=$DB"
