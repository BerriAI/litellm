#!/usr/bin/env bash
# extras.sh LEG PORT LABEL -- SDK clients, WebSockets, litellm_metadata on Responses, hostile caller values
set -u
LEG=$1 PORT=$2 LABEL=${3:-set}
R=~/rig-qa93b
J=$([ "$LEG" = base ] && echo 24611 || echo 24621)
P=http://127.0.0.1:$PORT
export LITELLM_MASTER_KEY=$(cat $R/mk)
OUT=$R/out-$LEG-$LABEL; mkdir -p $OUT
PY=/tmp/qa93b-venv/bin/python
run() { printf '$ %s\n' "$1"; eval "$1"; }
newtrace() { TRACE=$(openssl rand -hex 16); TP="00-$TRACE-$(openssl rand -hex 8)-01"; }
F='[.data[0].spans[] | {name: .operationName, server: any(.tags[]; .key=="span.kind" and .value=="server"), values: ([.tags[] | select(.key|startswith("litellm.metadata.spend_logs_metadata.")) | {(.key|ltrimstr("litellm.metadata.spend_logs_metadata.")): .value}] | add)}] | {server: [.[] | select(.server) | {name, values}], other_spans_with_values: ([.[] | select((.server|not) and .values != null)] | length), span_count: length}'
span() {
  for i in $(seq 1 40); do
    n=$(curl -s http://127.0.0.1:$J/api/traces/$TRACE | jq '[.data[0].spans[]? | select(any(.tags[]; .key=="span.kind" and .value=="server"))] | length' 2>/dev/null)
    [ "${n:-0}" -ge 1 ] && break; sleep 1
  done
  sleep 2
  run "curl -s http://127.0.0.1:$J/api/traces/$TRACE | jq -c \"\$F\""
  curl -s http://127.0.0.1:$J/api/traces/$TRACE > $OUT/trace-$CASE.json
}
VK=$(curl -s $P/key/generate -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H 'content-type: application/json' -d '{"metadata": {"spend_logs_metadata": {"key_tag": "from-key"}}}' | jq -r .key); export VK
T=$(openssl rand -hex 3)
hd() { echo; echo "== $1 [$LEG $LABEL] trace=$TRACE"; }

CASE=e01_sdk_sync; newtrace; hd "E1 OpenAI Python SDK, sync client, extra_body metadata"
run "$PY $R/sdk_call.py sync $P/v1 \"\$VK\" $TP sdk-$T-1"; span
CASE=e02_sdk_async_stream; newtrace; hd "E2 OpenAI Python SDK, async client, stream"
run "$PY $R/sdk_call.py async $P/v1 \"\$VK\" $TP sdk-$T-2"; span
CASE=e03_responses_litellm_metadata; newtrace; hd "E3 /v1/responses with litellm_metadata in the body"
run "curl -sS $P/v1/responses -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -o $OUT/$CASE.body -w 'HTTP %{http_code}\n' -d '{\"model\": \"gpt-real\", \"input\": \"say ok\", \"max_output_tokens\": 16, \"litellm_metadata\": {\"spend_logs_metadata\": {\"cost_center\": \"cc-$T-e3\"}}}'"
jq -c '{object, status}' $OUT/$CASE.body; span
CASE=e04_realtime_ws; newtrace; hd "E4 /v1/realtime WebSocket to real gpt-realtime-mini, values in the handshake header"
run "$PY $R/ws_call.py realtime ws://127.0.0.1:$PORT/v1/realtime?model=rt-real \"\$VK\" $TP '{\"cost_center\": \"cc-$T-e4\"}'"; span
CASE=e05_responses_ws; newtrace; hd "E5 Responses API WebSocket mode, values in the handshake header"
run "$PY $R/ws_call.py responses ws://127.0.0.1:$PORT/v1/responses?model=gpt-real \"\$VK\" $TP '{\"cost_center\": \"cc-$T-e5\"}'"; span
CASE=e06_header_not_json; newtrace; hd "E6 hostile: x-litellm-spend-logs-metadata is not JSON"
run "curl -sS $P/v1/chat/completions -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -H 'x-litellm-spend-logs-metadata: {not json' -o /dev/null -w 'HTTP %{http_code}\n' -d '{\"model\": \"gpt-real\", \"max_tokens\": 3, \"messages\": [{\"role\": \"user\", \"content\": \"ok\"}]}'"; span
CASE=e07_header_list; newtrace; hd "E7 hostile: header is a JSON list"
run "curl -sS $P/v1/chat/completions -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -H 'x-litellm-spend-logs-metadata: [1, 2]' -o /dev/null -w 'HTTP %{http_code}\n' -d '{\"model\": \"gpt-real\", \"max_tokens\": 3, \"messages\": [{\"role\": \"user\", \"content\": \"ok\"}]}'"; span
CASE=e08_body_slm_string; newtrace; hd "E8 hostile: body spend_logs_metadata is a string"
run "curl -sS $P/v1/chat/completions -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -o /dev/null -w 'HTTP %{http_code}\n' -d '{\"model\": \"gpt-real\", \"max_tokens\": 3, \"messages\": [{\"role\": \"user\", \"content\": \"ok\"}], \"metadata\": {\"spend_logs_metadata\": \"abc\"}}'"; span
CASE=e09_values_types; newtrace; hd "E9 listed values that are a boolean, an object, a list, an empty string"
run "curl -sS $P/v1/chat/completions -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -o /dev/null -w 'HTTP %{http_code}\n' -d '{\"model\": \"gpt-real\", \"max_tokens\": 3, \"messages\": [{\"role\": \"user\", \"content\": \"ok\"}], \"metadata\": {\"spend_logs_metadata\": {\"cost_center\": true, \"count\": [1, 2], \"post_decision\": {\"a\": 1}, \"stream_decision\": \"\"}}}'"; span
BIG=$(printf '9%.0s' $(seq 1 5000))
CASE=e10_big_int_body; newtrace; hd "E10 hostile: a 5000-digit integer under a listed key, in the body"
run "curl -sS $P/v1/chat/completions -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -o $OUT/$CASE.body -w 'HTTP %{http_code}\n' -d '{\"model\": \"gpt-real\", \"max_tokens\": 3, \"messages\": [{\"role\": \"user\", \"content\": \"ok\"}], \"metadata\": {\"spend_logs_metadata\": {\"cost_center\": \"cc-$T-e10\", \"count\": '\$BIG'}}}'"; head -c 300 $OUT/$CASE.body; echo; span
CASE=e11_big_int_header; newtrace; hd "E11 hostile: a 5000-digit integer under a listed key, in the header"
run "curl -sS $P/v1/chat/completions -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -H 'x-litellm-spend-logs-metadata: {\"cost_center\": \"cc-$T-e11\", \"count\": '\$BIG'}' -o $OUT/$CASE.body -w 'HTTP %{http_code}\n' -d '{\"model\": \"gpt-real\", \"max_tokens\": 3, \"messages\": [{\"role\": \"user\", \"content\": \"ok\"}]}'"; head -c 300 $OUT/$CASE.body; echo; span
CASE=e12_big_int_passthrough; newtrace; hd "E12 hostile: a 5000-digit integer in the header on /openai pass-through"
run "curl -sS $P/openai/v1/chat/completions -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -H 'x-litellm-spend-logs-metadata: {\"cost_center\": \"cc-$T-e12\", \"count\": '\$BIG'}' -o $OUT/$CASE.body -w 'HTTP %{http_code}\n' -d '{\"model\": \"gpt-4o-mini\", \"max_tokens\": 3, \"messages\": [{\"role\": \"user\", \"content\": \"ok\"}]}'"; head -c 300 $OUT/$CASE.body; echo; span
