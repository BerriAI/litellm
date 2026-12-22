#!/usr/bin/env bash
# cases.sh LEG PORT LABEL -- the functional cases, run identically on both legs.
# Every line printed with "$ " is the exact string that ran (printf, then eval of the same string).
set -u
LEG=$1 PORT=$2 LABEL=${3:-set}
R=~/rig-qa93c
J=$([ "$LEG" = base ] && echo 24611 || echo 24621)
ML=$([ "$LEG" = base ] && echo 24660 || echo 24670)
P=http://127.0.0.1:$PORT
export LITELLM_MASTER_KEY=$(cat $R/mk)
OUT=$R/out-$LEG-$LABEL; mkdir -p $OUT
run() { printf '$ %s\n' "$1"; eval "$1"; }
newtrace() { TRACE=$(openssl rand -hex 16); TP="00-$TRACE-$(openssl rand -hex 8)-01"; }
# F: the trace's server span (name, HTTP status, listed values), and how many other spans carry a listed value
F='.data[0].spans as $s | ($s | map(select(any(.tags[]; .key=="span.kind" and .value=="server")))) as $srv | (($srv[0].startTime // 0) + ($srv[0].duration // 0)) as $end | {server: [$srv[] | {name: .operationName, status: ([.tags[] | select(.key=="http.status_code" or .key=="http.response.status_code") | .value] | first), values: ([.tags[] | select(.key|startswith("litellm.metadata.spend_logs_metadata.")) | {(.key|ltrimstr("litellm.metadata.spend_logs_metadata.")): .value}] | add)}], guardrail_spans: [$s[] | select(.operationName|startswith("execute_guardrail")) | {name: .operationName, ended_before_server_span: ((.startTime + .duration) <= $end)}], other_spans_with_values: ([$s[] | select((any(.tags[]; .key=="span.kind" and .value=="server")|not) and any(.tags[]; .key|startswith("litellm.metadata.spend_logs_metadata.")))] | length), span_count: ($s|length)}'
export F
span() {
  for i in $(seq 1 40); do
    n=$(curl -s http://127.0.0.1:$J/api/traces/$TRACE | jq '[.data[0].spans[]? | select(any(.tags[]; .key=="span.kind" and .value=="server"))] | length' 2>/dev/null)
    [ "${n:-0}" -ge 1 ] && break; sleep 1
  done
  sleep 2
  run "curl -s http://127.0.0.1:$J/api/traces/$TRACE | jq -c \"\$F\""
  curl -s http://127.0.0.1:$J/api/traces/$TRACE > $OUT/trace-$CASE.json
  echo "$CASE $TRACE" >> $OUT/traces.txt
}
case_hdr() { echo; echo "== $1 [$LEG $LABEL] trace=$TRACE"; }
T=$(openssl rand -hex 3)

echo "== setup: a virtual key whose stored metadata carries spend_logs_metadata.key_tag=from-key"
VK=$(curl -s $P/key/generate -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H 'content-type: application/json' \
  -d '{"metadata": {"spend_logs_metadata": {"key_tag": "from-key"}}, "allowed_passthrough_routes": ["/qa-pt/chat"], "object_permission": {"mcp_servers": ["qa_echo"]}, "key_alias": "qa93c-'$LEG-$LABEL-$RANDOM'"}' | jq -r .key)
export VK; echo "VK minted: ${VK:0:6}... (len ${#VK})"; echo "$VK" > $OUT/vk

if [ -z "${ONLY:-}" ] || [ "${ONLY}" = core ]; then
CASE=c01_chat_user_flow; newtrace; case_hdr "C1 User Flow: chat non-stream, caller_tag in the body plus an unlisted key, a number, an escaped-dot key and a forged literal dotted key"
run "curl -sS $P/v1/chat/completions -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -D $OUT/$CASE.h -o $OUT/$CASE.body -w 'HTTP %{http_code}\n' -d '{\"model\": \"gpt-real\", \"messages\": [{\"role\": \"user\", \"content\": \"hi, reply ok\"}], \"max_tokens\": 5, \"metadata\": {\"spend_logs_metadata\": {\"caller_tag\": \"tag-$T-1\", \"note\": \"not listed\", \"count\": 3, \"dotted.key\": \"lit\", \"gr.rule\": \"forged-literal\"}}}'"
grep -i '^x-litellm-applied-guardrails' $OUT/$CASE.h; jq -c '{id, content: .choices[0].message.content}' $OUT/$CASE.body; jq -r .id $OUT/$CASE.body > $OUT/$CASE.reqid
span; echo "$TRACE" > $OUT/$CASE.trace

CASE=c01b_chat_forged_header; newtrace; case_hdr "C1b chat non-stream, the header forges gr_decision, post_decision and final_decision (like-for-like with C8)"
run "curl -sS $P/v1/chat/completions -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -H 'x-litellm-spend-logs-metadata: {\"caller_tag\": \"tag-$T-1b\", \"gr_decision\": \"forged-gr\", \"post_decision\": \"forged-post\", \"final_decision\": \"forged-final\"}' -o $OUT/$CASE.body -w 'HTTP %{http_code}\n' -d '{\"model\": \"gpt-real\", \"messages\": [{\"role\": \"user\", \"content\": \"say ok\"}], \"max_tokens\": 5}'"
jq -c '{id, content: .choices[0].message.content}' $OUT/$CASE.body
span; echo "$TRACE" > $OUT/$CASE.trace

CASE=c02_chat_blocked; newtrace; case_hdr "C2 User Flow: chat blocked by the pre-call guardrail, caller forges gr_decision in the body"
run "curl -sS $P/v1/chat/completions -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -w '\nHTTP %{http_code}\n' -d '{\"model\": \"gpt-real\", \"messages\": [{\"role\": \"user\", \"content\": \"BLOCKME please\"}], \"max_tokens\": 5, \"metadata\": {\"spend_logs_metadata\": {\"caller_tag\": \"tag-$T-2\", \"gr_decision\": \"forged-allow\"}}}'"
span; echo "$TRACE" > $OUT/$CASE.trace

CASE=c03_bad_key; newtrace; case_hdr "C3 invalid key, values in body and header"
run "curl -sS $P/v1/chat/completions -H 'Authorization: Bearer sk-not-a-real-key' -H 'content-type: application/json' -H 'traceparent: $TP' -H 'x-litellm-spend-logs-metadata: {\"caller_tag\": \"tag-$T-3h\"}' -w '\nHTTP %{http_code}\n' -d '{\"model\": \"gpt-real\", \"messages\": [{\"role\": \"user\", \"content\": \"hi\"}], \"metadata\": {\"spend_logs_metadata\": {\"caller_tag\": \"tag-$T-3\"}}}'"
span; echo "$TRACE" > $OUT/$CASE.trace

CASE=c04_stream; newtrace; case_hdr "C4 chat stream, default guardrails"
run "curl -sS -N $P/v1/chat/completions -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -o $OUT/$CASE.body -w 'HTTP %{http_code}\n' -d '{\"model\": \"gpt-real\", \"stream\": true, \"messages\": [{\"role\": \"user\", \"content\": \"say ok\"}], \"max_tokens\": 5, \"metadata\": {\"spend_logs_metadata\": {\"caller_tag\": \"tag-$T-4\"}}}'"
grep -c '^data: ' $OUT/$CASE.body | sed 's/^/sse data lines: /'; tail -c 40 $OUT/$CASE.body; echo
span

CASE=c05_stream_end_gr; newtrace; case_hdr "C5 chat stream with the stream-end guardrail requested"
run "curl -sS -N $P/v1/chat/completions -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -o $OUT/$CASE.body -w 'HTTP %{http_code}\n' -d '{\"model\": \"gpt-real\", \"stream\": true, \"guardrails\": [\"stream-end-gr\"], \"messages\": [{\"role\": \"user\", \"content\": \"say ok\"}], \"max_tokens\": 5, \"metadata\": {\"spend_logs_metadata\": {\"caller_tag\": \"tag-$T-5\"}}}'"
grep -c '^data: ' $OUT/$CASE.body | sed 's/^/sse data lines: /'
span
fi

if [ -z "${ONLY:-}" ] || [ "${ONLY}" = filesbatch ]; then
printf '%s\n' '{"custom_id": "r1", "method": "POST", "url": "/v1/chat/completions", "body": {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "say ok"}], "max_tokens": 3}}' > $OUT/batch.jsonl
CASE=c06_file_create; newtrace; case_hdr "C6 POST /v1/files (purpose=batch), caller_tag in the header"
run "curl -sS $P/v1/files -H \"Authorization: Bearer \$VK\" -H 'traceparent: $TP' -H 'x-litellm-spend-logs-metadata: {\"caller_tag\": \"tag-$T-6\"}' -F purpose=batch -F file=@$OUT/batch.jsonl -o $OUT/$CASE.body -w 'HTTP %{http_code}\n'"
jq -c '{id, object, purpose, status, error: .error.message}' $OUT/$CASE.body
FILE_ID=$(jq -r .id $OUT/$CASE.body)
span

CASE=c07_batch_create; newtrace; T7=$TRACE; case_hdr "C7 POST /v1/batches, caller_tag in the header"
run "curl -sS $P/v1/batches -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -H 'x-litellm-spend-logs-metadata: {\"caller_tag\": \"tag-$T-7\"}' -o $OUT/$CASE.body -w 'HTTP %{http_code}\n' -d '{\"input_file_id\": \"$FILE_ID\", \"endpoint\": \"/v1/chat/completions\", \"completion_window\": \"24h\"}'"
jq -c '{id, object, status, error: .error.message}' $OUT/$CASE.body
BATCH_ID=$(jq -r .id $OUT/$CASE.body)

CASE=c08_batch_cancel_forged; newtrace; T8=$TRACE; case_hdr "C8 POST /v1/batches/{id}/cancel right after create, the header forges gr_decision, post_decision and final_decision"
run "curl -sS -X POST $P/v1/batches/$BATCH_ID/cancel -H \"Authorization: Bearer \$VK\" -H 'traceparent: $TP' -H 'x-litellm-spend-logs-metadata: {\"caller_tag\": \"tag-$T-8\", \"gr_decision\": \"forged-gr\", \"post_decision\": \"forged-post\", \"final_decision\": \"forged-final\"}' -o $OUT/$CASE.body -w 'HTTP %{http_code}\n'"
jq -c '{id, object, status, error: .error.message}' $OUT/$CASE.body

CASE=c08b_batch_cancel_plain; newtrace; T8B=$TRACE; case_hdr "C8b a second batch, created and cancelled with no header at all (no caller values)"
B2=$(curl -sS $P/v1/batches -H "Authorization: Bearer $VK" -H 'content-type: application/json' -d '{"input_file_id": "'$FILE_ID'", "endpoint": "/v1/chat/completions", "completion_window": "24h"}' | jq -r .id)
echo "second batch created: $B2"
run "curl -sS -X POST $P/v1/batches/$B2/cancel -H \"Authorization: Bearer \$VK\" -H 'traceparent: $TP' -o $OUT/$CASE.body -w 'HTTP %{http_code}\n'"
jq -c '{id, object, status, error: .error.message}' $OUT/$CASE.body

TRACE=$T7; CASE=c07_batch_create; echo; echo "-- C7 span"; span
TRACE=$T8; CASE=c08_batch_cancel_forged; echo; echo "-- C8 span"; span; echo "$TRACE" > $OUT/$CASE.trace
TRACE=$T8B; CASE=c08b_batch_cancel_plain; echo; echo "-- C8b span"; span; echo "$TRACE" > $OUT/$CASE.trace

CASE=c09_batch_cancel_failed; newtrace; case_hdr "C9 cancel of a batch id the provider does not have, the header forges gr_decision"
run "curl -sS -X POST $P/v1/batches/batch_qa93c_does_not_exist_$T/cancel -H \"Authorization: Bearer \$VK\" -H 'traceparent: $TP' -H 'x-litellm-spend-logs-metadata: {\"caller_tag\": \"tag-$T-9\", \"gr_decision\": \"forged-gr\"}' -w '\nHTTP %{http_code}\n'"
span

CASE=c10_file_retrieve; newtrace; case_hdr "C10 GET /v1/files/{id}"
run "curl -sS $P/v1/files/$FILE_ID -H \"Authorization: Bearer \$VK\" -H 'traceparent: $TP' -H 'x-litellm-spend-logs-metadata: {\"caller_tag\": \"tag-$T-10\"}' -o $OUT/$CASE.body -w 'HTTP %{http_code}\n'"
jq -c '{id, object, purpose, error: .error.message}' $OUT/$CASE.body
span

CASE=c11_file_delete_forged; newtrace; case_hdr "C11 DELETE /v1/files/{id}, the header forges gr_decision"
run "curl -sS -X DELETE $P/v1/files/$FILE_ID -H \"Authorization: Bearer \$VK\" -H 'traceparent: $TP' -H 'x-litellm-spend-logs-metadata: {\"caller_tag\": \"tag-$T-11\", \"gr_decision\": \"forged-gr\"}' -o $OUT/$CASE.body -w 'HTTP %{http_code}\n'"
jq -c '{id, object, deleted, error: .error.message}' $OUT/$CASE.body
span

CASE=c12_file_delete_failed; newtrace; case_hdr "C12 DELETE of a file id the provider does not have, the header forges gr_decision"
run "curl -sS -X DELETE $P/v1/files/file-qa93cdoesnotexist$T -H \"Authorization: Bearer \$VK\" -H 'traceparent: $TP' -H 'x-litellm-spend-logs-metadata: {\"caller_tag\": \"tag-$T-12\", \"gr_decision\": \"forged-gr\"}' -w '\nHTTP %{http_code}\n'"
span
fi

if [ -z "${ONLY:-}" ] || [ "${ONLY}" = routes ]; then
CASE=c13_messages; newtrace; case_hdr "C13 /v1/messages to real Claude, values in the header, gr_decision forged"
run "curl -sS $P/v1/messages -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'anthropic-version: 2023-06-01' -H 'traceparent: $TP' -H 'x-litellm-spend-logs-metadata: {\"caller_tag\": \"tag-$T-13\", \"gr_decision\": \"forged-13\"}' -o $OUT/$CASE.body -w 'HTTP %{http_code}\n' -d '{\"model\": \"claude-real\", \"max_tokens\": 10, \"messages\": [{\"role\": \"user\", \"content\": \"say ok\"}]}'"
jq -c '{type, model, text: .content[0].text}' $OUT/$CASE.body
span

CASE=c14_responses; newtrace; case_hdr "C14 /v1/responses non-stream, values in the header"
run "curl -sS $P/v1/responses -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -H 'x-litellm-spend-logs-metadata: {\"caller_tag\": \"tag-$T-14\"}' -o $OUT/$CASE.body -w 'HTTP %{http_code}\n' -d '{\"model\": \"gpt-real\", \"input\": \"say ok\", \"max_output_tokens\": 16}'"
jq -c '{object, status}' $OUT/$CASE.body
span

CASE=c15_responses_stream; newtrace; case_hdr "C15 /v1/responses stream with the stream-end guardrail"
run "curl -sS -N $P/v1/responses -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -H 'x-litellm-spend-logs-metadata: {\"caller_tag\": \"tag-$T-15\"}' -o $OUT/$CASE.body -w 'HTTP %{http_code}\n' -d '{\"model\": \"gpt-real\", \"stream\": true, \"guardrails\": [\"stream-end-gr\"], \"input\": \"say ok\", \"max_output_tokens\": 16}'"
grep -c '^event: ' $OUT/$CASE.body | sed 's/^/sse events: /'
span

CASE=c16_embeddings; newtrace; case_hdr "C16 /v1/embeddings"
run "curl -sS $P/v1/embeddings -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -o $OUT/$CASE.body -w 'HTTP %{http_code}\n' -d '{\"model\": \"emb-real\", \"input\": \"hello\", \"metadata\": {\"spend_logs_metadata\": {\"caller_tag\": \"tag-$T-16\"}}}'"
jq -c '{object, n: (.data|length), dims: (.data[0].embedding|length)}' $OUT/$CASE.body
span

CASE=c17_moderations; newtrace; case_hdr "C17 /v1/moderations"
run "curl -sS $P/v1/moderations -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -H 'x-litellm-spend-logs-metadata: {\"caller_tag\": \"tag-$T-17\"}' -o $OUT/$CASE.body -w 'HTTP %{http_code}\n' -d '{\"model\": \"mod-real\", \"input\": \"hello there\"}'"
jq -c '{model, flagged: .results[0].flagged}' $OUT/$CASE.body
span

CASE=c18_speech; newtrace; case_hdr "C18 /v1/audio/speech"
run "curl -sS $P/v1/audio/speech -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -H 'x-litellm-spend-logs-metadata: {\"caller_tag\": \"tag-$T-18\"}' -o $OUT/$CASE.mp3 -w 'HTTP %{http_code} bytes=%{size_download}\n' -d '{\"model\": \"tts-real\", \"input\": \"ok\", \"voice\": \"alloy\"}'"
span

CASE=c19_generic_passthrough; newtrace; case_hdr "C19 generic pass-through route, the header forges gr_decision"
run "curl -sS $P/qa-pt/chat -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -H 'x-litellm-spend-logs-metadata: {\"caller_tag\": \"tag-$T-19\", \"gr_decision\": \"forged-19\"}' -o $OUT/$CASE.body -w 'HTTP %{http_code}\n' -d '{\"model\": \"gpt-4o-mini\", \"messages\": [{\"role\": \"user\", \"content\": \"say ok\"}], \"max_tokens\": 5}'"
jq -c '{object, content: .choices[0].message.content, error: .error.message}' $OUT/$CASE.body
span

CASE=c20_openai_passthrough; newtrace; case_hdr "C20 /openai provider pass-through, the header forges gr_decision"
run "curl -sS $P/openai/v1/chat/completions -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -H 'x-litellm-spend-logs-metadata: {\"caller_tag\": \"tag-$T-20\", \"gr_decision\": \"forged-20\"}' -o $OUT/$CASE.body -w 'HTTP %{http_code}\n' -d '{\"model\": \"gpt-4o-mini\", \"messages\": [{\"role\": \"user\", \"content\": \"say ok\"}], \"max_tokens\": 5}'"
jq -c '{object, content: .choices[0].message.content, error: .error.message}' $OUT/$CASE.body
span

CASE=c21_sdk_sync; newtrace; case_hdr "C21 OpenAI Python SDK, sync"
run "$R/client-venv/bin/python $R/sdk_call.py sync $P/v1 \"\$VK\" $TP tag-$T-21"
span
CASE=c22_sdk_async_stream; newtrace; case_hdr "C22 OpenAI Python SDK, async stream"
run "$R/client-venv/bin/python $R/sdk_call.py async $P/v1 \"\$VK\" $TP tag-$T-22"
span

CASE=c23_realtime_ws; newtrace; case_hdr "C23 /v1/realtime WebSocket to real gpt-realtime-mini"
run "$R/client-venv/bin/python $R/ws_call.py realtime 'ws://127.0.0.1:$PORT/v1/realtime?model=rt-real' \"\$VK\" $TP '{\"caller_tag\": \"tag-$T-23\"}'"
span
CASE=c24_responses_ws; newtrace; case_hdr "C24 Responses API WebSocket"
run "$R/client-venv/bin/python $R/ws_call.py responses 'ws://127.0.0.1:$PORT/v1/responses' \"\$VK\" $TP '{\"caller_tag\": \"tag-$T-24\"}'"
span
fi

if [ -z "${ONLY:-}" ] || [ "${ONLY}" = mcp ]; then
for mc in "c25_mcp_allowed:echo:hello-$T" "c26_mcp_blocked:echo:BLOCKME-$T" "c27_mcp_tool_error:explode:boom-$T" "c28_mcp_result_blocked:echo:BLOCKRESULT-$T"; do
  CASE=${mc%%:*}; rest=${mc#*:}; TOOL=qa_echo-${rest%%:*}; TEXT=${rest#*:}; newtrace
  case_hdr "${CASE} MCP tools/call over Streamable HTTP via the MCP SDK client, the header forges gr_decision and post_decision"
  run "$R/client-venv/bin/python $R/mcp_call.py $P/mcp/ \"\$VK\" $TP '{\"caller_tag\": \"tag-$T-$CASE\", \"gr_decision\": \"forged-mcp\", \"post_decision\": \"forged-mcp-post\"}' $TOOL '$TEXT'"
  span
done
fi

if [ -z "${ONLY:-}" ] || [ "${ONLY}" = core ]; then
echo; echo "== spend log of C1, as the operator reads it through /spend/logs"
sleep 15
RID=$(cat $OUT/c01_chat_user_flow.reqid)
run "curl -s '$P/spend/logs?request_id=$RID' -H \"Authorization: Bearer \$LITELLM_MASTER_KEY\" | jq -c '.[] | {request_id, status, spend_logs_metadata: .metadata.spend_logs_metadata}'"
fi
echo; echo "== done $LEG $LABEL"
