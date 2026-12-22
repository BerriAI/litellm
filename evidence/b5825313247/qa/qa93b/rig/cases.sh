#!/usr/bin/env bash
# cases.sh LEG PORT LABEL -- the functional cases, run identically on both legs.
# Every command line printed with "$ " is the exact string that ran (printf then eval).
set -u
LEG=$1 PORT=$2 LABEL=${3:-set}
R=~/rig-qa93b
J=$([ "$LEG" = base ] && echo 24611 || echo 24621)
P=http://127.0.0.1:$PORT
export LITELLM_MASTER_KEY=$(cat $R/mk)
OUT=$R/out-$LEG-$LABEL; mkdir -p $OUT
run() { printf '$ %s\n' "$1"; eval "$1"; }
newtrace() { TRACE=$(openssl rand -hex 16); TP="00-$TRACE-$(openssl rand -hex 8)-01"; }
# F: the server span and its listed values; also counts listed values on any other span
F='[.data[0].spans[] | {name: .operationName, server: any(.tags[]; .key=="span.kind" and .value=="server"), values: ([.tags[] | select(.key|startswith("litellm.metadata.spend_logs_metadata.")) | {(.key|ltrimstr("litellm.metadata.spend_logs_metadata.")): .value}] | add)}] | {server: [.[] | select(.server) | {name, values}], other_spans_with_values: ([.[] | select((.server|not) and .values != null)] | length), span_count: length}'
span() { # wait for the trace's server span to land in Jaeger, then print F
  for i in $(seq 1 40); do
    n=$(curl -s http://127.0.0.1:$J/api/traces/$TRACE | jq '[.data[0].spans[]? | select(any(.tags[]; .key=="span.kind" and .value=="server"))] | length' 2>/dev/null)
    [ "${n:-0}" -ge 1 ] && break; sleep 1
  done
  sleep 2
  run "curl -s http://127.0.0.1:$J/api/traces/$TRACE | jq -c \"\$F\""
  curl -s http://127.0.0.1:$J/api/traces/$TRACE > $OUT/trace-$CASE.json
}
hdr() { echo "-H 'Authorization: Bearer $1' -H 'content-type: application/json' -H 'traceparent: $TP'"; }

echo "== setup: a virtual key whose stored metadata carries spend_logs_metadata.key_tag"
VK=$(curl -s $P/key/generate -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H 'content-type: application/json' \
  -d '{"metadata": {"spend_logs_metadata": {"key_tag": "from-key"}}, "allowed_passthrough_routes": ["/qa-pt/chat"], "object_permission": {"mcp_servers": ["qa_echo"]}, "key_alias": "qa93b-'$LEG-$LABEL-$RANDOM'"}' | jq -r .key)
export VK; echo "VK minted: ${VK:0:8}..."

T=$(openssl rand -hex 3)
case_hdr() { echo; echo "== $1 [$LEG $LABEL] trace=$TRACE"; }

if [ -z "${MCP_ONLY:-}" ]; then
CASE=c01_docs_chat; newtrace; case_hdr "C1 chat non-stream, docs example body (cost_center listed, note unlisted, count number, escaped dot, literal dotted key)"
run "curl -sS $P/v1/chat/completions -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -D $OUT/$CASE.h -o $OUT/$CASE.body -w 'HTTP %{http_code}\n' -d '{\"model\": \"gpt-real\", \"messages\": [{\"role\": \"user\", \"content\": \"hi, reply ok\"}], \"max_tokens\": 5, \"metadata\": {\"spend_logs_metadata\": {\"cost_center\": \"cc-$T-1\", \"note\": \"not listed\", \"count\": 3, \"dotted.key\": \"lit\", \"guardrail.rule\": \"forged-literal\"}}}'"
grep -i '^x-litellm-applied-guardrails' $OUT/$CASE.h; jq -c '{id, content: .choices[0].message.content}' $OUT/$CASE.body; jq -r .id $OUT/$CASE.body > $OUT/$CASE.reqid
span

CASE=c02_stream_default; newtrace; case_hdr "C2 chat stream, default guardrails (post-call runs after the stream is sent)"
run "curl -sS -N $P/v1/chat/completions -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -o $OUT/$CASE.body -w 'HTTP %{http_code}\n' -d '{\"model\": \"gpt-real\", \"stream\": true, \"messages\": [{\"role\": \"user\", \"content\": \"say ok\"}], \"max_tokens\": 5, \"metadata\": {\"spend_logs_metadata\": {\"cost_center\": \"cc-$T-2\", \"post_decision\": \"forged-$T-2\"}}}'"
grep -c '^data: ' $OUT/$CASE.body | sed 's/^/sse data lines: /'; tail -c 60 $OUT/$CASE.body; echo
span

CASE=c03_stream_end_guardrail; newtrace; case_hdr "C3 chat stream with the stream-end guardrail requested"
run "curl -sS -N $P/v1/chat/completions -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -o $OUT/$CASE.body -w 'HTTP %{http_code}\n' -d '{\"model\": \"gpt-real\", \"stream\": true, \"guardrails\": [\"qa-stream-end\"], \"messages\": [{\"role\": \"user\", \"content\": \"say ok\"}], \"max_tokens\": 5, \"metadata\": {\"spend_logs_metadata\": {\"cost_center\": \"cc-$T-3\"}}}'"
grep -c '^data: ' $OUT/$CASE.body | sed 's/^/sse data lines: /'
span

CASE=c04_blocked; newtrace; case_hdr "C4 chat blocked by the pre-call guardrail"
run "curl -sS $P/v1/chat/completions -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -w '\nHTTP %{http_code}\n' -d '{\"model\": \"gpt-real\", \"messages\": [{\"role\": \"user\", \"content\": \"BLOCKME please\"}], \"max_tokens\": 5, \"metadata\": {\"spend_logs_metadata\": {\"cost_center\": \"cc-$T-4\", \"guardrail_decision\": \"forged-allow\"}}}'"
span

CASE=c05_bad_key; newtrace; case_hdr "C5 invalid key, values in body and header"
run "curl -sS $P/v1/chat/completions -H 'Authorization: Bearer sk-not-a-real-key' -H 'content-type: application/json' -H 'traceparent: $TP' -H 'x-litellm-spend-logs-metadata: {\"cost_center\": \"cc-$T-5h\"}' -w '\nHTTP %{http_code}\n' -d '{\"model\": \"gpt-real\", \"messages\": [{\"role\": \"user\", \"content\": \"hi\"}], \"metadata\": {\"spend_logs_metadata\": {\"cost_center\": \"cc-$T-5\"}}}'"
span

CASE=c06_messages; newtrace; case_hdr "C6 /v1/messages (Anthropic format) to real Claude, values in the header"
run "curl -sS $P/v1/messages -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'anthropic-version: 2023-06-01' -H 'traceparent: $TP' -H 'x-litellm-spend-logs-metadata: {\"cost_center\": \"cc-$T-6\", \"guardrail_decision\": \"forged-6\"}' -o $OUT/$CASE.body -w 'HTTP %{http_code}\n' -d '{\"model\": \"claude-real\", \"max_tokens\": 10, \"messages\": [{\"role\": \"user\", \"content\": \"say ok\"}]}'"
jq -c '{type, model, text: .content[0].text}' $OUT/$CASE.body
span

CASE=c07_responses; newtrace; case_hdr "C7 /v1/responses non-stream, values in the body"
run "curl -sS $P/v1/responses -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -o $OUT/$CASE.body -w 'HTTP %{http_code}\n' -d '{\"model\": \"gpt-real\", \"input\": \"say ok\", \"max_output_tokens\": 16, \"metadata\": {\"spend_logs_metadata\": {\"cost_center\": \"cc-$T-7\"}}}'"
jq -c '{object, status}' $OUT/$CASE.body
span

CASE=c08_responses_stream; newtrace; case_hdr "C8 /v1/responses stream with the stream-end guardrail, values in the header"
run "curl -sS -N $P/v1/responses -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -H 'x-litellm-spend-logs-metadata: {\"cost_center\": \"cc-$T-8\"}' -o $OUT/$CASE.body -w 'HTTP %{http_code}\n' -d '{\"model\": \"gpt-real\", \"stream\": true, \"guardrails\": [\"qa-stream-end\"], \"input\": \"say ok\", \"max_output_tokens\": 16}'"
grep -c '^event: ' $OUT/$CASE.body | sed 's/^/sse events: /'
span

CASE=c09_embeddings; newtrace; case_hdr "C9 /v1/embeddings"
run "curl -sS $P/v1/embeddings -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -o $OUT/$CASE.body -w 'HTTP %{http_code}\n' -d '{\"model\": \"emb-real\", \"input\": \"hello\", \"metadata\": {\"spend_logs_metadata\": {\"cost_center\": \"cc-$T-9\"}}}'"
jq -c '{object, n: (.data|length), dims: (.data[0].embedding|length)}' $OUT/$CASE.body
span

CASE=c10_moderations; newtrace; case_hdr "C10 /v1/moderations"
run "curl -sS $P/v1/moderations -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -H 'x-litellm-spend-logs-metadata: {\"cost_center\": \"cc-$T-10\"}' -o $OUT/$CASE.body -w 'HTTP %{http_code}\n' -d '{\"model\": \"mod-real\", \"input\": \"hello there\"}'"
jq -c '{model, flagged: .results[0].flagged}' $OUT/$CASE.body
span

CASE=c11_generic_passthrough; newtrace; case_hdr "C11 generic pass-through route, caller header forges guardrail_decision"
run "curl -sS $P/qa-pt/chat -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -H 'x-litellm-spend-logs-metadata: {\"cost_center\": \"cc-$T-11\", \"guardrail_decision\": \"forged-11\"}' -o $OUT/$CASE.body -w 'HTTP %{http_code}\n' -d '{\"model\": \"gpt-4o-mini\", \"messages\": [{\"role\": \"user\", \"content\": \"say ok\"}], \"max_tokens\": 5}'"
jq -c '{object, content: .choices[0].message.content, error: .error.message}' $OUT/$CASE.body
span

CASE=c12_openai_passthrough; newtrace; case_hdr "C12 /openai provider pass-through, caller header forges guardrail_decision"
run "curl -sS $P/openai/v1/chat/completions -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -H 'x-litellm-spend-logs-metadata: {\"cost_center\": \"cc-$T-12\", \"guardrail_decision\": \"forged-12\"}' -o $OUT/$CASE.body -w 'HTTP %{http_code}\n' -d '{\"model\": \"gpt-4o-mini\", \"messages\": [{\"role\": \"user\", \"content\": \"say ok\"}], \"max_tokens\": 5}'"
jq -c '{object, content: .choices[0].message.content, error: .error.message}' $OUT/$CASE.body
span

CASE=c13_passthrough_blocked; newtrace; case_hdr "C13 generic pass-through blocked by its pre-call guardrail, caller value in the header"
run "curl -sS $P/qa-pt/chat -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -H 'x-litellm-spend-logs-metadata: {\"cost_center\": \"cc-$T-13\"}' -w '\nHTTP %{http_code}\n' -d '{\"model\": \"gpt-4o-mini\", \"messages\": [{\"role\": \"user\", \"content\": \"BLOCKME\"}], \"max_tokens\": 5}'"
span

CASE=c14_realtime_secret; newtrace; case_hdr "C14 realtime client secret (real gpt-realtime-mini)"
run "curl -sS $P/v1/realtime/client_secrets -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -H 'x-litellm-spend-logs-metadata: {\"cost_center\": \"cc-$T-14\"}' -o $OUT/$CASE.body -w 'HTTP %{http_code}\n' -d '{\"session\": {\"type\": \"realtime\", \"model\": \"rt-real\"}}'"
jq -c '{has_value: (.value != null), expires_at: (.expires_at != null), error: .error}' $OUT/$CASE.body
span

fi
for mc in "c15_mcp_allowed:hello-$T" "c16_mcp_blocked:BLOCKME-$T" "c17_mcp_tool_error:boom-$T"; do
  CASE=${mc%%:*}; TEXT=${mc#*:}; newtrace
  TOOL=$([ "$CASE" = c17_mcp_tool_error ] && echo qa_echo-explode || echo qa_echo-echo)
  case_hdr "${CASE} MCP tools/call over Streamable HTTP via the MCP SDK client, caller header forges guardrail_decision"
  run "/tmp/qa93b-venv/bin/python $R/mcp_call.py $P/mcp/ \"\$VK\" $TP '{\"cost_center\": \"cc-$T-$CASE\", \"guardrail_decision\": \"forged-mcp\"}' $TOOL '$TEXT'"
  span
done

if [ -z "${MCP_ONLY:-}" ]; then
echo; echo "== spend logs for C1 (what the operator's spend log shows)"
sleep 20
RID=$(cat $OUT/c01_docs_chat.reqid)
run "curl -s '$P/spend/logs?request_id=$RID' -H \"Authorization: Bearer \$LITELLM_MASTER_KEY\" | jq -c '.[] | {request_id, status, spend_logs_metadata: .metadata.spend_logs_metadata}'"
fi
