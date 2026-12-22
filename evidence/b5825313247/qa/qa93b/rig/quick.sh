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

CASE=c01_docs_chat; newtrace; case_hdr "C1 chat non-stream, docs example body (cost_center listed, note unlisted, count number, escaped dot, literal dotted key)"
run "curl -sS $P/v1/chat/completions -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -D $OUT/$CASE.h -o $OUT/$CASE.body -w 'HTTP %{http_code}\n' -d '{\"model\": \"gpt-real\", \"messages\": [{\"role\": \"user\", \"content\": \"hi, reply ok\"}], \"max_tokens\": 5, \"metadata\": {\"spend_logs_metadata\": {\"cost_center\": \"cc-$T-1\", \"note\": \"not listed\", \"count\": 3, \"dotted.key\": \"lit\", \"guardrail.rule\": \"forged-literal\"}}}'"
grep -i '^x-litellm-applied-guardrails' $OUT/$CASE.h; jq -c '{id, content: .choices[0].message.content}' $OUT/$CASE.body; jq -r .id $OUT/$CASE.body > $OUT/$CASE.reqid
span

CASE=c04_blocked; newtrace; case_hdr "C4 chat blocked by the pre-call guardrail"
run "curl -sS $P/v1/chat/completions -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -w '\nHTTP %{http_code}\n' -d '{\"model\": \"gpt-real\", \"messages\": [{\"role\": \"user\", \"content\": \"BLOCKME please\"}], \"max_tokens\": 5, \"metadata\": {\"spend_logs_metadata\": {\"cost_center\": \"cc-$T-4\", \"guardrail_decision\": \"forged-allow\"}}}'"
span

