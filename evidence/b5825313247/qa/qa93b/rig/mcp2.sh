#!/usr/bin/env bash
# mcp2.sh LEG PORT LABEL -- post_mcp_call guardrail, /mcp-rest, and a gateway-native tool
set -u
LEG=$1 PORT=$2 LABEL=$3
R=~/rig-qa93b; J=$([ "$LEG" = base ] && echo 24611 || echo 24621); P=http://127.0.0.1:$PORT
export LITELLM_MASTER_KEY=$(cat $R/mk)
OUT=$R/out-$LEG-$LABEL; mkdir -p $OUT
run() { printf '$ %s\n' "$1"; eval "$1"; }
newtrace() { TRACE=$(openssl rand -hex 16); TP="00-$TRACE-$(openssl rand -hex 8)-01"; }
F='[.data[0].spans[] | select(any(.tags[]; .key=="span.kind" and .value=="server")) | {name: .operationName, values: ([.tags[] | select(.key|startswith("litellm.metadata.spend_logs_metadata.")) | {(.key|ltrimstr("litellm.metadata.spend_logs_metadata.")): .value}] | add)} | select(.values != null or (.name|test("POST /mcp-rest")))]'
span() { sleep 12; run "curl -s http://127.0.0.1:$J/api/traces/$TRACE | jq -c \"\$F\""; curl -s http://127.0.0.1:$J/api/traces/$TRACE > $OUT/trace-$CASE.json; }
VK=$(curl -s $P/key/generate -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H 'content-type: application/json' -d '{"metadata": {"spend_logs_metadata": {"key_tag": "from-key"}}, "object_permission": {"mcp_servers": ["qa_echo"]}}' | jq -r .key); export VK
T=$(openssl rand -hex 3)
hd() { echo; echo "== $1 [$LEG $LABEL] trace=$TRACE"; }
CASE=m1_post_mcp_ok; newtrace; hd "M1 Streamable HTTP tool call, post_mcp_call guardrail reads the result, caller forges post_decision"
run "/tmp/qa93b-venv/bin/python $R/mcp_call.py $P/mcp/ \"\$VK\" $TP '{\"cost_center\": \"cc-$T-m1\", \"post_decision\": \"forged-post\"}' qa_echo-echo 'hello-$T'"; span
CASE=m2_post_mcp_block; newtrace; hd "M2 Streamable HTTP tool call, post_mcp_call guardrail blocks the result"
run "/tmp/qa93b-venv/bin/python $R/mcp_call.py $P/mcp/ \"\$VK\" $TP '{\"cost_center\": \"cc-$T-m2\", \"post_decision\": \"forged-post\"}' qa_echo-echo 'BLOCKRESULT-$T'"; span
CASE=m3_mcp_rest; newtrace; hd "M3 POST /mcp-rest/tools/call"
run "curl -sS $P/mcp-rest/tools/call -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -H 'x-litellm-spend-logs-metadata: {\"cost_center\": \"cc-$T-m3\", \"guardrail_decision\": \"forged-rest\"}' -o $OUT/$CASE.body -w 'HTTP %{http_code}\n' -d '{\"server_id\": \"qa_echo\", \"name\": \"echo\", \"arguments\": {\"text\": \"rest-$T\"}}'"
head -c 300 $OUT/$CASE.body; echo; span
CASE=m4_native_tool; newtrace; hd "M4 gateway-native litellm_list_artifacts over Streamable HTTP"
run "/tmp/qa93b-venv/bin/python $R/mcp_call.py $P/mcp/ \"\$VK\" $TP '{\"cost_center\": \"cc-$T-m4\", \"guardrail_decision\": \"forged-native\"}' litellm_list_artifacts 'x'"; span
