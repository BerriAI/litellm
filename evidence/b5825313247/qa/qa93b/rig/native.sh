#!/usr/bin/env bash
# native.sh LEG PORT LABEL -- gateway-native litellm_list_artifacts with a key granted that server
set -u
LEG=$1 PORT=$2 LABEL=$3
R=~/rig-qa93b; J=$([ "$LEG" = base ] && echo 24611 || echo 24621); P=http://127.0.0.1:$PORT
export LITELLM_MASTER_KEY=$(cat $R/mk)
run() { printf '$ %s\n' "$1"; eval "$1"; }
F='[.data[0].spans[] | select(any(.tags[]; .key=="span.kind" and .value=="server")) | {name: .operationName, values: ([.tags[] | select(.key|startswith("litellm.metadata.spend_logs_metadata.")) | {(.key|ltrimstr("litellm.metadata.spend_logs_metadata.")): .value}] | add)} | select(.values != null)]'
U=qa93b-user-$RANDOM
curl -s $P/user/new -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H 'content-type: application/json' -d '{"user_id": "'$U'"}' > /dev/null
VK=$(curl -s $P/key/generate -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H 'content-type: application/json' -d '{"user_id": "'$U'", "metadata": {"spend_logs_metadata": {"key_tag": "from-key"}}, "object_permission": {"mcp_servers": ["qa_echo", "litellm_artifacts"]}}' | jq -r .key); export VK
TRACE=$(openssl rand -hex 16); TP="00-$TRACE-$(openssl rand -hex 8)-01"; T=$(openssl rand -hex 3)
echo "== M4 gateway-native litellm_list_artifacts [$LEG $LABEL] trace=$TRACE"
run "/tmp/qa93b-venv/bin/python $R/native_call.py $P/mcp/ \"\$VK\" $TP '{\"cost_center\": \"cc-$T-m4\", \"guardrail_decision\": \"forged-native\"}'"
sleep 12
run "curl -s http://127.0.0.1:$J/api/traces/$TRACE | jq -c \"\$F\""
