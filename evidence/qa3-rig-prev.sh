#!/bin/bash
# A /v1/responses conversation on a model LiteLLM serves through chat completions: a "no-log" turn, then a
# follow-up that continues it with previous_response_id. Usage: prev.sh <proxy port>
PORT=$1
S=$SCRATCH/qa3r
export LITELLM_MASTER_KEY=$(cat $S/sec/mk) PORT
export ALIAS="prev-no-log-$(openssl rand -hex 3)"
run() { printf '$ %s\n' "$1"; eval "$1"; echo; }
run 'KEY=$(curl -s localhost:$PORT/key/generate -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H "Content-Type: application/json" -d "{\"key_alias\": \"$ALIAS\"}" | jq -r .key)'
run 'FIRST=$(curl -s localhost:$PORT/v1/responses -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" -d "{\"model\": \"haiku\", \"input\": \"Remember the code word teal-kite. Reply with one short sentence.\", \"no-log\": true}" | jq -r .id); echo "$FIRST" | cut -c1-24'
sleep 12
run 'curl -s -w "\nHTTP %{http_code}\n" localhost:$PORT/v1/responses -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" -d "{\"model\": \"haiku\", \"input\": \"What was the code word?\", \"previous_response_id\": \"$FIRST\", \"no-log\": true}" | sed -E "s/resp_[A-Za-z0-9_-]+/resp_<id>/g"'
