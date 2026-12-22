#!/bin/bash
# Headline case: a developer's curl with "no-log": true, then what the admin sees in Prometheus, spend logs, Jaeger, and Langfuse.
# Usage: headline.sh <proxy port> <run name>
PORT=$1 NAME=$2
SEC=$SCRATCH/qa2x/sec
export LITELLM_MASTER_KEY=$(cat $SEC/mk)
export LANGFUSE_PUBLIC_KEY=$(grep '^LF_PK=' $SEC/lf.env | cut -d= -f2) LANGFUSE_SECRET_KEY=$(grep '^LF_SK=' $SEC/lf.env | cut -d= -f2)
HDR=$SCRATCH/qa2x/run/hdr-$NAME
export PORT NAME HDR
MARK="pm$(openssl rand -hex 8)"
export MARK
run() { printf '$ %s\n' "$1"; eval "$1"; echo; }
run 'KEY=$(curl -s localhost:$PORT/key/generate -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H "Content-Type: application/json" -d "{\"key_alias\": \"headline-no-log\"}" | jq -r .key)'
run 'curl -s -D $HDR localhost:$PORT/v1/chat/completions -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" -d "{\"model\": \"gpt-mini\", \"messages\": [{\"role\": \"user\", \"content\": \"Write one short sentence about a lighthouse at night. ref $MARK\"}], \"no-log\": true}" | jq -c "{model, answer: .choices[0].message.content, usage: {prompt_tokens: .usage.prompt_tokens, completion_tokens: .usage.completion_tokens}}"'
run 'grep -iE "^HTTP|x-litellm-call-id|x-litellm-response-cost" $HDR'
CALL_ID=$(grep -i x-litellm-call-id $HDR | awk '{print $2}' | tr -d '\r')
export CALL_ID
rm -f $HDR
sleep 35
run 'curl -s localhost:$PORT/metrics/ -H "Authorization: Bearer $LITELLM_MASTER_KEY" | grep "api_key_alias=\"headline-no-log\"" | grep -E "^litellm_(requests|spend|total_tokens)_metric_total" | sed -E "s/hashed_api_key=\"<redacted>\"/hashed_api_key=\"<hash>\"/"'
run 'curl -s "localhost:$PORT/spend/logs?request_id=$CALL_ID" -H "Authorization: Bearer $LITELLM_MASTER_KEY" | jq -c ".[] | {status, spend, total_tokens, messages, response, stored_no_log: .proxy_server_request[\"no-log\"]}"'
run 'curl -s "localhost:28204/api/traces?service=qa-$NAME&lookback=1h&tags=%7B%22litellm.call_id%22%3A%22$CALL_ID%22%7D" | jq -c "[.data[].spans[] | {span: .operationName, usage: ([.tags[] | select(.key | test(\"usage|cost\")) | {(.key): .value}] | add)}]"'
run 'curl -s -u "$LANGFUSE_PUBLIC_KEY:$LANGFUSE_SECRET_KEY" "localhost:28205/api/public/observations?limit=100" | jq -c --arg id $CALL_ID "[.data[] | select(.metadata.litellm_call_id == \$id) | {name, input, output, usageDetails, totalCost: .calculatedTotalCost}]"'
run 'curl -s -u "$LANGFUSE_PUBLIC_KEY:$LANGFUSE_SECRET_KEY" "localhost:28205/api/public/observations?limit=100" | grep -c "$MARK"'
export CB_EVENTS=$SCRATCH/qa2x/run/$NAME/cb/events.jsonl
run 'grep -h "$CALL_ID" $CB_EVENTS | jq -c "{event, prompt_tokens, completion_tokens, response_cost, slo_messages, slo_response, prompt_marks}"'
