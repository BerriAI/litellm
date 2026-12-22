#!/bin/bash
# Headline case (the User Flow): a developer's curl with "no-log": true, then what the admin sees in Prometheus, spend
# logs, key info, Jaeger, Langfuse, and the admin's own callback, including the hidden_params the callback reads from
# the request metadata. Usage: headline.sh <proxy port> <run name>
PORT=$1 NAME=$2
S=/private/tmp/claude-501/-Users-yucheng/48f7546b-b4b2-44fa-aa5b-9de4487efbcf/scratchpad/qa7r
export LITELLM_MASTER_KEY=$(cat $S/sec/mk)
export LANGFUSE_PUBLIC_KEY=$(grep '^LF_PK=' $S/sec/lf.env | cut -d= -f2) LANGFUSE_SECRET_KEY=$(grep '^LF_SK=' $S/sec/lf.env | cut -d= -f2)
HDR=$S/run/hdr-$NAME
export PORT NAME HDR
MARK="pm$(openssl rand -hex 8)"
export MARK
run() { printf '$ %s\n' "$1"; eval "$1"; echo; }
run 'KEY=$(curl -s localhost:$PORT/key/generate -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H "Content-Type: application/json" -d "{\"key_alias\": \"headline-no-log-$NAME\"}" | jq -r .key)'
run 'curl -s -D $HDR localhost:$PORT/v1/chat/completions -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" -d "{\"model\": \"gpt-mini\", \"messages\": [{\"role\": \"user\", \"content\": \"Write one short sentence about a lighthouse at night. ref $MARK\"}], \"no-log\": true}" | jq -c "{model, answer: .choices[0].message.content, usage: {prompt_tokens: .usage.prompt_tokens, completion_tokens: .usage.completion_tokens}}"'
run 'grep -iE "^HTTP|x-litellm-call-id|x-litellm-response-cost:" $HDR'
CALL_ID=$(grep -i x-litellm-call-id $HDR | awk '{print $2}' | tr -d '\r')
export CALL_ID
rm -f $HDR
sleep 35
run 'curl -s localhost:$PORT/metrics/ -H "Authorization: Bearer $LITELLM_MASTER_KEY" | grep "api_key_alias=\"headline-no-log-$NAME\"" | grep -E "^litellm_(requests|spend|total_tokens)_metric_total" | sed -E "s/hashed_api_key=\"<redacted>\"/hashed_api_key=\"<hash>\"/; s/model_id=\"[0-9a-f]+\"/model_id=\"<id>\"/"'
run 'curl -s "localhost:$PORT/spend/logs?request_id=$CALL_ID" -H "Authorization: Bearer $LITELLM_MASTER_KEY" | jq -c ".[] | {status, spend, prompt_tokens, completion_tokens, messages, response, proxy_server_request}"'
run 'curl -s "localhost:$PORT/key/info?key=$KEY" -H "Authorization: Bearer $LITELLM_MASTER_KEY" | jq -c "{key_alias: .info.key_alias, spend: .info.spend}"'
run 'curl -s "localhost:27504/api/traces?service=qa7-$NAME&lookback=1h&tags=%7B%22litellm.call_id%22%3A%22$CALL_ID%22%7D" | jq -c "[.data[].spans[] | select(.operationName | test(\"^(chat|POST|route)\")) | {span: .operationName, usage: ([.tags[] | select(.key | test(\"usage.(input|output|total)_tokens|cost.total\")) | {(.key): .value}] | add)}]"'
run 'curl -s -u "$LANGFUSE_PUBLIC_KEY:$LANGFUSE_SECRET_KEY" "localhost:27505/api/public/observations?limit=100" | jq -c --arg id $CALL_ID "[.data[] | select(.metadata.litellm_call_id == \$id) | {name, input, output, usageDetails, totalCost: .calculatedTotalCost}]"'
run 'curl -s -u "$LANGFUSE_PUBLIC_KEY:$LANGFUSE_SECRET_KEY" "localhost:27505/api/public/observations?limit=100" | grep -c "$MARK"'
export CB_EVENTS=$S/run/$NAME/cb/events.jsonl
run 'grep -h "$CALL_ID" $CB_EVENTS | jq -c "{event, prompt_tokens, completion_tokens, response_cost, slo_messages, prompt_marks}"'
run 'grep -h "$CALL_ID" $CB_EVENTS | jq -c "{hidden_params: (.hidden_params | {custom_llm_provider, provider_response_model, litellm_call_id, _response_ms, callback_duration_ms, model_id, response_cost})}"'
echo "CALL_ID=$CALL_ID MARK=$MARK"
