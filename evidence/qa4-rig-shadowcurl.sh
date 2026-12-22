#!/bin/bash
# Shadow headline: a developer's request with "no-log": true to a model group that has a silent_model, then what the
# admin sees for the primary call and its shadow in /spend/logs, Prometheus, Jaeger, Langfuse, and the admin's own
# callback. Usage: shadowcurl.sh <proxy port> <run name> <responses|messages>
PORT=$1 NAME=$2 SURFACE=$3
S=$SCRATCH/qa4r
export LITELLM_MASTER_KEY=$(cat $S/sec/mk)
export LANGFUSE_PUBLIC_KEY=$(grep '^LF_PK=' $S/sec/lf.env | cut -d= -f2) LANGFUSE_SECRET_KEY=$(grep '^LF_SK=' $S/sec/lf.env | cut -d= -f2)
HDR=$S/run/hdr-$NAME-$SURFACE
ALIAS="shadow-no-log-$SURFACE-$NAME-${QA_RUN:-1}"
MARK="pm$(openssl rand -hex 8)" INS="pm$(openssl rand -hex 8)" TOOL="qa_tool_$(openssl rand -hex 4)"
export PORT NAME HDR ALIAS MARK INS TOOL
run() { printf '$ %s\n' "$1"; eval "$1"; echo; }
run 'KEY=$(curl -s localhost:$PORT/key/generate -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H "Content-Type: application/json" -d "{\"key_alias\": \"$ALIAS\"}" | jq -r .key)'
case "$KEY" in sk-*) ;; *) echo "key/generate gave no key (alias $ALIAS taken?)"; exit 3;; esac
if [ "$SURFACE" = responses ]; then
run 'curl -s -D $HDR localhost:$PORT/v1/responses -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" -d "{\"model\": \"resp-primary\", \"instructions\": \"Answer plainly in one sentence. ins $INS\", \"input\": \"Write one short sentence about a lighthouse at night. ref $MARK\", \"tools\": [{\"type\": \"function\", \"name\": \"$TOOL\", \"description\": \"Look up a lighthouse by name.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"name\": {\"type\": \"string\"}}}}], \"no-log\": true}" | jq -c "{model, answer: ([.output[]? | select(.type == \"message\") | .content[]?.text] | join(\"\")), usage: {input_tokens: .usage.input_tokens, output_tokens: .usage.output_tokens}}"'
else
run 'curl -s -D $HDR localhost:$PORT/v1/messages -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" -d "{\"model\": \"msg-primary\", \"max_tokens\": 200, \"system\": \"Answer plainly in one sentence. sys $INS\", \"messages\": [{\"role\": \"user\", \"content\": \"Write one short sentence about a lighthouse at night. ref $MARK\"}], \"tools\": [{\"name\": \"$TOOL\", \"description\": \"Look up a lighthouse by name.\", \"input_schema\": {\"type\": \"object\", \"properties\": {\"name\": {\"type\": \"string\"}}}}], \"no-log\": true}" | jq -c "{model, answer: ([.content[]? | select(.type == \"text\") | .text] | join(\"\")), usage: {input_tokens: .usage.input_tokens, output_tokens: .usage.output_tokens}}"'
fi
run 'grep -iE "^HTTP|x-litellm-call-id" $HDR'
CALL_ID=$(grep -i x-litellm-call-id $HDR | awk '{print $2}' | tr -d '\r')
export CALL_ID
rm -f $HDR
sleep 45
run 'curl -s "localhost:$PORT/spend/logs?api_key=$KEY" -H "Authorization: Bearer $LITELLM_MASTER_KEY" | jq -c ".[] | {model_group, is_silent_experiment: .metadata.is_silent_experiment, status, spend, prompt_tokens, completion_tokens, messages, response, proxy_server_request}"'
run 'curl -s "localhost:$PORT/spend/logs?api_key=$KEY" -H "Authorization: Bearer $LITELLM_MASTER_KEY" | grep -oE "$MARK|$INS|$TOOL|redacted-by-litellm" | sort | uniq -c'
run 'curl -s localhost:$PORT/metrics/ -H "Authorization: Bearer $LITELLM_MASTER_KEY" | grep "api_key_alias=\"$ALIAS\"" | grep -E "^litellm_(requests|spend)_metric_total" | sed -E "s/^([a-z_]+)\{.*requested_model=\"([^\"]*)\".*\} (.*)$/\1 requested_model=\2 \3/"'
run 'curl -s "localhost:25204/api/traces?service=qa4-$NAME&lookback=1h&limit=3000" | jq -c --arg a "$ALIAS" "[.data[] | select([.spans[].tags[]? | select(.value == \$a)] | length > 0) | [.spans[] | .operationName + ((([.tags[] | select(.key | test(\"usage.(input|output)_tokens\")) | (.key | sub(\".*usage.\"; \"\")) + \"=\" + (.value | tostring)]) | if length > 0 then \" (\" + join(\" \") + \")\" else \"\" end))] | map(select(test(\"^(postgres|redis)\") | not)) | sort] | map(select(length > 0))"'
run 'curl -s "localhost:25204/api/traces?service=qa4-$NAME&lookback=1h&limit=3000" | grep -oE "$MARK|$INS|$TOOL" | sort | uniq -c'
run 'curl -s -u "$LANGFUSE_PUBLIC_KEY:$LANGFUSE_SECRET_KEY" "localhost:25205/api/public/observations?limit=100" | jq -c --arg n "litellm:$ALIAS" "[.data[] | select(.name == \$n) | {model, input: (.input | tostring | .[0:90]), output: ([.output | .. | objects | (.text // .content) | strings] | join(\" \") | .[0:60]), usage: .usageDetails.total}]"'
run 'curl -s -u "$LANGFUSE_PUBLIC_KEY:$LANGFUSE_SECRET_KEY" "localhost:25205/api/public/observations?limit=100" | grep -oE "$MARK|$INS|$TOOL" | sort | uniq -c'
export CB_EVENTS=$S/run/$NAME/cb/events.jsonl
run 'grep -h "\"$ALIAS\"" $CB_EVENTS | jq -c "{event, model_group, is_silent_experiment, prompt_tokens, response_cost, slo_messages: .slo_messages[0:60], prompt_marks}"'
echo "CALL_ID=$CALL_ID MARK=$MARK INS=$INS TOOL=$TOOL"
