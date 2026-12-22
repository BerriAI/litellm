#!/bin/bash
# hidden_params case: the same chat request sent "no-log": true, plain, and with x-litellm-enable-message-redaction,
# and a streamed "no-log": true request, then the request metadata's hidden_params as the admin's own callback reads them
# (litellm_params.metadata.hidden_params) and as Langfuse stores them. Usage: hp.sh <proxy port> <run name>
# VARIANTS picks the variants (plain-stream adds a streamed plain twin); HP_TAG suffixes the key alias.
PORT=$1 NAME=$2
S=/private/tmp/claude-501/-Users-yucheng/48f7546b-b4b2-44fa-aa5b-9de4487efbcf/scratchpad/qa5r
export LITELLM_MASTER_KEY=$(cat $S/sec/mk)
export LANGFUSE_PUBLIC_KEY=$(grep '^LF_PK=' $S/sec/lf.env | cut -d= -f2) LANGFUSE_SECRET_KEY=$(grep '^LF_SK=' $S/sec/lf.env | cut -d= -f2)
export PORT NAME
export CB_EVENTS=$S/run/$NAME/cb/events.jsonl
run() { printf '$ %s\n' "$1"; eval "$1"; echo; }
run 'KEY=$(curl -s localhost:$PORT/key/generate -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H "Content-Type: application/json" -d "{\"key_alias\": \"hidden-params$HP_TAG-$NAME\"}" | jq -r .key)'
declare -a IDS
for VARIANT in ${VARIANTS:-no-log plain redaction-header no-log-stream}; do
  MARK="pm$(openssl rand -hex 8)"; HDR=$S/run/hdr-$NAME-$VARIANT
  export MARK HDR
  case $VARIANT in
    no-log) run 'curl -s -D $HDR localhost:$PORT/v1/chat/completions -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" -d "{\"model\": \"gpt-mini\", \"messages\": [{\"role\": \"user\", \"content\": \"Write one short sentence about a lighthouse at night. ref $MARK\"}], \"no-log\": true}" | jq -c "{answer: .choices[0].message.content}"';;
    plain) run 'curl -s -D $HDR localhost:$PORT/v1/chat/completions -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" -d "{\"model\": \"gpt-mini\", \"messages\": [{\"role\": \"user\", \"content\": \"Write one short sentence about a lighthouse at night. ref $MARK\"}]}" | jq -c "{answer: .choices[0].message.content}"';;
    redaction-header) run 'curl -s -D $HDR localhost:$PORT/v1/chat/completions -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" -H "x-litellm-enable-message-redaction: true" -d "{\"model\": \"gpt-mini\", \"messages\": [{\"role\": \"user\", \"content\": \"Write one short sentence about a lighthouse at night. ref $MARK\"}]}" | jq -c "{answer: .choices[0].message.content}"';;
    plain-stream) run 'curl -sN -D $HDR localhost:$PORT/v1/chat/completions -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" -d "{\"model\": \"gpt-mini\", \"stream\": true, \"messages\": [{\"role\": \"user\", \"content\": \"Write one short sentence about a lighthouse at night. ref $MARK\"}]}" | sed -n "s/^data: //p" | grep -v "^\[DONE\]" | jq -rj ".choices[0].delta.content // empty"; echo';;
    no-log-stream) run 'curl -sN -D $HDR localhost:$PORT/v1/chat/completions -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" -d "{\"model\": \"gpt-mini\", \"stream\": true, \"messages\": [{\"role\": \"user\", \"content\": \"Write one short sentence about a lighthouse at night. ref $MARK\"}], \"no-log\": true}" | sed -n "s/^data: //p" | grep -v "^\[DONE\]" | jq -rj ".choices[0].delta.content // empty"; echo';;
  esac
  CALL_ID=$(grep -i '^x-litellm-call-id' $HDR | awk '{print $2}' | tr -d '\r')
  printf '%s: HTTP %s, x-litellm-call-id %s, prompt marker %s\n\n' "$VARIANT" "$(head -1 $HDR | awk '{print $2}')" "$CALL_ID" "$MARK"
  IDS+=("$VARIANT=$CALL_ID")
  rm -f $HDR
done
sleep 40
for pair in "${IDS[@]}"; do
  VARIANT=${pair%%=*} CALL_ID=${pair#*=}
  export CALL_ID
  echo "## $VARIANT"
  run 'jq -c --arg id $CALL_ID "select(.call_id == \$id) | {event, hidden_params_from, hidden_params: (.hidden_params // {} | with_entries(select(.value != \"redacted-by-litellm\"))), redacted_fields: [(.hidden_params // {}) | to_entries[] | select(.value == \"redacted-by-litellm\") | .key], prompt_marker_in_hidden_params: (.hidden_params_prompt_marks | length > 0), prompt_marker_in_event: (.prompt_marks | length > 0)}" $CB_EVENTS'
  run 'curl -s -u "$LANGFUSE_PUBLIC_KEY:$LANGFUSE_SECRET_KEY" "localhost:25405/api/public/observations?limit=100" | jq -c --arg id $CALL_ID "[.data[] | select(.metadata.litellm_call_id == \$id) | {name, hidden_params: (.metadata.hidden_params // {} | {custom_llm_provider, provider_response_model, litellm_call_id, _response_ms, callback_duration_ms})}]"'
done
