#!/bin/bash
# Silent model shadow cases for a no-log request on a proxy with no_log_mode: redact. Each case mints its own virtual
# key (some with key metadata litellm_disabled_callbacks), sends one request to a model group that has a silent_model,
# then, after the loggers flush, reads what the admin sees for the primary call and its shadow: /spend/logs,
# Prometheus /metrics, Langfuse, Jaeger (OTel v2), the admin's own callback, and, for the guardrail model pairs, what
# the admin's Generic Guardrail API service received for each call.
# Usage: [TAG=<alias suffix>] shadis7.sh <proxy port> <run name> <leg> <case ids...|all>
PORT=$1 NAME=$2 LEG=$3
shift 3
S=/private/tmp/claude-501/-Users-yucheng/48f7546b-b4b2-44fa-aa5b-9de4487efbcf/scratchpad/qa7r
export LITELLM_MASTER_KEY=$(cat $S/sec/mk)
export LANGFUSE_PUBLIC_KEY=$(grep '^LF_PK=' $S/sec/lf.env | cut -d= -f2) LANGFUSE_SECRET_KEY=$(grep '^LF_SK=' $S/sec/lf.env | cut -d= -f2)
export PORT NAME LEG
export CB_EVENTS=$S/run/$NAME/cb/events.jsonl GR_CALLS=$S/run/gr/guardrail-calls.jsonl
run() { printf '$ %s\n' "$1"; eval "$1"; echo; }
# id|surface|model group|no-log|x-litellm-disable-callbacks value|key metadata litellm_disabled_callbacks (JSON list)|x-tenant-id|stream
CASES='A1|responses|resp-primary|1|langfuse|||0
A2|responses|resp-primary|1||||0
A3|messages|msg-primary|1|langfuse|||0
A4|messages|msg-primary|1||||0
A5|responses|resp-primary|0|langfuse|||0
A6|messages|msg-primary|0|langfuse|||0
B1|responses|resp-primary|1|langfuse|["prometheus"]||0
B2|messages|msg-primary|1|langfuse|["prometheus"]||0
B3|responses|resp-primary|1||["prometheus"]||0
B4|messages|msg-primary|1||["prometheus"]||0
C1|responses|resp-primary|1| Langfuse , PROMETHEUS |||0
C2|messages|msg-xprimary|1|langfuse|||0
C3|responses|resp-primary|1|langfuse|||1
C4|responses|resp-badshadow|1|langfuse|||0
G1|responses|resp-g-primary|1|langfuse||1|0
G2|responses|resp-g-primary|1|||1|0
G3|responses|resp-g-primary|0|langfuse||1|0
G4|messages|msg-g-primary|1|langfuse||1|0
G5|messages|msg-g-primary|1|||1|0
G6|messages|msg-g-primary|0|langfuse||1|0
M1|responses|resp-primary|1|langfuse|["prometheus", 123, null]||0
M2|messages|msg-primary|1|langfuse|["prometheus", 123, null]||0
M3|responses|resp-primary|1||["prometheus", 123, null]||0
M4|messages|msg-primary|1||["prometheus", 123, null]||0
M5|responses|resp-primary|1|langfuse|[" Prometheus ", 123, null, {"name": "x"}]||0
M6|messages|msg-g-primary|1|langfuse|["prometheus", 123, null]|1|0
M7|responses|resp-primary|1|langfuse|["otel", 123, null]||0
M8|messages|msg-primary|1|langfuse|["otel", 123, null]||0
O1|responses|resp-primary|1|otel|||0
O2|responses|resp-primary|1|langfuse|["otel"]||0
O3|responses|resp-primary|0||["otel"]||0
O4|responses|resp-primary|0|otel|||0'
WANT=" $* "
declare -a DONE
while IFS='|' read -r ID SURFACE MODEL NOLOG DISV KEYMETA TENANT STREAM; do
  [ "$WANT" = " all " ] || [[ "$WANT" == *" $ID "* ]] || continue
  ALIAS="$ID-$NAME${TAG:-}" MARK="pm$(openssl rand -hex 8)" HDR=$S/run/hdr-$NAME-$ID
  export ALIAS MARK HDR
  H=''
  [ -n "$DISV" ] && H="$H -H \"x-litellm-disable-callbacks: $DISV\""
  [ "$TENANT" = 1 ] && H="$H -H \"x-tenant-id: tenant-42\""
  NL='' ; [ "$NOLOG" = 1 ] && NL=', \"no-log\": true'
  ST='' ; [ "$STREAM" = 1 ] && ST=', \"stream\": true'
  echo "## $ID: $SURFACE to $MODEL, no-log=$NOLOG, x-litellm-disable-callbacks='$DISV', key litellm_disabled_callbacks='$KEYMETA', x-tenant-id=$TENANT, stream=$STREAM"
  if [ -n "$KEYMETA" ]; then
    KM_ESC=$(printf '%s' "$KEYMETA" | sed 's/"/\\"/g')
    run "KEY=\$(curl -s localhost:\$PORT/key/generate -H \"Authorization: Bearer \$LITELLM_MASTER_KEY\" -H \"Content-Type: application/json\" -d \"{\\\"key_alias\\\": \\\"\$ALIAS\\\", \\\"metadata\\\": {\\\"litellm_disabled_callbacks\\\": $KM_ESC}}\" | jq -r .key)"
    run 'curl -s "localhost:$PORT/key/info?key=$KEY" -H "Authorization: Bearer $LITELLM_MASTER_KEY" | jq -c "{key_alias: .info.key_alias, metadata: .info.metadata}"'
  else
    run 'KEY=$(curl -s localhost:$PORT/key/generate -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H "Content-Type: application/json" -d "{\"key_alias\": \"$ALIAS\"}" | jq -r .key)'
  fi
  if [ "$SURFACE" = responses ] && [ "$STREAM" = 1 ]; then
    run "curl -sN -D \$HDR localhost:\$PORT/v1/responses -H \"Authorization: Bearer \$KEY\" -H \"Content-Type: application/json\"$H -d \"{\\\"model\\\": \\\"$MODEL\\\", \\\"input\\\": \\\"Write one short sentence about a lighthouse at night. ref \$MARK\\\"$NL$ST}\" | grep -oE '\"type\":\"response\\.(created|output_text\\.done|completed)\"' | sort | uniq -c"
  elif [ "$SURFACE" = responses ]; then
    run "curl -s -D \$HDR localhost:\$PORT/v1/responses -H \"Authorization: Bearer \$KEY\" -H \"Content-Type: application/json\"$H -d \"{\\\"model\\\": \\\"$MODEL\\\", \\\"input\\\": \\\"Write one short sentence about a lighthouse at night. ref \$MARK\\\"$NL}\" | jq -c \"{model, status, answer: ([.output[]? | select(.type == \\\"message\\\") | .content[]?.text] | join(\\\"\\\"))}\""
  else
    run "curl -s -D \$HDR localhost:\$PORT/v1/messages -H \"Authorization: Bearer \$KEY\" -H \"Content-Type: application/json\"$H -d \"{\\\"model\\\": \\\"$MODEL\\\", \\\"max_tokens\\\": 200, \\\"messages\\\": [{\\\"role\\\": \\\"user\\\", \\\"content\\\": \\\"Write one short sentence about a lighthouse at night. ref \$MARK\\\"}]$NL}\" | jq -c \"{model, stop_reason, answer: ([.content[]? | select(.type == \\\"text\\\") | .text] | join(\\\"\\\"))}\""
  fi
  CALL_ID=$(grep -i '^x-litellm-call-id' $HDR | awk '{print $2}' | tr -d '\r')
  printf 'HTTP %s, x-litellm-call-id %s, MARK=%s\n\n' "$(head -1 $HDR | awk '{print $2}')" "$CALL_ID" "$MARK"
  rm -f $HDR
  DONE+=("$ID|$ALIAS|$KEY|$MARK|$TENANT|$CALL_ID")
done <<< "$CASES"
sleep 50
for item in "${DONE[@]}"; do
  IFS='|' read -r ID ALIAS KEY MARK TENANT CALL_ID <<< "$item"
  export ALIAS KEY MARK CALL_ID
  echo "## $ID: what the admin sees"
  run 'curl -s "localhost:$PORT/spend/logs?api_key=$KEY" -H "Authorization: Bearer $LITELLM_MASTER_KEY" | jq -c "[.[] | {model_group, is_silent_experiment: .metadata.is_silent_experiment, status, spend, content_free: ((.messages == {}) and (.response == {}) and (.proxy_server_request == {}))}] | sort_by(.model_group)"'
  run 'curl -s localhost:$PORT/metrics/ -H "Authorization: Bearer $LITELLM_MASTER_KEY" | grep "api_key_alias=\"$ALIAS\"" | grep -E "^litellm_requests_metric_total" | sed -E "s/^([a-z_]+)\{.*requested_model=\"([^\"]*)\".*\} (.*)$/\1 requested_model=\2 \3/" | sort'
  if [ "$ID" = C4 ]; then
    run 'curl -s localhost:$PORT/metrics/ -H "Authorization: Bearer $LITELLM_MASTER_KEY" | grep -E "^litellm_[a-z_]*fail[a-z_]*_total\{" | grep -E "shadow-badkey|api_key_alias=\"$ALIAS\"" | sed -E "s/^([a-z_]+)\{.*(requested_model|model_group)=\"([^\"]*)\".*\} (.*)$/\1 \2=\3 \4/" | sort | uniq'
  fi
  run 'curl -s -u "$LANGFUSE_PUBLIC_KEY:$LANGFUSE_SECRET_KEY" "localhost:27505/api/public/observations?name=litellm:$ALIAS&limit=50" | jq -c "[.data[] | {model, is_silent_experiment: (.metadata.is_silent_experiment // false), level, input: (.input | tostring | .[0:60])}] | sort_by(.is_silent_experiment)"'
  run 'curl -s "localhost:27504/api/traces?service=qa7-$NAME&lookback=1h&limit=100&tags=%7B%22litellm.metadata.user_api_key_alias%22%3A%22$ALIAS%22%7D" | jq -c "[.data[] | .spans[] | .operationName | select(test(\"^(chat|responses|messages|anthropic_messages) \"))] | sort"'
  run 'jq -c --arg a "$ALIAS" "select(.key_alias == \$a) | {event, model_group, is_silent_experiment, slo_messages: .slo_messages[0:60]}" $CB_EVENTS | sort'
  run 'curl -s "localhost:$PORT/spend/logs?api_key=$KEY" -H "Authorization: Bearer $LITELLM_MASTER_KEY" | grep -c "$MARK"; curl -s -u "$LANGFUSE_PUBLIC_KEY:$LANGFUSE_SECRET_KEY" "localhost:27505/api/public/observations?name=litellm:$ALIAS&limit=50" | grep -c "$MARK"; jq -c --arg a "$ALIAS" --arg m "$MARK" "select(.key_alias == \$a and (.prompt_marks | index(\$m)))" $CB_EVENTS | wc -l | tr -d " "'
  if [ "$TENANT" = 1 ]; then
    echo "# the admin's guardrail service, calls for this key: the primary is the call id the client got in x-litellm-call-id ($CALL_ID), the other call is the shadow"
    run 'jq -c --arg a "$ALIAS" --arg leg "$LEG" --arg cid "$CALL_ID" "select(.leg == \$leg and .key_alias == \$a) | {call: (if .litellm_call_id == \$cid then \"primary\" else \"shadow\" end), input_type, request_headers}" $GR_CALLS | sort'
  fi
done
