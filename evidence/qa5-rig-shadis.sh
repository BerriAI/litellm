#!/bin/bash
# Silent model shadow and x-litellm-disable-callbacks: a developer's request to a model group that has a silent_model,
# sent "no-log": true with the header naming the Langfuse logger, the same request without the header, and a plain
# request with the header. Then, for each request, what the admin sees for the primary call and its shadow in
# /spend/logs, Prometheus, Langfuse, Jaeger, and the admin's own callback.
# Usage: shadis.sh <proxy port> <run name> <responses|messages>
PORT=$1 NAME=$2 SURFACE=$3
S=/private/tmp/claude-501/-Users-yucheng/48f7546b-b4b2-44fa-aa5b-9de4487efbcf/scratchpad/qa5r
export LITELLM_MASTER_KEY=$(cat $S/sec/mk)
export LANGFUSE_PUBLIC_KEY=$(grep '^LF_PK=' $S/sec/lf.env | cut -d= -f2) LANGFUSE_SECRET_KEY=$(grep '^LF_SK=' $S/sec/lf.env | cut -d= -f2)
export PORT NAME SURFACE
export CB_EVENTS=$S/run/$NAME/cb/events.jsonl
run() { printf '$ %s\n' "$1"; eval "$1"; echo; }
declare -a DONE
for VARIANT in no-log+disable-langfuse no-log plain+disable-langfuse; do
  ALIAS="shadis-$SURFACE-$VARIANT-$NAME" MARK="pm$(openssl rand -hex 8)" HDR=$S/run/hdr-$NAME-$SURFACE-$VARIANT
  case $VARIANT in *disable*) DIS='-H "x-litellm-disable-callbacks: langfuse"';; *) DIS='';; esac
  case $VARIANT in no-log*) NL=', \"no-log\": true';; *) NL='';; esac
  export ALIAS MARK HDR
  echo "## $SURFACE, $VARIANT"
  run 'KEY=$(curl -s localhost:$PORT/key/generate -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H "Content-Type: application/json" -d "{\"key_alias\": \"$ALIAS\"}" | jq -r .key)'
  if [ "$SURFACE" = responses ]; then
    run "curl -s -D \$HDR localhost:\$PORT/v1/responses -H \"Authorization: Bearer \$KEY\" -H \"Content-Type: application/json\" $DIS -d \"{\\\"model\\\": \\\"resp-primary\\\", \\\"input\\\": \\\"Write one short sentence about a lighthouse at night. ref \$MARK\\\"$NL}\" | jq -c \"{model, answer: ([.output[]? | select(.type == \\\"message\\\") | .content[]?.text] | join(\\\"\\\"))}\""
  else
    run "curl -s -D \$HDR localhost:\$PORT/v1/messages -H \"Authorization: Bearer \$KEY\" -H \"Content-Type: application/json\" $DIS -d \"{\\\"model\\\": \\\"msg-primary\\\", \\\"max_tokens\\\": 200, \\\"messages\\\": [{\\\"role\\\": \\\"user\\\", \\\"content\\\": \\\"Write one short sentence about a lighthouse at night. ref \$MARK\\\"}]$NL}\" | jq -c \"{model, answer: ([.content[]? | select(.type == \\\"text\\\") | .text] | join(\\\"\\\"))}\""
  fi
  printf 'HTTP %s, x-litellm-call-id %s\n\n' "$(head -1 $HDR | awk '{print $2}')" "$(grep -i '^x-litellm-call-id' $HDR | awk '{print $2}' | tr -d '\r')"
  rm -f $HDR
  DONE+=("$VARIANT|$ALIAS|$KEY|$MARK")
done
sleep 50
for item in "${DONE[@]}"; do
  IFS='|' read -r VARIANT ALIAS KEY MARK <<< "$item"
  export ALIAS KEY MARK
  echo "## $SURFACE, $VARIANT: what the admin sees"
  run 'curl -s "localhost:$PORT/spend/logs?api_key=$KEY" -H "Authorization: Bearer $LITELLM_MASTER_KEY" | jq -c "[.[] | {model_group, is_silent_experiment: .metadata.is_silent_experiment, status, spend}] | sort_by(.model_group)"'
  run 'curl -s localhost:$PORT/metrics/ -H "Authorization: Bearer $LITELLM_MASTER_KEY" | grep "api_key_alias=\"$ALIAS\"" | grep -E "^litellm_requests_metric_total" | sed -E "s/^([a-z_]+)\{.*requested_model=\"([^\"]*)\".*\} (.*)$/\1 requested_model=\2 \3/" | sort'
  run 'curl -s -u "$LANGFUSE_PUBLIC_KEY:$LANGFUSE_SECRET_KEY" "localhost:25405/api/public/observations?limit=100" | jq -c --arg n "litellm:$ALIAS" "[.data[] | select(.name == \$n) | {model, is_silent_experiment: (.metadata.is_silent_experiment // false), input: (.input | tostring | .[0:70])}]"'
  run 'curl -s "localhost:25404/api/traces?service=qa5-$NAME&lookback=1h&limit=3000" | jq -c --arg a "$ALIAS" "[.data[] | select([.spans[].tags[]? | select(.value == \$a)] | length > 0) | [.spans[] | .operationName | select(test(\"^(chat|responses|messages) \"))] | sort[]]"'
  run 'jq -c --arg a "$ALIAS" "select(.key_alias == \$a) | {event, model_group, is_silent_experiment, slo_messages: .slo_messages[0:60]}" $CB_EVENTS | sort'
  run 'for src in "spend/logs?api_key=$KEY"; do curl -s "localhost:$PORT/$src" -H "Authorization: Bearer $LITELLM_MASTER_KEY"; done | grep -c "$MARK"; curl -s -u "$LANGFUSE_PUBLIC_KEY:$LANGFUSE_SECRET_KEY" "localhost:25405/api/public/observations?limit=100" | grep -c "$MARK"'
done
