#!/bin/bash
# A "no-log" Responses request to the model with a silent_model, with x-litellm-disable-callbacks: langfuse, sent with a
# virtual key the proxy does not know: rejected at auth before the request is set up (the same handler as the chaos
# run's failures while Postgres was paused). Then the same without the header. Usage: authfail5.sh <proxy port> <run name>
PORT=$1 NAME=$2
S=/private/tmp/claude-501/-Users-yucheng/48f7546b-b4b2-44fa-aa5b-9de4487efbcf/scratchpad/qa5r
export LANGFUSE_PUBLIC_KEY=$(grep '^LF_PK=' $S/sec/lf.env | cut -d= -f2) LANGFUSE_SECRET_KEY=$(grep '^LF_SK=' $S/sec/lf.env | cut -d= -f2)
export PORT NAME CB_EVENTS=$S/run/$NAME/cb/events.jsonl UNKNOWN_KEY="sk-qa5-unknown-$(openssl rand -hex 6)"
run() { printf '$ %s\n' "$1"; eval "$1"; echo; }
declare -a MARKS
for VARIANT in no-log+disable-langfuse no-log; do
  MARK="pm$(openssl rand -hex 8)"; export MARK
  case $VARIANT in *disable*) DIS='-H "x-litellm-disable-callbacks: langfuse"';; *) DIS='';; esac
  echo "## $VARIANT, unknown virtual key"
  run 'curl -s -w "\nHTTP %{http_code}\n" localhost:$PORT/v1/responses -H "Authorization: Bearer $UNKNOWN_KEY" -H "Content-Type: application/json" '"$DIS"' -d "{\"model\": \"resp-primary\", \"input\": \"Write one short sentence about a lighthouse at night. ref $MARK\", \"no-log\": true}"'
  MARKS+=("$VARIANT=$MARK")
done
sleep 30
for pair in "${MARKS[@]}"; do
  VARIANT=${pair%%=*} MARK=${pair#*=}; export MARK
  echo "## $VARIANT: what the admin sees"
  run 'curl -s -u "$LANGFUSE_PUBLIC_KEY:$LANGFUSE_SECRET_KEY" "localhost:25405/api/public/observations?limit=100" | jq -c --arg m "$MARK" "[.data[] | select(.input | tostring | contains(\$m)) | {name, level, input: (.input | tostring | .[0:110])}]"'
  run 'grep -h "$MARK" $CB_EVENTS | jq -c "{event, model_group, prompt_marks}"'
done
