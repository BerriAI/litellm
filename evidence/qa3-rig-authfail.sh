#!/bin/bash
# A "no-log" request with a virtual key the proxy does not know: rejected at auth, before the request is set up.
# Usage: authfail.sh <proxy port> <run name>
PORT=$1 NAME=$2
S=$SCRATCH/qa3r
export LANGFUSE_PUBLIC_KEY=$(grep '^LF_PK=' $S/sec/lf.env | cut -d= -f2) LANGFUSE_SECRET_KEY=$(grep '^LF_SK=' $S/sec/lf.env | cut -d= -f2)
export PORT NAME MARK="pm$(openssl rand -hex 8)" CB_EVENTS=$S/run/$NAME/cb/events.jsonl
run() { printf '$ %s\n' "$1"; eval "$1"; echo; }
run 'curl -s -w "\nHTTP %{http_code}\n" localhost:$PORT/v1/chat/completions -H "Authorization: Bearer <redacted>" -H "Content-Type: application/json" -d "{\"model\": \"gpt-mini\", \"messages\": [{\"role\": \"user\", \"content\": \"Write one short sentence about a lighthouse at night. ref $MARK\"}], \"no-log\": true}"'
sleep 30
run 'curl -s -u "$LANGFUSE_PUBLIC_KEY:$LANGFUSE_SECRET_KEY" "localhost:29405/api/public/observations?limit=100" | jq -c --arg m "$MARK" "[.data[] | select(.input | tostring | contains(\$m)) | {name, level, input: (.input | tostring | .[0:110])}]"'
run 'grep -h "$MARK" $CB_EVENTS | jq -c "{event, status, prompt_marks}"'
