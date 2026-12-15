#!/bin/bash
# usage: headline.sh <proxy port> <jaeger api base>   (LITELLM_MASTER_KEY in env)
PORT=$1; JAPI=$2
KEY=$(curl -s http://127.0.0.1:$PORT/key/generate -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H 'Content-Type: application/json' -d '{}' | jq -r .key)
TRACE_ALLOW=$(openssl rand -hex 16); SPAN_ALLOW=$(openssl rand -hex 8)
TRACE_BLOCK=$(openssl rand -hex 16); SPAN_BLOCK=$(openssl rand -hex 8)
SERVER_SPAN='.data[0].spans[] | select(any(.tags[]; .key == "span.kind" and .value == "server")) | {span: .operationName, spend_logs_metadata_tags: ([.tags[] | select(.key | contains("spend_logs_metadata")) | {(.key): .value}] | add // {})}'
OTHER_SPANS='[.data[0].spans[] | select(any(.tags[]; .key | contains("spend_logs_metadata")) and (any(.tags[]; .key == "span.kind" and .value == "server") | not)) | .operationName]'
set -x
curl -sS http://127.0.0.1:$PORT/v1/chat/completions -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" -H "traceparent: 00-$TRACE_ALLOW-$SPAN_ALLOW-01" -d '{"model": "gpt-real", "messages": [{"role": "user", "content": "Say ok"}], "max_tokens": 16, "metadata": {"spend_logs_metadata": {"caller_tag": "tag-1", "caller_private": "unlisted"}}, "guardrails": ["post-call-decision-guardrail"]}' -w '\nHTTP %{http_code}, x-litellm-applied-guardrails: %header{x-litellm-applied-guardrails}\n'
curl -sS http://127.0.0.1:$PORT/v1/chat/completions -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" -H "traceparent: 00-$TRACE_BLOCK-$SPAN_BLOCK-01" -d '{"model": "gpt-real", "messages": [{"role": "user", "content": "Say ok"}], "max_tokens": 16, "metadata": {"spend_logs_metadata": {"caller_tag": "block-1", "caller_private": "unlisted"}}}' -w '\nHTTP %{http_code}\n'
sleep 10
curl -s $JAPI/api/traces/$TRACE_ALLOW | jq -c "$SERVER_SPAN"
curl -s $JAPI/api/traces/$TRACE_ALLOW | jq -c "$OTHER_SPANS"
curl -s $JAPI/api/traces/$TRACE_BLOCK | jq -c "$SERVER_SPAN"
curl -s $JAPI/api/traces/$TRACE_BLOCK | jq -c "$OTHER_SPANS"
