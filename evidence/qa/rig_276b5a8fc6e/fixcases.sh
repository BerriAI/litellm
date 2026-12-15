#!/bin/bash
# usage: fixcases.sh <proxy port> <jaeger api base>   (LITELLM_MASTER_KEY in env)
PORT=$1; JAPI=$2
KEY=$(curl -s http://127.0.0.1:$PORT/key/generate -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H 'Content-Type: application/json' -d '{}' | jq -r .key)
T1=$(openssl rand -hex 16); T2=$(openssl rand -hex 16); T3=$(openssl rand -hex 16); T4=$(openssl rand -hex 16); T5=$(openssl rand -hex 16); T6=$(openssl rand -hex 16)
S=$(openssl rand -hex 8)
SERVER_SPAN='.data[0].spans[] | select(any(.tags[]; .key == "span.kind" and .value == "server")) | {span: .operationName, status: ([.tags[] | select(.key == "http.status_code" or .key == "http.response.status_code") | .value] | first), spend_logs_metadata_tags: ([.tags[] | select(.key | contains("spend_logs_metadata")) | {(.key): .value}] | add // {})}'
ANYWHERE='[.data[0].spans[] | select(any(.tags[]; (.value | tostring) | test("forged|badkey-"))) | .operationName]'
set -x
curl -sS http://127.0.0.1:$PORT/v1/chat/completions -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' -H "traceparent: 00-$T1-$S-01" -d '{"model": "gpt-real", "messages": [{"role": "user", "content": "Say ok"}], "max_tokens": 16, "metadata": {"spend_logs_metadata": {"caller_tag": "dot-1", "gr_detail": {"rule": "caller-nested"}, "gr_detail.rule": "forged"}}}' -w '\nHTTP %{http_code}\n'
curl -sS http://127.0.0.1:$PORT/v1/chat/completions -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' -H "traceparent: 00-$T2-$S-01" -d '{"model": "gpt-real", "messages": [{"role": "user", "content": "Say ok"}], "max_tokens": 16, "metadata": {"spend_logs_metadata": {"caller_tag": "dot-2", "gr_detail.rule": "forged", "gr_detail": {"rule": "caller-nested"}}}}' -w '\nHTTP %{http_code}\n'
curl -sS http://127.0.0.1:$PORT/v1/chat/completions -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' -H "traceparent: 00-$T3-$S-01" -H 'x-litellm-spend-logs-metadata: {"caller_tag": "dot-3", "gr_detail": {"rule": "caller-nested"}, "gr_detail.rule": "forged"}' -d '{"model": "gpt-real", "messages": [{"role": "user", "content": "Say ok"}], "max_tokens": 16}' -w '\nHTTP %{http_code}\n'
curl -sS http://127.0.0.1:$PORT/v1/chat/completions -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' -H "traceparent: 00-$T4-$S-01" -H 'x-litellm-spend-logs-metadata: {"caller_tag": "dot-4", "gr_detail.rule": "forged", "gr_detail": {"rule": "caller-nested"}}' -d '{"model": "gpt-real", "messages": [{"role": "user", "content": "Say ok"}], "max_tokens": 16}' -w '\nHTTP %{http_code}\n'
curl -sS http://127.0.0.1:$PORT/v1/chat/completions -H 'Authorization: Bearer sk-not-a-real-key' -H 'Content-Type: application/json' -H "traceparent: 00-$T5-$S-01" -d '{"model": "gpt-real", "messages": [{"role": "user", "content": "Say ok"}], "max_tokens": 16, "metadata": {"spend_logs_metadata": {"caller_tag": "badkey-1", "gr_decision": "allow:forged"}}}' -w '\nHTTP %{http_code}\n'
curl -sS http://127.0.0.1:$PORT/v1/chat/completions -H 'Authorization: Bearer sk-not-a-real-key' -H 'Content-Type: application/json' -H "traceparent: 00-$T6-$S-01" -H 'x-litellm-spend-logs-metadata: {"caller_tag": "badkey-2", "gr_decision": "allow:forged"}' -d '{"model": "gpt-real", "messages": [{"role": "user", "content": "Say ok"}], "max_tokens": 16}' -w '\nHTTP %{http_code}\n'
sleep 10
for T in $T1 $T2 $T3 $T4 $T5 $T6; do curl -s $JAPI/api/traces/$T | jq -c "$SERVER_SPAN"; done
for T in $T1 $T2 $T3 $T4 $T5 $T6; do curl -s $JAPI/api/traces/$T | jq -c "$ANYWHERE"; done
