#!/usr/bin/env bash
# extras2.sh LEG PORT LABEL -- files, speech, images, realtime call failure, fine-tuning list
set -u
LEG=$1 PORT=$2 LABEL=${3:-set}
R=~/rig-qa93b
J=$([ "$LEG" = base ] && echo 24611 || echo 24621)
P=http://127.0.0.1:$PORT
export LITELLM_MASTER_KEY=$(cat $R/mk)
OUT=$R/out-$LEG-$LABEL; mkdir -p $OUT
run() { printf '$ %s\n' "$1"; eval "$1"; }
newtrace() { TRACE=$(openssl rand -hex 16); TP="00-$TRACE-$(openssl rand -hex 8)-01"; }
F='[.data[0].spans[] | {name: .operationName, server: any(.tags[]; .key=="span.kind" and .value=="server"), values: ([.tags[] | select(.key|startswith("litellm.metadata.spend_logs_metadata.")) | {(.key|ltrimstr("litellm.metadata.spend_logs_metadata.")): .value}] | add)}] | {server: [.[] | select(.server) | {name, values}], other_spans_with_values: ([.[] | select((.server|not) and .values != null)] | length), span_count: length}'
span() {
  for i in $(seq 1 40); do
    n=$(curl -s http://127.0.0.1:$J/api/traces/$TRACE | jq '[.data[0].spans[]? | select(any(.tags[]; .key=="span.kind" and .value=="server"))] | length' 2>/dev/null)
    [ "${n:-0}" -ge 1 ] && break; sleep 1
  done
  sleep 2
  run "curl -s http://127.0.0.1:$J/api/traces/$TRACE | jq -c \"\$F\""
  curl -s http://127.0.0.1:$J/api/traces/$TRACE > $OUT/trace-$CASE.json
}
VK=$(curl -s $P/key/generate -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H 'content-type: application/json' -d '{"metadata": {"spend_logs_metadata": {"key_tag": "from-key"}}}' | jq -r .key); export VK
T=$(openssl rand -hex 3)
hd() { echo; echo "== $1 [$LEG $LABEL] trace=$TRACE"; }
printf '{"custom_id": "r1", "method": "POST", "url": "/v1/chat/completions", "body": {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]}}\n' > $OUT/batch.jsonl

CASE=x01_file_upload; newtrace; hd "X1 POST /v1/files (upload to OpenAI)"
run "curl -sS $P/v1/files -H \"Authorization: Bearer \$VK\" -H 'traceparent: $TP' -H 'x-litellm-spend-logs-metadata: {\"cost_center\": \"cc-$T-x1\"}' -F purpose=batch -F custom_llm_provider=openai -F file=@$OUT/batch.jsonl -o $OUT/$CASE.body -w 'HTTP %{http_code}\n'"
FID=$(jq -r .id $OUT/$CASE.body); jq -c '{object, purpose, status, error: .error.message}' $OUT/$CASE.body; span
CASE=x02_file_get; newtrace; hd "X2 GET /v1/files/{id}"
run "curl -sS '$P/v1/files/$FID?provider=openai' -H \"Authorization: Bearer \$VK\" -H 'traceparent: $TP' -H 'x-litellm-spend-logs-metadata: {\"cost_center\": \"cc-$T-x2\"}' -o $OUT/$CASE.body -w 'HTTP %{http_code}\n'"
jq -c '{object, purpose, error: .error.message}' $OUT/$CASE.body; span
CASE=x03_file_content; newtrace; hd "X3 GET /v1/files/{id}/content"
run "curl -sS '$P/v1/files/$FID/content?provider=openai' -H \"Authorization: Bearer \$VK\" -H 'traceparent: $TP' -H 'x-litellm-spend-logs-metadata: {\"cost_center\": \"cc-$T-x3\"}' -o $OUT/$CASE.body -w 'HTTP %{http_code}\n'"
head -c 80 $OUT/$CASE.body; echo; span
CASE=x04_file_delete; newtrace; hd "X4 DELETE /v1/files/{id}"
run "curl -sS -X DELETE '$P/v1/files/$FID?provider=openai' -H \"Authorization: Bearer \$VK\" -H 'traceparent: $TP' -H 'x-litellm-spend-logs-metadata: {\"cost_center\": \"cc-$T-x4\"}' -o $OUT/$CASE.body -w 'HTTP %{http_code}\n'"
jq -c '{deleted, error: .error.message}' $OUT/$CASE.body; span
CASE=x05_speech; newtrace; hd "X5 POST /v1/audio/speech (real gpt-4o-mini-tts)"
run "curl -sS $P/v1/audio/speech -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -o $OUT/$CASE.mp3 -w 'HTTP %{http_code} %{size_download} bytes\n' -d '{\"model\": \"tts-real\", \"input\": \"ok\", \"voice\": \"alloy\", \"metadata\": {\"spend_logs_metadata\": {\"cost_center\": \"cc-$T-x5\"}}}'"
span
CASE=x06_image; newtrace; hd "X6 POST /v1/images/generations (real gpt-image-1)"
run "curl -sS $P/v1/images/generations -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: $TP' -o $OUT/$CASE.body -w 'HTTP %{http_code}\n' -d '{\"model\": \"img-real\", \"prompt\": \"a small red square\", \"size\": \"1024x1024\", \"quality\": \"low\", \"metadata\": {\"spend_logs_metadata\": {\"cost_center\": \"cc-$T-x6\"}}}'"
jq -c '{n: (.data|length), error: .error.message}' $OUT/$CASE.body; span
CASE=x07_realtime_call_fail; newtrace; hd "X7 POST /v1/realtime/calls with a client secret and an SDP offer OpenAI refuses"
SECRET=$(curl -s $P/v1/realtime/client_secrets -H "Authorization: Bearer $VK" -H 'content-type: application/json' -d '{"session": {"type": "realtime", "model": "rt-real"}}' | jq -r .value); export SECRET
run "curl -sS '$P/v1/realtime/calls' -H \"Authorization: Bearer \$SECRET\" -H 'content-type: application/sdp' -H 'traceparent: $TP' -H 'x-litellm-spend-logs-metadata: {\"cost_center\": \"cc-$T-x7\"}' --data-binary 'v=0' -o $OUT/$CASE.body -w 'HTTP %{http_code}\n'"
head -c 200 $OUT/$CASE.body; echo; span
CASE=x08_ft_list; newtrace; hd "X8 GET /v1/fine_tuning/jobs"
run "curl -sS '$P/v1/fine_tuning/jobs?custom_llm_provider=openai' -H \"Authorization: Bearer \$VK\" -H 'traceparent: $TP' -H 'x-litellm-spend-logs-metadata: {\"cost_center\": \"cc-$T-x8\"}' -o $OUT/$CASE.body -w 'HTTP %{http_code}\n'"
head -c 200 $OUT/$CASE.body; echo; span
