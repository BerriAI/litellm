#!/usr/bin/env bash
# scale_key.sh LEG PORT_A PORT_B -- change the key's stored key_tag through instance A, then call through B
set -u
LEG=$1 PA=$2 PB=$3
R=~/rig-qa93b
J=$([ "$LEG" = base ] && echo 24611 || echo 24621)
export LITELLM_MASTER_KEY=$(cat $R/mk)
run() { printf '$ %s\n' "$1"; eval "$1"; }
VK=$(curl -s http://127.0.0.1:$PA/key/generate -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H 'content-type: application/json' -d '{"metadata": {"spend_logs_metadata": {"key_tag": "v1"}}}' | jq -r .key); export VK
F='[.data[0].spans[] | select(any(.tags[]; .key=="span.kind" and .value=="server")) | {name: .operationName, key_tag: ([.tags[] | select(.key=="litellm.metadata.spend_logs_metadata.key_tag") | .value][0]), cost_center: ([.tags[] | select(.key=="litellm.metadata.spend_logs_metadata.cost_center") | .value][0])}]'
call() { # $1 port $2 tag
  TRACE=$(openssl rand -hex 16)
  run "curl -s http://127.0.0.1:$1/v1/chat/completions -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'traceparent: 00-$TRACE-$(openssl rand -hex 8)-01' -d '{\"model\": \"gpt-real\", \"max_tokens\": 3, \"messages\": [{\"role\": \"user\", \"content\": \"ok $2\"}], \"metadata\": {\"spend_logs_metadata\": {\"cost_center\": \"$2\"}}}' | jq -r .id | tee /tmp/qa93b-rid"
  echo "$2 $(cat /tmp/qa93b-rid) $TRACE" >> $R/scale-$LEG.ids
}
: > $R/scale-$LEG.ids
echo "== calls through A ($PA) and B ($PB) with key_tag v1"
call $PA sc-$LEG-a1; call $PB sc-$LEG-b1
echo "== key_tag changed to v2 through A"
run "curl -s http://127.0.0.1:$PA/key/update -H \"Authorization: Bearer \$LITELLM_MASTER_KEY\" -H 'content-type: application/json' -d '{\"key\": \"'\$VK'\", \"metadata\": {\"spend_logs_metadata\": {\"key_tag\": \"v2\"}}}' | jq -c '{key_alias, metadata}'"
call $PB sc-$LEG-b2; call $PA sc-$LEG-a2
sleep 70
echo "== after the key cache TTL"
call $PB sc-$LEG-b3
sleep 25
echo "== each call: span key_tag vs the spend log's key_tag (via /spend/logs)"
while read tag rid trace; do
  s=$(curl -s http://127.0.0.1:$J/api/traces/$trace | jq -c "$F")
  l=$(curl -s "http://127.0.0.1:$PA/spend/logs?request_id=$rid" -H "Authorization: Bearer $LITELLM_MASTER_KEY" | jq -c '[.[] | .metadata.spend_logs_metadata | {key_tag, cost_center}]')
  echo "$tag span=$s spend_log=$l"
done < $R/scale-$LEG.ids
