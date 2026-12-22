#!/usr/bin/env bash
# extras.sh -- settings forms: env var only (both legs), YAML + env var (head), a non-list setting and a bad entry (head).
set -u
R=~/rig-qa93c
export LITELLM_MASTER_KEY=$(cat $R/mk)
run() { printf '$ %s\n' "$1"; eval "$1"; }
bash $R/stop.sh base-a-unset head-a-unset
timeout 500 bash $R/boot.sh base env 24630 & timeout 500 bash $R/boot.sh head env 24640 & wait
echo "### env var only: LITELLM_OTEL_SERVER_SPAN_METADATA_KEYS=spend_logs_metadata.caller_tag,spend_logs_metadata.key_tag, no YAML list"
ONLY=core timeout 600 bash $R/cases.sh head 24640 env > $R/cases-head-env-core.log 2>&1 & ONLY=core timeout 600 bash $R/cases.sh base 24630 env > $R/cases-base-env-core.log 2>&1 & wait
for l in head base; do echo "## $l env"; grep -E "^== C1 |^== C2 |^== C3 |^\{\"server" $R/cases-$l-env-core.log | head -8; done
bash $R/stop.sh base-a-env head-a-env
timeout 500 bash $R/boot.sh head yamlenv 24640 & timeout 500 bash $R/boot.sh head bad5 24641 & timeout 500 bash $R/boot.sh head badentry 24642 & wait
for spec in "yamlenv 24640" "bad5 24641" "badentry 24642"; do
  set -- $spec; M=$1; PORT=$2; J=24621
  TRACE=$(openssl rand -hex 16); TP="00-$TRACE-$(openssl rand -hex 8)-01"
  echo; echo "### head $M on :$PORT"
  grep -A3 server_span_metadata_keys $R/head-a-$M/config.yaml | head -4
  VK=$(curl -s http://127.0.0.1:$PORT/key/generate -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H 'content-type: application/json' -d '{"metadata": {"spend_logs_metadata": {"key_tag": "from-key"}}}' | jq -r .key)
  run "curl -sS http://127.0.0.1:$PORT/v1/chat/completions -H 'Authorization: Bearer $VK' -H 'content-type: application/json' -H 'traceparent: $TP' -o /dev/null -w 'HTTP %{http_code}\n' -d '{\"model\": \"gpt-real\", \"messages\": [{\"role\": \"user\", \"content\": \"say ok\"}], \"max_tokens\": 3, \"metadata\": {\"spend_logs_metadata\": {\"caller_tag\": \"tag-$M\"}}}'" | sed "s/$VK/\$VK/"
  sleep 6
  run "curl -s http://127.0.0.1:$J/api/traces/$TRACE | jq -c '[.data[0].spans[] | select(any(.tags[]; .key==\"span.kind\" and .value==\"server\")) | {name: .operationName, values: ([.tags[] | select(.key|startswith(\"litellm.metadata.spend_logs_metadata.\")) | {(.key|ltrimstr(\"litellm.metadata.spend_logs_metadata.\")): .value}] | add)}]'"
  echo "proxy log lines naming server_span_metadata_keys: $(grep -c 'server_span_metadata_keys' $R/head-a-$M/proxy.log)"
  grep 'server_span_metadata_keys' $R/head-a-$M/proxy.log | sed 's/^.*\(server_span_metadata_keys[^\x1b]*\).*$/\1/' | sort | uniq -c | head -3
done
bash $R/stop.sh head-a-yamlenv head-a-bad5 head-a-badentry
echo extras-done
