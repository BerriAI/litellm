#!/usr/bin/env bash
# mlflow_cases.sh LEG PORT MLFLOW_PORT -- the reporter's path: proxy -> OTel Collector -> MLflow, read back from MLflow
set -u
LEG=$1 PORT=$2 MP=$3
R=~/rig-qa93b; P=http://127.0.0.1:$PORT; M=http://127.0.0.1:$MP
export LITELLM_MASTER_KEY=$(cat $R/mk)
FIND="$R/mlflow-venv/bin/python $R/mlflow_find.py"
run() { printf '$ %s\n' "$1"; eval "$1"; }
VK=$(curl -s $P/key/generate -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H 'content-type: application/json' -d '{}' | jq -r .key); export VK
T=$(openssl rand -hex 3)
now() { echo $(( $(date +%s%3N) - 1000 )); }
hd() { echo; echo "== $1 [$LEG]"; }

hd "K1 chat, allowed (caller sends cost_center; the pre-call guardrail writes guardrail_decision)"; S=$(now)
run "curl -sS $P/v1/chat/completions -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -o /dev/null -w 'HTTP %{http_code}\n' -d '{\"model\": \"gpt-real\", \"messages\": [{\"role\": \"user\", \"content\": \"say ok\"}], \"max_tokens\": 5, \"metadata\": {\"spend_logs_metadata\": {\"cost_center\": \"col-$T-1\", \"note\": \"not listed\"}}}'"
run "$FIND $M $S /v1/chat/completions"

hd "K2 chat, blocked by the pre-call guardrail, caller forges guardrail_decision"; S=$(now)
run "curl -sS $P/v1/chat/completions -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -w '\nHTTP %{http_code}\n' -d '{\"model\": \"gpt-real\", \"messages\": [{\"role\": \"user\", \"content\": \"BLOCKME\"}], \"max_tokens\": 5, \"metadata\": {\"spend_logs_metadata\": {\"cost_center\": \"col-$T-2\", \"guardrail_decision\": \"forged-allow\"}}}'"
run "$FIND $M $S /v1/chat/completions"

hd "K3 chat stream, allowed, values in the x-litellm-spend-logs-metadata header"; S=$(now)
run "curl -sS -N $P/v1/chat/completions -H \"Authorization: Bearer \$VK\" -H 'content-type: application/json' -H 'x-litellm-spend-logs-metadata: {\"cost_center\": \"col-$T-3\"}' -o /dev/null -w 'HTTP %{http_code}\n' -d '{\"model\": \"gpt-real\", \"stream\": true, \"messages\": [{\"role\": \"user\", \"content\": \"say ok\"}], \"max_tokens\": 5}'"
run "$FIND $M $S /v1/chat/completions"

hd "K4 invalid key, caller values in the body"; S=$(now)
run "curl -sS $P/v1/chat/completions -H 'Authorization: Bearer sk-not-a-real-key' -H 'content-type: application/json' -w '\nHTTP %{http_code}\n' -d '{\"model\": \"gpt-real\", \"messages\": [{\"role\": \"user\", \"content\": \"hi\"}], \"metadata\": {\"spend_logs_metadata\": {\"cost_center\": \"col-$T-4\"}}}'"
run "$FIND $M $S /v1/chat/completions"
