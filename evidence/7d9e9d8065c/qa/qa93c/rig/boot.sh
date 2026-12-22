#!/usr/bin/env bash
# boot.sh LEG MODE PORT [TAG] -- boots one 2-worker proxy for the leg; provider secrets come from the caller's env.
set -u
LEG=$1 MODE=$2 PORT=$3 TAG=${4:-a}
R=~/rig-qa93c
TREE=$([ "$LEG" = base ] && echo ~/w/st93-base-20c9a0f9 || echo ~/w/st93f)
OTLP=$([ "$LEG" = base ] && echo 24610 || echo 24620)
D=$R/$LEG-$TAG-$MODE
mkdir -p $D
[ -f $R/mk ] || echo "sk-qa93c-$(openssl rand -hex 16)" > $R/mk
[ -f $R/salt ] || echo "sk-salt-$(openssl rand -hex 16)" > $R/salt
cp $R/qa_guardrails.py $D/qa_guardrails.py
$TREE/.venv/bin/python $R/mkconfig.py $LEG $MODE $D/config.yaml >/dev/null
cd $TREE || exit 1
echo "tree=$TREE"
[ -d .git ] && echo "HEAD=$(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l)"
export DATABASE_URL="postgresql://postgres:$(cat $R/pgpw)@127.0.0.1:24600/qa93c_$LEG"
export LITELLM_MASTER_KEY=$(cat $R/mk) LITELLM_SALT_KEY=$(cat $R/salt)
export LITELLM_OTEL_V2=true OTEL_EXPORTER=otlp_http OTEL_ENDPOINT=http://127.0.0.1:$OTLP OTEL_SERVICE_NAME=litellm-$LEG-$TAG
export STORE_MODEL_IN_DB=True LITELLM_LOG=INFO PYTHONDONTWRITEBYTECODE=1
unset TIMEOUT_WORKER_HEALTHCHECK LITELLM_OTEL_SERVER_SPAN_METADATA_KEYS
if [ "$MODE" = env ] || [ "$MODE" = yamlenv ]; then
  export LITELLM_OTEL_SERVER_SPAN_METADATA_KEYS="spend_logs_metadata.caller_tag,spend_logs_metadata.key_tag"
fi
cd $D || exit 1
setsid nohup $TREE/.venv/bin/litellm --config $D/config.yaml --port $PORT --num_workers 2 < /dev/null > $D/proxy.log 2>&1 &
echo $! > $D/pid
for i in $(seq 1 150); do
  code=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$PORT/health/liveliness)
  [ "$code" = 200 ] && break
  sleep 2
done
echo "leg=$LEG mode=$MODE port=$PORT pid=$(cat $D/pid) liveliness=$code workers=$(pgrep -P $(cat $D/pid) | wc -l)"
