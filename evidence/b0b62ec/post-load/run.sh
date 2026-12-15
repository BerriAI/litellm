#!/bin/zsh
# run.sh <leg name> <tree> <flag value or UNSET>: one 2-minute POST load leg against a fresh 4-worker proxy
set -u
LEG=$1; TREE=$2; FLAG=$3
RIG=.
cd $RIG || exit 1
mkdir -p legs
export LITELLM_MASTER_KEY=$(cat $RIG/.mk) FAKE_UPSTREAM_KEY=unused
eval "$(grep -E '^LITELLM_LICENSE=' $ENV_FILE)"; export LITELLM_LICENSE
export LITELLM_OTEL_V2=true OTEL_EXPORTER=otlp_http OTEL_ENDPOINT=http://127.0.0.1:16221 OTEL_SERVICE_NAME="load-$LEG"
if [ "$FLAG" = UNSET ]; then unset OTEL_IGNORE_CONTEXT_PROPAGATION; else export OTEL_IGNORE_CONTEXT_PROPAGATION="$FLAG"; fi
unset DATABASE_URL
PYTHONPATH=$TREE "$TREE/.venv/bin/litellm" --config config.yaml --port 16200 --num_workers 4 > legs/$LEG.proxy.log 2>&1 &
PROXY=$!
for i in $(seq 1 90); do curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:16200/health/liveliness 2>/dev/null | grep -q 200 && break; sleep 2; done
grep -m1 -i "address already in use" legs/$LEG.proxy.log && { kill $PROXY; exit 1; }
echo "leg=$LEG tree=$(git -C $TREE rev-parse --short=11 HEAD) flag=$FLAG proxy=$PROXY"
perl -e 'alarm 200; exec @ARGV' $HEAD_TREE/.venv/bin/python $RIG/drive.py 16200 120 32 legs/$LEG.json > legs/$LEG.drive.log 2>&1
cat legs/$LEG.drive.log | tail -1
for c in $(pgrep -P $PROXY); do kill $c 2>/dev/null; done; kill $PROXY 2>/dev/null
for i in $(seq 1 30); do /usr/sbin/lsof -nP -iTCP:16200 -sTCP:LISTEN >/dev/null 2>&1 || break; sleep 1; done
/usr/sbin/lsof -nP -iTCP:16200 -sTCP:LISTEN -t 2>/dev/null | xargs kill -9 2>/dev/null
sleep 3
