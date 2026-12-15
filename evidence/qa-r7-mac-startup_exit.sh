#!/bin/bash
# usage: startup_exit.sh <label> <port> <workers> <litellm_settings line>   Mac copy: run from the tree root.
# Starts a proxy whose litellm_settings holds the given line and prints whether it got ready or how it exited.
set -u
LABEL=$1; PORT=$2; WORKERS=$3; LINE=$4; OUT=$HOME/rigs/lit11195/qa/r7/mac/q-$LABEL; rm -rf $OUT; mkdir -p $OUT
VENV=$HOME/venvs/lit11195-mac; export PYTHONPATH=$PWD:$PWD/litellm/enterprise:$PWD/litellm/proxy-extras
printf 'model_list:\n  - model_name: gpt-mini\n    litellm_params: {model: openai/gpt-5.4-mini, api_key: os.environ/OPENAI_API_KEY}\nlitellm_settings:\n  %s\ngeneral_settings:\n  master_key: <redacted>\n' "$LINE" > $OUT/config.yaml
echo "--- litellm_settings line: $LINE, $WORKERS worker(s)"
env -u TIMEOUT_WORKER_HEALTHCHECK -u DATABASE_URL $HOME/rigs/lit11195/qa/r7/mac/q-setsid nohup $VENV/bin/litellm --config $OUT/config.yaml --port $PORT --num_workers $WORKERS > $OUT/proxy.log 2>&1 < /dev/null &
PID=$!
STATE=timeout
for i in $(seq 1 60); do
  kill -0 $PID 2>/dev/null || { wait $PID; STATE="exited with status $?"; break; }
  curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$PORT/health/readiness | grep -q 200 && { STATE=ready; break; }
  sleep 3
done
echo "proxy state: $STATE"
grep -E "Error|error|Exiting" $OUT/proxy.log | tail -4 | cut -c1-250
kill -TERM -$PID 2>/dev/null; sleep 3; kill -0 $PID 2>/dev/null && kill -KILL -$PID 2>/dev/null
echo "leftover processes on port $PORT: $(ps -axo pid,command | grep -c "[p]ort $PORT ")"
