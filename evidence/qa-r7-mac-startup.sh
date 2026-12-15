#!/bin/bash
# usage: startup.sh <label> <port> <no_log_mode value>   Mac copy: run from the tree root, imports from that tree through PYTHONPATH.
# Starts a proxy (2 workers, no database) whose config sets litellm_settings.no_log_mode to the given value, waits up
# to 3 minutes for it to be ready or to exit, prints what the operator sees, and when it is up sends one no-log chat
# completion and one plain one. Stops the proxy at the end.
set -u
LABEL=$1; PORT=$2; VALUE=$3; OUT=$HOME/rigs/lit11195/qa/r7/mac/q-$LABEL; rm -rf $OUT; mkdir -p $OUT
VENV=$HOME/venvs/lit11195-mac; export PYTHONPATH=$PWD:$PWD/litellm/enterprise:$PWD/litellm/proxy-extras
lsof -nP -iTCP:$PORT -sTCP:LISTEN > /dev/null && { echo "PORT $PORT IN USE"; exit 1; }
cat > $OUT/config.yaml <<YAML
model_list:
  - model_name: gpt-mini
    litellm_params: {model: openai/gpt-5.4-mini, api_key: os.environ/OPENAI_API_KEY}
litellm_settings:
  no_log_mode: $VALUE
general_settings:
  master_key: <redacted>
YAML
echo "--- config.yaml"; cat $OUT/config.yaml
printf '$ %s\n' "litellm --config config.yaml --port $PORT --num_workers 2"
env -u TIMEOUT_WORKER_HEALTHCHECK -u DATABASE_URL $HOME/rigs/lit11195/qa/r7/mac/q-setsid nohup $VENV/bin/litellm --config $OUT/config.yaml --port $PORT --num_workers 2 > $OUT/proxy.log 2>&1 < /dev/null &
PID=$!
STATE=timeout
for i in $(seq 1 60); do
  kill -0 $PID 2>/dev/null || { wait $PID; STATE="exited with status $?"; break; }
  curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$PORT/health/readiness | grep -q 200 && { STATE=ready; break; }
  sleep 3
done
echo "--- proxy state after start: $STATE"
echo "--- last lines of the proxy's output"
grep -v '^\s*$' $OUT/proxy.log | tail -12 | cut -c1-400
if [ "$STATE" = ready ]; then
  for body in '{"model":"gpt-mini","messages":[{"role":"user","content":"Reply with the word ok."}],"no-log":true}' '{"model":"gpt-mini","messages":[{"role":"user","content":"Reply with the word ok."}]}'; do
    printf '$ %s\n' "curl -s localhost:$PORT/v1/chat/completions -H 'Authorization: Bearer sk-<rig master key>' -d '$body'"
    curl -s -o $OUT/resp.json -w "HTTP %{http_code}\n" http://127.0.0.1:$PORT/v1/chat/completions -H "Authorization: Bearer <redacted>" -H 'Content-Type: application/json' -d "$body"
    $VENV/bin/python -c 'import json,sys; r=json.load(open(sys.argv[1])); print("answer:", r["choices"][0]["message"]["content"] if "choices" in r else r)' $OUT/resp.json
  done
fi
kill -TERM -$PID 2>/dev/null; sleep 4; kill -0 $PID 2>/dev/null && kill -KILL -$PID 2>/dev/null
echo "leftover processes on port $PORT: $(ps -axo pid,command | grep -c "[p]ort $PORT ")"
