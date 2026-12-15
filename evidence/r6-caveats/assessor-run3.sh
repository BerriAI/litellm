#!/bin/bash
# usage: run.sh <label> <port> <raw:0|1>, from the synced tree root on the VM
set -u
LABEL=$1; PORT=$2; RAW=$3; MODE=$4; D=/tmp/lit11195-caveats-probe; OUT=$D/$LABEL; rm -rf $OUT; mkdir -p $OUT
cp $D/capture.py $OUT/
[ -f ~/rig-lit11195/_rust.abi3.so ] && cp ~/rig-lit11195/_rust.abi3.so litellm/rust_bridge/_rust.abi3.so
git rev-parse HEAD 2>/dev/null || true
.venv/bin/python -c 'import litellm; print("tree", litellm.__file__, getattr(litellm, "no_log_mode", "ABSENT"))'
cat > $OUT/config.yaml <<CFG
model_list:
  - model_name: gpt-mini
    litellm_params: {model: openai/gpt-5.4-mini, api_key: os.environ/OPENAI_API_KEY}
  - model_name: gpt-bad
    litellm_params: {model: openai/gpt-5.4-mini, api_key: os.environ/OPENAI_API_KEY, temperature: 99}
prompts:
  - prompt_id: probe
    litellm_params:
      prompt_id: probe
      prompt_integration: dotprompt
      dotprompt_content: |
        ---
        model: gpt-mini
        ---
        User: Reply with only the word ok. Note {{name}}
litellm_settings:
  callbacks: capture.handler
  no_log_mode: $MODE
$( [ "$RAW" = 1 ] && echo "  log_raw_request_response: true" )
general_settings:
  master_key: os.environ/LITELLM_MASTER_KEY
CFG
cat $OUT/config.yaml
export LITELLM_MASTER_KEY="sk-cav-$(head -c 8 /dev/urandom | od -An -tx1 | tr -d ' \n')" CAPTURE_FILE=$OUT/capture.jsonl
cd $OUT || exit 1
setsid nohup timeout 600 $OLDPWD/.venv/bin/litellm --config $OUT/config.yaml --port $PORT --num_workers 1 > $OUT/proxy.log 2>&1 < /dev/null &
PID=$!
echo "proxy pid $PID"
for i in $(seq 1 80); do kill -0 $PID 2>/dev/null || break; curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$PORT/health/readiness | grep -q 200 && break; sleep 3; done
curl -s -o /dev/null -w "readiness %{http_code}\n" http://127.0.0.1:$PORT/health/readiness || tail -20 $OUT/proxy.log
H=(-H "Authorization: Bearer $LITELLM_MASTER_KEY" -H "Content-Type: application/json")
PM() { echo "pm$(head -c 12 /dev/urandom | od -An -tx1 | tr -d ' \n')"; }
LET() { LC_ALL=C tr -dc 'a-z' < /dev/urandom | head -c 12; }
P() { echo "ref $1. Reply with only the text rq followed directly by the letters $2 with no spaces and nothing else."; }
send() { # name path extra_header body
  local name=$1 path=$2 hdr=$3 body=$4
  local resp; resp=$(curl -s -m 150 -w '\n%{http_code} %{time_total}s' -D $OUT/h http://127.0.0.1:$PORT$path "${H[@]}" ${hdr:+-H "$hdr"} -d "$body")
  local cid; cid=$(grep -i '^x-litellm-call-id' $OUT/h | tr -d '\r' | awk '{print $2}')
  echo "$cid|$name" >> $OUT/ids
  echo "$name -> tail=$(tail -c 60 <<<"$resp" | tr '\n' ' ') code=$(head -1 $OUT/h | tr -d '\r') answer_marker_in_client_reply=$(grep -c 'rq[a-z]\{12\}' <<<"$resp") call_id=$cid"
}
for kind in plain nolog nolog2; do
  case $kind in nolog|nolog2) X='"no-log":true,';; plain) X='';; esac
  m=$(PM); t0=$(date +%s); send "prompt-vars $kind" /v1/chat/completions "" "{$X\"model\":\"gpt-mini\",\"prompt_id\":\"probe\",\"prompt_variables\":{\"name\":\"$m\"},\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}]}"; echo "  took $(( $(date +%s) - t0 ))s"
done
m=$(PM); l=$(LET); t0=$(date +%s); send "chat nolog" /v1/chat/completions "" "{\"no-log\":true,\"model\":\"gpt-mini\",\"messages\":[{\"role\":\"user\",\"content\":\"$(P $m $l)\"}]}"; echo "  took $(( $(date +%s) - t0 ))s"
sleep 12
echo "--- fields of the callback kwargs holding the prompt marker (P) or the answer marker (A)"
$OLDPWD/.venv/bin/python -I - "$CAPTURE_FILE" "$OUT/ids" <<'PYX'
import json, os, sys
recs = [json.loads(l) for l in open(sys.argv[1])] if os.path.exists(sys.argv[1]) else []
for line in open(sys.argv[2]):
    cid, name = line.strip().split("|", 1)
    mine = [r for r in recs if r["call_id"] == cid]
    if not mine:
        print(f"{name:22s} events=0"); continue
    for r in mine:
        print(f"{name:22s} {r['kind']} hits={r['hits']}")
PYX
kill -TERM -$PID 2>/dev/null; sleep 3; kill -0 $PID 2>/dev/null && kill -KILL -$PID 2>/dev/null
echo "leftover: $(ps -eo pid,args | grep -c "[p]ort $PORT")"
