#!/bin/bash
# variant of run.sh with a local Anthropic stand-in upstream. usage: run2.sh <label> <port>, from the synced tree root on the VM. Boots one proxy with no_log_mode: redact,
# sends Anthropic requests with a five-minute cache breakpoint (plain, no-log, redaction header) and an OpenAI
# no-log chat, then prints what the custom logger hooks and the prompt cache alert detector received.
set -u
LABEL=$1; PORT=$2; D=/tmp/lit11195-caveats-probe; OUT=$D/$LABEL; rm -rf $OUT; mkdir -p $OUT
STUB=$((PORT+21)); sed "s/STUBPORT/$STUB/" $D/config2.yaml > $OUT/config.yaml; cp $D/probe_capture.py $OUT/
setsid nohup .venv/bin/python $D/stub_anthropic.py $STUB > $OUT/stub.log 2>&1 < /dev/null &
STUBPID=$!
[ -f ~/rig-lit11195/_rust.abi3.so ] && cp ~/rig-lit11195/_rust.abi3.so litellm/rust_bridge/_rust.abi3.so
.venv/bin/python -c 'import litellm; print("tree", litellm.__file__, getattr(litellm, "no_log_mode", "ABSENT"))'
export LITELLM_MASTER_KEY="sk-probe-$(head -c 8 /dev/urandom | od -An -tx1 | tr -d ' \n')" CAPTURE_FILE=$OUT/capture.jsonl
M() { echo "mk$(head -c 12 /dev/urandom | od -An -tx1 | tr -d ' \n')"; }
C1=$(M); C2=$(M); C3=$(M); C4=$(M)
cd $OUT
setsid nohup $OLDPWD/.venv/bin/litellm --config $OUT/config.yaml --port $PORT --num_workers 1 > $OUT/proxy.log 2>&1 < /dev/null &
PID=$!
cd $OLDPWD
for i in $(seq 1 100); do kill -0 $PID 2>/dev/null || break; curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$PORT/health/readiness | grep -q 200 && break; sleep 3; done
curl -s -o /dev/null -w "readiness %{http_code}\n" http://127.0.0.1:$PORT/health/readiness
H=(-H "Authorization: Bearer $LITELLM_MASTER_KEY" -H "Content-Type: application/json")
show() { echo "$1 -> $(cut -c1-90 <<<"$2" | tr '\n' ' ') call_id=$(grep -i '^x-litellm-call-id' $OUT/h | tr -d '\r' | awk '{print $2}')"; grep -i '^x-litellm-call-id' $OUT/h | tr -d '\r' | awk -v n="$1" '{print $2"|"n}' >> $OUT/ids; }
claude() { # $1 marker, $2 extra json, rest curl args
  local m=$1 extra=$2; shift 2
  curl -s -D $OUT/h http://127.0.0.1:$PORT/v1/chat/completions "${H[@]}" "$@" -d "{\"model\":\"claude\",\"max_tokens\":20,\"messages\":[{\"role\":\"system\",\"content\":[{\"type\":\"text\",\"text\":\"You answer with one word. ref $m\",\"cache_control\":{\"type\":\"ephemeral\"}}]},{\"role\":\"user\",\"content\":\"Reply with the single word ok. ref $m\"}]$extra}"
}
show "claude cached plain" "$(claude $C1 '')"
show "claude cached no-log" "$(claude $C2 ',"no-log":true')"
show "claude cached redaction header" "$(claude $C3 '' -H 'x-litellm-enable-message-redaction: true')"
# show "openai chat no-log" "$(curl -s -D $OUT/h http://127.0.0.1:$PORT/v1/chat/completions "${H[@]}" -d "{\"model\":\"gpt-mini\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with the single word ok. ref $C4\"}],\"no-log\":true}")"
sleep 8
echo "--- what each hook received (prompt = the request's marker)"
.venv/bin/python - "$CAPTURE_FILE" "$OUT/ids" "$C1,$C2,$C3,$C4" <<'PYX'
import json, os, sys
records = [json.loads(line) for line in open(sys.argv[1])] if os.path.exists(sys.argv[1]) else []
markers = sys.argv[3].split(",")
has = lambda s: any(m in s for m in markers)
for line in open(sys.argv[2]):
    call_id, name = line.strip().split("|", 1)
    mine = [r for r in records if r["call_id"] == call_id]
    print(f"{name}: events={len(mine)}")
    for r in mine:
        if r["hook"] == "prompt_cache_alert":
            print(f"    prompt_cache_alert update={r['update']} event={r['event']} prefix={r['prefix']} body_keys={r['body_keys']} original_response_redacted={r['original_response_is_redacted']}")
        else:
            print(f"    {r['hook']:14s} messages_prompt={has(r['messages'])} raw_request_prompt={has(r['raw_request'])} additional_args_prompt={has(r['additional_args'])} raw_request_typed_dict_prompt={has(r.get('raw_request_typed_dict',''))} raw_response={r['raw_response'][:60]!r}")
PYX
kill -TERM -$PID 2>/dev/null; kill -TERM $STUBPID 2>/dev/null; sleep 3; kill -0 $PID 2>/dev/null && kill -KILL -$PID 2>/dev/null
echo "leftover proxy processes: $(ps -eo pid,args | grep -c "[p]ort $PORT")"
