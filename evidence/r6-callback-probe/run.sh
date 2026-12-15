#!/bin/bash
# usage: run.sh <label> <port>, from the synced tree root on the VM. Boots the proxy with no_log_mode: redact and an
# admin-written callback, sends no-log requests on chat, chat stream, Responses, and Messages, plus a plain and a
# header-redacted control, and prints which raw copies of the prompt and the answer the callback received.
set -u
LABEL=$1; PORT=$2; D=/tmp/lit11195-rawprobe6; OUT=$D/$LABEL; rm -rf $OUT; mkdir -p $OUT
cp $D/config.yaml $D/custom_capture.py $OUT/
[ -f ~/rig-lit11195/_rust.abi3.so ] && cp ~/rig-lit11195/_rust.abi3.so litellm/rust_bridge/_rust.abi3.so
.venv/bin/python -c 'import litellm; print("tree", litellm.__file__, getattr(litellm, "no_log_mode", "ABSENT"))'
export LITELLM_MASTER_KEY="sk-probe-$(head -c 8 /dev/urandom | od -An -tx1 | tr -d ' \n')" CAPTURE_FILE=$OUT/capture.jsonl
M() { echo "mk$(head -c 12 /dev/urandom | od -An -tx1 | tr -d ' \n')"; }
CHAT=$(M); STREAM=$(M); MSTREAM=$(M); RESP=$(M); MSGS=$(M); PLAIN=$(M); HEADER=$(M); export MARKERS="$CHAT,$STREAM,$MSTREAM,$RESP,$MSGS,$PLAIN,$HEADER"
setsid nohup .venv/bin/litellm --config $OUT/config.yaml --port $PORT --num_workers 2 > $OUT/proxy.log 2>&1 < /dev/null &
PID=$!
for i in $(seq 1 100); do kill -0 $PID 2>/dev/null || break; curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$PORT/health/readiness | grep -q 200 && break; sleep 3; done
curl -s -o /dev/null -w "readiness %{http_code}\n" http://127.0.0.1:$PORT/health/readiness
H=(-H "Authorization: Bearer $LITELLM_MASTER_KEY" -H "Content-Type: application/json")
P() { echo "Reply with the single word ok. ref $1"; }
show() { echo "$1 -> $(cut -c1-110 <<<"$2" | tr '\n' ' ') call_id=$(grep -i '^x-litellm-call-id' $OUT/h | tr -d '\r' | awk '{print $2}')"; grep -i '^x-litellm-call-id' $OUT/h | tr -d '\r' | awk -v n="$1" '{print $2"|"n}' >> $OUT/ids; }
show "chat no-log" "$(curl -s -D $OUT/h http://127.0.0.1:$PORT/v1/chat/completions "${H[@]}" -d "{\"model\":\"gpt-mini\",\"messages\":[{\"role\":\"user\",\"content\":\"$(P $CHAT)\"}],\"no-log\":true}")"
show "chat stream no-log" "$(curl -s -N -D $OUT/h http://127.0.0.1:$PORT/v1/chat/completions "${H[@]}" -d "{\"model\":\"gpt-mini\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"$(P $STREAM)\"}],\"no-log\":true}" | tail -c 200)"
show "responses no-log" "$(curl -s -D $OUT/h http://127.0.0.1:$PORT/v1/responses "${H[@]}" -d "{\"model\":\"gpt-mini\",\"input\":\"$(P $RESP)\",\"no-log\":true}")"
show "messages no-log" "$(curl -s -D $OUT/h http://127.0.0.1:$PORT/v1/messages "${H[@]}" -d "{\"model\":\"gpt-mini\",\"max_tokens\":50,\"messages\":[{\"role\":\"user\",\"content\":\"$(P $MSGS)\"}],\"no-log\":true}")"
show "messages stream no-log" "$(curl -s -N -D $OUT/h http://127.0.0.1:$PORT/v1/messages "${H[@]}" -d "{\"model\":\"gpt-mini\",\"max_tokens\":50,\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"$(P $MSTREAM)\"}],\"no-log\":true}" | tail -c 200)"
show "chat plain" "$(curl -s -D $OUT/h http://127.0.0.1:$PORT/v1/chat/completions "${H[@]}" -d "{\"model\":\"gpt-mini\",\"messages\":[{\"role\":\"user\",\"content\":\"$(P $PLAIN)\"}]}")"
show "chat redaction header" "$(curl -s -D $OUT/h http://127.0.0.1:$PORT/v1/chat/completions "${H[@]}" -H "x-litellm-enable-message-redaction: true" -d "{\"model\":\"gpt-mini\",\"messages\":[{\"role\":\"user\",\"content\":\"$(P $HEADER)\"}]}")"
sleep 10
echo "--- what the callback received (prompt = the request's marker, answer = 'ok' text in the raw response)"
.venv/bin/python - "$CAPTURE_FILE" "$OUT/ids" "$CHAT,$STREAM,$MSTREAM,$RESP,$MSGS,$PLAIN,$HEADER" <<'PYX'
import json, os, sys
records = [json.loads(line) for line in open(sys.argv[1])] if os.path.exists(sys.argv[1]) else []
markers = sys.argv[3].split(",")
for line in open(sys.argv[2]):
    call_id, name = line.strip().split("|", 1)
    mine = [r for r in records if r["call_id"] == call_id]
    if not mine:
        print(f"{name:22s} events=0")
        continue
    for r in mine:
        has_prompt = any(m in r["raw_request"] or m in r["kwargs_messages"] for m in markers)
        print(f"{name:22s} events={len(mine)} status={r['status']} messages_prompt={any(m in r['kwargs_messages'] for m in markers)} raw_request_prompt={any(m in r['raw_request'] for m in markers)} raw_response_redacted={'redacted' in r['raw_response']} raw_request_dict_prompt={any(m in r['raw_request_dict'] for m in markers)} served_output_has_text={r['served_output'] not in ('null', '[]')} served_output={r['served_output'][:60]} raw_request={r['raw_request'][:80]} raw_response={r['raw_response'][:50]}")
PYX
kill -TERM -$PID 2>/dev/null; sleep 3; kill -0 $PID 2>/dev/null && kill -KILL -$PID 2>/dev/null
echo "leftover proxy processes: $(ps -eo pid,args | grep -c "[p]ort $PORT")"
