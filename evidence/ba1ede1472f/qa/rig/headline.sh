#!/bin/bash
# usage: headline.sh <leg> <port> <tree> — the headline case as an end user runs it, every command printed before its output
cd ~/rig-qa87 || exit 1
LEG=$1; PORT=$2; TREE=$3
export VKEY=$(cat keys/$TREE.vkey) MK=$(cat keys/$TREE.mk)
OUT=out/headline-$LEG.txt
TAG=$(openssl rand -hex 4)
run() { printf '$ %s\n' "$1" >> $OUT; eval "$1" >> $OUT 2>&1; echo >> $OUT; }
: > $OUT
run "grep -A1 -E '^environment_variables' cfg/$LEG.yaml || echo '(no environment_variables in config)'"
run "tr '\\0' '\\n' < /proc/\$(cat $LEG.pid)/environ | grep -E '^(LITELLM_OTEL_V2|OTEL_IGNORE_CONTEXT_PROPAGATION)=' "
run "cvenv/bin/python client_app.py http://127.0.0.1:$PORT $TAG | tee out/headline-$LEG.app"
APP=$(awk '/app trace id/{print $4}' out/headline-$LEG.app); TR=$(awk '/traceresponse/{print $2}' out/headline-$LEG.app); TRID=$(echo $TR | cut -d- -f2); CALL=$(awk '/x-litellm-call-id/{print $2}' out/headline-$LEG.app)
sleep 20
J='import json,sys; d=json.load(sys.stdin); sp=[(s, t["processes"][s["processID"]]["serviceName"]) for t in (d.get("data") or []) for s in t["spans"]]; print(len(sp), "spans"); [print(" ", s["operationName"], "| parent:", next((r["spanID"] for r in s.get("references",[]) if r["refType"]=="CHILD_OF"), "none (root)"), "| litellm.team.id:", next((x["value"] for x in s.get("tags",[]) if x["key"]=="litellm.team.id"), "-"), "| session.id:", next((x["value"] for x in s.get("tags",[]) if x["key"]=="session.id"), "-")) for s,svc in sorted(sp, key=lambda p: p[0]["startTime"]) if svc.startswith("qa87-")]'
run "curl -s http://127.0.0.1:24121/api/traces/$APP | python3 -c '$J'   # Jaeger: the app's own trace"
run "curl -s http://127.0.0.1:24121/api/traces/$TRID | python3 -c '$J'   # Jaeger: the trace the traceresponse names"
run "curl -s 'http://127.0.0.1:$PORT/spend/logs?request_id=$CALL' -H \"Authorization: Bearer \$MK\" | python3 -c 'import json,sys; r=json.load(sys.stdin)[0]; print({k: r[k] for k in (\"session_id\", \"end_user\", \"team_id\")})'"
run "grep -h '$CALL' logs/mixpanel_sink.jsonl | python3 -c 'import json,sys; print(sorted({json.loads(l)[\"user.id\"] for l in sys.stdin if json.loads(l)[\"user.id\"]}))'   # Mixpanel OTLP sink: user.id"
echo "APP=$APP TRID=$TRID CALL=$CALL"
