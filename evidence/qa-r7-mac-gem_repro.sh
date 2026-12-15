#!/bin/bash
# usage: gem_repro.sh <port> <label> <model> <nolog|plain|header>
# One Gemini-format generateContent request (contents plus systemInstruction, the way a Gemini REST client sends it) on a
# redact-mode proxy, then what the spend logs API and the admin's own callback (success event and async_logging_hook)
# hold for it. gem-flash is gemini/gemini-2.5-flash-lite, called through Google's own generateContent API. gem-badkey-<twin>
# is the same model with an invalid API key, so Google answers 401 and the proxy writes a failure row.
PORT=$1; LABEL=$2; MODEL=$3; MODE=$4; M=<redacted>
P="pm$(python3 -c 'import uuid;print(uuid.uuid4().hex)')"; S="pm$(python3 -c 'import uuid;print(uuid.uuid4().hex)')"
EXTRA=""; [ "$MODE" = nolog ] && EXTRA=', "no-log": true'
HDR=(); [ "$MODE" = header ] && HDR=(-H 'x-litellm-enable-message-redaction: true')
BODY="{\"contents\": [{\"role\": \"user\", \"parts\": [{\"text\": \"ref $P. Reply with the word ok.\"}]}], \"systemInstruction\": {\"parts\": [{\"text\": \"sys $S. Be brief.\"}]}$EXTRA}"
printf '$ %s\n' "curl -s -D - localhost:$PORT/v1beta/models/$MODEL:generateContent -H 'x-goog-api-key: \$LITELLM_MASTER_KEY' -H 'Content-Type: application/json' ${HDR[*]:+-H '${HDR[1]}' }-d '$BODY'"
RESP=$(curl -s -D $HOME/rigs/lit11195/qa/r7/mac/q-gem-h-$LABEL.txt "localhost:$PORT/v1beta/models/$MODEL:generateContent" -H "x-goog-api-key: $M" -H 'Content-Type: application/json' "${HDR[@]}" -d "$BODY")
head -1 $HOME/rigs/lit11195/qa/r7/mac/q-gem-h-$LABEL.txt | tr -d '\r'
grep -i '^x-litellm-\(call-id\|response-cost\)' $HOME/rigs/lit11195/qa/r7/mac/q-gem-h-$LABEL.txt | tr -d '\r'
CID=$(grep -i '^x-litellm-call-id' $HOME/rigs/lit11195/qa/r7/mac/q-gem-h-$LABEL.txt | tr -d '\r' | cut -d' ' -f2); rm -f $HOME/rigs/lit11195/qa/r7/mac/q-gem-h-$LABEL.txt
echo "$RESP" | python3 -c 'import json,sys; d=json.load(sys.stdin); print(json.dumps({"candidates[0].content.parts[0].text": d["candidates"][0]["content"]["parts"][0]["text"].strip(), "modelVersion": d.get("modelVersion")}) if "candidates" in d else json.dumps({"error.code": d.get("error", {}).get("code"), "error.message": str(d.get("error", {}).get("message"))[:160]}))'
sleep 15
printf '$ %s\n' "curl -s 'localhost:$PORT/spend/logs?request_id=$CID' -H 'Authorization: Bearer \$LITELLM_MASTER_KEY'   # below, the row's messages, response text, and proxy_server_request contents, systemInstruction, and no-log"
curl -s "localhost:$PORT/spend/logs?request_id=$CID" -H "Authorization: Bearer $M" | python3 -c '
import json, sys
r = json.load(sys.stdin)[0]
psr = r.get("proxy_server_request") or {}
resp = r.get("response") or {}
text = ((resp.get("choices") or [{}])[0].get("message") or {}).get("content") if isinstance(resp, dict) else resp
print(json.dumps({"status": r.get("status"), "messages": r.get("messages"), "response.choices[0].message.content": text,
                  "proxy_server_request": {k: psr.get(k) for k in ("contents", "systemInstruction", "no-log")}}, indent=1))
print("prompt marker in the row:", sys.argv[1] in json.dumps(r), "| system marker in the row:", sys.argv[2] in json.dumps(r))' $P $S
echo "# admin callback (custom_cb) records for $CID: paths that hold the prompt or system marker, and the stored request body fields"
python3 -c '
import json, os, sys
for name in ("custom_cb.jsonl", "hook_cb.jsonl"):
    path = f"$HOME/rigs/lit11195/qa/r7/mac/q-{sys.argv[1]}/{name}"
    for line in open(path) if os.path.exists(path) else []:
        x = json.loads(line)
        if x["call_id"] == sys.argv[2]:
            print(x["kind"], {"prompt_paths": x.get("prompt_paths"), "stored_body_fields": x.get("stored_body_fields"), "stored_body_no_log": x.get("stored_body_no_log")})' $LABEL $CID
