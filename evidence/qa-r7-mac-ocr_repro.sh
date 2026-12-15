#!/bin/bash
# usage: ocr_repro.sh <port> <label> <native|default> <url|datauri|failurl> <nolog|plain|header>
# One /v1/ocr request (Mistral OCR through the scripted upstream) on a redact-mode proxy, then what the spend logs API
# and the admin's own callback (success or failure event and async_logging_hook) hold for it. failurl is a document URL
# holding FAIL400, which the scripted upstream answers with a 400, so the proxy writes a failure row.
PORT=$1; LABEL=$2; FMT=$3; DOC=$4; MODE=$5; M=<redacted>
P="pm$(python3 -c 'import uuid;print(uuid.uuid4().hex)')"
if [ "$DOC" = datauri ]; then
  URL="data:application/pdf;base64,$(printf 'ref %s. Please file the code RQOCRREPROCODE today.' "$P" | base64 | tr -d '\n')"
elif [ "$DOC" = failurl ]; then
  URL="https://docs.example.com/private/contract-$P-FAIL400.pdf"
else
  URL="https://docs.example.com/private/contract-$P.pdf"
fi
EXTRA=""; [ "$MODE" = nolog ] && EXTRA=', "no-log": true'
[ "$FMT" = native ] && EXTRA="$EXTRA"', "req_format": "native"'
HDR=(); [ "$MODE" = header ] && HDR=(-H 'x-litellm-enable-message-redaction: true')
BODY="{\"model\": \"ocr\", \"document\": {\"type\": \"document_url\", \"document_url\": \"$URL\"}$EXTRA}"
printf '$ %s\n' "curl -s -D - localhost:$PORT/v1/ocr -H 'Authorization: Bearer \$LITELLM_MASTER_KEY' -H 'Content-Type: application/json' ${HDR[*]:+-H '${HDR[1]}' }-d '$BODY'"
RESP=$(curl -s -D $HOME/rigs/lit11195/qa/r7/mac/q-ocr-h-$LABEL.txt localhost:$PORT/v1/ocr -H "Authorization: Bearer $M" -H 'Content-Type: application/json' "${HDR[@]}" -d "$BODY")
head -1 $HOME/rigs/lit11195/qa/r7/mac/q-ocr-h-$LABEL.txt | tr -d '\r'
grep -i '^x-litellm-\(call-id\|model-id\|response-cost\|model-api-base\)' $HOME/rigs/lit11195/qa/r7/mac/q-ocr-h-$LABEL.txt | tr -d '\r' | sed 's#http://127.0.0.1:[0-9]*#http://127.0.0.1:<upstream port>#'
CID=$(grep -i '^x-litellm-call-id' $HOME/rigs/lit11195/qa/r7/mac/q-ocr-h-$LABEL.txt | tr -d '\r' | cut -d' ' -f2); rm -f $HOME/rigs/lit11195/qa/r7/mac/q-ocr-h-$LABEL.txt
echo "$RESP" | cut -c1-200
sleep 15
printf '$ %s\n' "curl -s 'localhost:$PORT/spend/logs?request_id=$CID' -H 'Authorization: Bearer \$LITELLM_MASTER_KEY'   # below, the row's messages, response, and proxy_server_request document and no-log"
curl -s "localhost:$PORT/spend/logs?request_id=$CID" -H "Authorization: Bearer $M" | python3 -c '
import json, sys
r = json.load(sys.stdin)[0]
psr = r.get("proxy_server_request") or {}
resp = r.get("response")
print(json.dumps({"status": r.get("status"), "messages": r.get("messages"), "response": resp if not isinstance(resp, dict) or "pages" not in resp else {"pages[0].markdown": resp["pages"][0]["markdown"], "...": "..."},
                  "proxy_server_request": {"document": psr.get("document"), "no-log": psr.get("no-log")}}, indent=1))'
echo "# admin callback (custom_cb) records for $CID: paths that hold the prompt marker or a data URI, the stored request body document, and response_obj._hidden_params"
python3 -c '
import json, os, sys
for name in ("custom_cb.jsonl", "hook_cb.jsonl"):
    path = f"$HOME/rigs/lit11195/qa/r7/mac/q-{sys.argv[1]}/{name}"
    for line in open(path) if os.path.exists(path) else []:
        x = json.loads(line)
        if x["call_id"] == sys.argv[2]:
            print(x["kind"], {k: x.get(k) for k in ("prompt_paths", "datauri_paths", "stored_body_document", "stored_body_no_log", "resp_hp", "resp_hp_raw")})' $LABEL $CID
