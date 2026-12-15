#!/bin/bash
# usage: ocr_repro.sh <port> <label>   One no-log /v1/ocr request (Mistral OCR through the scripted upstream) on a
# redact-mode proxy, then what the spend logs API and the admin's own callback hold for it.
PORT=$1; LABEL=$2; M=sk-<rig master key>
DOC="https://docs.example.com/private/contract-pm$(python3 -c 'import uuid;print(uuid.uuid4().hex)').pdf"
BODY="{\"model\": \"ocr\", \"document\": {\"type\": \"document_url\", \"document_url\": \"$DOC\"}, \"no-log\": true}"
printf '$ %s\n' "curl -s -D - localhost:$PORT/v1/ocr -H 'Authorization: Bearer \$LITELLM_MASTER_KEY' -H 'Content-Type: application/json' -d '$BODY'"
RESP=$(curl -s -D /tmp/lit11195-qa-ocr-h.txt localhost:$PORT/v1/ocr -H "Authorization: Bearer $M" -H 'Content-Type: application/json' -d "$BODY")
CID=$(grep -i '^x-litellm-call-id' /tmp/lit11195-qa-ocr-h.txt | tr -d '\r' | cut -d' ' -f2); rm -f /tmp/lit11195-qa-ocr-h.txt
echo "HTTP 200, x-litellm-call-id: $CID"; echo "$RESP" | cut -c1-160
sleep 15
printf '$ %s\n' "curl -s 'localhost:$PORT/spend/logs?request_id=$CID' -H 'Authorization: Bearer \$LITELLM_MASTER_KEY'   # below, the row's messages, response, and proxy_server_request document and no-log"
curl -s "localhost:$PORT/spend/logs?request_id=$CID" -H "Authorization: Bearer $M" | python3 -c '
import json, sys
r = json.load(sys.stdin)[0]
psr = r.get("proxy_server_request") or {}
print(json.dumps({"messages": r.get("messages"), "response": r.get("response"), "proxy_server_request": {"document": psr.get("document"), "no-log": psr.get("no-log")}}, indent=1))'
echo "# admin callback (custom_cb) record for $CID: paths that hold the document URL, and the redacted hidden_params keys"
python3 -c '
import json, sys
for line in open(sys.argv[1]):
    x = json.loads(line)
    if x["call_id"] == sys.argv[2]:
        print(x["kind"], {"prompt_paths": x["prompt_paths"], "answer_paths": x["answer_paths"], "hidden_params_redacted": x.get("md_hidden_params_redacted_keys")})' /tmp/lit11195-qa-$LABEL/custom_cb.jsonl $CID
