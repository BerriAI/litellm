"""The admin's own guardrail service, speaking LiteLLM's Generic Guardrail API (POST <base>/beta/litellm_basic_guardrail_api).

It allows every call ({"action": "NONE"}) and appends one line per call to <out>/guardrail-calls.jsonl with what LiteLLM
sent it: the call id, input type, model, the request headers LiteLLM forwarded (values LiteLLM hides arrive as
"[present]"), the key alias from request_data, and which prompt markers (pm + 16 hex) the texts carry. The leg is the
first path segment of the URL (each proxy's config points api_base at /<leg>). Any header value that is not "[present]"
and whose name holds a credential is dropped before the line is written.
Usage: grsvc.py <port> <out dir>
"""

import json
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT, OUT = int(sys.argv[1]), sys.argv[2]
MARK = re.compile(r"pm[0-9a-f]{16}")
CRED = re.compile(r"authorization|api-key|api_key|cookie|token|secret|password", re.I)
LOCK = threading.Lock()


def _headers_view(headers):
    if not isinstance(headers, dict):
        return headers
    return {k: (v if v == "[present]" or not CRED.search(str(k)) else "<dropped-credential>") for k, v in sorted(headers.items())}


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("content-length") or 0))
        try:
            data = json.loads(body)
        except ValueError:
            data = {}
        rd = data.get("request_data") or {}
        line = {
            "t": round(time.time(), 3),
            "leg": self.path.strip("/").split("/")[0],
            "litellm_call_id": data.get("litellm_call_id"),
            "input_type": data.get("input_type"),
            "model": data.get("model"),
            "key_alias": rd.get("user_api_key_alias") if isinstance(rd, dict) else None,
            "request_headers": _headers_view(data.get("request_headers")),
            "texts": len(data.get("texts") or []),
            "prompt_marks": sorted(set(MARK.findall(json.dumps(data.get("texts") or [])))),
        }
        with LOCK, open(f"{OUT}/guardrail-calls.jsonl", "a") as f:
            f.write(json.dumps(line, sort_keys=True) + "\n")
        reply = json.dumps({"action": "NONE"}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)

    def log_message(self, *args):
        pass


ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
