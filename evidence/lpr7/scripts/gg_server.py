"""Generic Guardrail API endpoint for the rig: implements the litellm generic guardrail protocol (POST
/beta/litellm_basic_guardrail_api), records what litellm sent (request_headers, input_type, model, call id, whether
the texts hold a prompt marker), and answers {"action": "NONE"} so every request proceeds.

usage: python gg_server.py <port> <log_path>
"""

import json
import os
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT, LOG = int(sys.argv[1]), sys.argv[2]
MARK = re.compile(r"PRM_([a-z]\d+)([a-z0-9]+)_END")
SECRET = ("authorization", "api-key", "api_key", "token", "secret", "cookie", "credential", "password")


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        n = int(self.headers.get("content-length") or 0)
        raw = self.rfile.read(n) if n else b""
        try:
            body = json.loads(raw)
        except Exception:
            body = {}
        rh = body.get("request_headers") or {}
        texts = json.dumps(body.get("texts") or []) + json.dumps(body.get("structured_messages") or [])
        m = MARK.search(texts)
        rec = {
            "ts": time.time(), "path": self.path, "input_type": body.get("input_type"), "model": body.get("model"),
            "litellm_call_id": body.get("litellm_call_id"),
            "scen": m.group(1) if m else None, "texts_hold_marker": bool(m),
            "request_headers": {k: (f"<redacted len={len(str(v))}>" if any(s in k.lower() for s in SECRET) and v != "[present]" else v)
                                for k, v in (rh.items() if isinstance(rh, dict) else [])},
            "request_data_keys": sorted((body.get("request_data") or {}).keys()),
        }
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        out = b'{"action": "NONE"}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *_):
        return


os.close(os.open(LOG, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600))
srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
print(f"gg pid={os.getpid()} listening on 127.0.0.1:{PORT} log={LOG}", flush=True)
srv.serve_forever()
