"""HTTP sink for the generic_api logger and the Langfuse OTLP exporter: appends each request (path, headers, parsed body, or base64 of a non-JSON body) as one JSON line.

usage: python sink.py <port> <log_path>
"""

import base64
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT, LOG = int(sys.argv[1]), sys.argv[2]
SECRET = ("authorization", "api-key", "api_key", "token", "secret", "cookie", "credential", "password")


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        n = int(self.headers.get("content-length") or 0)
        raw = self.rfile.read(n) if n else b""
        try:
            body = json.loads(raw)
        except Exception:
            body = {"raw_b64": base64.b64encode(raw).decode()}
        hdrs = {k: (f"<redacted len={len(v)}>" if any(m in k.lower() for m in SECRET) else v)
                for k, v in self.headers.items()}
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.time(), "path": self.path, "headers": hdrs, "body": body}) + "\n")
        out = b'{"ok": true}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    do_PUT = do_POST

    def log_message(self, *_):
        return


os.close(os.open(LOG, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600))
srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
print(f"sink pid={os.getpid()} listening on 127.0.0.1:{PORT} log={LOG}", flush=True)
srv.serve_forever()
