"""plugin_echo.py <port> <log.jsonl>: the rig's /plugin-proxy backend. Logs every request as one JSON line with its raw
header list in arrival order (credential values replaced by `<redacted len=N>`), then answers 200 with a small JSON
echo of the method, path and query."""
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT, LOG = int(sys.argv[1]), sys.argv[2]
SECRET = ("authorization", "api-key", "api_key", "token", "secret", "cookie", "credential", "password")


class Echo(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _handle(self) -> None:
        length = int(self.headers.get("content-length") or 0)
        body = self.rfile.read(length) if length else b""
        raw = [[k, f"<redacted len={len(v)}>" if any(m in k.lower() for m in SECRET) else v]
               for k, v in self.headers.items()]
        with open(LOG, "a", encoding="utf-8") as log:
            log.write(json.dumps({"ts": time.time(), "method": self.command, "path": self.path, "raw_headers": raw,
                                  "headers": dict(raw), "body": body.decode("utf-8", "replace")}) + "\n")
        payload = json.dumps({"plugin": "lpr-echo", "method": self.command, "path": self.path}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = _handle

    def log_message(self, *_: object) -> None:
        return


os.close(os.open(LOG, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600))
server = ThreadingHTTPServer(("127.0.0.1", PORT), Echo)
print(f"plugin echo listening on 127.0.0.1:{PORT} log={LOG}", flush=True)
server.serve_forever()
