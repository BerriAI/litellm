"""fail500.py <port> <log>: answers every request with HTTP 500 and an OpenAI-shaped error body (upstream fault)."""
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT, LOG = int(sys.argv[1]), sys.argv[2]


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _h(self) -> None:
        n = int(self.headers.get("content-length") or 0)
        body = self.rfile.read(n) if n else b""
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.time(), "path": self.path,
                                "traceparent": self.headers.get("traceparent"),
                                "baggage": self.headers.get("baggage"),
                                "body_head": body[:200].decode("utf-8", "replace")}) + "\n")
        out = json.dumps({"error": {"message": "lpr synthetic upstream failure", "type": "server_error"}}).encode()
        self.send_response(500)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    do_GET = do_POST = _h

    def log_message(self, *_: object) -> None:
        return


open(LOG, "w").close()
print(f"fail500 listening on 127.0.0.1:{PORT}", flush=True)
ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
