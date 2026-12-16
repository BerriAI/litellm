"""ddsink.py <port> <log>: stands in for the Datadog agent's HTTP intake (a real socket at the agent boundary).
Logs method, path and payload size of every request and answers 200 so the tracer keeps flushing."""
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
            f.write(json.dumps({"ts": time.time(), "method": self.command, "path": self.path, "bytes": len(body),
                                "trace_count": self.headers.get("X-Datadog-Trace-Count")}) + "\n")
        out = b'{"rate_by_service":{}}' if "traces" in self.path else b"{}"
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    do_GET = do_POST = do_PUT = _h

    def log_message(self, *_: object) -> None:
        return


open(LOG, "w").close()
print(f"ddsink listening on 127.0.0.1:{PORT}", flush=True)
ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
