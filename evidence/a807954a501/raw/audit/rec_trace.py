"""Forwarding OTLP/HTTP recorder for the PR 58687 baggage audit.

usage: rec_trace.py <listen_port> <jaeger_otlp_base> <langfuse_base> <jsonl_log>

Every export the proxy sends is decoded (protobuf or JSON) and logged as one JSON line per span: destination, service,
trace/span/parent ids, name, kind, links, and every span attribute (string values cut at 400 chars). The same bytes
are then forwarded to the real destination (paths under /api/public/otel to the self-hosted Langfuse, everything else
to Jaeger) and the destination's status is logged with the span. Request headers are never logged.
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from google.protobuf.json_format import Parse
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

PORT, JAEGER, LANGFUSE, LOG = int(sys.argv[1]), sys.argv[2].rstrip("/"), sys.argv[3].rstrip("/"), sys.argv[4]
HOP = frozenset({"host", "content-length", "transfer-encoding", "connection", "accept-encoding"})


def attr_value(v):
    kind = v.WhichOneof("value")
    if kind is None:
        return None
    raw = getattr(v, kind)
    if kind == "array_value":
        return [attr_value(x) for x in raw.values]
    if kind == "kvlist_value":
        return {kv.key: attr_value(kv.value) for kv in raw.values}
    if kind == "bytes_value":
        return raw.hex()
    if isinstance(raw, str) and len(raw) > 400:
        return raw[:400] + f"...<{len(raw)} chars>"
    return raw


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("content-length") or 0))
        dest = "langfuse" if self.path.startswith("/api/public/otel") else "jaeger"
        upstream = (LANGFUSE if dest == "langfuse" else JAEGER) + self.path
        batch = time.time_ns()
        lines = []
        try:
            req = ExportTraceServiceRequest()
            if "json" in (self.headers.get("content-type") or ""):
                Parse(body.decode(), req)
            else:
                req.ParseFromString(body)
            for rs in req.resource_spans:
                res = {kv.key: attr_value(kv.value) for kv in rs.resource.attributes}
                for ss in rs.scope_spans:
                    for sp in ss.spans:
                        lines.append({
                            "ts": time.time(), "batch": batch, "dest": dest, "path": self.path,
                            "service": res.get("service.name"), "resource": res,
                            "trace_id": sp.trace_id.hex(), "span_id": sp.span_id.hex(),
                            "parent": sp.parent_span_id.hex() or None, "name": sp.name, "kind": sp.kind,
                            "scope": ss.scope.name,
                            "links": [[l.trace_id.hex(), l.span_id.hex()] for l in sp.links],
                            "attrs": {kv.key: attr_value(kv.value) for kv in sp.attributes},
                        })
        except Exception as e:  # noqa: BLE001
            lines.append({"ts": time.time(), "batch": batch, "dest": dest, "path": self.path, "decode_error": repr(e)[:300], "bytes": len(body)})
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        try:
            with urllib.request.urlopen(urllib.request.Request(upstream, data=body, headers=headers, method="POST"), timeout=30) as r:
                status, payload, rh = r.status, r.read(), r.headers
        except urllib.error.HTTPError as e:
            status, payload, rh = e.code, e.read(), e.headers
        except Exception as e:  # noqa: BLE001
            status, payload, rh = 502, repr(e).encode(), {}
        with open(LOG, "a", encoding="utf-8") as f:
            for ln in lines:
                ln["upstream_status"] = status
                f.write(json.dumps(ln) + "\n")
        self.send_response(status)
        for k, v in (rh.items() if hasattr(rh, "items") else []):
            if k.lower() not in HOP:
                self.send_header(k, v)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_):
        return


if not os.path.exists(LOG):
    os.close(os.open(LOG, os.O_WRONLY | os.O_CREAT, 0o600))
print(f"trace recorder pid={os.getpid()} on 127.0.0.1:{PORT} jaeger={JAEGER} langfuse={LANGFUSE} log={LOG}", flush=True)
ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
