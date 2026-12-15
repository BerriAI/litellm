"""mix_sink.py <port> <log>: an OTLP/HTTP trace sink standing in for Mixpanel's ingestion endpoint (no Mixpanel Cloud
token exists for this audit). Decodes each ExportTraceServiceRequest (protobuf or JSON, gzip or not) and logs one line
per span with every attribute and the resource's service.name. Request headers are never logged; only whether an
Authorization header was present."""
import gzip
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from google.protobuf.json_format import Parse
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest, ExportTraceServiceResponse

PORT, LOG = int(sys.argv[1]), sys.argv[2]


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
        raw = self.rfile.read(int(self.headers.get("content-length") or 0))
        if (self.headers.get("content-encoding") or "").lower() == "gzip":
            raw = gzip.decompress(raw)
        req = ExportTraceServiceRequest()
        rows = []
        try:
            if "json" in (self.headers.get("content-type") or ""):
                Parse(raw.decode(), req)
            else:
                req.ParseFromString(raw)
            for rs in req.resource_spans:
                res = {kv.key: attr_value(kv.value) for kv in rs.resource.attributes}
                for ss in rs.scope_spans:
                    for sp in ss.spans:
                        rows.append({
                            "ts": time.time(), "path": self.path, "has_authorization": "authorization" in {k.lower() for k in self.headers},
                            "service": res.get("service.name"), "trace_id": sp.trace_id.hex(), "span_id": sp.span_id.hex(),
                            "parent": sp.parent_span_id.hex() or None, "name": sp.name, "scope": ss.scope.name,
                            "attrs": {kv.key: attr_value(kv.value) for kv in sp.attributes},
                        })
        except Exception as e:  # noqa: BLE001
            rows.append({"ts": time.time(), "path": self.path, "decode_error": repr(e)[:300]})
        with open(LOG, "a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        payload = ExportTraceServiceResponse().SerializeToString()
        self.send_response(200)
        self.send_header("Content-Type", "application/x-protobuf")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_):
        return


if not os.path.exists(LOG):
    os.close(os.open(LOG, os.O_WRONLY | os.O_CREAT, 0o600))
print(f"mixpanel sink pid={os.getpid()} on 127.0.0.1:{PORT} log={LOG}", flush=True)
ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
