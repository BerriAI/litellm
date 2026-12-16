"""mix_recorder.py <port> <log>: an OTLP/HTTP trace sink standing in for Mixpanel's ingestion endpoint.

Decodes each ExportTraceServiceRequest (protobuf or JSON, gzip or not) and logs one line per span: trace and span id,
name, and the span attributes that say who the request was for (user.id, litellm.call_id, session ids, team id and
any attribute whose value came from the caller's baggage). Never logs request headers."""

import gzip
import json
import sys
import time

import uvicorn
from google.protobuf.json_format import MessageToDict
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route

PORT = int(sys.argv[1])
LOG = sys.argv[2]


def b64hex(v: str | None) -> str | None:
    import base64

    return base64.b64decode(v).hex() if v else None


def value(v: dict) -> object:
    for k in ("stringValue", "intValue", "boolValue", "doubleValue"):
        if k in v:
            return v[k]
    return json.dumps(v)[:200]


async def ingest(request: Request) -> Response:
    raw = await request.body()
    if request.headers.get("content-encoding", "").lower() == "gzip":
        raw = gzip.decompress(raw)
    ctype = request.headers.get("content-type", "")
    msg = ExportTraceServiceRequest()
    if "json" in ctype:
        from google.protobuf.json_format import Parse

        Parse(raw.decode(), msg)
    else:
        msg.ParseFromString(raw)
    d = MessageToDict(msg)
    rows = []
    for rs in d.get("resourceSpans", []):
        for ss in rs.get("scopeSpans", []):
            for s in ss.get("spans", []):
                attrs = {a["key"]: value(a.get("value", {})) for a in s.get("attributes", [])}
                rows.append(
                    {
                        "t": time.time(),
                        "path": request.url.path,
                        "has_authorization": "authorization" in request.headers,
                        "trace": b64hex(s.get("traceId")),
                        "span": b64hex(s.get("spanId")),
                        "parent": b64hex(s.get("parentSpanId")),
                        "name": s.get("name"),
                        "attrs": {k: v for k, v in attrs.items() if k in ("user.id", "session.id", "litellm.call_id", "litellm.team.id", "litellm.session_id", "gen_ai.conversation.id") or k.startswith("litellm.metadata.") or (isinstance(v, str) and "from-caller" in v)},
                    }
                )
    with open(LOG, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return Response(ExportTraceServiceResponse().SerializeToString(), media_type="application/x-protobuf")


app = Starlette(routes=[Route("/{path:path}", ingest, methods=["POST"])])

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
