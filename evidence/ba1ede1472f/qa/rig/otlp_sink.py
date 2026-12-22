"""OTLP/HTTP sink standing in for Mixpanel's OTLP endpoint: logs each span's trace id, name and user.id."""
import gzip, json, os, sys, time
from pathlib import Path
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest, ExportTraceServiceResponse
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route

LOG = Path(os.path.expanduser("~/rig-qa87/logs/mixpanel_sink.jsonl"))


def val(v):
    for f in ("string_value", "int_value", "bool_value", "double_value"):
        if v.HasField(f):
            return getattr(v, f)
    return None


async def traces(request: Request):
    body = await request.body()
    if request.headers.get("content-encoding") == "gzip":
        body = gzip.decompress(body)
    req = ExportTraceServiceRequest()
    req.ParseFromString(body)
    with LOG.open("a") as f:
        for rs in req.resource_spans:
            svc = next((val(a.value) for a in rs.resource.attributes if a.key == "service.name"), None)
            for ss in rs.scope_spans:
                for s in ss.spans:
                    attrs = {a.key: val(a.value) for a in s.attributes}
                    f.write(json.dumps({"ts": time.time(), "service": svc, "trace_id": s.trace_id.hex(), "name": s.name,
                                        "user.id": attrs.get("user.id"), "call_id": attrs.get("litellm.call_id"),
                                        "auth": bool(request.headers.get("authorization"))}) + "\n")
    return Response(ExportTraceServiceResponse().SerializeToString(), media_type="application/x-protobuf")


app = Starlette(routes=[Route("/v1/traces", traces, methods=["POST"]), Route("/{p:path}", traces, methods=["POST"])])

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]), log_level="warning")
