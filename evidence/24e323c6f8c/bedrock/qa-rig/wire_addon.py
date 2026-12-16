"""mitmdump addon: records what each upstream (Bedrock) request carried, and nothing else.

One JSON line per request to $QA_WIRE_LOG: time, host, method, path without its query string, response status (or the
error), the request's W3C `traceparent`, `tracestate` and `baggage` values, and any qa<12 hex> marks in the request
body. Header names are allowlisted: `authorization`, `x-amz-*` and every other header are never read or written, and
the query string (where a presigned URL would carry `X-Amz-Signature`) is dropped. Flows are never saved."""

import json
import os
import re
import time

from mitmproxy import http

LOG = os.environ["QA_WIRE_LOG"]
KEEP = ("traceparent", "tracestate", "baggage")
MARK = re.compile(rb"qa[0-9a-f]{12}")


def _record(flow: http.HTTPFlow, status: int | None, error: str | None) -> None:
    body = flow.request.raw_content or b""
    row = {
        "t": time.time(),
        "host": flow.request.pretty_host,
        "method": flow.request.method,
        "path": flow.request.path.split("?", 1)[0],
        "status": status,
        "error": error,
        "marks": sorted({m.decode() for m in MARK.findall(body)}),
        **{name: flow.request.headers.get_all(name) for name in KEEP},
    }
    with open(LOG, "a") as fh:
        fh.write(json.dumps(row) + "\n")


class Wire:
    def response(self, flow: http.HTTPFlow) -> None:
        _record(flow, flow.response.status_code if flow.response else None, None)

    def error(self, flow: http.HTTPFlow) -> None:
        _record(flow, None, type(flow.error).__name__ if flow.error else "error")


addons = [Wire()]
