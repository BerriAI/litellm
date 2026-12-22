"""Find the request's trace in MLflow with the MLflow client, the way an operator reads it, and print its server span.

usage: mlflow_find.py TRACKING_URI SINCE_MS ROUTE
The request's trace is the one created after SINCE_MS whose server span has http.target == ROUTE.
"""
import json
import sys
import time

from mlflow import MlflowClient

uri, since_ms, route = sys.argv[1], int(sys.argv[2]), sys.argv[3]
client = MlflowClient(tracking_uri=uri)
PREFIX = "litellm.metadata.spend_logs_metadata."


def server_span(trace):
    for span in trace.data.spans:
        if (span.attributes or {}).get("http.target") == route:
            return span
    return None


found = None
for _ in range(45):
    for info in client.search_traces(experiment_ids=["0"], filter_string=f"trace.timestamp_ms > {since_ms}", max_results=50):
        trace = client.get_trace(info.info.trace_id) if not info.data.spans else info
        span = server_span(trace)
        if span is not None:
            found = (trace, span)
            break
    if found:
        break
    time.sleep(2)
if not found:
    print(json.dumps({"error": f"no trace with a server span for {route} after {since_ms}"}))
    sys.exit(1)
trace, span = found
attrs = span.attributes or {}
listed = {k[len(PREFIX):]: v for k, v in sorted(attrs.items()) if k.startswith(PREFIX)}
others = sum(1 for s in trace.data.spans if s is not span and any(k.startswith(PREFIX) for k in (s.attributes or {})))
print(json.dumps({
    "trace_id": trace.info.trace_id,
    "server_span": span.name,
    "http.status_code": attrs.get("http.status_code"),
    "listed": listed or None,
    "other_spans_with_listed": others,
    "span_count": len(trace.data.spans),
}))
