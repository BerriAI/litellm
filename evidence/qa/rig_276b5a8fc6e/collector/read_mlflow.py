"""Print each trace's server span, as MLflow stored it, with its spend_logs_metadata attributes."""
import json
import sys

from mlflow import MlflowClient

client = MlflowClient(tracking_uri="http://127.0.0.1:15802")
for otel_id in sys.argv[1:]:
    trace = client.get_trace(f"tr-{otel_id}")
    server = [s for s in trace.data.spans if s.name.startswith("POST")]
    for span in server:
        attrs = {k: v for k, v in (span.attributes or {}).items() if "spend_logs_metadata" in k}
        status = (span.attributes or {}).get("http.status_code")
        print(json.dumps({"mlflow_trace": trace.info.trace_id, "span": span.name, "http.status_code": status, "spend_logs_metadata": attrs}))
