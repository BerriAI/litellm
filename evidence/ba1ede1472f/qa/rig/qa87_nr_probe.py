"""Custom success callback: records what a logging callback receives and the trace ID New Relic's own resolution
(NewRelicLogger._get_trace_context, unchanged) computes from the same kwargs."""
import json, os, time
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.newrelic.newrelic import NewRelicLogger

LOG = os.path.expanduser("~/rig-qa87/logs/nr_probe.jsonl")


class NRProbe(CustomLogger):
    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        lp = kwargs.get("litellm_params") or {}
        md = lp.get("metadata") or {}
        hdrs = md.get("headers")
        slo = kwargs.get("standard_logging_object") or {}
        nr_trace = NewRelicLogger._get_trace_context(None, kwargs, slo)
        with open(LOG, "a") as f:
            f.write(json.dumps({"ts": time.time(), "call_id": kwargs.get("litellm_call_id"),
                                "metadata_has_headers": isinstance(hdrs, dict), "header_names": sorted(hdrs)[:40] if isinstance(hdrs, dict) else None,
                                "headers_traceparent": next((v for k, v in (hdrs or {}).items() if k.lower() == "traceparent"), None),
                                "slo_trace_id": slo.get("trace_id"), "newrelic_trace_id": nr_trace}) + "\n")


proxy_handler_instance = NRProbe()
