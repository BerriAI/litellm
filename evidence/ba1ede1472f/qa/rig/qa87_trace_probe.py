"""A user-written custom success callback: records the trace sources a logging integration receives for each call
(the request headers' traceparent that New Relic reads first, and the StandardLoggingPayload trace_id)."""
import json, os, time
from litellm.integrations.custom_logger import CustomLogger

LOG = os.path.expanduser("~/rig-qa87/logs/trace_probe.jsonl")


class TraceProbe(CustomLogger):
    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        lp = kwargs.get("litellm_params") or {}
        md = lp.get("metadata") or {}
        hdrs = md.get("headers") or {}
        slo = kwargs.get("standard_logging_object") or {}
        with open(LOG, "a") as f:
            f.write(json.dumps({"ts": time.time(), "call_id": kwargs.get("litellm_call_id"),
                                "metadata_headers_traceparent": next((v for k, v in hdrs.items() if k.lower() == "traceparent"), None),
                                "standard_logging_trace_id": slo.get("trace_id"),
                                "session_id": slo.get("session_id") if isinstance(slo, dict) else None}) + "\n")


proxy_handler_instance = TraceProbe()
