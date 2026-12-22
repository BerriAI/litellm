"""Rig CustomLogger: records, per request, the trace id New Relic's logger would stamp on its AIM events (by calling
NewRelicLogger._get_trace_context on the real callback kwargs) beside the StandardLoggingPayload trace id."""
import json
import os

from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.newrelic.newrelic import NewRelicLogger

OUT = os.environ["LPR_NR_OUT"]


class Rec(CustomLogger):
    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        slo = kwargs.get("standard_logging_object") or {}
        md = (kwargs.get("litellm_params") or {}).get("metadata") or {}
        nr_tid = NewRelicLogger._get_trace_context(NewRelicLogger.__new__(NewRelicLogger), kwargs, slo)
        with open(OUT, "a") as f:
            f.write(json.dumps({"call_id": kwargs.get("litellm_call_id"), "slo_trace_id": slo.get("trace_id"),
                                "metadata_traceparent": (md.get("headers") or {}).get("traceparent"),
                                "newrelic_trace_id": nr_tid}) + "\n")


proxy_handler_instance = Rec()
