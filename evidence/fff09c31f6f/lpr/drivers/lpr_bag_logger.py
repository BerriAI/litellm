"""Rig probe loaded through the documented custom-callback extension point.

Records, for every proxy hook and logging event, the OpenTelemetry Baggage and span the code runs under, keyed by the
request's marker (``lpr-<tag>.`` in the prompt) and its call id. Also captures every record the
``opentelemetry.context`` logger emits (``Failed to detach context``) so a context error cannot hide in stdout noise."""
import json
import logging
import os
import re
import threading
import time

from opentelemetry import baggage, context, trace

from litellm.integrations.custom_logger import CustomLogger

OUT = os.environ.get("LPR_BAG_OUT", "/home/yucheng_berri_ai/w/wt-lit11969-lpr8-a981637f/.cvm-out/lpr/rb4b9/bag-events.jsonl")
CTX_ERR = os.environ.get("LPR_CTX_ERR_OUT", "/home/yucheng_berri_ai/w/wt-lit11969-lpr8-a981637f/.cvm-out/lpr/rb4b9/ctx-errors.log")
_lock = threading.Lock()
_MARK = re.compile(r"lpr-[a-z0-9_]+\.")


class _CtxErrors(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        try:
            with open(CTX_ERR, "a", encoding="utf-8") as f:
                f.write(json.dumps({"ts": time.time(), "pid": os.getpid(), "logger": record.name,
                                    "level": record.levelname, "msg": record.getMessage(),
                                    "exc": logging.Formatter().formatException(record.exc_info) if record.exc_info else None}) + "\n")
        except Exception:
            pass


_h = _CtxErrors(level=logging.WARNING)
for name in ("opentelemetry.context", "opentelemetry.attributes", "opentelemetry.sdk.trace", "opentelemetry.trace"):
    logging.getLogger(name).addHandler(_h)


def _marker(obj: object) -> str | None:
    try:
        text = json.dumps(obj, default=str)[:20000]
    except Exception:
        text = str(obj)[:20000]
    m = _MARK.search(text)
    return m.group(0) if m else None


def _sess_from_data(data: object) -> dict:
    """Session fields the request carries into a proxy hook (``data`` is the request body dict)."""
    if not isinstance(data, dict):
        return {}
    out = {"litellm_session_id": data.get("litellm_session_id"), "litellm_trace_id": data.get("litellm_trace_id")}
    for bucket in ("metadata", "litellm_metadata"):
        md = data.get(bucket)
        if isinstance(md, dict):
            for k in ("session_id", "trace_id", "_complexity_router_child_session_id", "litellm_caller_session_id",
                      "litellm_session_id_generated", "tags"):
                if k in md:
                    out[f"{bucket}.{k}"] = md[k] if not isinstance(md[k], (set, tuple)) else sorted(md[k])
    return out


def _sess_from_kwargs(kwargs: object) -> dict:
    """Session fields the logging payload carries (standard logging object and litellm_params metadata)."""
    if not isinstance(kwargs, dict):
        return {}
    out = {"litellm_session_id": (kwargs.get("litellm_params") or {}).get("litellm_session_id")}
    slo = kwargs.get("standard_logging_object")
    if isinstance(slo, dict):
        out["slo.session_id"] = slo.get("session_id")
        out["slo.trace_id"] = slo.get("trace_id")
        out["slo.request_tags"] = slo.get("request_tags")
    md = (kwargs.get("litellm_params") or {}).get("metadata")
    if isinstance(md, dict):
        for k in ("session_id", "_complexity_router_child_session_id", "litellm_session_id_generated", "tags"):
            if k in md:
                out[f"metadata.{k}"] = md[k]
    return out


def _record(event: str, payload: object, call_id: object = None, sess: dict | None = None) -> None:
    span = trace.get_current_span()
    sc = span.get_span_context()
    row = {
        "ts": time.time(),
        "pid": os.getpid(),
        "thread": threading.current_thread().name,
        "event": event,
        "marker": _marker(payload),
        "call_id": call_id if isinstance(call_id, str) else None,
        "baggage": {k: str(v) for k, v in baggage.get_all(context.get_current()).items()},
        "span_trace": format(sc.trace_id, "032x") if sc.is_valid else None,
        "span_name": getattr(span, "name", None),
        "span_recording": span.is_recording(),
        "sess": sess or {},
    }
    with _lock, open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


class LprBagLogger(CustomLogger):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        _record("pre_call_hook", data.get("messages") or data.get("input") or data, data.get("litellm_call_id"), _sess_from_data(data))
        return data

    async def async_post_call_success_hook(self, data, user_api_key_dict, response):
        _record("post_call_success_hook", data.get("messages") or data.get("input") or data, data.get("litellm_call_id"))
        return response

    async def async_post_call_failure_hook(self, request_data, original_exception, user_api_key_dict, traceback_str=None):
        _record("post_call_failure_hook", request_data.get("messages") or request_data, request_data.get("litellm_call_id"), _sess_from_data(request_data))

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        _record("log_success", kwargs.get("messages") or kwargs.get("input") or kwargs.get("standard_logging_object"), kwargs.get("litellm_call_id"), _sess_from_kwargs(kwargs))

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        _record("log_failure", kwargs.get("messages") or kwargs.get("input") or kwargs.get("standard_logging_object"), kwargs.get("litellm_call_id"), _sess_from_kwargs(kwargs))

    async def async_log_failed_attempt(self, kwargs, start_time, end_time):
        _record("log_failed_attempt", kwargs.get("messages") or kwargs.get("input"), kwargs.get("litellm_call_id"))

    def log_success_event(self, kwargs, response_obj, start_time, end_time):
        _record("sync_log_success", kwargs.get("messages") or kwargs.get("input"), kwargs.get("litellm_call_id"))


proxy_handler_instance = LprBagLogger()
