"""An admin's own logging callback: records what each success and failure event carries."""

import json
import os
import re
import time

from litellm.integrations.custom_logger import CustomLogger

OUT_DIR = os.environ["QA_CB_DIR"]
LIGHT = os.environ.get("QA_CB_LIGHT") == "1"
PROMPT_MARK = re.compile(r"pm[0-9a-f]{16}")


def _plain(o):
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set, frozenset)):
        return [_plain(v) for v in o]
    return o


def _dump(obj):
    return json.dumps(_plain(obj), default=lambda o: _plain(getattr(o, "model_dump", lambda: repr(o))()), sort_keys=True)


def _summary(kwargs, response_obj, event):
    slo = kwargs.get("standard_logging_object") or {}
    body = ((kwargs.get("litellm_params") or {}).get("proxy_server_request") or {}).get("body") or {}
    return {
        "t": time.time(),
        "pid": os.getpid(),
        "event": event,
        "call_id": kwargs.get("litellm_call_id"),
        "status": slo.get("status"),
        "key_alias": (slo.get("metadata") or {}).get("user_api_key_alias"),
        "model_group": slo.get("model_group"),
        "prompt_tokens": slo.get("prompt_tokens"),
        "completion_tokens": slo.get("completion_tokens"),
        "response_cost": slo.get("response_cost"),
        "slo_messages": str(slo.get("messages"))[:160],
        "slo_response": str(slo.get("response"))[:160],
        "stored_body_no_log": body.get("no-log"),
        "routing_decision": (slo.get("metadata") or {}).get("routing_decision"),
        "is_silent_experiment": (slo.get("metadata") or {}).get("is_silent_experiment"),
        "call_type": slo.get("call_type"),
    }


class QACallback(CustomLogger):
    def _record(self, kwargs, response_obj, event):
        summary = _summary(kwargs, response_obj, event)
        if LIGHT:
            text = str(kwargs.get("messages")) + str(kwargs.get("standard_logging_object")) + str(response_obj)
            summary["prompt_marks"] = sorted(set(PROMPT_MARK.findall(text)))
        else:
            text = _dump({"kwargs": kwargs, "response_obj": response_obj})
            summary["prompt_marks"] = sorted(set(PROMPT_MARK.findall(text)))
            with open(os.path.join(OUT_DIR, f"{summary['call_id']}.{event}.{os.getpid()}.json"), "w") as f:
                f.write(text)
        with open(os.path.join(OUT_DIR, "events.jsonl"), "a") as f:
            f.write(json.dumps(summary, default=str) + "\n")

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self._record(kwargs, response_obj, "success")

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self._record(kwargs, response_obj, "failure")


handler = QACallback()
