"""An admin's own logging callback: records what each success and failure event carries.

Writes one summary line per event to events.jsonl, including the request metadata's ``hidden_params`` as the callback
reads it from ``litellm_params.metadata`` (or ``litellm_params.litellm_metadata``), and a full dump per event for the
prompt search. Before anything is written, every credential-holding field (api_key, authorization and the other names
in _CRED_KEYS, at any depth) is dropped and every secret value from the process environment is replaced.
"""

import json
import os
import re
import time

from litellm.integrations.custom_logger import CustomLogger

OUT_DIR = os.environ["QA_CB_DIR"]
LIGHT = os.environ.get("QA_CB_LIGHT") == "1"
PROMPT_MARK = re.compile(r"pm[0-9a-f]{16}")
REDACTED = "redacted-by-litellm"
_SECRET_ENV = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "LITELLM_MASTER_KEY", "LITELLM_LICENSE", "LANGFUSE_SECRET_KEY",
               "LANGFUSE_PUBLIC_KEY", "DATABASE_URL", "QA_BAD_OPENAI_KEY")
_SECRETS = tuple(v for v in (os.environ.get(k) for k in _SECRET_ENV) if v and len(v) > 8)
_CRED_KEYS = frozenset({
    "api_key", "authorization", "x-api-key", "api-key", "master_key", "litellm_license", "aws_secret_access_key",
    "aws_session_token", "aws_access_key_id", "client_secret", "password", "token", "x-goog-api-key",
    "proxy-authorization", "cookie", "set-cookie", "user_api_key", "langfuse_secret", "langfuse_public_key",
    "langfuse_secret_key", "database_url", "openai-organization", "llm_provider-openai-organization",
    "openai-project", "llm_provider-openai-project",
})
# hidden_params fields shown by value; every other field is shown as its redaction state or its type only.
_SHOWN = ("custom_llm_provider", "provider_response_model", "litellm_call_id", "_response_ms", "callback_duration_ms",
          "model_id", "api_base", "response_cost", "litellm_overhead_time_ms", "litellm_model_name")


def _scrub_str(s):
    for secret in _SECRETS:
        if secret in s:
            s = s.replace(secret, "<scrubbed-secret>")
    return s


def _plain(o, depth=0):
    if depth > 40:
        return _scrub_str(repr(o))
    if isinstance(o, dict):
        return {str(k): ("<dropped-credential>" if str(k).lower() in _CRED_KEYS else _plain(v, depth + 1))
                for k, v in o.items()}
    if isinstance(o, (list, tuple, set, frozenset)):
        return [_plain(v, depth + 1) for v in o]
    if isinstance(o, str):
        return _scrub_str(o)
    if isinstance(o, (int, float, bool)) or o is None:
        return o
    dump = getattr(o, "model_dump", None)
    if callable(dump):
        try:
            return _plain(dump(), depth + 1)
        except Exception:  # noqa: BLE001
            pass
    return _scrub_str(repr(o))


def _hidden_params_view(hp):
    if not isinstance(hp, dict):
        return None
    view = {}
    for k, v in sorted(hp.items()):
        if v == REDACTED:
            view[k] = REDACTED
        elif k in _SHOWN and (v is None or isinstance(v, (str, int, float, bool))):
            view[k] = v if not isinstance(v, str) else _scrub_str(v)[:80]
        else:
            view[k] = f"<{type(v).__name__}>"
    return view


def _summary(kwargs, event):
    slo = kwargs.get("standard_logging_object") or {}
    lp = kwargs.get("litellm_params") or {}
    body = (lp.get("proxy_server_request") or {}).get("body") or {}
    md = lp.get("metadata") if isinstance(lp.get("metadata"), dict) else {}
    lmd = lp.get("litellm_metadata") if isinstance(lp.get("litellm_metadata"), dict) else {}
    hp = md.get("hidden_params") if "hidden_params" in md else lmd.get("hidden_params")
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
        "slo_messages": _scrub_str(str(slo.get("messages")))[:160],
        "slo_response": _scrub_str(str(slo.get("response")))[:160],
        "stored_body_no_log": body.get("no-log"),
        "routing_decision": _plain((slo.get("metadata") or {}).get("routing_decision")),
        "is_silent_experiment": (slo.get("metadata") or {}).get("is_silent_experiment"),
        "call_type": slo.get("call_type"),
        "hidden_params_from": "metadata" if "hidden_params" in md else ("litellm_metadata" if "hidden_params" in lmd else None),
        "hidden_params": _hidden_params_view(hp),
        "hidden_params_prompt_marks": sorted(set(PROMPT_MARK.findall(json.dumps(_plain(hp), default=str)))),
    }


class QACallback(CustomLogger):
    def _record(self, kwargs, response_obj, event):
        summary = _summary(kwargs, event)
        if LIGHT:
            text = str(kwargs.get("messages")) + str(kwargs.get("standard_logging_object")) + str(response_obj)
        else:
            text = json.dumps(_plain({"kwargs": kwargs, "response_obj": response_obj}), default=str, sort_keys=True)
        summary["prompt_marks"] = sorted(set(PROMPT_MARK.findall(text)))
        if not LIGHT:
            with open(os.path.join(OUT_DIR, f"{summary['call_id']}.{event}.{os.getpid()}.json"), "w") as f:
                f.write(text)
        with open(os.path.join(OUT_DIR, "events.jsonl"), "a") as f:
            f.write(json.dumps(summary, default=str) + "\n")

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self._record(kwargs, response_obj, "success")

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self._record(kwargs, response_obj, "failure")


handler = QACallback()
