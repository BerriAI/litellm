"""Admin-written callbacks for the caveats probe.

Capture records what a custom logger's pre-call, post-call, success, and failure hooks receive.
CacheProbe is the built-in prompt cache alert logger with its Redis step replaced by a record of the
update its detector computes from the same kwargs.
"""
import json
import os

from litellm.integrations.custom_logger import CustomLogger


def _write(record):
    with open(os.environ["CAPTURE_FILE"], "a") as f:
        f.write(json.dumps(record) + "\n")


def _record(kwargs, hook):
    additional_args = kwargs.get("additional_args") or {}
    _write(
        {
            "hook": hook,
            "call_id": kwargs.get("litellm_call_id"),
            "messages": json.dumps(kwargs.get("messages"), default=str),
            "raw_request": json.dumps(additional_args.get("complete_input_dict"), default=str),
            "additional_args": json.dumps(additional_args, default=str),
            "raw_response": str(kwargs.get("original_response")),
            "raw_request_typed_dict": json.dumps(kwargs.get("raw_request_typed_dict"), default=str),
        }
    )


class Capture(CustomLogger):
    def log_pre_api_call(self, model, messages, kwargs):
        _record(kwargs, "pre_api_call")

    def log_post_api_call(self, kwargs, response_obj, start_time, end_time):
        _record(kwargs, "post_api_call")

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        _record(kwargs, "success")

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        _record(kwargs, "failure")


capture_instance = Capture()

try:
    from litellm.integrations.prompt_cache_alerts.detector import PromptCacheAlertLogger, observe
    from litellm.integrations.prompt_cache_alerts.evidence import cacheable_prefix

    class CacheProbe(PromptCacheAlertLogger):
        async def _observe(self, kwargs, succeeded):
            update = observe(kwargs, b"k" * 32, succeeded)
            body = (kwargs.get("additional_args") or {}).get("complete_input_dict")
            _write(
                {
                    "hook": "prompt_cache_alert",
                    "call_id": kwargs.get("litellm_call_id"),
                    "update": type(update).__name__,
                    "event": getattr(update, "event", None),
                    "prefix": type(cacheable_prefix(body, b"k" * 32)).__name__,
                    "body_keys": sorted(body) if isinstance(body, dict) else str(type(body)),
                    "original_response_is_redacted": "redacted-by-litellm" in str(kwargs.get("original_response")),
                }
            )

    cache_probe_instance = CacheProbe(b"k" * 32, lambda: None, None)
except ImportError as e:  # not on this tree
    print("no prompt cache alerts on this tree", e)

    class _Noop(CustomLogger):
        pass

    cache_probe_instance = _Noop()
