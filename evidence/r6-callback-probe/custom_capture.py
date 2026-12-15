"""An admin-written callback that records the raw provider request and response it receives."""
import json
import os

from litellm.integrations.custom_logger import CustomLogger


def _record(kwargs, status):
    additional_args = kwargs.get("additional_args") or {}
    record = {
        "status": status,
        "call_id": kwargs.get("litellm_call_id"),
        "kwargs_messages": json.dumps(kwargs.get("messages"), default=str),
        "raw_request": json.dumps(additional_args.get("complete_input_dict"), default=str),
        "raw_response": str(kwargs.get("original_response")),
        "raw_request_dict": json.dumps(kwargs.get("raw_request_typed_dict"), default=str),
        "served_output": json.dumps(kwargs.get("served_output_texts"), default=str),
    }
    with open(os.environ["CAPTURE_FILE"], "a") as f:
        f.write(json.dumps(record) + "\n")


class Capture(CustomLogger):
    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        _record(kwargs, "success")

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        _record(kwargs, "failure")


capture_instance = Capture()
