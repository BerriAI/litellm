"""An admin's own logging callback: append what each success and failure event hands it to a file."""
import json, os

from litellm.integrations.custom_logger import CustomLogger


def _dump(value):
    return json.dumps(value, default=str)


class RecordingLogger(CustomLogger):
    def _write(self, kind, kwargs, response_obj):
        slo = kwargs.get("standard_logging_object") or {}
        record = {
            "kind": kind,
            "call_id": kwargs.get("litellm_call_id"),
            "kwargs_messages": _dump(kwargs.get("messages")),
            "kwargs_input": _dump(kwargs.get("input")),
            "complete_input_dict": _dump((kwargs.get("additional_args") or {}).get("complete_input_dict")),
            "original_response": _dump(kwargs.get("original_response")),
            "response_obj": _dump(response_obj),
            "slo_messages": _dump(slo.get("messages")),
            "slo_response": _dump(slo.get("response")),
        }
        with open(os.environ["QA_CB_FILE"], "a") as f:
            f.write(json.dumps(record) + "\n")

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self._write("success", kwargs, response_obj)

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self._write("failure", kwargs, response_obj)


handler = RecordingLogger()
