"""An admin's own logging callback. For each success and failure event it appends to a file which top-level kwargs
fields (and the response object) carry a QA prompt marker (pm + 32 hex) or answer marker (rq + 12 lowercase letters),
plus the shape of the raw provider request and response. It never writes field contents, so no key reaches the file."""
import json, os, re

from litellm.integrations.custom_logger import CustomLogger

PROMPT = re.compile(r"pm[0-9a-f]{32}")
ANSWER = re.compile(r"rq[a-z]{12}")


def _dump(value):
    try:
        return json.dumps(value, default=str)
    except Exception as e:  # circular or odd values
        return f"<unserializable {type(e).__name__}>"


def _markers(text):
    return sorted(set(PROMPT.findall(text))), sorted(set(ANSWER.findall(text)))


class RecordingLogger(CustomLogger):
    def _write(self, kind, kwargs, response_obj):
        slo = kwargs.get("standard_logging_object") or {}
        additional_args = kwargs.get("additional_args")
        cid = additional_args.get("complete_input_dict") if isinstance(additional_args, dict) else None
        orig = kwargs.get("original_response")
        prompt_in, answer_in = {}, {}
        for name, value in [*kwargs.items(), ("<response_obj>", response_obj)]:
            p, a = _markers(_dump(value))
            if p:
                prompt_in[name] = p
            if a:
                answer_in[name] = a
        record = {
            "kind": kind,
            "call_id": kwargs.get("litellm_call_id"),
            "call_type": str(kwargs.get("call_type")),
            "complete_input_dict_keys": sorted(cid) if isinstance(cid, dict) else (None if cid is None else type(cid).__name__),
            "complete_input_dict_extra_body_keys": sorted(cid["extra_body"]) if isinstance(cid, dict) and isinstance(cid.get("extra_body"), dict) else None,
            "original_response": orig if orig == "redacted-by-litellm" or orig is None else f"<{type(orig).__name__}, {len(_dump(orig))} chars>",
            "response_obj_type": type(response_obj).__name__,
            "response_cost": kwargs.get("response_cost"),
            "slo_response_cost": slo.get("response_cost") if isinstance(slo, dict) else None,
            "slo_total_tokens": slo.get("total_tokens") if isinstance(slo, dict) else None,
            "slo_status": slo.get("status") if isinstance(slo, dict) else None,
            "prompt_in": prompt_in,
            "answer_in": answer_in,
        }
        with open(os.environ["QA_CB_FILE"], "a") as f:
            f.write(json.dumps(record) + "\n")

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self._write("success", kwargs, response_obj)

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self._write("failure", kwargs, response_obj)


handler = RecordingLogger()
