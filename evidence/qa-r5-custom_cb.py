"""An admin's own logging callback. For each success and failure event it appends to a file which top-level kwargs
fields (and the response object) carry a QA prompt marker (pm + 32 hex) or answer marker (rq + 12 lowercase letters),
plus the shape of the raw provider request, the raw request copy that log_raw_request_response adds, the curl string
some providers log, the raw response, and the streamed answer. It never writes field contents, so no key reaches the
file."""
import json, os, re

from litellm.integrations.custom_logger import CustomLogger

PROMPT = re.compile(r"pm[0-9a-f]{32}")
ANSWER = re.compile(r"rq[a-z]{12}")
REDACTED = "redacted-by-litellm"


def _dump(value):
    try:
        return json.dumps(value, default=str)
    except Exception as e:  # circular or odd values
        return f"<unserializable {type(e).__name__}>"


def _markers(text):
    return sorted(set(PROMPT.findall(text))), sorted(set(ANSWER.findall(text)))


def _shape(d):
    """(sorted keys, sorted keys whose value is not the redaction marker) of a provider request dict."""
    if d is None:
        return None, None
    if not isinstance(d, dict):
        return type(d).__name__, None
    return sorted(d), sorted(k for k, v in d.items() if v != REDACTED)


def _short(value):
    if value is None or value == REDACTED:
        return value
    return f"<{type(value).__name__}, {len(_dump(value))} chars>"


class RecordingLogger(CustomLogger):
    def _write(self, kind, kwargs, response_obj):
        slo = kwargs.get("standard_logging_object") or {}
        additional_args = kwargs.get("additional_args")
        cid = additional_args.get("complete_input_dict") if isinstance(additional_args, dict) else None
        raw = kwargs.get("raw_request_typed_dict")
        raw_body = raw.get("raw_request_body") if isinstance(raw, dict) else None
        metadata = (kwargs.get("litellm_params") or {}).get("metadata") or {}
        orig = kwargs.get("original_response")
        prompt_in, answer_in = {}, {}
        for name, value in [*kwargs.items(), ("<response_obj>", response_obj)]:
            p, a = _markers(_dump(value))
            if p:
                prompt_in[name] = p
            if a:
                answer_in[name] = a
        cid_keys, cid_kept = _shape(cid)
        raw_keys, raw_kept = _shape(raw_body)
        served = kwargs.get("served_output_texts")
        record = {
            "kind": kind,
            "call_id": kwargs.get("litellm_call_id"),
            "call_type": str(kwargs.get("call_type")),
            "complete_input_dict_keys": cid_keys,
            "complete_input_dict_kept": cid_kept,
            "complete_input_dict_extra_body_keys": sorted(cid["extra_body"]) if isinstance(cid, dict) and isinstance(cid.get("extra_body"), dict) else None,
            "raw_request_typed_dict": None if raw is None else sorted(raw) if isinstance(raw, dict) else type(raw).__name__,
            "raw_request_body_keys": raw_keys,
            "raw_request_body_kept": raw_kept,
            "metadata_raw_request": _short(metadata.get("raw_request")) if isinstance(metadata, dict) else None,
            "request_str": _short(additional_args.get("request_str")) if isinstance(additional_args, dict) else None,
            "served_output_texts": None if served is None else f"<{len(served)} entries>" if isinstance(served, list) else type(served).__name__,
            "original_response": _short(orig),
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
