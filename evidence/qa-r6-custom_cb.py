"""An admin's own logging callback. For each success and failure event it appends to a file which top-level kwargs
fields (and the response object) carry a QA prompt marker (pm + 32 hex) or answer marker (rq + 12 lowercase letters),
the dotted paths inside kwargs where either marker sits, plus the shape of the raw provider request, the raw request
copy that log_raw_request_response adds, the curl string some providers log, the raw response, the raw response copy
in litellm_params.metadata.hidden_params (and litellm_metadata.hidden_params, and the stored request body's metadata),
and the streamed answer. Its async_logging_hook writes the same record to a second file. It never writes field
contents, so no key reaches the file."""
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


def _plain(value, depth=0, seen=frozenset()):
    if depth > 14:
        return "<depth>"
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    if id(value) in seen:
        return "<cycle>"
    seen = seen | {id(value)}
    if isinstance(value, dict):
        return {str(k): _plain(v, depth + 1, seen) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_plain(v, depth + 1, seen) for v in value]
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        try:
            return _plain(dump(), depth + 1, seen)
        except Exception:
            pass
    return str(value)


def _paths(value, path, pattern, found):
    if len(found) >= 16:
        return
    if isinstance(value, str):
        if pattern.search(value):
            found.append(path)
        return
    if isinstance(value, dict):
        for k, v in value.items():
            _paths(v, f"{path}.{k}" if path else k, pattern, found)
    elif isinstance(value, list):
        for i, v in enumerate(value):
            _paths(v, f"{path}[{i}]", pattern, found)


def _raw_response_shape(value):
    """What a raw provider response copy looks like: absent, the redaction marker, or a JSON text with its keys."""
    if value is None or value == REDACTED:
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except ValueError:
            return f"<str, {len(value)} chars, not JSON>"
        if isinstance(parsed, dict):
            return f"<JSON text, keys {','.join(sorted(parsed))}>"
        return f"<JSON text, {type(parsed).__name__}>"
    return f"<{type(value).__name__}>"


def _get(d, *keys):
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def _record(kind, kwargs, response_obj):
    slo = kwargs.get("standard_logging_object") or {}
    additional_args = kwargs.get("additional_args")
    cid = additional_args.get("complete_input_dict") if isinstance(additional_args, dict) else None
    raw = kwargs.get("raw_request_typed_dict")
    raw_body = raw.get("raw_request_body") if isinstance(raw, dict) else None
    litellm_params = kwargs.get("litellm_params") or {}
    metadata = litellm_params.get("metadata") or {}
    orig = kwargs.get("original_response")
    prompt_in, answer_in = {}, {}
    for name, value in [*kwargs.items(), ("<response_obj>", response_obj)]:
        p, a = _markers(_dump(value))
        if p:
            prompt_in[name] = p
        if a:
            answer_in[name] = a
    plain_kwargs = _plain(kwargs)
    prompt_paths, answer_paths = [], []
    _paths(plain_kwargs, "", PROMPT, prompt_paths)
    _paths(plain_kwargs, "", ANSWER, answer_paths)
    cid_keys, cid_kept = _shape(cid)
    raw_keys, raw_kept = _shape(raw_body)
    served = kwargs.get("served_output_texts")
    md_orig = _get(metadata, "hidden_params", "original_response")
    lmd_orig = _get(litellm_params, "litellm_metadata", "hidden_params", "original_response")
    psr_orig = _get(litellm_params, "proxy_server_request", "body", "metadata", "hidden_params", "original_response")
    return {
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
        "md_hidden_original_response": _raw_response_shape(md_orig),
        "md_hidden_original_response_answer": bool(isinstance(md_orig, str) and ANSWER.search(md_orig)),
        "lmd_hidden_original_response": _raw_response_shape(lmd_orig),
        "psr_hidden_original_response": _raw_response_shape(psr_orig),
        "md_hidden_params_keys": sorted(_get(metadata, "hidden_params") or {}) if isinstance(_get(metadata, "hidden_params"), dict) else None,
        "md_hidden_params_redacted_keys": sorted(k for k, v in hp.items() if v == REDACTED) if isinstance(hp := _get(metadata, "hidden_params"), dict) else None,
        "md_hidden_params_content_keys": sorted(k for k, v in hp.items() if any(_markers(_dump(_plain(v))))) if isinstance(hp, dict) else None,
        "response_obj_type": type(response_obj).__name__,
        "response_cost": kwargs.get("response_cost"),
        "slo_response_cost": slo.get("response_cost") if isinstance(slo, dict) else None,
        "slo_total_tokens": slo.get("total_tokens") if isinstance(slo, dict) else None,
        "slo_status": slo.get("status") if isinstance(slo, dict) else None,
        "prompt_in": prompt_in,
        "answer_in": answer_in,
        "prompt_paths": prompt_paths,
        "answer_paths": answer_paths,
    }


class RecordingLogger(CustomLogger):
    def _write(self, kind, kwargs, response_obj, env="QA_CB_FILE"):
        record = _record(kind, kwargs, response_obj)
        with open(os.environ[env], "a") as f:
            f.write(json.dumps(record) + "\n")

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self._write("success", kwargs, response_obj)

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self._write("failure", kwargs, response_obj)

    async def async_logging_hook(self, kwargs, result, call_type):
        self._write("logging_hook", kwargs, result, env="QA_HOOK_FILE")
        return kwargs, result


handler = RecordingLogger()
