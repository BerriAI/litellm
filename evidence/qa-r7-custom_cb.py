"""An admin's own logging callback. For each success and failure event it appends to a file which top-level kwargs
fields (and the response object) carry a QA prompt marker (pm + 32 hex) or answer marker (rq + 12 lowercase letters),
the dotted paths inside kwargs where either marker sits, plus the shape of the raw provider request, the raw request
copy that log_raw_request_response adds, the curl string some providers log, the raw response, the raw response copy
in litellm_params.metadata.hidden_params (and litellm_metadata.hidden_params, and the stored request body's metadata),
and the streamed answer. Round 7 adds the response object's own _hidden_params (which keys it has, which read
redacted-by-litellm, which hold a marker, the shape of the three raw provider payload fields, and the readable values
of provider_response_model, model_id, response_cost, and the names of additional_headers), the stored request body's
document field (and, for the Gemini format, its contents, systemInstruction, and system_instruction fields, with the
same fields at the top level of kwargs), and the paths of any base64 data URI. Its async_logging_hook writes the same record to a second file.
It never writes header values or field contents beyond those shapes, so no key reaches the file."""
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


RAW_PAYLOADS = ("original_response", "scaledown_response", "provider_native_response")
DATAURI = re.compile(r"data:[a-z/+-]+;base64,")


def _payload_shape(value):
    """A raw provider payload in the response's hidden params: absent, the marker, or its type and which markers it holds."""
    if value is None or value == REDACTED:
        return value
    p, a = _markers(_dump(_plain(value)))
    return f"<{type(value).__name__}, prompt {'in' if p else 'not in'} it, answer {'in' if a else 'not in'} it>"


def _response_hidden_params(response_obj):
    hp = getattr(response_obj, "_hidden_params", None)
    if not isinstance(hp, dict):
        return {"resp_hp": None if hp is None else type(hp).__name__}
    headers = hp.get("additional_headers")
    return {
        "resp_hp": "dict",
        "resp_hp_keys": sorted(hp),
        "resp_hp_redacted_keys": sorted(k for k, v in hp.items() if v == REDACTED),
        "resp_hp_content_keys": sorted(k for k, v in hp.items() if any(_markers(_dump(_plain(v))))),
        "resp_hp_raw": {k: _payload_shape(hp.get(k)) for k in RAW_PAYLOADS if k in hp},
        "resp_hp_provider_response_model": hp.get("provider_response_model"),
        "resp_hp_model_id": hp.get("model_id"),
        "resp_hp_response_cost": hp.get("response_cost"),
        "resp_hp_additional_headers": None if headers is None else
            {"n": len(headers), "ratelimit": sorted(k for k in headers if "ratelimit" in str(k).lower())} if isinstance(headers, dict) else type(headers).__name__,
    }


def _document_shape(value):
    if value is None or value == REDACTED:
        return value
    p, _ = _markers(_dump(value))
    return f"<{type(value).__name__}, prompt marker {'in' if p else 'not in'} it, data URI {'in' if DATAURI.search(_dump(value)) else 'not in'} it>"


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
    datauri_paths = []
    _paths(plain_kwargs, "", DATAURI, datauri_paths)
    return {
        **_response_hidden_params(response_obj),
        "stored_body_document": _document_shape(_get(litellm_params, "proxy_server_request", "body", "document")),
        "stored_body_fields": {k: _document_shape(v) for k in ("contents", "systemInstruction", "system_instruction", "document")
                               if (v := _get(litellm_params, "proxy_server_request", "body", k)) is not None},
        "top_level_fields": {k: _document_shape(v) for k in ("contents", "systemInstruction", "system_instruction", "document")
                             if (v := kwargs.get(k)) is not None},
        "stored_body_no_log": _get(litellm_params, "proxy_server_request", "body", "no-log"),
        "datauri_paths": datauri_paths,
        "kind": kind,
        "call_id": kwargs.get("litellm_call_id"),
        "key_alias": (metadata.get("user_api_key_alias") if isinstance(metadata, dict) else None) or _get(slo, "metadata", "user_api_key_alias"),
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
