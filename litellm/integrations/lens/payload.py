from collections.abc import Iterable, Mapping, Sequence
from enum import Enum
from typing import Final
from urllib.parse import urlsplit

from typing_extensions import TypeIs

from litellm.litellm_core_utils.core_helpers import as_str_mapping

MAX_EVENT_BYTES: Final = 1024 * 1024


class ExportFailure(Enum):
    TOO_LARGE = "record exceeds the export budget"
    INVALID = "record cannot be serialized"


def _is_mapping(
    value: object,
) -> TypeIs[Mapping[object, object]]:  # guard-ok: bounds arbitrary callback mappings before validation
    return isinstance(value, Mapping)


def _is_sequence(
    value: object,
) -> TypeIs[Sequence[object]]:  # guard-ok: bounds arbitrary callback sequences before validation
    return isinstance(value, (tuple, list))


def check_size(value: object, remaining: int, depth: int = 0) -> int | ExportFailure:
    if remaining <= 0 or depth > 32:
        return ExportFailure.TOO_LARGE
    if isinstance(value, str):
        if len(value) > remaining:
            return ExportFailure.TOO_LARGE
        try:
            return remaining - len(value.encode())
        except UnicodeError:
            return ExportFailure.INVALID
    if _is_mapping(value):
        return _check_sequence(value.items(), remaining, depth)
    if _is_sequence(value):
        return _check_sequence(value, remaining, depth)
    return remaining - 32


def _check_sequence(values: Iterable[object], remaining: int, depth: int) -> int | ExportFailure:
    budget = remaining  # rebind-ok: consumes a finite serialization budget
    for value in values:
        match check_size(value, budget - 8, depth + 1):
            case ExportFailure() as failure:
                return failure
            case int() as checked:
                budget = checked
    if budget < 0:
        return ExportFailure.TOO_LARGE
    return budget


def _token_count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def lens_request_payload(kwargs: Mapping[str, object], *, include_response: bool) -> object:
    raw: Final = kwargs.get("standard_logging_object")
    payload: Final = as_str_mapping(raw)
    if payload is None or payload.get("call_type") != "pass_through_endpoint":
        return raw
    wrapper: Final = as_str_mapping(payload.get("response"))
    if wrapper is None or "response" not in wrapper:
        return raw

    route: Final = as_str_mapping(kwargs.get("passthrough_logging_payload")) or {}
    final: Final = as_str_mapping(route.get("response_body"))
    url: Final = route.get("url")
    creates_response: Final = (
        route.get("request_method") == "POST"
        and isinstance(url, str)
        and urlsplit(url).path.rstrip("/").endswith("/responses")
    )
    if not creates_response or final is None or final.get("object") != "response":
        return {**payload, "response": {}}

    response: Final = (
        final
        if include_response and isinstance(check_size(final, MAX_EVENT_BYTES), int)
        else {key: final[key] for key in ("id", "model") if key in final}
    )
    result: Final = {**payload, "response": response}
    if final.get("background") is True or any(
        payload.get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens")
    ):
        return result
    usage: Final = as_str_mapping(final.get("usage")) or {}
    inputs: Final = _token_count(usage.get("input_tokens"))
    outputs: Final = _token_count(usage.get("output_tokens"))
    if inputs is None or outputs is None:
        return result
    return {**result, "prompt_tokens": inputs, "completion_tokens": outputs, "total_tokens": inputs + outputs}
