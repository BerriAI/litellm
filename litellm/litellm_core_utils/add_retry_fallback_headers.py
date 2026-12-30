import json
import math
from collections.abc import Awaitable, Mapping
from types import MappingProxyType
from typing import Final, Protocol, TypedDict, cast

from pydantic import BaseModel, TypeAdapter, ValidationError

from litellm.exceptions import UnsupportedParamsError
from litellm.litellm_core_utils.hidden_params import (
    HIDDEN_PARAMS_ATTR as _HIDDEN_PARAMS_ATTR,
)
from litellm.litellm_core_utils.hidden_params import (
    RouterWrappedStream,
    get_hidden_params_storage,
    set_hidden_params,
    stored_attribute,
)


class FallbackErrorInfo(TypedDict):
    message: str
    type: str
    param: str | None
    code: str | None


class HiddenParamsHost(Protocol):
    _hidden_params: dict[str, object]


_HiddenParamsHost = HiddenParamsHost


class AsyncIteratorProtocol(Protocol):
    def __anext__(self) -> Awaitable[object]: ...


_EMPTY_OBJECT_MAPPING: Final[Mapping[str, object]] = MappingProxyType({})
_ROUTING_HEADER_MAPPING: Final = TypeAdapter(Mapping[str, object])
_COMPLEXITY_ROUTER_HEADER_PREFIX: Final = "x-litellm-complexity-router-"


def _routing_header_mapping(value: object) -> Mapping[str, object]:
    try:
        mapping: Final[Mapping[str, object]] = _ROUTING_HEADER_MAPPING.validate_python(value, strict=True)
        return mapping
    except ValidationError:
        return _EMPTY_OBJECT_MAPPING


def _dict_or_none(value: object) -> Mapping[object, object] | None:
    return value if isinstance(value, dict) else None


def _header_string(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    normalized: Final = value.strip()
    return normalized if normalized and all(" " <= character <= "~" for character in normalized) else None


def complexity_router_decision_headers(request_kwargs: object) -> Mapping[str, str]:
    data: Final = _routing_header_mapping(request_kwargs)
    metadata_key: Final = "litellm_metadata" if "litellm_metadata" in data else "metadata"
    decision: Final = _routing_header_mapping(_routing_header_mapping(data.get(metadata_key)).get("routing_decision"))
    if decision.get("router_type") != "complexity":
        return MappingProxyType({})
    score: Final = decision.get("score")
    values: Final = (
        ("tier", decision.get("tier")),
        ("cause", decision.get("cause")),
        (
            "score",
            str(score)
            if isinstance(score, (int, float)) and not isinstance(score, bool) and math.isfinite(score)
            else None,
        ),
        (
            "reasoning-effort",
            _routing_header_mapping(decision.get("tier_litellm_params")).get("reasoning_effort"),
        ),
    )
    return MappingProxyType(
        {
            f"{_COMPLEXITY_ROUTER_HEADER_PREFIX}{key}": header_value
            for key, value in values
            if (header_value := _header_string(value)) is not None
        }
    )


def replace_complexity_router_headers(
    existing_headers: Mapping[str, object], new_headers: Mapping[str, object]
) -> Mapping[str, object]:
    return MappingProxyType(
        {
            key: value
            for key, value in (*existing_headers.items(), *new_headers.items())
            if key in new_headers or not key.startswith(_COMPLEXITY_ROUTER_HEADER_PREFIX)
        }
    )


class HiddenParamsAsyncIteratorWrapper:
    """
    Wraps a bare async generator/iterator (e.g. a provider's raw SSE
    streaming response) that cannot itself hold a ``_hidden_params``
    attribute, so router-derived headers (ITPM/OTPM, model-group, retry,
    fallback) can attach to a streaming response the same way they attach
    to object-based responses (e.g. ``CustomStreamWrapper``).
    """

    def __init__(self, inner: object) -> None:
        self.inner = inner
        shared: Final = get_hidden_params_storage(inner) if isinstance(inner, RouterWrappedStream) else None
        self._hidden_params: dict[str, object] = shared if isinstance(shared, dict) else {}

    @property
    def _inner(self) -> object:
        return self.inner

    @_inner.setter
    def _inner(self, value: object) -> None:
        self.inner = value

    @property
    def custom_llm_provider(self) -> str | None:
        provider: Final = stored_attribute(self.inner, "custom_llm_provider")
        return provider if isinstance(provider, str) else None

    def __aiter__(self) -> "HiddenParamsAsyncIteratorWrapper":
        return self

    async def __anext__(self) -> object:
        return await cast(  # cast-ok: provider stream is guarded by __anext__
            AsyncIteratorProtocol, self.inner
        ).__anext__()

    async def aclose(self) -> None:
        aclose: Final = getattr(self.inner, "aclose", None)
        if callable(aclose):
            await aclose()


def prepare_response_for_header_attachment(response: object) -> object | None:
    if response is None:
        return None
    if isinstance(response, RouterWrappedStream):
        return HiddenParamsAsyncIteratorWrapper(response)
    if _dict_or_none(response) is not None or hasattr(response, "_hidden_params"):
        return response
    if hasattr(response, "__anext__"):
        return HiddenParamsAsyncIteratorWrapper(response)
    return response


def response_has_hidden_params(response: object) -> bool:
    if isinstance(response, dict):
        return "_hidden_params" in response
    return hasattr(response, "_hidden_params")


def ensure_response_additional_headers(response: object) -> dict[str, object]:
    hidden_params: Final = get_hidden_params_dict(response, create=isinstance(response, dict))
    _write_hidden_params(response, hidden_params)
    additional_headers = hidden_params.get("additional_headers")
    if not isinstance(additional_headers, dict):
        additional_headers = {}
        hidden_params["additional_headers"] = additional_headers
    return additional_headers


def apply_response_model_id(response: object, request_metadata: Mapping[str, object] | None) -> None:
    if request_metadata is None:
        return
    model_id: Final = _routing_header_mapping(request_metadata.get("model_info")).get("id")
    if not isinstance(model_id, str) or not model_id:
        return
    hidden_params: Final = get_hidden_params_dict(response, create=isinstance(response, dict))
    if hidden_params.get("model_id"):
        return
    hidden_params["model_id"] = model_id
    _write_hidden_params(response, hidden_params)


def apply_quality_router_decision_headers(
    additional_headers: dict[str, object],
    request_kwargs: object,
) -> None:
    kwargs_dict: Final = _dict_or_none(request_kwargs)
    metadata: Final = _dict_or_none((kwargs_dict.get("metadata") or {}) if kwargs_dict is not None else {})
    decision: Final = _dict_or_none(metadata.get("quality_router_decision") if metadata is not None else None)
    if decision is None:
        return
    quality_header_fields: Final = (
        ("routed_model", "x-litellm-quality-router-model"),
        ("quality_tier", "x-litellm-quality-router-tier"),
        ("routed_via", "x-litellm-quality-router-via"),
        ("matched_keyword", "x-litellm-quality-router-keyword"),
        ("complexity_tier", "x-litellm-quality-router-complexity"),
    )
    for field, header in quality_header_fields:
        if decision.get(field) is not None:
            additional_headers[header] = str(decision[field])


def response_total_token_count(response: object) -> int:
    response_dict: Final = _dict_or_none(response)
    usage: Final = response_dict.get("usage") if response_dict is not None else getattr(response, "usage", None)
    if usage is None:
        return 0
    if isinstance(usage, dict):
        total: Final = int(usage.get("total_tokens") or 0)
        if total:
            return total
        return int(usage.get("input_tokens") or 0) + int(usage.get("output_tokens") or 0)
    return int(getattr(usage, "total_tokens", 0) or 0)


def apply_remaining_usage_headers(
    additional_headers: dict[str, object],
    remaining_usage: Mapping[str, object],
) -> None:
    for header, value in remaining_usage.items():
        if value is not None and header not in additional_headers:
            additional_headers[header] = value


def _normalize_hidden_params(hidden_params: object) -> dict[str, object]:
    if isinstance(hidden_params, BaseModel):
        return cast("dict[str, object]", hidden_params.model_dump())
    if isinstance(hidden_params, dict):
        return cast("dict[str, object]", hidden_params)
    return {}


def get_hidden_params_dict(
    response: object,
    *,
    create: bool = False,
) -> dict[str, object]:
    if isinstance(response, dict):
        hidden_params = _normalize_hidden_params(response.get("_hidden_params"))
        if not hidden_params and create:
            hidden_params = {}
            response["_hidden_params"] = hidden_params
        return hidden_params

    hidden_params = _normalize_hidden_params(cast(object, getattr(response, "_hidden_params", None)))
    return hidden_params


def _write_hidden_params(response: object, hidden_params: dict[str, object]) -> None:
    if _dict_or_none(response) is not None or hasattr(response, _HIDDEN_PARAMS_ATTR):
        set_hidden_params(response, hidden_params)


def _ensure_additional_headers_dict(
    hidden_params: dict[str, object],
) -> dict[str, object]:
    additional_headers: Final = hidden_params.get("additional_headers")
    if isinstance(additional_headers, dict):
        return cast("dict[str, object]", additional_headers)
    return {}


def get_fallback_error_info(error: Exception) -> FallbackErrorInfo:
    message: Final = cast(object, getattr(error, "message", str(error)))
    error_type: Final = (
        error.__class__.__name__
        if isinstance(error, UnsupportedParamsError)
        else cast(object, getattr(error, "type", error.__class__.__name__))
    )
    param: Final = cast(object, getattr(error, "param", None))
    code: Final = cast(object, getattr(error, "status_code", getattr(error, "code", None)))
    return FallbackErrorInfo(
        message=str(message),
        type=str(error_type),
        param=str(param) if param is not None else None,
        code=str(code) if code is not None else None,
    )


def _coerce_error_dicts(items: list[object]) -> list[dict[str, object]]:
    return [cast("dict[str, object]", item) for item in items if isinstance(item, dict)]


def get_fallback_errors_from_headers(
    additional_headers: dict[str, object],
) -> list[dict[str, object]]:
    existing_errors: Final = additional_headers.get("x-litellm-fallback-errors")
    if isinstance(existing_errors, list):
        return _coerce_error_dicts(cast("list[object]", existing_errors))
    if isinstance(existing_errors, str):
        try:
            parsed_errors: Final[object] = cast(object, json.loads(existing_errors))
        except json.JSONDecodeError:
            return []
        if isinstance(parsed_errors, list):
            return _coerce_error_dicts(cast("list[object]", parsed_errors))
    return []


def _add_headers_to_response(response: object, headers: dict[str, object]) -> object:
    """
    Helper function to add headers to a response's hidden params
    """
    if response is None:
        return response

    if (
        not isinstance(response, BaseModel)
        and _dict_or_none(response) is None
        and not hasattr(response, "_hidden_params")
    ):
        return response

    hidden_params: Final = get_hidden_params_dict(response, create=isinstance(response, dict))
    additional_headers: Final = _ensure_additional_headers_dict(hidden_params)
    additional_headers.update(headers)
    hidden_params["additional_headers"] = additional_headers

    _write_hidden_params(response, hidden_params)
    return response


def add_retry_headers_to_response(
    response: object,
    attempted_retries: int,
    max_retries: int | None = None,
) -> object:
    """
    Add retry headers to the request
    """
    retry_headers: Final[dict[str, object]] = {
        "x-litellm-attempted-retries": attempted_retries,
    }
    if max_retries is not None:
        retry_headers["x-litellm-max-retries"] = max_retries

    return _add_headers_to_response(response, retry_headers)


def add_fallback_headers_to_response(
    response: object,
    attempted_fallbacks: int,
    fallback_errors: list[FallbackErrorInfo] | None = None,
) -> object:
    """
    Add fallback headers to the response

    Args:
        response: The response to add the headers to
        attempted_fallbacks: The number of fallbacks attempted

    Returns:
        The response with the headers added

    Note: It's intentional that we don't add max_fallbacks in response headers
    Want to avoid bloat in the response headers for performance.
    """
    fallback_headers: Final[dict[str, object]] = {
        "x-litellm-attempted-fallbacks": attempted_fallbacks,
    }
    response = _add_headers_to_response(response, fallback_headers)
    if fallback_errors is None or response is None:
        return response

    hidden_params: Final = get_hidden_params_dict(response, create=isinstance(response, dict))
    additional_headers: Final = _ensure_additional_headers_dict(hidden_params)
    merged_errors: Final = get_fallback_errors_from_headers(additional_headers) + [
        cast("dict[str, object]", error) for error in fallback_errors
    ]
    additional_headers["x-litellm-fallback-errors"] = json.dumps(merged_errors)
    hidden_params["additional_headers"] = additional_headers
    _write_hidden_params(response, hidden_params)
    return response
