from collections.abc import Mapping
from typing import Final

import httpx
from pydantic import TypeAdapter, ValidationError

from litellm.constants import PROVIDER_REQUEST_ID_HEADERS

_HEADERS: Final = TypeAdapter(Mapping[str, str])
_REQUEST_ID_HEADERS: Final = ("request-id", "x-request-id", "llm_provider-request-id", "llm_provider-x-request-id")
_OPENAI_HEADERS: Final = (
    "x-ratelimit-limit-requests",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-tokens",
    "retry-after",
    "retry-after-ms",
)


def get_provider_request_id(headers: object) -> str | None:
    try:
        values: Final = _HEADERS.validate_python(headers)
    except ValidationError:
        return None
    normalized: Final = {name.lower(): value for name, value in values.items()}
    return next((normalized[name] for name in _REQUEST_ID_HEADERS if normalized.get(name)), None)


def provider_request_id_headers(headers: Mapping[str, object] | None) -> httpx.Headers | None:
    """The provider request id headers in `headers` whose values are ASCII strings, or None when there are none."""
    request_id_headers: Final = tuple(
        (name, value)
        for name, value in (headers or {}).items()
        if name.lower() in PROVIDER_REQUEST_ID_HEADERS and isinstance(value, str) and value.isascii()
    )
    return httpx.Headers(request_id_headers) if request_id_headers else None


def get_response_headers(_response_headers: Mapping[str, str] | None = None) -> dict:
    """

    Sets the Appropriate OpenAI headers for the response and forward all headers as llm_provider-{header}

    Note: _response_headers Passed here should be OpenAI compatible headers

    Args:
        _response_headers (Optional[dict], optional): _response_headers. Defaults to None.

    Returns:
        dict: _response_headers with OpenAI headers and llm_provider-{header}

    """
    if _response_headers is None:
        return {}

    openai_headers: Final = {name: _response_headers[name] for name in _OPENAI_HEADERS if name in _response_headers}
    llm_provider_headers: Final = _get_llm_provider_headers(_response_headers)
    request_id: Final = get_provider_request_id(_response_headers)
    native_headers: Final = {"request-id": request_id} if request_id is not None else {}
    return {**llm_provider_headers, **openai_headers, **native_headers}


def _get_llm_provider_headers(response_headers: Mapping[str, str]) -> dict[str, str]:
    """
    Adds a llm_provider-{header} to all headers that are not already prefixed with llm_provider

    Forward all headers as llm_provider-{header}

    """
    llm_provider_headers: Final[dict[str, str]] = {}
    for k, v in response_headers.items():
        if "llm_provider" not in k:
            _key = "{}-{}".format("llm_provider", k)
            llm_provider_headers[_key] = v
        else:
            llm_provider_headers[k] = v
    return llm_provider_headers
