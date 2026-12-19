"""The `POST /llm/v1/screen` contract: the screening request around the provider bodies, and the verdict."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from fnmatch import fnmatchcase
from typing import TYPE_CHECKING, Final, Literal

import httpx
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter, ValidationError
from pydantic_core import to_jsonable_python

import litellm
from litellm.litellm_core_utils.core_helpers import as_str_mapping

from .errors import ScreeningFailed, ScreeningUnavailable

if TYPE_CHECKING:
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

_GATEWAY: Final = "litellm"
_CONTEXT_HEADERS: Final = "chkp-*"
# A header whose name contains one of these is never forwarded, even when an `extra_headers` pattern matches it.
_SECRET_HEADER_PARTS: Final = ("auth", "token", "key", "secret", "cookie", "password")
_UNAVAILABLE_STATUSES: Final = frozenset({502, 503, 504})
_JSON_VALUE: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)
_CALLER_FIELDS: Final = (
    "user_api_key_alias",
    "user_api_key_user_id",
    "user_api_key_team_id",
    "user_api_key_team_alias",
    "user_api_key_org_id",
    "user_api_key_end_user_id",
)


class Verdict(BaseModel):
    model_config = ConfigDict(frozen=True)

    action: Literal["allow", "monitor", "block", "mitigate"]
    screening_id: str | None = None
    breakdown: tuple[Mapping[str, JsonValue], ...] | None = None
    llm_request: Mapping[str, JsonValue] | None = None
    llm_response: Mapping[str, JsonValue] | None = None


def screening_request(
    *,
    api: str,
    request: Mapping[str, object],
    response: Mapping[str, object] | None,
    project_id: str | None,
    data: Mapping[str, object],
    metadata: Mapping[str, object],
    labels: Mapping[str, object],
    guardrail_name: str | None,
    extra_headers: Sequence[str],
) -> Mapping[str, object]:
    optional: Final = {
        "project_id": project_id,
        "llm_response": response,
        "headers": forwarded_headers(client_headers(data), extra_headers),
        "metadata": {**labels, **caller_metadata(data, metadata, guardrail_name)},
    }
    return {"api": api, "gateway": _GATEWAY, "llm_request": request} | {k: v for k, v in optional.items() if v}


def client_headers(data: Mapping[str, object]) -> Mapping[str, str]:
    """The client's request headers as LiteLLM recorded them, with lowercased names."""
    proxy_request: Final = as_str_mapping(data.get("proxy_server_request"))
    headers: Final = as_str_mapping(proxy_request.get("headers")) if proxy_request else None
    if headers is None:
        return {}
    return {name.lower(): value for name, value in headers.items() if isinstance(value, str)}


def forwarded_headers(headers: Mapping[str, str], extra_headers: Sequence[str] = ()) -> Mapping[str, str]:
    """The `chkp-*` headers and those matching `extra_headers`, names or glob patterns in any case."""
    patterns: Final = (_CONTEXT_HEADERS, *(pattern.lower() for pattern in extra_headers))
    return {
        name: value
        for name, value in headers.items()
        if any(fnmatchcase(name, pattern) for pattern in patterns)
        and not any(part in name for part in _SECRET_HEADER_PARTS)
    }


def caller_metadata(
    data: Mapping[str, object], metadata: Mapping[str, object], guardrail_name: str | None
) -> Mapping[str, str]:
    """Identity LiteLLM authenticated for this call, for Check Point's logs only."""
    fields: Final = {
        **{field: metadata.get(field) for field in _CALLER_FIELDS},
        "litellm_call_id": data.get("litellm_call_id"),
        "guardrail_name": guardrail_name,
    }
    return {key: value for key, value in fields.items() if isinstance(value, str) and value}


async def screen(
    client: AsyncHTTPHandler,
    *,
    url: str,
    api_key: str | None,
    payload: Mapping[str, object],
    timeout: float | httpx.Timeout | None,
) -> Verdict | ScreeningUnavailable | ScreeningFailed:
    """Network errors, timeouts, 502, 503 and 504 are ScreeningUnavailable, any other failure is ScreeningFailed.

    Other 5xx say Check Point failed on this input, which a client could repeat, so they never count as unreachable.
    """
    try:
        result: Final = await client.post(
            url=url,
            headers={"Authorization": f"Bearer {api_key}"} if api_key else None,
            # LiteLLM mixes pydantic objects, such as response tool calls, into the bodies it hands over.
            json=_JSON_VALUE.validate_python(to_jsonable_python(payload)),
            timeout=timeout,
        )
    except httpx.HTTPStatusError as error:
        status: Final = error.response.status_code
        screening_id: Final = _error_screening_id(error.response)
        if status in _UNAVAILABLE_STATUSES:
            return ScreeningUnavailable(f"Check Point is unavailable with HTTP {status}", screening_id)
        return ScreeningFailed(f"Check Point failed the screening with HTTP {status}", screening_id)
    except (httpx.HTTPError, litellm.Timeout) as error:
        return ScreeningUnavailable(f"Check Point is unreachable ({type(error).__name__})")
    try:
        return Verdict.model_validate_json(result.content)
    except ValidationError:
        return ScreeningFailed("Check Point returned an invalid verdict")


def _error_screening_id(response: httpx.Response) -> str | None:
    try:
        body: Final = _JSON_VALUE.validate_json(response.content)
    except (ValidationError, httpx.ResponseNotRead):
        return None
    screening_id: Final = body.get("screening_id") if isinstance(body, dict) else None
    return screening_id if isinstance(screening_id, str) else None
