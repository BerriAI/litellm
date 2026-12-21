from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from io import BytesIO
from types import MappingProxyType
from typing import Final
from urllib.parse import quote

import httpx
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError
from pydantic_core import to_json

from litellm.litellm_core_utils.internal_call_metadata import caller_scoped_session_id
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, default_user_agent
from litellm.router_strategy.emissary_router.config import EmissaryConnection
from litellm.types.utils import EmissaryFallbackReason

COUNTED_FAILURES: Final[frozenset[EmissaryFallbackReason]] = frozenset({"timeout", "connection_error", "http_5xx"})
EMISSARY_FORWARDED_HEADERS: Final = frozenset(
    {
        "user-agent",
        "originator",
        "x-emissary-client",
        "x-claude-code-session-id",
        "x-session-id",
        "session-id",
        "thread-id",
        "x-task-id",
        "x-request-id",
        "x-client-request-id",
    }
)
# What Emissary reads to route a request. Anything else may carry a credential or an identity, so it stays here.
_ROUTED_PARAMS: Final = frozenset(
    {
        "model",
        "messages",
        "input",
        "system",
        "instructions",
        "tools",
        "max_tokens",
        "max_output_tokens",
        "max_completion_tokens",
        "reasoning",
        "reasoning_effort",
        "thinking",
        "thinking_effort",
        "effort",
        "output_config",
        "prompt_cache_key",
    }
)
# What defines a tool for the model. Its connection settings (URLs, headers, tokens) stay here.
_TOOL_FIELDS: Final = frozenset(
    {
        "type",
        "name",
        "description",
        "parameters",
        "input_schema",
        "function",
        "custom",
        "format",
        "server_label",
        "tools",
    }
)
MAX_RESPONSE_BYTES: Final = 256 * 1024
_INVALID_ROUTER_CONFIG: Final = "Invalid router_config"
_DOT_SEGMENTS: Final = frozenset({".", ".."})
_MAPPING: Final = TypeAdapter(Mapping[str, object])
_ITEMS: Final = TypeAdapter(tuple[object, ...])
_JSON: Final = TypeAdapter(object)


class _WireModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")


class EmissaryCandidate(_WireModel):
    model: str
    model_id: str
    confidence: float | None = None
    effort: str | None = None


class EmissaryWarning(_WireModel):
    code: str
    message: str = ""


class EmissaryRouteResponse(_WireModel):
    decision_id: str
    request_id: str | None = None
    reason: str | None = None
    candidates: tuple[EmissaryCandidate, ...]
    warnings: tuple[EmissaryWarning, ...] = ()


@dataclass(frozen=True, slots=True)
class EmissaryCallFailure:
    reason: EmissaryFallbackReason
    status: int | None = None
    detail: str | None = None


def _mapping(value: object) -> Mapping[str, object]:
    try:
        return _MAPPING.validate_python(value)
    except ValidationError:
        return MappingProxyType({})


def forwarded_headers(request_kwargs: Mapping[str, object]) -> Mapping[str, str]:
    proxy_request: Final = _mapping(request_kwargs.get("proxy_server_request"))
    client: Final = _mapping(proxy_request.get("headers"))
    return {
        name.lower(): value
        for name, value in client.items()
        if isinstance(value, str) and name.lower() in EMISSARY_FORWARDED_HEADERS
    }


def _items(value: object) -> tuple[object, ...] | None:
    try:
        return _ITEMS.validate_python(value)
    except ValidationError:
        return None


def _routed_tools(tools: object) -> Sequence[Mapping[str, object]]:
    return tuple(_routed_tool(_mapping(tool)) for tool in _items(tools) or ())


def _routed_tool(tool: Mapping[str, object]) -> Mapping[str, object]:
    return {
        key: _routed_tools(value) if key == "tools" else value for key, value in tool.items() if key in _TOOL_FIELDS
    }


def _routed_item(item: object) -> object:
    fields: Final = _mapping(item)
    return {**fields, "tools": _routed_tools(fields["tools"])} if "tools" in fields else item


def _routed_input(value: object) -> object:
    """Codex carries tool definitions in input items, so those are trimmed like the top-level ones."""
    items: Final = _items(value)
    return value if items is None else tuple(_routed_item(item) for item in items)


def _client_request(body: Mapping[str, object]) -> Mapping[str, object]:
    kept: Final = {key: value for key, value in body.items() if key in _ROUTED_PARAMS}
    return {
        **kept,
        **({"input": _routed_input(kept["input"])} if "input" in kept else {}),
        **({"tools": _routed_tools(kept["tools"])} if "tools" in kept else {}),
    }


def _request_body(
    model: str, messages: Sequence[Mapping[str, object]] | None, input: object, request_kwargs: Mapping[str, object]
) -> Mapping[str, object]:
    proxied: Final = _mapping(_mapping(request_kwargs.get("proxy_server_request")).get("body"))
    built: Final = {"model": model, "messages": messages} if messages else {"model": model, "input": input}
    return _client_request(proxied or built)


def route_body(
    *,
    template: Mapping[str, object],
    model: str,
    messages: Sequence[Mapping[str, object]] | None,
    input: object,
    request_kwargs: Mapping[str, object],
) -> Mapping[str, object]:
    session: Final = caller_scoped_session_id(request_kwargs)
    request_id: Final = request_kwargs.get("litellm_call_id")
    return {
        "router_config": template,
        "body": _request_body(model, messages, input, request_kwargs),
        "headers": forwarded_headers(request_kwargs),
        **({"session_id": session} if session else {}),
        **({"request_id": request_id} if isinstance(request_id, str) else {}),
    }


def _invalid_router_config_detail(response: httpx.Response) -> str | None:
    try:
        payload: Final = _mapping(_JSON.validate_json(response.content))
    except ValueError:
        return None
    if payload.get("error") != _INVALID_ROUTER_CONFIG:
        return None
    return json.dumps(payload.get("details"))


def _jsonable(value: object) -> object:
    try:
        return dict(_MAPPING.validate_python(value))
    except ValidationError:
        return str(value)


def _status_failure(response: httpx.Response) -> EmissaryCallFailure:
    status: Final = response.status_code
    if status in (401, 403):
        return EmissaryCallFailure("unauthorized", status)
    if status >= 500:
        return EmissaryCallFailure("http_5xx", status)
    detail: Final = _invalid_router_config_detail(response) if status == 400 else None
    if detail is not None:
        return EmissaryCallFailure("invalid_router_config", status, detail)
    return EmissaryCallFailure("invalid_response", status)


async def _bounded_body(response: httpx.Response) -> bytes:
    """The body, or nothing when it is over the limit, which then fails as an unreadable answer."""
    with BytesIO() as body:
        async for chunk in response.aiter_bytes():
            if body.tell() + len(chunk) > MAX_RESPONSE_BYTES:
                return b""
            _ = body.write(chunk)
        return body.getvalue()


class EmissaryClient:
    def __init__(self, connection: EmissaryConnection, http: AsyncHTTPHandler, timeout_s: float) -> None:
        self._connection = connection
        self._http = http
        self._timeout_s = timeout_s

    def _headers(self) -> Mapping[str, str]:
        return {
            "Authorization": f"Bearer {self._connection.api_key}",
            "User-Agent": default_user_agent(),
            "Content-Type": "application/json",
        }

    async def _send(self, url: str, content: bytes, timeout_s: float) -> httpx.Response:
        async with self._http.client.stream(
            "POST", url, content=content, headers=self._headers(), timeout=timeout_s, follow_redirects=False
        ) as response:
            return httpx.Response(response.status_code, content=await _bounded_body(response))

    async def _post(
        self, path: str, payload: Mapping[str, object], timeout_s: float
    ) -> httpx.Response | EmissaryCallFailure:
        url: Final = f"{self._connection.api_base}{path}"
        try:
            content: Final = to_json(payload, fallback=_jsonable, bytes_mode="base64")
            response: Final = await asyncio.wait_for(self._send(url, content, timeout_s), timeout_s)
        except (TimeoutError, httpx.TimeoutException):
            return EmissaryCallFailure("timeout")
        except httpx.RequestError:
            return EmissaryCallFailure("connection_error")
        except (httpx.HTTPError, httpx.InvalidURL, ValueError, TypeError):
            return EmissaryCallFailure("invalid_response")
        return response if response.is_success else _status_failure(response)

    async def route(self, body: Mapping[str, object]) -> EmissaryRouteResponse | EmissaryCallFailure:
        response: Final = await self._post("/v1/route", body, self._timeout_s)
        if isinstance(response, EmissaryCallFailure):
            return response
        try:
            return EmissaryRouteResponse.model_validate_json(response.content)
        except ValidationError:
            return EmissaryCallFailure("invalid_response", response.status_code)

    async def report_usage(
        self, decision_id: str, payload: Mapping[str, object], timeout_s: float
    ) -> None | EmissaryCallFailure:
        if decision_id in _DOT_SEGMENTS:
            return EmissaryCallFailure("invalid_response")
        response: Final = await self._post(f"/v1/route/{quote(decision_id, safe='')}/usage", payload, timeout_s)
        return response if isinstance(response, EmissaryCallFailure) else None
