from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final
from urllib.parse import quote

import httpx
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError
from pydantic_core import to_json

import litellm
from litellm.litellm_core_utils.internal_call_metadata import caller_scoped_session_id
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, default_user_agent
from litellm.router_strategy.emissary_router.config import EmissaryConnection
from litellm.types.router import CredentialLiteLLMParams
from litellm.types.utils import EmissaryFallbackReason, is_litellm_owned_kwarg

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
_CREDENTIAL_PARAMS: Final = frozenset(
    {"extra_body", "extra_headers", "user_config", *CredentialLiteLLMParams.model_fields}
)
_INVALID_ROUTER_CONFIG: Final = "Invalid router_config"
_DOT_SEGMENTS: Final = frozenset({".", ".."})
_MAPPING: Final = TypeAdapter(Mapping[str, object])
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


def _client_request(body: Mapping[str, object]) -> Mapping[str, object]:
    return {
        key: value for key, value in body.items() if key not in _CREDENTIAL_PARAMS and not is_litellm_owned_kwarg(key)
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

    async def _post(
        self, path: str, payload: Mapping[str, object], timeout_s: float
    ) -> httpx.Response | EmissaryCallFailure:
        url: Final = f"{self._connection.api_base}{path}"
        try:
            content: Final = to_json(payload, fallback=_jsonable, bytes_mode="base64")
            return await asyncio.wait_for(
                self._http.post(url, content=content, headers=self._headers(), timeout=timeout_s), timeout_s
            )
        except (TimeoutError, litellm.Timeout):
            return EmissaryCallFailure("timeout")
        except httpx.HTTPStatusError as error:
            return _status_failure(error.response)
        except httpx.RequestError:
            return EmissaryCallFailure("connection_error")
        except (httpx.HTTPError, httpx.InvalidURL, ValueError, TypeError):
            return EmissaryCallFailure("invalid_response")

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
