# pyright: reportUnknownArgumentType=false
# This module forwards JSON-RPC payloads through the untyped a2a-sdk compat
# conversions (pb2_v10/ParseDict/MessageToDict/to_compat_*), so SDK and decoded-JSON
# values flow in as Unknown. The rule is off file-wide rather than scattering per-line
# ignores across every SDK and JSON-RPC call.
"""
A2A Protocol endpoints for LiteLLM Proxy.

Allows clients to invoke agents through LiteLLM using the A2A protocol.
The A2A SDK can point to LiteLLM's URL and invoke agents registered with LiteLLM.
"""

import hashlib
import json
from collections.abc import AsyncGenerator, Callable, Coroutine, Mapping
from contextlib import aclosing
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol
from urllib.parse import urlparse

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.cost.shared.guardrail_cost import is_str_keyed_dict
from litellm.litellm_core_utils.core_helpers import as_str_mapping, http_response_status, keyword_arguments, require_get
from litellm.litellm_core_utils.url_utils import SSRFError, validate_url
from litellm.llms.a2a.common_utils import resolve_a2a_hop_auth_header
from litellm.llms.azure.common_utils import caused_by_entra_rejection
from litellm.llms.base_llm.guardrail_translation.utils import UnappliableRequestRewrite
from litellm.llms.custom_httpx.sse_lines import aiter_sse_lines
from litellm.proxy._types import ProxyException, UserAPIKeyAuth
from litellm.proxy.a2a.agent_card import point_agent_card_at_proxy
from litellm.proxy.a2a.version_convert import (
    A2AVersion,
    normalize_agent_card,
    normalize_jsonrpc_response,
    normalize_request_params,
    normalize_stream_event,
)
from litellm.proxy.agent_endpoints.databricks_oauth import (
    AgentBackendAuth,
    has_databricks_oauth,
    resolve_databricks_backend_auth,
)
from litellm.proxy.agent_endpoints.utils import merge_agent_headers
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.custom_openapi_spec import inline_request_body
from litellm.proxy.common_utils.http_parsing_utils import form_labelled_body_error
from litellm.proxy.common_utils.openai_error_payload import sendable_headers, status_typed_proxy_exception
from litellm.proxy.common_utils.sse_keepalive import (
    SSE_COMMENT_PING,
    coerce_keepalive_interval,
    wrap_sse_stream_with_keepalive_pings,
)
from litellm.proxy.guardrails.guardrail_hooks.unified_guardrail.unified_guardrail import a2a_jsonrpc_error_chunk
from litellm.proxy.utils import ProxyLogging, get_custom_url
from litellm.types.utils import all_litellm_params

if TYPE_CHECKING:
    from a2a.compat.v0_3.types import MessageSendParams

    from litellm.a2a_protocol.providers.base import BaseA2AProviderConfig
    from litellm.types.agents import AgentResponse

router: Final = APIRouter()


class _A2AJsonRpcRequest(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    jsonrpc: Literal["2.0"]
    id: str | int | None = None
    method: str
    params: Mapping[str, object]


class _A2AJsonRpcResponse(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    jsonrpc: Literal["2.0"]
    id: str | int | None
    result: object | None = None
    error: Mapping[str, object] | None = None


_A2A_MESSAGE_STREAM_REQUEST_BODY: Final = inline_request_body(
    _A2AJsonRpcRequest,
    {
        "jsonrpc": "2.0",
        "id": "stream-1",
        "method": "message/stream",
        "params": {
            "message": {
                "messageId": "message-1",
                "role": "user",
                "parts": [{"kind": "text", "text": "Hello"}],
                "kind": "message",
            }
        },
    },
)

# Mirrors the native seam's own headers: a reverse proxy that batches the whole
# stream would swallow the keepalives this route sends to defeat idle timeouts.
_SSE_KEEPALIVE_HEADERS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    }
)

_PASCAL_TO_WIRE: Final[Mapping[str, str]] = {
    "SendMessage": "message/send",
    "SendStreamingMessage": "message/stream",
    "GetTask": "tasks/get",
    "ListTasks": "tasks/list",
    "CancelTask": "tasks/cancel",
    "SubscribeToTask": "tasks/resubscribe",
    "CreateTaskPushNotificationConfig": "tasks/pushNotificationConfig/set",
    "GetTaskPushNotificationConfig": "tasks/pushNotificationConfig/get",
    "ListTaskPushNotificationConfigs": "tasks/pushNotificationConfig/list",
    "DeleteTaskPushNotificationConfig": "tasks/pushNotificationConfig/delete",
    "GetExtendedAgentCard": "agent/getAuthenticatedExtendedCard",
}


_DECODED_JSON: Final = TypeAdapter(object)


def _httpx_url(url: object) -> str | httpx.URL:
    if isinstance(url, (str, httpx.URL)):
        return url
    return httpx.URL(url)  # pyright: ignore[reportArgumentType]  # httpx.URL raises its own TypeError


def _post_url(url: object) -> str:
    target: Final = _httpx_url(url)
    return target if isinstance(target, str) else str(target)


def _sse_event(payload: object) -> str:
    """Frame a JSON-RPC object as a single A2A SSE event (``data: <json>\\n\\n``)."""
    return f"data: {json.dumps(payload)}\n\n"


def _to_jsonrpc_object(chunk: object) -> object:
    """Coerce a streamed chunk to the JSON-RPC object it carries.

    Chunks arrive as SDK models, plain dicts, or, when a guardrail terminates a
    stream, as an already serialized JSON-RPC object.
    """
    if isinstance(chunk, (str, bytes, bytearray)):
        try:
            return _DECODED_JSON.validate_python(json.loads(chunk))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return chunk
    if hasattr(chunk, "model_dump"):
        return chunk.model_dump(mode="json", exclude_none=True)
    return chunk


def _build_message_send_params(params: object) -> "MessageSendParams":
    """Build MessageSendParams from wire (0.3) or A2A 1.0 JSON-RPC params."""
    from a2a.compat.v0_3.types import MessageSendParams

    fields: Final = dict(**keyword_arguments(params, MessageSendParams))
    try:
        return MessageSendParams.model_validate(fields)
    except ValidationError:
        from a2a.compat.v0_3.conversions import pb2_v10, to_compat_send_message_request
        from google.protobuf.json_format import ParseDict, ParseError

        pb: Final = pb2_v10.SendMessageRequest()
        try:
            ParseDict(fields, pb, ignore_unknown_fields=True)
        except ParseError as e:
            raise ValueError(f"Invalid message/send params: {e}") from e
        return to_compat_send_message_request(pb, "").params


def _served_version(agent: "AgentResponse", request: Request, original_method: str | None = None) -> A2AVersion:
    """Protocol version LiteLLM serves for this agent.

    The agent's configured version governs. For agents that pin no version, fall back
    to the client's signal: PascalCase JSON-RPC methods and an ``a2a-version: 1.x``
    header both mark a 1.0 caller; otherwise default to 0.3.
    """
    configured: Final = (agent.agent_card_params or {}).get("protocolVersion")
    if configured in ("0.3", "1.0"):
        return configured
    if original_method in _PASCAL_TO_WIRE:
        return "1.0"
    return "1.0" if request.headers.get("a2a-version", "").startswith("1.") else "0.3"


def _validate_push_notification_url(url: str) -> None:
    parsed: Final = urlparse(url)
    if parsed.scheme != "https":
        raise HTTPException(
            status_code=400,
            detail="Push notification URL must use HTTPS",
        )
    try:
        validate_url(url)
    except (SSRFError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


def _caller_identity_headers(user_api_key_dict: UserAPIKeyAuth) -> Mapping[str, str]:
    """The human behind this call. An agent key acting for an invoking user forwards that user, not
    itself, so a chain of agents stays capped at what the original caller may reach."""
    caller: Final = user_api_key_dict.agent_caller
    user_id: Final = caller.user_id if caller is not None else user_api_key_dict.user_id
    team_id: Final = caller.team_id if caller is not None else user_api_key_dict.team_id
    return MappingProxyType(
        {
            name: value
            for name, value in (
                ("X-LiteLLM-User-Id", user_id),
                ("X-LiteLLM-Team-Id", team_id),
            )
            if value
        }
    )


def _bridge_session_principal(auth: UserAPIKeyAuth, method: str | None, provider: object, model: object) -> str | None:
    from litellm.a2a_protocol.providers.config_manager import is_bedrock_agentcore

    key: Final = auth.api_key
    user_id: Final = auth.user_id if auth.authenticated_by_custom_auth else None
    if method in ("message/send", "message/stream", "tasks/get", "tasks/cancel", "tasks/resubscribe") and user_id and is_bedrock_agentcore(provider, model):
        principal: Final = json.dumps(["custom_auth", key or None, user_id]).encode("utf-8")
        digest: Final = hashlib.sha256(principal).hexdigest()
        if not key:
            from litellm.a2a_protocol.providers.bedrock_agentcore.transformation import KeylessAgentCoreSessionPrincipal

            return KeylessAgentCoreSessionPrincipal(digest)
        return digest
    return _a2a_session_principal(auth)


async def _resolve_backend_auth(
    litellm_params: dict[str, object],
    custom_llm_provider: object,
    agent_extra_headers: Mapping[str, str] | None = None,
) -> AgentBackendAuth:
    databricks_auth: Final = await resolve_databricks_backend_auth(litellm_params)
    if has_databricks_oauth(litellm_params):
        return databricks_auth
    return AgentBackendAuth(
        litellm_params=databricks_auth.litellm_params,
        header=await resolve_a2a_hop_auth_header(
            litellm_params, custom_llm_provider, agent_extra_headers=agent_extra_headers
        ),
    )


def _forwarding_headers(
    caller_identity: Mapping[str, str],
    request_data: Mapping[str, object],
    agent_extra_headers: Mapping[str, str] | None,
    backend_auth_header: Mapping[str, str] | None,
) -> dict[str, str] | None:
    backend_auth: Final = tuple(backend_auth_header.items()) if backend_auth_header else ()
    minted_names: Final = frozenset(name.lower() for name, _ in backend_auth)
    passthrough: Final = tuple(
        (name, value)
        for name, value in (agent_extra_headers.items() if agent_extra_headers else ())
        if not name.lower().startswith("x-litellm-") and name.lower() not in minted_names
    )
    trace_id: Final = request_data.get("litellm_trace_id")
    trace: Final = (("X-LiteLLM-Trace-Id", str(trace_id)),) if trace_id else ()
    merged: Final = dict((*passthrough, *caller_identity.items(), *trace, *backend_auth))
    return merged or None


async def _log_agent_rejection(
    *,
    proxy_logging_obj: ProxyLogging,
    user_api_key_dict: UserAPIKeyAuth,
    request_id: object,
    method: str | None,
    rejection: HTTPException,
    target_agent_id: str,
    model: str,
) -> None:
    request_data: Final[dict[str, object]] = {  # mutable-ok: the failure hook stamps its logging state onto it
        "jsonrpc": "2.0",
        "id": request_id,
        "method": method,
        "model": model,
        "agent_id": target_agent_id,
        "metadata": {"agent_id": target_agent_id},
    }
    try:
        await proxy_logging_obj.post_call_failure_hook(  # pyright: ignore[reportUnknownMemberType]  # bare dict in sig
            request_data=request_data,
            original_exception=rejection,
            user_api_key_dict=user_api_key_dict,
            route="/a2a/{agent_id}",
        )
    except Exception:  # noqa: BLE001  # a logging failure must not change the rejection the caller gets
        verbose_proxy_logger.exception("Failed to log rejected A2A request")


def _jsonrpc_error(
    request_id: object,
    code: int,
    message: str,
    status_code: int = 400,
) -> JSONResponse:
    """Create a JSON-RPC 2.0 error response."""
    return JSONResponse(
        content={
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": code, "message": message},
        },
        status_code=status_code,
    )


class _JsonRpcRequestId(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str | int | None = None


async def _jsonrpc_request_id(request: Request) -> str | int | None:
    try:
        return _JsonRpcRequestId.model_validate_json(await request.body()).id
    except (ValidationError, RuntimeError):
        return None


async def _jsonrpc_refusal(request: Request, refusal: ProxyException | HTTPException) -> JSONResponse:
    from litellm.proxy.proxy_server import (
        _close_dangling_otel_server_span,  # pyright: ignore[reportPrivateUsage]  # proxy_server keeps the span-close helper private; a route that answers an error itself must stamp the OTel server span like the global ProxyException handler does
    )

    error: Final = refusal if isinstance(refusal, ProxyException) else status_typed_proxy_exception(refusal)
    raised_status: Final = http_response_status(error.code)
    status_code: Final = raised_status or status.HTTP_500_INTERNAL_SERVER_ERROR
    _close_dangling_otel_server_span(request, status_code, exc=refusal)
    return JSONResponse(
        content={
            "jsonrpc": "2.0",
            "id": await _jsonrpc_request_id(request),
            "error": {
                "code": -32000,
                "message": error.message,
                "data": {
                    "type": error.type,
                    "param": error.param,
                    "code": error.code if raised_status is not None else str(status_code),
                },
            },
        },
        status_code=status_code,
        headers=sendable_headers(error.headers),
    )


class _JsonRpcRefusalRoute(APIRoute):
    def get_route_handler(self) -> Callable[[Request], Coroutine[object, object, Response]]:
        handler: Final = super().get_route_handler()

        async def answer_refusals_as_jsonrpc(request: Request) -> Response:
            try:
                return await handler(request)
            except (ProxyException, HTTPException) as refusal:
                return await _jsonrpc_refusal(request, refusal)

        return answer_refusals_as_jsonrpc


jsonrpc_router: Final = APIRouter(route_class=_JsonRpcRefusalRoute)


async def _get_agent(agent_id: str) -> "AgentResponse | None":
    """Look up an agent by ID or name. Returns None if not found."""
    from litellm.proxy.common_utils.registry_read_through import (
        get_agent_with_read_through,
    )

    return await get_agent_with_read_through(agent_id)


def _enforce_inbound_trace_id(agent: "AgentResponse", request: Request) -> None:
    """Raise 400 if agent requires x-litellm-trace-id on inbound calls and it is missing."""
    agent_litellm_params: Final = agent.litellm_params or {}
    if not agent_litellm_params.get("require_trace_id_on_calls_to_agent"):
        return

    from litellm.proxy.litellm_pre_call_utils import get_chain_id_from_headers

    headers_dict: Final = dict(request.headers)
    trace_id: Final = get_chain_id_from_headers(headers_dict)
    if not trace_id:
        raise HTTPException(
            status_code=400,
            detail=(f"Agent '{agent.agent_id}' requires x-litellm-trace-id header on all inbound requests."),
        )


class _JsonRpcResponse(Protocol):
    def json(self) -> dict[str, object]: ...


def _jsonrpc_body(response: _JsonRpcResponse) -> dict[str, object]:
    """The decoded JSON-RPC body of ``response``."""
    return response.json()


async def _forward_jsonrpc(
    agent_url: object,
    body: Mapping[str, object],
    extra_headers: Mapping[str, str] | None = None,
) -> dict[str, object]:
    from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
    from litellm.types.llms.custom_http import httpxSpecialProvider

    headers: Final = {"Content-Type": "application/json", **(extra_headers or {})}
    handler: Final = get_async_httpx_client(
        llm_provider=httpxSpecialProvider.A2A,
        params={"timeout": 60.0},
    )
    resp: Final = await handler.post(_post_url(agent_url), json=dict(body), headers=headers)
    try:
        result: Final = _jsonrpc_body(resp)
    except Exception:
        resp.raise_for_status()
        raise
    if not resp.is_success and "error" not in result:
        resp.raise_for_status()
    return result


async def _a2a_sse_event_source(
    agent_url: object,
    body: Mapping[str, object],
    request_id: str | int | None = None,
    extra_headers: Mapping[str, str] | None = None,
) -> AsyncGenerator[object, None]:
    """Stream an upstream A2A SSE response as parsed JSON-RPC event dicts.

    Upstream HTTP/JSON-RPC errors are surfaced as a single JSON-RPC error event
    so the caller can relay them instead of breaking the stream.
    """
    from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
    from litellm.types.agents import normalize_a2a_jsonrpc_response
    from litellm.types.llms.custom_http import httpxSpecialProvider

    headers: Final = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        **(extra_headers or {}),
    }
    handler: Final = get_async_httpx_client(
        llm_provider=httpxSpecialProvider.A2A,
        params={"timeout": None},
    )
    async_client: Final = handler.client
    req: Final = async_client.build_request("POST", _httpx_url(agent_url), json=body, headers=headers)
    resp: Final = await async_client.send(req, stream=True)
    try:
        if not resp.is_success:
            error_body: Final = await resp.aread()
            error_event: Mapping[str, object] | None = None
            try:
                parsed: Final = _DECODED_JSON.validate_python(json.loads(error_body))
                if isinstance(parsed, dict) and "error" in parsed:
                    error_event = normalize_a2a_jsonrpc_response(parsed, request_id=request_id)
            except Exception:
                error_event = None
            yield error_event or {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": -32603, "message": resp.reason_phrase},
            }
            return
        async for line in aiter_sse_lines(resp.aiter_text()):
            stripped = line.strip()
            if not stripped.startswith("data:"):
                continue
            payload = stripped[len("data:") :].strip()
            if not payload:
                continue
            try:
                event = _DECODED_JSON.validate_python(json.loads(payload))
            except Exception:
                continue
            event_fields = as_str_mapping(event)
            if isinstance(event_fields, dict):
                # Keep streamed events in canonical 0.3 while proxy hooks and output
                # guardrails inspect them; _wrap_jsonrpc_sse_stream converts to
                # served_version when serializing each SSE frame.
                yield normalize_stream_event(event_fields, "0.3", request_id=request_id)
            else:
                yield event
    finally:
        await resp.aclose()


async def _refusals_as_jsonrpc_errors(
    frames: AsyncGenerator[str, None], request_id: str | int | None
) -> AsyncGenerator[str, None]:
    async with aclosing(frames):
        try:
            async for frame in frames:
                yield frame
        except HTTPException as refusal:
            yield _sse_event(a2a_jsonrpc_error_chunk(refusal, request_id))


def _sse_streaming_response(generator: AsyncGenerator[str, None], request_id: str | int | None) -> StreamingResponse:
    frames: Final = _refusals_as_jsonrpc_errors(generator, request_id)
    # The upstream agent is only contacted once this generator is first pulled, so
    # a slow first event leaves the response body idle for its whole
    # time-to-first-token and an intermediary with an idle read timeout drops a
    # healthy connection. Off until an operator sets an interval, and the
    # buffering hint only goes out when there are keepalives to protect.
    keepalive_interval: Final = coerce_keepalive_interval(litellm.sse_keepalive_ping_interval_seconds)
    if keepalive_interval is None:
        return StreamingResponse(frames, media_type="text/event-stream")
    return StreamingResponse(
        wrap_sse_stream_with_keepalive_pings(frames, keepalive_interval, ping_chunk=SSE_COMMENT_PING),
        media_type="text/event-stream",
        headers=_SSE_KEEPALIVE_HEADERS,
    )


def _wrap_jsonrpc_sse_stream(
    event_source: AsyncGenerator[object, None],
    *,
    request_id: str | int | None = None,
    proxy_logging_obj: ProxyLogging | None = None,
    user_api_key_dict: UserAPIKeyAuth | None = None,
    request_data: dict[str, object] | None = None,  # mutable-ok: matches ProxyBaseLLMRequestProcessing hook contract
    served_version: A2AVersion = "0.3",
) -> StreamingResponse:
    def _serialize_chunk(chunk: object) -> str:
        obj: Final = _to_jsonrpc_object(chunk)
        obj_fields: Final = as_str_mapping(obj)
        payload: object = (
            normalize_stream_event(dict(obj_fields), served_version, request_id=request_id)
            if obj_fields is not None
            else obj
        )
        return _sse_event(payload)

    def _serialize_error(proxy_exc: object) -> str:
        return (
            "data: "
            + json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {
                        "code": -32603,
                        "message": getattr(proxy_exc, "message", str(proxy_exc)),
                    },
                }
            )
            + "\n\n"
        )

    if proxy_logging_obj is not None and user_api_key_dict is not None and request_data is not None:
        # Route streamed events through the shared streaming generator so the
        # post-call streaming hook (and therefore agent guardrails) inspects
        # tasks/resubscribe output the same way message/stream does.
        from litellm.proxy.common_request_processing import (
            ProxyBaseLLMRequestProcessing,
        )

        generator: AsyncGenerator[str, None] = ProxyBaseLLMRequestProcessing.async_streaming_data_generator(
            response=event_source,
            user_api_key_dict=user_api_key_dict,
            request_data=request_data,
            proxy_logging_obj=proxy_logging_obj,
            serialize_chunk=_serialize_chunk,
            serialize_error=_serialize_error,
        )
    else:

        async def _passthrough() -> AsyncGenerator[str, None]:
            async for chunk in event_source:
                yield _serialize_chunk(chunk)

        generator = _passthrough()

    return _sse_streaming_response(generator, request_id)


def _http_status_error_event(
    exc: httpx.HTTPStatusError,
    request_id: str | int | None,
) -> Mapping[str, object]:
    from litellm.types.agents import normalize_a2a_jsonrpc_response

    try:
        parsed: Final = _DECODED_JSON.validate_python(json.loads(exc.response.content))
        parsed_map: Final = as_str_mapping(parsed)
        if parsed_map is not None and "error" in parsed_map:
            return normalize_a2a_jsonrpc_response(dict(parsed_map), request_id=request_id)
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError, httpx.ResponseNotRead):
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": -32603, "message": exc.response.reason_phrase or str(exc)},
        }
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": -32603, "message": exc.response.reason_phrase or str(exc)},
    }


def _normalize_provider_stream_event(
    event: Mapping[str, object],
    request_id: str | int | None,
) -> Mapping[str, object]:
    from litellm.types.agents import normalize_a2a_jsonrpc_response

    event_fields: Final = as_str_mapping(event)
    if event_fields is None:
        return event
    if "error" in event_fields:
        return normalize_a2a_jsonrpc_response(dict(event_fields), request_id=request_id)
    # Keep streamed events in canonical 0.3 while proxy hooks and output
    # guardrails inspect them; _wrap_jsonrpc_sse_stream converts to
    # served_version when serializing each SSE frame.
    return normalize_stream_event(dict(event_fields), "0.3", request_id=request_id)


async def _provider_a2a_sse_event_source(
    provider_config: "BaseA2AProviderConfig",
    method: str,
    request_id: str | int | None,
    params: Mapping[str, object],
    litellm_params: Mapping[str, object],
    agent_extra_headers: Mapping[str, str] | None = None,
) -> AsyncGenerator[object, None]:
    """Stream an upstream A2A SSE response from a native JSON-RPC provider."""
    try:
        async for event in provider_config.handle_jsonrpc_streaming(
            method=method,
            request_id=request_id,
            params=params,
            litellm_params=litellm_params,
            agent_extra_headers=agent_extra_headers,
        ):
            yield _normalize_provider_stream_event(event, request_id)
    except litellm.BadRequestError as e:
        yield {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": -32602, "message": e.message},
        }
    except httpx.HTTPStatusError as e:
        yield _http_status_error_event(e, request_id)


async def _forward_jsonrpc_sse(
    agent_url: object,
    body: Mapping[str, object],
    request_id: str | int | None = None,
    extra_headers: Mapping[str, str] | None = None,
    proxy_logging_obj: ProxyLogging | None = None,
    user_api_key_dict: UserAPIKeyAuth | None = None,
    request_data: dict[str, object] | None = None,  # mutable-ok: proxy hook mutates data
    served_version: A2AVersion = "0.3",
) -> StreamingResponse:
    event_source: Final = _a2a_sse_event_source(
        agent_url,
        body,
        request_id=request_id,
        extra_headers=extra_headers,
    )
    return _wrap_jsonrpc_sse_stream(
        event_source,
        request_id=request_id,
        proxy_logging_obj=proxy_logging_obj,
        user_api_key_dict=user_api_key_dict,
        request_data=request_data,
        served_version=served_version,
    )


async def _handle_stream_message(
    api_base: str | None,
    request_id: str | int,
    params: object,
    litellm_params: dict[str, object] | None = None,
    agent_id: str | None = None,
    metadata: dict[str, object] | None = None,
    proxy_server_request: dict[str, object] | None = None,
    *,
    agent_extra_headers: dict[str, str] | None = None,
    agent_name: str | None = None,
    user_api_key_dict: UserAPIKeyAuth | None = None,
    request_data: dict[str, object] | None = None,
    proxy_logging_obj: ProxyLogging | None = None,
    served_version: A2AVersion = "0.3",
) -> StreamingResponse:
    """Handle message/stream method via SDK functions.

    The A2A JSON-RPC binding streams responses as SSE (text/event-stream) with
    each JSON-RPC object framed as ``data: <json>\n\n``, matching the official
    a2a-sdk client which rejects any other Content-Type. When user_api_key_dict,
    request_data, and proxy_logging_obj are provided, events are routed through
    common_request_processing.async_streaming_data_generator so proxy hooks and
    cost injection apply.
    """
    from litellm.a2a_protocol import asend_message_streaming
    from litellm.a2a_protocol.main import A2A_SDK_AVAILABLE

    if not A2A_SDK_AVAILABLE:

        async def _error_stream():
            yield _sse_event(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {
                        "code": -32603,
                        "message": "Server error: 'a2a' package not installed",
                    },
                }
            )

        return StreamingResponse(_error_stream(), media_type="text/event-stream")

    from a2a.compat.v0_3.types import SendStreamingMessageRequest

    use_proxy_hooks = user_api_key_dict is not None and request_data is not None and proxy_logging_obj is not None

    try:
        message_send_params: Final = _build_message_send_params(params)
    except (ValidationError, ValueError) as e:
        invalid_params_message: Final = f"Invalid params: {e}"

        async def _invalid_params_stream():
            yield _sse_event(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {"code": -32602, "message": invalid_params_message},
                }
            )

        return StreamingResponse(_invalid_params_stream(), media_type="text/event-stream")

    def _sse_chunk(chunk: object) -> str:
        obj = _to_jsonrpc_object(chunk)
        if isinstance(obj, dict):
            obj = normalize_stream_event(obj, served_version, request_id=request_id)
        return _sse_event(obj)

    async def stream_response():
        try:
            a2a_request: Final = SendStreamingMessageRequest(
                id=request_id,
                params=message_send_params,
            )
            a2a_stream: Final = asend_message_streaming(
                request=a2a_request,
                api_base=api_base,
                litellm_params=litellm_params,
                agent_id=agent_id,
                metadata=metadata,
                proxy_server_request=proxy_server_request,
                agent_extra_headers=agent_extra_headers,
                agent_name=agent_name,
            )

            if (
                use_proxy_hooks
                and user_api_key_dict is not None
                and request_data is not None
                and proxy_logging_obj is not None
            ):
                from litellm.proxy.common_request_processing import (
                    ProxyBaseLLMRequestProcessing,
                )

                def _sse_error(proxy_exc: object) -> str:
                    return _sse_event(
                        {
                            "jsonrpc": "2.0",
                            "id": request_id,
                            "error": {
                                "code": -32603,
                                "message": getattr(
                                    proxy_exc,
                                    "message",
                                    f"Streaming error: {proxy_exc}",
                                ),
                            },
                        }
                    )

                async for line in ProxyBaseLLMRequestProcessing.async_streaming_data_generator(
                    response=a2a_stream,
                    user_api_key_dict=user_api_key_dict,
                    request_data=request_data,
                    proxy_logging_obj=proxy_logging_obj,
                    serialize_chunk=_sse_chunk,
                    serialize_error=_sse_error,
                ):
                    yield line
            else:
                async for chunk in a2a_stream:
                    yield _sse_chunk(chunk)
        except Exception as e:
            verbose_proxy_logger.exception("Error streaming A2A response: %s", e)
            if (
                use_proxy_hooks
                and proxy_logging_obj is not None
                and user_api_key_dict is not None
                and request_data is not None
            ):
                transformed_exception: Final = await proxy_logging_obj.post_call_failure_hook(
                    user_api_key_dict=user_api_key_dict,
                    original_exception=e,
                    request_data=request_data,
                )
                if transformed_exception is not None:
                    e = transformed_exception
            if isinstance(e, HTTPException):
                raise
            yield _sse_event(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {
                        "code": -32603,
                        "message": f"Streaming error: {e}",
                    },
                }
            )

    return _sse_streaming_response(stream_response(), request_id)


@router.get(
    "/a2a/{agent_id}/.well-known/agent-card.json",
    tags=["[beta] A2A Agents"],
    dependencies=[Depends(user_api_key_auth)],
)
@router.get(
    "/a2a/{agent_id}/.well-known/agent.json",
    tags=["[beta] A2A Agents"],
    dependencies=[Depends(user_api_key_auth)],
)
async def get_agent_card(
    agent_id: str,
    request: Request,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Get the agent card for an agent (A2A discovery endpoint).

    Supports both standard paths:
    - /.well-known/agent-card.json
    - /.well-known/agent.json

    The URL in the agent card is rewritten to point to the LiteLLM proxy,
    so all subsequent A2A calls go through LiteLLM for logging and cost tracking.
    """
    from litellm.proxy.agent_endpoints.auth.agent_permission_handler import (
        AgentRequestHandler,
    )

    try:
        agent: Final = await _get_agent(agent_id)
        if agent is None:
            raise HTTPException(status_code=404, detail=f"Agent '{agent_id}' not found")

        is_allowed: Final = await AgentRequestHandler.is_agent_allowed(
            agent_id=agent.agent_id,
            user_api_key_auth=user_api_key_dict,
        )
        if not is_allowed:
            raise HTTPException(
                status_code=403,
                detail=f"Agent '{agent_id}' is not allowed for your key/team. Contact proxy admin for access.",
            )

        if not agent.agent_card_params:
            raise HTTPException(
                status_code=404,
                detail=f"Agent '{agent_id}' has no agent card configured",
            )

        proxy_url: Final = get_custom_url(str(request.base_url), route=f"a2a/{agent_id}")
        agent_card: Final = point_agent_card_at_proxy(agent.agent_card_params, proxy_url)
        served_version: Final = _served_version(agent, request)
        normalized_agent_card: Final = normalize_agent_card(agent_card, served_version)

        verbose_proxy_logger.debug("Returning agent card for '%s' with proxy URL: %s", agent_id, proxy_url)
        return JSONResponse(content=normalized_agent_card)

    except HTTPException:
        raise
    except Exception as e:
        verbose_proxy_logger.exception("Error getting agent card: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


_TASK_JSONRPC_METHODS: Final = frozenset(
    {
        "tasks/get",
        "tasks/list",
        "tasks/cancel",
        "tasks/pushNotificationConfig/set",
        "tasks/pushNotificationConfig/get",
        "tasks/pushNotificationConfig/list",
        "tasks/pushNotificationConfig/delete",
        "agent/getAuthenticatedExtendedCard",
    }
)


def _resolve_native_jsonrpc_provider(
    custom_llm_provider: object,
    model: object,
) -> "BaseA2AProviderConfig | None":
    from litellm.a2a_protocol.providers.config_manager import A2AProviderConfigManager

    provider_config: Final = A2AProviderConfigManager.get_provider_config(
        custom_llm_provider,
        model=model,
    )
    if provider_config is not None and provider_config.supports_jsonrpc():
        return provider_config
    return None


def _validate_push_notification_params(params: object) -> None:
    if not is_str_keyed_dict(params):
        raise HTTPException(
            status_code=400,
            detail="params must be an object",
        )
    push_config: Final = params.get("pushNotificationConfig", {})
    if not is_str_keyed_dict(push_config):
        raise HTTPException(
            status_code=400,
            detail="pushNotificationConfig must be an object",
        )
    for callback_url in (params.get("url"), push_config.get("url")):
        if not callback_url:
            continue
        if not isinstance(callback_url, str):
            raise HTTPException(
                status_code=400,
                detail="Push notification URL must be a string",
            )
        _validate_push_notification_url(callback_url)


_INTERFACE_ITEMS: Final = TypeAdapter(tuple[object, ...])


def _finalize_task_jsonrpc_result(
    result: Mapping[str, object],
    *,
    method: str,
    agent_id: str,
    request: Request,
    served_version: A2AVersion,
) -> dict[str, object]:  # mutable-ok: matches normalize_jsonrpc_response return type
    result_dict: Final = dict(result)
    if method == "agent/getAuthenticatedExtendedCard":
        card: Final = as_str_mapping(result_dict.get("result"))
        if card is not None:
            proxy_url: Final = get_custom_url(str(request.base_url), route=f"a2a/{agent_id}")
            # Rewrite the upstream agent URL in both 0.3 (top-level `url`)
            # and 1.0 (`supportedInterfaces[0].url`) wire formats so that
            # downstream clients never see the upstream internal address.
            raw_interfaces: Final = card.get("supportedInterfaces")
            interface_items: Final = (
                _INTERFACE_ITEMS.validate_python(raw_interfaces) if isinstance(raw_interfaces, list) else None
            )
            first_interface: Final = as_str_mapping(interface_items[0]) if interface_items else None
            updated_interfaces: Final = (
                [{**first_interface, "url": proxy_url}, *interface_items[1:]]
                if interface_items is not None and first_interface is not None
                else raw_interfaces
            )
            rewritten_card: Final[dict[str, object]] = {  # mutable-ok: normalize_agent_card expects JsonDict
                **card,
                **({"url": proxy_url} if "url" in card else {}),
                **({"supportedInterfaces": updated_interfaces} if updated_interfaces is not None else {}),
            }
            return {**result_dict, "result": normalize_agent_card(rewritten_card, served_version)}
        return result_dict
    return normalize_jsonrpc_response(result_dict, served_version, method=method)


def _a2a_session_principal(user_api_key_dict: UserAPIKeyAuth) -> str | None:
    if user_api_key_dict.api_key:
        return user_api_key_dict.api_key
    caller: Final = user_api_key_dict.agent_caller
    if caller is not None:
        if caller.user_id:
            return f"user:{caller.user_id}"
        if caller.team_id:
            return f"team:{caller.team_id}"
    claims: Final = user_api_key_dict.jwt_claims
    if isinstance(claims, Mapping):
        sub: Final = claims.get("sub")
        iss: Final = claims.get("iss")
        if isinstance(sub, str | int) and str(sub):
            return f"jwt:{iss or ''}:{sub}"
    for prefix, candidate in (
        ("user", user_api_key_dict.user_id),
        ("end_user", user_api_key_dict.end_user_id),
        ("email", user_api_key_dict.user_email),
        ("agent", user_api_key_dict.agent_id),
        ("team", user_api_key_dict.team_id),
        ("org", user_api_key_dict.org_id),
    ):
        if candidate:
            return f"{prefix}:{candidate}"
    return None


def _strip_unscoped_context_id(params: object) -> object:
    if not is_str_keyed_dict(params):
        return params
    sanitized: Final[dict[str, object]] = {  # mutable-ok: shallow copy excluding unscoped contextId
        k: v for k, v in params.items() if k != "contextId"
    }
    message: Final = sanitized.get("message")
    if is_str_keyed_dict(message) and "contextId" in message:
        sanitized["message"] = {k: v for k, v in message.items() if k != "contextId"}
    return sanitized


def _with_inbound_runtime_session_id(
    litellm_params: Mapping[str, object],
    custom_llm_provider: object,
    inbound_runtime_session_id: str | None,
    *,
    has_principal: bool,
) -> Mapping[str, object]:
    if not custom_llm_provider or not inbound_runtime_session_id or not has_principal:
        return litellm_params
    from litellm.a2a_protocol.litellm_completion_bridge.handler import (
        A2A_RUNTIME_SESSION_ID_PARAM,
    )

    return {
        **litellm_params,
        A2A_RUNTIME_SESSION_ID_PARAM: inbound_runtime_session_id,
    }


async def _dispatch_task_jsonrpc(
    *,
    method: str,
    request_id: str | int | None,
    normalized_params: object,
    agent_url: object,
    agent_extra_headers: Mapping[str, str] | None,
    native_jsonrpc_provider: "BaseA2AProviderConfig | None",
    provider_litellm_params: Mapping[str, object],
) -> Mapping[str, object]:
    if native_jsonrpc_provider is not None:
        provider_params: Final = normalized_params if is_str_keyed_dict(normalized_params) else {}
        return await native_jsonrpc_provider.handle_jsonrpc(
            method=method,
            request_id=request_id,
            params=provider_params,
            api_base=agent_url if isinstance(agent_url, str) else None,
            litellm_params=provider_litellm_params,
            agent_extra_headers=agent_extra_headers,
        )
    forward_body: Final[Mapping[str, object]] = {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": method,
        "params": normalized_params,
    }
    return await _forward_jsonrpc(agent_url, forward_body, extra_headers=agent_extra_headers)


async def _handle_task_jsonrpc_method(
    *,
    method: str,
    request_id: str | int | None,
    params: object,
    agent_id: str,
    agent_url: object,
    request: Request,
    served_version: A2AVersion,
    agent_extra_headers: Mapping[str, str] | None,
    native_jsonrpc_provider: "BaseA2AProviderConfig | None",
    provider_litellm_params: Mapping[str, object],
    proxy_logging_obj: ProxyLogging,
    user_api_key_auth_for_call: UserAPIKeyAuth,
    data: dict[str, object],  # mutable-ok: matches proxy_logging_obj post_call_success_hook contract
) -> JSONResponse:
    if native_jsonrpc_provider is None and not agent_url:
        return _jsonrpc_error(request_id, -32000, f"Agent '{agent_id}' has no URL configured", 500)

    normalized_params: Final = (
        normalize_request_params(params, served_version, method=method) if is_str_keyed_dict(params) else params
    )
    if method == "tasks/pushNotificationConfig/set":
        _validate_push_notification_params(normalized_params)

    result_map: Final = await _dispatch_task_jsonrpc(
        method=method,
        request_id=request_id,
        normalized_params=normalized_params,
        agent_url=agent_url,
        agent_extra_headers=agent_extra_headers,
        native_jsonrpc_provider=native_jsonrpc_provider,
        provider_litellm_params=provider_litellm_params,
    )
    finalized_result: Final = _finalize_task_jsonrpc_result(
        result_map,
        method=method,
        agent_id=agent_id,
        request=request,
        served_version=served_version,
    )
    from litellm.types.agents import LiteLLMSendMessageResponse

    raw_response: Final = LiteLLMSendMessageResponse.from_dict(finalized_result, request_id=request_id)
    hooked_response: Final = await proxy_logging_obj.post_call_success_hook(
        user_api_key_dict=user_api_key_auth_for_call,
        data=data,
        response=raw_response,
    )
    return JSONResponse(
        content=(
            hooked_response.model_dump(mode="json", exclude_none=True)
            if hasattr(hooked_response, "model_dump")
            else hooked_response
        )
    )


async def _handle_resubscribe_method(
    *,
    request_id: str | int | None,
    params: object,
    agent_id: str,
    agent_url: object,
    served_version: A2AVersion,
    agent_extra_headers: Mapping[str, str] | None,
    native_jsonrpc_provider: "BaseA2AProviderConfig | None",
    provider_litellm_params: Mapping[str, object],
    proxy_logging_obj: ProxyLogging,
    user_api_key_auth_for_call: UserAPIKeyAuth,
    data: dict[str, object],  # mutable-ok: matches _wrap_jsonrpc_sse_stream contract
) -> StreamingResponse | JSONResponse:
    if native_jsonrpc_provider is None and not agent_url:
        return _jsonrpc_error(request_id, -32000, f"Agent '{agent_id}' has no URL configured", 500)

    normalized_params: Final = (
        normalize_request_params(params, served_version, method="tasks/resubscribe")
        if is_str_keyed_dict(params)
        else params
    )
    if native_jsonrpc_provider is not None:
        provider_params: Final = normalized_params if is_str_keyed_dict(normalized_params) else {}
        event_source: Final = _provider_a2a_sse_event_source(
            native_jsonrpc_provider,
            method="tasks/resubscribe",
            request_id=request_id,
            params=provider_params,
            litellm_params=provider_litellm_params,
            agent_extra_headers=agent_extra_headers,
        )
        return _wrap_jsonrpc_sse_stream(
            event_source,
            request_id=request_id,
            proxy_logging_obj=proxy_logging_obj,
            user_api_key_dict=user_api_key_auth_for_call,
            request_data=data,
            served_version=served_version,
        )

    forward_body: Final[Mapping[str, object]] = {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": "tasks/resubscribe",
        "params": normalized_params,
    }
    return await _forward_jsonrpc_sse(
        agent_url,
        forward_body,
        request_id=request_id,
        extra_headers=agent_extra_headers,
        proxy_logging_obj=proxy_logging_obj,
        user_api_key_dict=user_api_key_auth_for_call,
        request_data=data,
        served_version=served_version,
    )


@jsonrpc_router.post(
    "/a2a/{agent_id}",
    tags=["[beta] A2A Agents"],
    dependencies=[Depends(user_api_key_auth)],
)
@jsonrpc_router.post(
    "/a2a/{agent_id}/message/send",
    tags=["[beta] A2A Agents"],
    dependencies=[Depends(user_api_key_auth)],
)
@jsonrpc_router.post(
    "/v1/a2a/{agent_id}/message/send",
    tags=["[beta] A2A Agents"],
    dependencies=[Depends(user_api_key_auth)],
)
@router.post(
    "/a2a/{agent_id}/message/stream",
    tags=["[beta] A2A Agents"],
    dependencies=[Depends(user_api_key_auth)],
    openapi_extra={"requestBody": _A2A_MESSAGE_STREAM_REQUEST_BODY},
    responses={200: {"model": _A2AJsonRpcResponse}},
)
@router.post(
    "/v1/a2a/{agent_id}/message/stream",
    tags=["[beta] A2A Agents"],
    dependencies=[Depends(user_api_key_auth)],
    openapi_extra={"requestBody": _A2A_MESSAGE_STREAM_REQUEST_BODY},
    responses={200: {"model": _A2AJsonRpcResponse}},
)
async def invoke_agent_a2a(
    agent_id: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Invoke an agent using the A2A protocol (JSON-RPC 2.0).

    Supported methods:
    - message/send: Send a message and get a response
    - message/stream: Send a message and stream the response
    """
    from litellm.proxy.agent_endpoints.auth.agent_permission_handler import (
        AgentRequestHandler,
    )
    from litellm.proxy.proxy_server import (
        current_general_settings,
        general_settings,
        proxy_config,
        proxy_logging_obj,
        version,
    )

    body: dict[str, Any] = {}
    request_data: dict[str, object] = body
    try:
        try:
            body = await request.json()
        except RuntimeError as error:
            refusal: Final = form_labelled_body_error(request, error)
            if not isinstance(refusal, ProxyException):
                raise
            return await _jsonrpc_refusal(request, refusal)
        request_data = body

        verbose_proxy_logger.debug("A2A request for agent '%s': %s", agent_id, body)

        # Validate JSON-RPC format
        if body.get("jsonrpc") != "2.0":
            return _jsonrpc_error(body.get("id"), -32600, "Invalid Request: jsonrpc must be '2.0'")

        request_id: Final[Any | None] = body.get("id")
        original_method: Final[str | None] = body.get("method")
        method: str | None = original_method
        params = require_get(body).get("params", {})

        if method:
            method = _PASCAL_TO_WIRE.get(method, method)

        if is_str_keyed_dict(params):
            # extract any litellm params from the params - eg. 'guardrails'
            # ``metadata`` is intentionally excluded: it's a first-class A2A
            # ``MessageSendParams`` field that the completion bridge forwards
            # downstream via ``get_forward_metadata``. Stripping it here would
            # collide with litellm's spend-tracking ``metadata`` kwarg and
            # silently drop the caller's A2A request-level metadata.
            params_to_remove: Final[list[str]] = []
            for key, value in params.items():
                if key in all_litellm_params and key not in {"id", "metadata"}:
                    params_to_remove.append(key)
                    body[key] = value
            for key in params_to_remove:
                params.pop(key)

        # Find the agent
        agent: Final = await _get_agent(agent_id)
        if agent is None:
            await _log_agent_rejection(
                proxy_logging_obj=proxy_logging_obj,
                user_api_key_dict=user_api_key_dict,
                request_id=request_id,
                method=method,
                rejection=HTTPException(status_code=404, detail=f"Agent '{agent_id}' not found"),
                target_agent_id=agent_id,
                model=f"a2a_agent/{agent_id}",
            )
            return _jsonrpc_error(request_id, -32000, f"Agent '{agent_id}' not found", 404)

        served_version: Final = _served_version(agent, request, original_method)

        is_allowed: Final = await AgentRequestHandler.is_agent_allowed(
            agent_id=agent.agent_id,
            user_api_key_auth=user_api_key_dict,
        )
        if not is_allowed:
            denial: Final = HTTPException(
                status_code=403,
                detail=f"Agent '{agent_id}' is not allowed for your key/team. Contact proxy admin for access.",
            )
            await _log_agent_rejection(
                proxy_logging_obj=proxy_logging_obj,
                user_api_key_dict=user_api_key_dict,
                request_id=request_id,
                method=method,
                rejection=denial,
                target_agent_id=agent.agent_id,
                model=f"a2a_agent/{(as_str_mapping(agent.agent_card_params or {}) or {}).get('name', agent_id)}",
            )
            raise denial

        user_api_key_dict.invoked_agent_id = agent.agent_id
        strict_policy: Final = agent.identity_managed or bool(user_api_key_dict.requires_fresh_policy)
        user_api_key_auth_for_call: Final = await AgentRequestHandler.personal_key_agent_billing_auth(
            user_api_key_dict, agent.agent_id, strict=strict_policy
        )

        _enforce_inbound_trace_id(agent, request)

        # Get backend URL and agent name
        agent_card_params: Final = agent.agent_card_params or {}
        agent_url: Final = agent_card_params.get("url")
        agent_name: Final = (as_str_mapping(agent_card_params) or {}).get("name", agent_id)

        # Get litellm_params (may include custom_llm_provider for completion bridge)
        litellm_params: dict[str, object] = agent.litellm_params or {}
        custom_llm_provider: Final = litellm_params.get("custom_llm_provider")

        # Hand the authenticated principal identifier to the completion bridge so
        # provider configs can scope provider-side session state per principal
        # (e.g. LangFlow or AgentCore) instead of trusting raw client session IDs.
        session_principal: str | None = None
        if custom_llm_provider:
            from litellm.a2a_protocol.litellm_completion_bridge.handler import (
                A2A_USER_API_KEY_HASH_PARAM,
            )

            session_principal = _bridge_session_principal(
                user_api_key_dict, method, custom_llm_provider, litellm_params.get("model")
            )
            if session_principal:
                litellm_params = {
                    **litellm_params,
                    A2A_USER_API_KEY_HASH_PARAM: session_principal,
                }

        # URL is required unless using completion bridge with a provider that derives endpoint from model
        # (e.g., bedrock/agentcore derives endpoint from ARN in model string)
        if not agent_url and not custom_llm_provider:
            return _jsonrpc_error(request_id, -32000, f"Agent '{agent_id}' has no URL configured", 500)

        verbose_proxy_logger.info(
            "Proxying A2A request to agent '%s' at %s", agent_id, agent_url or "completion-bridge"
        )

        # Set up data dict for litellm processing
        if "metadata" not in body:
            body["metadata"] = {}
        body["metadata"]["agent_id"] = agent.agent_id
        body["metadata"]["model_group"] = f"a2a_agent/{agent_name}"
        body["metadata"]["model_info"] = {"id": agent.agent_id}
        body["agent_id"] = agent.agent_id

        body.update(
            {
                "model": f"a2a_agent/{agent_name}",
                "custom_llm_provider": "a2a_agent",
            }
        )

        # Reject unknown agent guardrails before pre-call hooks reserve rate limits.
        _agent_guardrails = litellm_params.get("guardrails")
        if _agent_guardrails:
            from litellm.proxy.guardrails.guardrail_helpers import (
                reject_unregistered_guardrails_enabled,
                reject_unregistered_request_guardrails,
            )

            if reject_unregistered_guardrails_enabled(current_general_settings()):
                reject_unregistered_request_guardrails({"guardrails": _agent_guardrails})

        # Add litellm data (user_api_key, user_id, team_id, etc.)
        from litellm.proxy.common_request_processing import (
            ProxyBaseLLMRequestProcessing,
        )

        caller_identity: Final = _caller_identity_headers(user_api_key_dict)
        processor: Final = ProxyBaseLLMRequestProcessing(data=body)
        data, logging_obj = await processor.common_processing_pre_call_logic(
            request=request,
            general_settings=general_settings,
            user_api_key_dict=user_api_key_auth_for_call,
            proxy_logging_obj=proxy_logging_obj,
            proxy_config=proxy_config,
            route_type="asend_message",
            version=version,
        )
        request_data = data

        # Build merged headers for the backend agent
        static_headers: Final[Mapping[str, str]] = dict(agent.static_headers or {})

        raw_headers: Final = dict(request.headers)
        normalized: Final = {k.lower(): v for k, v in raw_headers.items()}

        dynamic_headers: Final[dict[str, str]] = {}

        # 1. Admin-configured extra_headers: forward named headers from client request
        if agent.extra_headers:
            for header_name in agent.extra_headers:
                header_name_str = str(header_name)
                val = normalized.get(header_name_str.lower())
                if val is not None:
                    dynamic_headers[header_name_str] = val

        # 2. Convention-based forwarding: x-a2a-{agent_id_or_name}-{header_name}
        #    Matches both agent_id (UUID) and agent_name (alias), case-insensitive.
        for alias in (agent.agent_id.lower(), agent.agent_name.lower()):
            prefix = f"x-a2a-{alias}-"
            for key, val in normalized.items():
                if key.startswith(prefix):
                    header_name = key[len(prefix) :]
                    if header_name:
                        dynamic_headers[header_name] = val

        merged_agent_headers: Final = merge_agent_headers(
            dynamic_headers=dynamic_headers or None,
            static_headers=static_headers or None,
        )
        backend_auth: Final = await _resolve_backend_auth(litellm_params, custom_llm_provider, merged_agent_headers)
        agent_extra_headers: Final = _forwarding_headers(
            caller_identity=caller_identity,
            request_data=data,
            agent_extra_headers=merged_agent_headers,
            backend_auth_header=backend_auth.header,
        )
        session_litellm_params: Final = _with_inbound_runtime_session_id(
            backend_auth.litellm_params,
            custom_llm_provider,
            normalized.get("x-amzn-bedrock-agentcore-runtime-session-id"),
            has_principal=bool(session_principal),
        )
        effective_params: Final = (
            _strip_unscoped_context_id(params) if custom_llm_provider and not session_principal else params
        )
        from litellm.a2a_protocol.providers.bedrock_agentcore.caller_token import bind_caller_token

        provider_litellm_params: Final = bind_caller_token(
            request,
            dict(session_litellm_params),
            proxy_config.agentcore_caller_token_runtime_arns,
        )

        native_jsonrpc_provider: Final = _resolve_native_jsonrpc_provider(
            custom_llm_provider,
            model=provider_litellm_params.get("model"),
        )

        # Merge agent-level guardrails into data so post_call_success_hook and
        # _handle_stream_message both pick them up.  A2A agents use model
        # a2a_agent/*, which is not an llm_router deployment, so
        # _check_and_merge_model_level_guardrails() skips them.
        if _agent_guardrails:
            if not isinstance(_agent_guardrails, list):
                _agent_guardrails = [_agent_guardrails]
            _existing_guardrails: list[object] = data.get("guardrails") or []
            if not isinstance(_existing_guardrails, list):
                _existing_guardrails = [_existing_guardrails]
            data["guardrails"] = _existing_guardrails + [g for g in _agent_guardrails if g not in _existing_guardrails]

        # Route through SDK functions
        if method == "message/send":
            from litellm.a2a_protocol import asend_message
            from litellm.a2a_protocol.main import A2A_SDK_AVAILABLE

            if not A2A_SDK_AVAILABLE:
                return _jsonrpc_error(
                    request_id,
                    -32603,
                    "Server error: 'a2a' package not installed. Please install 'a2a-sdk'.",
                    500,
                )
            from a2a.compat.v0_3.types import SendMessageRequest

            try:
                message_send_params: Final = _build_message_send_params(_DECODED_JSON.validate_python(effective_params))
            except (ValidationError, ValueError) as e:
                return _jsonrpc_error(request_id, -32602, f"Invalid params: {e}")

            a2a_request: Final = SendMessageRequest(
                id=request_id if request_id is not None else "",
                params=message_send_params,
            )
            # Defer spend-log until after post_call_success_hook so guardrail
            # results written by the unified_guardrail hook are captured.
            logging_obj.defer_async_logging = True
            response = await asend_message(
                model=f"a2a_agent/{agent_name}",
                request=a2a_request,
                api_base=agent_url,
                litellm_params=dict(provider_litellm_params),
                agent_id=agent.agent_id,
                metadata=data.get("metadata", {}),
                proxy_server_request=data.get("proxy_server_request"),
                litellm_logging_obj=logging_obj,
                agent_extra_headers=agent_extra_headers,
            )

            try:
                response = await proxy_logging_obj.post_call_success_hook(
                    user_api_key_dict=user_api_key_auth_for_call,
                    data=data,
                    response=response,
                )
            finally:
                _enqueue_fn: Final = getattr(logging_obj, "enqueue_deferred_logging", None)
                if _enqueue_fn is not None:
                    logging_obj.enqueue_deferred_logging = None
                    _enqueue_fn()

            response_dict: Final[dict[str, object]] = (
                response.model_dump(mode="json", exclude_none=True)
                if hasattr(response, "model_dump")
                else response
                if isinstance(response, dict)
                else {}
            )
            return JSONResponse(
                content=normalize_jsonrpc_response(
                    response_dict,
                    served_version,
                    method="message/send",
                )
            )

        elif method == "message/stream":
            return await _handle_stream_message(
                api_base=agent_url,
                request_id=request_id if request_id is not None else "",
                params=effective_params,
                litellm_params=provider_litellm_params,
                agent_id=agent.agent_id,
                metadata=data.get("metadata", {}),
                proxy_server_request=data.get("proxy_server_request"),
                agent_extra_headers=agent_extra_headers,
                agent_name=str(agent_name),
                user_api_key_dict=user_api_key_auth_for_call,
                request_data=data,
                proxy_logging_obj=proxy_logging_obj,
                served_version=served_version,
            )
        elif method in _TASK_JSONRPC_METHODS:
            return await _handle_task_jsonrpc_method(
                method=method,
                request_id=request_id,
                params=effective_params,
                agent_id=agent_id,
                agent_url=agent_url,
                request=request,
                served_version=served_version,
                agent_extra_headers=agent_extra_headers,
                native_jsonrpc_provider=native_jsonrpc_provider,
                provider_litellm_params=provider_litellm_params,
                proxy_logging_obj=proxy_logging_obj,
                user_api_key_auth_for_call=user_api_key_auth_for_call,
                data=data,
            )

        elif method == "tasks/resubscribe":
            return await _handle_resubscribe_method(
                request_id=request_id,
                params=effective_params,
                agent_id=agent_id,
                agent_url=agent_url,
                served_version=served_version,
                agent_extra_headers=agent_extra_headers,
                native_jsonrpc_provider=native_jsonrpc_provider,
                provider_litellm_params=provider_litellm_params,
                proxy_logging_obj=proxy_logging_obj,
                user_api_key_auth_for_call=user_api_key_auth_for_call,
                data=data,
            )

        else:
            return _jsonrpc_error(request_id, -32601, f"Method '{method}' not found")

    except HTTPException:
        raise
    except Exception as e:
        verbose_proxy_logger.exception("Error invoking agent: %s", e)
        try:
            await proxy_logging_obj.post_call_failure_hook(
                user_api_key_dict=user_api_key_dict,
                original_exception=e,
                request_data=request_data,
            )
        except Exception:
            pass
        if isinstance(e, UnappliableRequestRewrite):
            return _jsonrpc_error(body.get("id"), -32000, str(e), 400)
        if isinstance(e, litellm.BadRequestError):
            return _jsonrpc_error(body.get("id"), -32602, e.message, 400)
        if isinstance(e, litellm.AuthenticationError) and caused_by_entra_rejection(e):
            return _jsonrpc_error(body.get("id"), -32000, e.message, 401)
        return _jsonrpc_error(body.get("id"), -32603, f"Internal error: {e}", 500)


router.include_router(jsonrpc_router)
