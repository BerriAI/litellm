import hashlib
import inspect
import json
from collections.abc import AsyncIterator, Mapping
from datetime import datetime, timezone
from enum import Enum
from typing import Annotated, Final
from uuid import uuid4

import httpx
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.params import Depends
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, TypeAdapter, ValidationError

from litellm.caching.in_memory_cache import InMemoryCache
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.cost_calculator import cost_per_token
from litellm.exceptions import ModelNotMappedError
from litellm.integrations.custom_guardrail import CustomGuardrail, guardrail_request_data_with_streaming
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.secret_redaction import redact_string, redact_tokens
from litellm.llms.custom_httpx.http_handler import create_direct_async_httpx_client
from litellm.proxy.auth.auth_checks import escape_ilike
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup, add_guardrails_from_auth_metadata
from litellm.proxy.spend_tracking.subscription_estimates import ANTIGRAVITY_SUBSCRIPTION_CALL_TYPE
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.proxy.auth.special_headers import SpecialHeaders
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.utils import PromptTokensDetailsWrapper, Usage

router: Final = APIRouter(prefix="/antigravity/code-assist")
_UPSTREAM: Final = "https://cloudcode-pa.googleapis.com"
_DAILY_UPSTREAM: Final = "https://daily-cloudcode-pa.googleapis.com"
_TOKENINFO: Final = "https://oauth2.googleapis.com/tokeninfo"
_TTL: Final = 30
_CACHE: Final = InMemoryCache(default_ttl=_TTL)
_CLIENTS: Final = LLMClientCache()
_OBJECT: Final = TypeAdapter(dict[str, object])
_CLIENT_IDS: Final = TypeAdapter(tuple[str, ...])
_SPEND_LOGGER: Final = ProxyDBLogger()
_MAX_BODY: Final = 16 * 1024 * 1024
_RESPONSE_CHUNK_SIZE: Final = 65536
_KEY_HEADER: Final = SpecialHeaders.custom_litellm_api_key.value


class _CodeAssistMethod(str, Enum):
    GENERATE_CONTENT = "generateContent"
    STREAM_GENERATE_CONTENT = "streamGenerateContent"
    COUNT_TOKENS = "countTokens"
    FETCH_ADMIN_CONTROLS = "fetchAdminControls"
    FETCH_AVAILABLE_MODELS = "fetchAvailableModels"
    FETCH_USER_INFO = "fetchUserInfo"
    LOAD_CODE_ASSIST = "loadCodeAssist"
    ONBOARD_USER = "onboardUser"
    LIST_EXPERIMENTS = "listExperiments"
    RETRIEVE_USER_QUOTA = "retrieveUserQuota"
    RETRIEVE_USER_QUOTA_SUMMARY = "retrieveUserQuotaSummary"
    LIST_MODEL_CONFIGS = "listModelConfigs"

    @property
    def is_inference(self) -> bool:
        return self in (_CodeAssistMethod.GENERATE_CONTENT, _CodeAssistMethod.STREAM_GENERATE_CONTENT)


async def _authenticate(request: Request) -> UserAPIKeyAuth:
    if not _settings():
        raise HTTPException(404, "Antigravity subscription routing is disabled.")
    keys: Final = request.headers.getlist(_KEY_HEADER)
    if len(keys) != 1 or not keys[0].strip():
        raise HTTPException(401, "A LiteLLM key is required in x-litellm-api-key.")
    from litellm.proxy.proxy_server import general_settings_view

    configured_header: Final = general_settings_view().get("litellm_key_header_name")
    if (
        isinstance(configured_header, str)
        and configured_header.lower() != _KEY_HEADER
        and configured_header in request.headers
    ):
        raise HTTPException(400, "Conflicting LiteLLM authentication headers.")
    lengths: Final = request.headers.getlist("content-length")
    length: Final = lengths[0] if lengths else "0"
    if len(lengths) > 1 or not length.isascii() or not length.isdecimal():
        raise HTTPException(400, "Invalid Content-Length.")
    if len(length) > 8 or int(length) > _MAX_BODY:
        raise HTTPException(413, "Code Assist request is too large.")
    if lengths and request.headers.get("transfer-encoding"):
        raise HTTPException(400, "Conflicting request framing headers.")
    assert callable(user_api_key_auth)
    result: Final[object] = user_api_key_auth(request, keys[0], None, None, None, None, keys[0])
    if not inspect.isawaitable(result):
        raise HTTPException(500, "LiteLLM authentication returned an invalid result.")
    auth: Final = _auth_result(await result)
    if (
        auth.impersonated_by is not None
        or auth.user_id is None
        or LiteLLMProxyRequestSetup.get_logged_api_key(auth) is None
    ):
        raise HTTPException(403, "A LiteLLM credential assigned to a user is required.")
    return auth


def _auth_result(result: object) -> UserAPIKeyAuth:
    if isinstance(result, UserAPIKeyAuth):
        return result
    raise HTTPException(500, "LiteLLM authentication returned an invalid result.")


_RELAY_AUTH: Final = Depends(_authenticate)


def _fields(data: bytes) -> Mapping[str, object]:
    try:
        return _OBJECT.validate_json(data)
    except ValidationError:
        return {}


def _object(value: object) -> Mapping[str, object]:
    try:
        return _OBJECT.validate_python(value)
    except ValidationError:
        return {}


def _settings() -> tuple[str, ...]:
    from litellm.proxy.proxy_server import general_settings_view

    try:
        return _CLIENT_IDS.validate_python(
            general_settings_view().get("antigravity_subscription_google_client_ids", ())
        )
    except ValidationError:
        return ()


def _upstream_url() -> str:
    from litellm.proxy.proxy_server import general_settings_view

    use_daily: Final = general_settings_view().get("antigravity_subscription_use_daily_upstream") is True
    return _DAILY_UPSTREAM if use_daily else _UPSTREAM


@router.get("/status")
async def status() -> Response:
    if not _settings():
        raise HTTPException(404, "Antigravity subscription routing is disabled.")
    return Response(status_code=204)


def _client() -> httpx.AsyncClient:
    cached: Final[object] = _CLIENTS.get_cache("antigravity_subscription")  # pyright: ignore[reportUnknownVariableType]  # cache returns an untyped value checked below
    if isinstance(cached, httpx.AsyncClient) and not cached.is_closed:
        return cached
    client: Final = create_direct_async_httpx_client(httpx.Timeout(120, connect=5))
    _CLIENTS.set_cache("antigravity_subscription", client, litellm_owned_client=True)
    return client


def _seconds(value: object) -> int:
    if type(value) is int:
        return max(value, 0)
    return int(value) if isinstance(value, str) and value.isascii() and value.isdecimal() and len(value) <= 10 else 0


async def _google_email(authorization: str, client_ids: tuple[str, ...]) -> str:
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise HTTPException(401, "A Google access token is required.")
    if len(token) > 8192 or any(char.isspace() for char in token):
        raise HTTPException(401, "A Google access token is required.")
    cache_key: Final = hashlib.sha256(token.encode()).hexdigest()
    cached: Final = _object(_CACHE.get_cache(cache_key))  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # legacy cache interface
    if cached:
        return _verified_email(cached, client_ids)
    try:
        reply: Final = await _client().post(
            _TOKENINFO,
            data={"access_token": token},
            timeout=5,
        )
    except httpx.HTTPError:
        raise HTTPException(503, "Google token verification is unavailable.") from None
    if reply.status_code != 200:
        raise HTTPException(401, "Google did not verify the access token.")
    fields: Final = _fields(reply.content)
    email: Final = _verified_email(fields, client_ids)
    ttl: Final = min(_TTL, _seconds(fields.get("expires_in")))
    if ttl <= 0:
        raise HTTPException(401, "The Google access token has expired.")
    _CACHE.set_cache(  # pyright: ignore[reportUnknownMemberType]  # legacy cache interface
        cache_key,
        {key: fields[key] for key in ("aud", "azp", "email", "email_verified") if key in fields},
        ttl=ttl,
    )
    return email


def _verified_email(fields: Mapping[str, object], client_ids: tuple[str, ...]) -> str:
    email: Final = fields.get("email")
    audience: Final = fields.get("aud")
    if audience not in client_ids or fields.get("azp", audience) not in client_ids:
        raise HTTPException(403, "Google account or OAuth client is not allowed.")
    if fields.get("email_verified") not in (True, "true") or not isinstance(email, str) or "@" not in email:
        raise HTTPException(403, "Google account or OAuth client is not allowed.")
    return email.lower()


class _User(BaseModel, frozen=True):
    user_id: str


_USERS: Final = TypeAdapter(tuple[_User, ...])


async def _registered_user(email: str) -> str:
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(503, "Antigravity subscription routing requires a LiteLLM database.")
    users: Final = _USERS.validate_python(
        await prisma_client.db.litellm_usertable.find_many(  # pyright: ignore[reportAny]  # generated Prisma boundary
            where={"user_email": {"equals": escape_ilike(email), "mode": "insensitive"}}, take=2
        ),
        from_attributes=True,
    )
    if len(users) != 1:
        raise HTTPException(403, "The Google account must match exactly one LiteLLM user.")
    return users[0].user_id


def _usage(data: bytes) -> Usage | None:
    details: Final = _object(_object(_fields(data).get("response")).get("usageMetadata"))
    if not details:
        return None
    prompt: Final = _seconds(details.get("promptTokenCount"))
    completion: Final = _seconds(details.get("candidatesTokenCount")) + _seconds(details.get("thoughtsTokenCount"))
    return Usage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=_seconds(details.get("totalTokenCount")) or (prompt + completion),
        prompt_tokens_details=PromptTokensDetailsWrapper(
            cached_tokens=_seconds(details.get("cachedContentTokenCount"))
        ),
    )


async def _record_usage(
    auth: UserAPIKeyAuth, google_email: str, model: str, usage: Usage | None, started: datetime, upstream_url: str
) -> None:
    if usage is None or not model:
        return
    try:
        costs: Final = cost_per_token(model=model, custom_llm_provider="gemini", usage_object=usage)
    except (ValueError, KeyError, ModelNotMappedError):
        await _log_estimate(auth, google_email, model, usage, started, upstream_url, None)
        return
    await _log_estimate(auth, google_email, model, usage, started, upstream_url, sum(costs))


async def _log_estimate(
    auth: UserAPIKeyAuth,
    google_email: str,
    model: str,
    usage: Usage,
    started: datetime,
    upstream_url: str,
    estimate: float | None,
) -> None:
    metadata: Final = LiteLLMProxyRequestSetup.get_sanitized_user_information_from_key(auth)
    await _SPEND_LOGGER.async_log_success_event(
        {
            "call_type": ANTIGRAVITY_SUBSCRIPTION_CALL_TYPE,
            "litellm_call_id": str(uuid4()),
            "model": model,
            "response_cost": estimate if estimate is not None else 0.0,
            "custom_llm_provider": "gemini",
            "litellm_params": {
                "api_base": upstream_url,
                "metadata": {
                    **metadata,
                    "user_api_key": metadata.get("user_api_key_hash"),
                    "user_api_key_user_email": google_email,
                    "subscription_price_unknown": estimate is None,
                },
            },
        },
        {"usage": usage.model_dump()},
        started,
        datetime.now(timezone.utc),
    )


class _StreamUsage:
    def __init__(self) -> None:
        self.pending = bytearray()
        self.last: Usage | None = None

    def feed(self, chunk: bytes) -> None:
        self.pending.extend(chunk)
        while (end := self.pending.find(b"\n")) >= 0:
            line = bytes(self.pending[:end]).rstrip(b"\r")
            del self.pending[: end + 1]
            if line.startswith(b"data:"):
                self.last = _usage(line[5:]) or self.last
        if len(self.pending) > 1024 * 1024:
            self.pending.clear()


async def _stream(
    reply: httpx.Response,
    auth: UserAPIKeyAuth,
    google_email: str,
    model: str,
    started: datetime,
    upstream_url: str,
) -> AsyncIterator[bytes]:
    meter: Final = _StreamUsage()
    try:
        async for chunk in reply.aiter_bytes():
            meter.feed(chunk)
            yield chunk
        meter.feed(b"\n")
    finally:
        await reply.aclose()
    await _record_usage(auth, google_email, model, meter.last, started, upstream_url)


def _upstream_error(reply: httpx.Response, content: bytes, authorization: str) -> Response:
    if not reply.is_error:
        return Response(status_code=502)
    error: Final = _object(_fields(content).get("error"))
    message: Final = error.get("message")
    token: Final = authorization.partition(" ")[2]
    safe_message: Final = (
        redact_tokens(redact_string(message.replace(token, "[REDACTED]")))[:2048]
        if isinstance(message, str) and token
        else "Google Code Assist returned an error."
    )
    retry_after: Final = reply.headers.get("retry-after")
    headers: Final = {"retry-after": retry_after} if retry_after is not None else None
    return JSONResponse({"error": {"code": reply.status_code, "message": safe_message}}, reply.status_code, headers)


async def _bounded_response_chunks(reply: httpx.Response) -> AsyncIterator[bytes]:
    chunks: Final = reply.aiter_bytes(chunk_size=_RESPONSE_CHUNK_SIZE)
    for offset in range(0, _MAX_BODY + 1, _RESPONSE_CHUNK_SIZE):
        if (chunk := await anext(chunks, None)) is None:
            return
        if offset + len(chunk) > _MAX_BODY:
            raise HTTPException(502, "Code Assist response is too large.")
        yield chunk


async def _guarded_inference_body(
    body: bytes, auth: UserAPIKeyAuth, method: _CodeAssistMethod, started: datetime
) -> tuple[bytes, dict[str, object] | None]:
    from litellm.proxy.proxy_server import proxy_logging_obj
    from litellm.proxy.utils import ProxyLogging

    envelope: Final = _fields(body)
    is_streaming: Final = method is _CodeAssistMethod.STREAM_GENERATE_CONTENT
    model: Final = envelope.get("model")
    hook_data: Final = guardrail_request_data_with_streaming(
        {"request": envelope.get("request"), "model": model, "metadata": {}},
        is_streaming=is_streaming,
    )
    add_guardrails_from_auth_metadata(auth, hook_data, "metadata")
    has_pre_call: Final = proxy_logging_obj.request_has_pre_call_guardrails(hook_data)
    callbacks: Final = ProxyLogging.callback_capabilities().resolved_callbacks
    has_post_call: Final = any(
        isinstance(callback, CustomGuardrail)
        and callback.should_run_guardrail(data=hook_data, event_type=GuardrailEventHooks.post_call)  # pyright: ignore[reportUnknownMemberType]  # legacy callback accepts the typed hook data
        for callback in callbacks
    )
    if (is_streaming and has_post_call) or any(
        isinstance(callback, CustomGuardrail)
        and callback.should_run_guardrail(data=hook_data, event_type=GuardrailEventHooks.during_call)  # pyright: ignore[reportUnknownMemberType]  # legacy callback accepts the typed hook data
        for callback in callbacks
    ):
        raise HTTPException(403, "This Code Assist method cannot enforce the configured guardrails.")
    if not (has_pre_call or has_post_call):
        return body, None
    if not isinstance(envelope.get("request"), dict):
        raise HTTPException(400, "A Code Assist inference request object is required.")
    checked: Final = (
        _OBJECT.validate_python(
            await proxy_logging_obj.pre_call_hook(
                user_api_key_dict=auth,
                data=hook_data,
                call_type="pass_through_endpoint",
                guardrails_only=True,
            )
        )
        if has_pre_call
        else hook_data
    )
    provider_request: Final = _OBJECT.validate_python(checked.get("request"))
    post_call_data: Final = (
        {
            **checked,
            "metadata": hook_data["metadata"],
            "litellm_logging_obj": Logging(
                model=model if isinstance(model, str) else "",
                messages=[],
                stream=False,
                call_type="pass_through_endpoint",
                start_time=started,
                litellm_call_id=str(uuid4()),
                function_id="antigravity_subscription",
            ),
        }
        if has_post_call
        else None
    )
    return json.dumps({**envelope, "request": provider_request}).encode() if has_pre_call else body, post_call_data


async def _guarded_inference_response(content: bytes, data: dict[str, object], auth: UserAPIKeyAuth) -> bytes:
    from litellm.proxy.proxy_server import proxy_logging_obj

    try:
        response: Final = _OBJECT.validate_json(content)
    except ValidationError:
        raise HTTPException(502, "Code Assist returned a response that could not be inspected.") from None
    guarded: Final[object] = await proxy_logging_obj.post_call_success_hook(
        data=data,
        user_api_key_dict=auth,
        response=response,  # pyright: ignore[reportArgumentType]  # same provider JSON as the generic passthrough hook
    )
    return json.dumps(_OBJECT.validate_python(guarded)).encode()


async def _relay(
    request: Request, path: str, auth: UserAPIKeyAuth, *, method: _CodeAssistMethod | None = None
) -> Response:
    client_ids: Final = _settings()
    if not client_ids:
        raise HTTPException(404, "Antigravity subscription routing is disabled.")
    started: Final = datetime.now(timezone.utc)
    authorizations: Final = request.headers.getlist("authorization")
    if len(authorizations) != 1:
        raise HTTPException(401, "A Google access token is required.")
    authorization: Final = authorizations[0]
    google_email: Final = await _google_email(authorization, client_ids)
    if auth.user_id != await _registered_user(google_email):
        raise HTTPException(403, "The LiteLLM key and Google account must belong to the same user.")
    body: Final = await request.body()
    inference: Final = method is not None and method.is_inference
    requested_model: Final = _fields(body).get("model") if inference else None
    provider_body, post_call_data = (
        await _guarded_inference_body(body, auth, method, started)
        if method is not None and method.is_inference
        else (body, None)
    )
    model: Final = requested_model.removeprefix("models/") if isinstance(requested_model, str) else ""
    upstream_url: Final = _upstream_url()
    headers: Final = {
        name: request.headers[name]
        for name in ("accept", "authorization", "content-type", "user-agent", "x-goog-api-client")
        if name in request.headers
    }
    client: Final = _client()
    try:
        upstream: Final = client.build_request(
            request.method,
            upstream_url + path,
            params={"alt": "sse"} if request.query_params.get("alt") == "sse" else None,
            headers=headers,
            content=provider_body,
        )
        reply: Final = await client.send(upstream, stream=True)
    except httpx.HTTPError:
        raise HTTPException(502, "Code Assist is unavailable.") from None
    content_type: Final = reply.headers.get("content-type", "application/json")
    if reply.is_success and content_type.startswith("text/event-stream"):
        if post_call_data is not None:
            await reply.aclose()
            raise HTTPException(502, "Code Assist returned a stream that could not be inspected.")
        return StreamingResponse(
            _stream(reply, auth, google_email, model, started, upstream_url), media_type=content_type
        )
    try:
        content: Final = b"".join([chunk async for chunk in _bounded_response_chunks(reply)])
    except httpx.HTTPError:
        raise HTTPException(502, "Code Assist is unavailable.") from None
    finally:
        await reply.aclose()
    if not reply.is_success:
        return _upstream_error(reply, content, authorization)
    response_body: Final = (
        await _guarded_inference_response(content, post_call_data, auth) if post_call_data is not None else content
    )
    if inference:
        await _record_usage(auth, google_email, model, _usage(content), started, upstream_url)
    return Response(response_body, status_code=reply.status_code, media_type=content_type)


@router.post(
    "/v1internal:{method}",
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {"application/json": {"schema": {"type": "object", "additionalProperties": True}}},
        }
    },
    response_model=dict[str, object],
    responses={200: {"content": {"text/event-stream": {"schema": {"type": "string"}}}}},
)
async def code_assist_method(method: str, request: Request, auth: Annotated[UserAPIKeyAuth, _RELAY_AUTH]) -> Response:
    """Relay a supported Google Code Assist method using the user's Google subscription."""
    try:
        selected_method: Final = _CodeAssistMethod(method)
    except ValueError:
        raise HTTPException(404, "Unknown Code Assist method.") from None
    return await _relay(request, f"/v1internal:{selected_method.value}", auth, method=selected_method)


@router.get("/v1internal/operations/{operation}")
async def code_assist_operation(
    operation: str, request: Request, auth: Annotated[UserAPIKeyAuth, _RELAY_AUTH]
) -> Response:
    if not operation or not operation.replace("-", "").replace("_", "").isalnum():
        raise HTTPException(404, "Unknown Code Assist operation.")
    return await _relay(request, f"/v1internal/operations/{operation}", auth)
