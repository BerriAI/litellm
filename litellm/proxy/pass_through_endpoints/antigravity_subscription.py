import hashlib
from collections.abc import AsyncIterator, Mapping
from datetime import datetime, timezone
from typing import Final
from uuid import uuid4

import httpx
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, TypeAdapter, ValidationError

from litellm.caching.in_memory_cache import InMemoryCache
from litellm.cost_calculator import cost_per_token
from litellm.exceptions import ModelNotMappedError
from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
from litellm.types.utils import PromptTokensDetailsWrapper, Usage

router: Final = APIRouter(prefix="/antigravity/code-assist")
_UPSTREAM: Final = "https://cloudcode-pa.googleapis.com"
_DAILY_UPSTREAM: Final = "https://daily-cloudcode-pa.googleapis.com"
_TOKENINFO: Final = "https://oauth2.googleapis.com/tokeninfo"
ANTIGRAVITY_SUBSCRIPTION_CALL_TYPE: Final = "antigravity_subscription_list_price_estimate"
_TTL: Final = 30
_CACHE: Final = InMemoryCache(default_ttl=_TTL)
_OBJECT: Final = TypeAdapter(dict[str, object])
_CLIENT_IDS: Final = TypeAdapter(tuple[str, ...])
_INFERENCE: Final = frozenset({"generateContent", "streamGenerateContent"})
_METHODS: Final = _INFERENCE | frozenset(
    {
        "countTokens",
        "fetchAdminControls",
        "fetchAvailableModels",
        "fetchUserInfo",
        "loadCodeAssist",
        "onboardUser",
        "listExperiments",
        "retrieveUserQuota",
        "retrieveUserQuotaSummary",
        "listModelConfigs",
    }
)
_SPEND_LOGGER: Final = ProxyDBLogger()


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

    use_daily = general_settings_view().get("antigravity_subscription_use_daily_upstream") is True
    return _DAILY_UPSTREAM if use_daily else _UPSTREAM


@router.get("/status")
async def status() -> Response:
    if not _settings():
        raise HTTPException(404, "Antigravity subscription routing is disabled.")
    return Response(status_code=204)


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(trust_env=False, follow_redirects=False, timeout=httpx.Timeout(120, connect=5))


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
        async with _client() as client:
            reply: Final = await client.post(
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
            where={"user_email": {"equals": email, "mode": "insensitive"}}, take=2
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


async def _record_usage(user_id: str, model: str, usage: Usage | None, started: datetime, upstream_url: str) -> None:
    if usage is None or not model:
        return
    try:
        input_cost, output_cost = cost_per_token(model=model, custom_llm_provider="gemini", usage_object=usage)
    except (ValueError, KeyError, ModelNotMappedError):
        input_cost, output_cost = 0.0, 0.0
    await _SPEND_LOGGER.async_log_success_event(
        {
            "call_type": ANTIGRAVITY_SUBSCRIPTION_CALL_TYPE,
            "litellm_call_id": str(uuid4()),
            "model": model,
            "response_cost": input_cost + output_cost,
            "custom_llm_provider": "gemini",
            "litellm_params": {"api_base": upstream_url, "metadata": {"user_api_key_user_id": user_id}},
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
    client: httpx.AsyncClient,
    reply: httpx.Response,
    user_id: str,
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
    except httpx.HTTPError:
        return
    finally:
        await reply.aclose()
        await client.aclose()
        await _record_usage(user_id, model, meter.last, started, upstream_url)


async def _relay(request: Request, path: str, *, inference: bool = False) -> Response:
    client_ids: Final = _settings()
    if not client_ids:
        raise HTTPException(404, "Antigravity subscription routing is disabled.")
    started: Final = datetime.now(timezone.utc)
    authorization: Final = request.headers.get("Authorization", "")
    user_id: Final = await _registered_user(await _google_email(authorization, client_ids))
    body: Final = await request.body()
    requested_model: Final = _fields(body).get("model") if inference else None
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
            content=body,
        )
        reply: Final = await client.send(upstream, stream=True)
    except httpx.HTTPError:
        await client.aclose()
        raise HTTPException(502, "Code Assist is unavailable.") from None
    content_type: Final = dict(reply.headers.items()).get("content-type", "application/json")
    if reply.is_success and content_type.startswith("text/event-stream"):
        return StreamingResponse(_stream(client, reply, user_id, model, started, upstream_url), media_type=content_type)
    try:
        if not reply.is_success:
            return Response(status_code=reply.status_code if reply.is_error else 502)
        content: Final = await reply.aread()
    except httpx.HTTPError:
        raise HTTPException(502, "Code Assist is unavailable.") from None
    finally:
        await reply.aclose()
        await client.aclose()
    if inference:
        await _record_usage(user_id, model, _usage(content), started, upstream_url)
    return Response(content, status_code=reply.status_code, media_type=content_type)


@router.post("/v1internal:{method}")
async def code_assist_method(method: str, request: Request) -> Response:
    if method not in _METHODS:
        raise HTTPException(404, "Unknown Code Assist method.")
    return await _relay(request, f"/v1internal:{method}", inference=method in _INFERENCE)


@router.get("/v1internal/operations/{operation}")
async def code_assist_operation(operation: str, request: Request) -> Response:
    if not operation or not operation.replace("-", "").replace("_", "").isalnum():
        raise HTTPException(404, "Unknown Code Assist operation.")
    return await _relay(request, f"/v1internal/operations/{operation}")
