"""A2A push notifications relayed through the proxy.

The agent never sees the client's webhook. It gets a config that points at
``POST /a2a/{agent_id}/push`` and whose token seals the client's URL, token and
credentials together with the key that registered them. The proxy opens that
token on every notification, checks the key, and posts the body to the client.
"""

import asyncio
import secrets
from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime, timezone
from types import MappingProxyType
from typing import TYPE_CHECKING, Final
from urllib.parse import urlparse

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.litellm_core_utils.url_utils import SSRFError, validate_url
from litellm.proxy.common_utils.custom_openapi_spec import inline_request_body
from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_bearer_token, encrypt_bearer_token

if TYPE_CHECKING:
    from a2a.compat.v0_3.types import PushNotificationConfig

    from litellm.proxy._types import UserAPIKeyAuth

NOTIFICATION_TOKEN_HEADER: Final = "X-A2A-Notification-Token"
_PUSH_TOKEN_PREFIX: Final = "litellm-a2a-push."
_RETRY_DELAYS_SECONDS: Final = (0.5, 1.0)

push_router: Final = APIRouter()


class _PushTarget(BaseModel):
    model_config = ConfigDict(frozen=True)

    agent_id: str
    key_hash: str
    url: str
    token: str | None = None
    authorization: str | None = None


class _PushNotification(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)


class _PushDelivery(BaseModel):
    model_config = ConfigDict(frozen=True)

    delivered: bool


_PUSH_NOTIFICATION_BODY: Final = inline_request_body(
    _PushNotification,
    {"id": "task-1", "contextId": "ctx-1", "kind": "task", "status": {"state": "completed"}},
)


def validate_push_notification_url(url: str) -> tuple[str, str]:
    """The URL to connect to and its Host header, or a 400 when the URL is not a public HTTPS endpoint."""
    if urlparse(url).scheme != "https":
        raise HTTPException(status_code=400, detail="Push notification URL must use HTTPS")
    try:
        return validate_url(url)
    except (SSRFError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


def _authorization(config: "PushNotificationConfig") -> str | None:
    auth: Final = config.authentication
    if auth is None or not auth.credentials or not auth.schemes:
        return None
    return f"{auth.schemes[0]} {auth.credentials}"


def seal_push_config(
    config: "PushNotificationConfig", *, agent_id: str, key_hash: str | None, push_url: str
) -> "PushNotificationConfig":
    """The config the agent gets in place of the client's: it names the proxy's push route instead."""
    if not key_hash:
        raise HTTPException(status_code=400, detail="Push notifications need a LiteLLM virtual key")
    _ = validate_push_notification_url(config.url)
    target: Final = _PushTarget(
        agent_id=agent_id,
        key_hash=key_hash,
        url=config.url,
        token=config.token,
        authorization=_authorization(config),
    )
    return config.model_copy(
        update={
            "url": push_url,
            "token": encrypt_bearer_token(target.model_dump_json(exclude_none=True), prefix=_PUSH_TOKEN_PREFIX),
            "authentication": None,
        }
    )


def seal_task_push_config(
    params: object, seal: Callable[["PushNotificationConfig"], "PushNotificationConfig"]
) -> Mapping[str, object]:
    from a2a.compat.v0_3.types import TaskPushNotificationConfig

    try:
        config: Final[TaskPushNotificationConfig] = TaskPushNotificationConfig.model_validate(params)
    except ValidationError as e:
        raise HTTPException(status_code=400, detail=f"Invalid push notification config: {e}") from e
    sealed: Final = config.model_copy(update={"push_notification_config": seal(config.push_notification_config)})
    return sealed.model_dump(mode="json", exclude_none=True)


def _open(token: str) -> _PushTarget | None:
    payload: Final = decrypt_bearer_token(token, prefix=_PUSH_TOKEN_PREFIX)
    if payload is None:
        return None
    try:
        return _PushTarget.model_validate_json(payload)
    except ValidationError:
        return None


def _restore(value: object, key_hash: str | None) -> object:
    listed: Final = as_object_list(value)
    if listed is not None:
        return [_restore(item, key_hash) for item in listed]
    mapping: Final = as_str_mapping(value)
    if mapping is None:
        return value
    restored: Final = {key: _restore(item, key_hash) for key, item in mapping.items()}
    token: Final = restored.get("token")
    target: Final = _open(token) if isinstance(token, str) else None
    if target is None:
        return restored
    without_token: Final = {key: item for key, item in restored.items() if key != "token"}
    if key_hash is None or not secrets.compare_digest(target.key_hash, key_hash):
        return without_token
    client_token: Final = {"token": target.token} if target.token is not None else {}
    return {**without_token, "url": target.url, **client_token}


def restore_client_push_configs(response: Mapping[str, object], key_hash: str | None) -> Mapping[str, object]:
    """Show the caller its own webhook in place of the proxy's, and hide other keys' push tokens."""
    return MappingProxyType({key: _restore(value, key_hash) for key, value in response.items()})


def _expired(expires: datetime | str | None) -> bool:
    if expires is None:
        return False
    moment: Final = expires if isinstance(expires, datetime) else datetime.fromisoformat(expires)
    aware: Final = moment if moment.tzinfo is not None else moment.replace(tzinfo=timezone.utc)
    return aware < datetime.now(timezone.utc)


async def _registered_key(key_hash: str) -> "UserAPIKeyAuth | None":
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.auth.auth_checks import get_key_object
    from litellm.proxy.proxy_server import master_key, prisma_client, user_api_key_cache
    from litellm.proxy.utils import hash_token

    if isinstance(master_key, str) and secrets.compare_digest(key_hash, hash_token(master_key)):
        return UserAPIKeyAuth(api_key=key_hash, user_role=LitellmUserRoles.PROXY_ADMIN)
    try:
        key: Final = await get_key_object(
            hashed_token=key_hash, prisma_client=prisma_client, user_api_key_cache=user_api_key_cache
        )
    except Exception:  # noqa: BLE001  # get_key_object raises a bare Exception for a missing DB and ProxyException for a deleted key
        verbose_proxy_logger.debug("A2A push: the registering key could not be loaded", exc_info=True)
        return None
    if key.blocked or key.team_blocked or _expired(key.expires):
        return None
    return key


async def _key_may_use_agent(target: _PushTarget) -> bool:
    from litellm.proxy.agent_endpoints.auth.agent_permission_handler import AgentRequestHandler

    key: Final = await _registered_key(target.key_hash)
    return key is not None and await AgentRequestHandler.is_agent_allowed(
        agent_id=target.agent_id, user_api_key_auth=key
    )


async def _post_to_client(target: _PushTarget, body: bytes) -> int | None:
    from litellm.llms.custom_httpx.http_handler import (
        get_async_httpx_client,  # pyright: ignore[reportUnknownVariableType]  # its params arg is a bare dict in http_handler
    )
    from litellm.types.llms.custom_http import httpxSpecialProvider

    try:
        url, host = await asyncio.to_thread(validate_push_notification_url, target.url)
    except HTTPException as e:
        verbose_proxy_logger.warning("A2A push: client webhook refused: %s", e.detail)
        return None
    headers: Final = {
        "Content-Type": "application/json",
        "Host": host,
        **({NOTIFICATION_TOKEN_HEADER: target.token} if target.token else {}),
        **({"Authorization": target.authorization} if target.authorization else {}),
    }
    client: Final = get_async_httpx_client(llm_provider=httpxSpecialProvider.A2A).client
    try:
        response: Final = await client.post(url, content=body, headers=headers, follow_redirects=False, timeout=30.0)
    except httpx.HTTPError as e:
        verbose_proxy_logger.warning("A2A push: client webhook unreachable: %s", e)
        return None
    return response.status_code


async def _deliver(post: Callable[[], Awaitable[int | None]], delays: tuple[float, ...]) -> int | None:
    status: Final = await post()
    if (status is not None and status < 500) or not delays:
        return status
    await asyncio.sleep(delays[0])
    return await _deliver(post, delays[1:])


@push_router.post(
    "/a2a/{agent_id}/push",
    tags=["[beta] A2A Agents"],
    openapi_extra={"requestBody": _PUSH_NOTIFICATION_BODY},
    responses={200: {"model": _PushDelivery}, 502: {"model": _PushDelivery}},
)
async def relay_push_notification(agent_id: str, request: Request) -> JSONResponse:
    """Receive a push notification from an agent and post it to the webhook the client registered.

    The agent authenticates with the ``X-A2A-Notification-Token`` the proxy gave it, not a virtual key.
    """
    target: Final = _open(request.headers.get(NOTIFICATION_TOKEN_HEADER, ""))
    if target is None or target.agent_id != agent_id:
        raise HTTPException(status_code=401, detail="Invalid push notification token")
    if not await _key_may_use_agent(target):
        raise HTTPException(status_code=403, detail="The key that registered this push notification lost access")
    body: Final = await request.body()
    status: Final = await _deliver(lambda: _post_to_client(target, body), _RETRY_DELAYS_SECONDS)
    delivered: Final = status is not None and 200 <= status < 300
    verbose_proxy_logger.info(
        "A2A push: agent %s -> client webhook %s, status %s", agent_id, urlparse(target.url).netloc, status
    )
    return JSONResponse(
        _PushDelivery(delivered=delivered).model_dump(mode="json"), status_code=200 if delivered else 502
    )
