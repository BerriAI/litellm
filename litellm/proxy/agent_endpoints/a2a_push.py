"""A2A push notifications relayed through the proxy.

The agent never sees the client's webhook. It gets a config that points at
``POST /a2a/{agent_id}/push`` and whose token seals the client's URL, token and
credentials together with the key that registered them and the guardrails of the
registering call. The proxy opens that token on every notification, checks the key,
runs those guardrails over the body, and posts it to the client.
"""

import asyncio
import json
import secrets
from collections.abc import Awaitable, Callable, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal
from urllib.parse import urlparse

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.cost.shared.guardrail_cost import is_str_keyed_dict
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, loads_json_object
from litellm.litellm_core_utils.url_utils import SSRFError, validate_url
from litellm.proxy.common_utils.custom_openapi_spec import inline_request_body
from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_bearer_token, encrypt_bearer_token
from litellm.proxy.policy_engine.policy_resolver import PolicyResolver
from litellm.types.agents import LiteLLMSendMessageResponse
from litellm.types.proxy.policy_engine.pipeline_types import GuardrailPipeline

if TYPE_CHECKING:
    from a2a.compat.v0_3.types import PushNotificationConfig

    from litellm.proxy._types import UserAPIKeyAuth

NOTIFICATION_TOKEN_HEADER: Final = "X-A2A-Notification-Token"
_PUSH_TOKEN_PREFIX: Final = "litellm-a2a-push."
_RETRY_DELAYS_SECONDS: Final = (0.5, 1.0)

push_router: Final = APIRouter()


class PushContext(BaseModel):
    """What the registering call knew that delivery needs: the agent, the client's protocol version, and the
    guardrails and tags that call ran with."""

    model_config = ConfigDict(frozen=True)

    agent_id: str
    model: str
    served_version: Literal["0.3", "1.0"]
    guardrails: tuple[str | Mapping[str, object], ...] | None = None
    metadata_guardrails: tuple[str | Mapping[str, object], ...] | None = None
    pipelines: tuple[tuple[str, GuardrailPipeline], ...] = ()
    tags: tuple[str, ...] = ()


class _PushTarget(BaseModel):
    model_config = ConfigDict(frozen=True)

    context: PushContext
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
    try:
        if urlparse(url).scheme != "https":
            raise HTTPException(status_code=400, detail="Push notification URL must use HTTPS")
        validated: Final = validate_url(url)
    except (SSRFError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return validated


def _authorization(config: "PushNotificationConfig") -> str | None:
    auth: Final = config.authentication
    if auth is None or not auth.credentials or not auth.schemes:
        return None
    return f"{auth.schemes[0]} {auth.credentials}"


async def seal_push_config(
    config: "PushNotificationConfig", *, context: PushContext, key_hash: str | None, push_url: str | None
) -> "PushNotificationConfig":
    """The config the agent gets in place of the client's: it names the proxy's push route instead.

    ``push_url`` is None when ``PROXY_BASE_URL`` is unset, since a URL built from the request's Host
    header would let the caller pick where the agent posts.
    """
    if not key_hash:
        raise HTTPException(status_code=400, detail="Push notifications need a LiteLLM virtual key")
    _ = await asyncio.to_thread(validate_push_notification_url, config.url)
    if push_url is None:
        raise HTTPException(status_code=400, detail="Set PROXY_BASE_URL on the proxy to use A2A push notifications")
    target: Final = _PushTarget(
        context=context,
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


async def seal_task_push_config(
    params: object, seal: Callable[["PushNotificationConfig"], Awaitable["PushNotificationConfig"]]
) -> Mapping[str, object]:
    from a2a.compat.v0_3.types import TaskPushNotificationConfig

    try:
        config: Final[TaskPushNotificationConfig] = TaskPushNotificationConfig.model_validate(params)
    except ValidationError as e:
        raise HTTPException(status_code=400, detail=f"Invalid push notification config: {e}") from e
    sealed: Final = config.model_copy(update={"push_notification_config": await seal(config.push_notification_config)})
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


async def _with_owner_role(key: "UserAPIKeyAuth") -> "UserAPIKeyAuth":
    if key.user_role is not None or key.user_id is None:
        return key
    from litellm.proxy.auth.auth_checks import get_user_object, get_user_role
    from litellm.proxy.proxy_server import prisma_client, user_api_key_cache
    from litellm.types.proxy.auth.auth_checks import UserNotFoundError

    try:
        owner: Final = await get_user_object(
            user_id=key.user_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            user_id_upsert=False,
        )
    except UserNotFoundError:
        return key
    return key.model_copy(update={"user_role": get_user_role(user_obj=owner)})


async def _with_active_team_and_project(key: "UserAPIKeyAuth") -> "UserAPIKeyAuth":
    from litellm.proxy.auth.auth_checks import get_project_object, get_team_object
    from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

    team: Final = (
        await get_team_object(team_id=key.team_id, prisma_client=prisma_client, user_api_key_cache=user_api_key_cache)
        if key.team_id is not None
        else None
    )
    if team is not None and team.blocked:
        raise HTTPException(status_code=403, detail="The team that registered this push notification is blocked")
    project: Final = (
        await get_project_object(
            project_id=key.project_id, prisma_client=prisma_client, user_api_key_cache=user_api_key_cache
        )
        if key.project_id is not None
        else None
    )
    if project is not None and project.blocked:
        raise HTTPException(status_code=403, detail="The project that registered this push notification is blocked")
    if team is None:
        return key
    return key.model_copy(
        update={"team_metadata": as_str_mapping(team.model_dump(include={"metadata"}).get("metadata"))}
    )


async def _admitted_key(target: _PushTarget) -> "UserAPIKeyAuth":
    from litellm.proxy.agent_endpoints.auth.agent_permission_handler import AgentRequestHandler
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler

    reloaded: Final = await MCPRequestHandler._reload_admitted_key(target.key_hash)  # pyright: ignore[reportPrivateUsage]  # the authoritative key reload has no public seam
    admitted: Final = await _with_active_team_and_project(reloaded)
    key: Final = await _with_owner_role(admitted)
    if not await AgentRequestHandler.is_agent_allowed(agent_id=target.context.agent_id, user_api_key_auth=key):
        raise HTTPException(status_code=403, detail="The key that registered this push notification lost access")
    return key


def _guardrail_request(
    context: PushContext, key: "UserAPIKeyAuth"
) -> dict[str, object]:  # mutable-ok: guardrail hooks record their state on the request dict
    listed: Final = {"guardrails": list(context.guardrails)} if context.guardrails is not None else {}
    listed_in_metadata: Final = (
        {"guardrails": list(context.metadata_guardrails)} if context.metadata_guardrails is not None else {}
    )
    pipelines: Final = list(context.pipelines)
    return {
        "model": context.model,
        "agent_id": context.agent_id,
        "metadata": {
            "agent_id": context.agent_id,
            "tags": list(context.tags),
            "user_api_key_metadata": dict(as_str_mapping(key.metadata) or {}),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # UserAPIKeyAuth.metadata is a bare dict
            "user_api_key_team_metadata": dict(as_str_mapping(key.team_metadata) or {}),
            "_guardrail_pipelines": pipelines,
            "_pipeline_managed_guardrails": PolicyResolver.get_pipeline_managed_guardrails(pipelines),
            **listed_in_metadata,
        },
        **listed,
    }


async def _guarded_body(context: PushContext, key: "UserAPIKeyAuth", body: bytes) -> bytes:
    """The notification after the registering call's output guardrails, in the client's protocol version.

    Guardrails read A2A 0.3 shapes, so the body is checked as 0.3 and converted back afterwards.
    """
    from litellm.proxy.a2a.version_convert import normalize_stream_event
    from litellm.proxy.proxy_server import proxy_logging_obj

    event: Final = loads_json_object(body)
    if event is None:
        raise HTTPException(status_code=400, detail="Push notification body must be a JSON object")
    as_03: Final = normalize_stream_event({"jsonrpc": "2.0", "id": None, "result": dict(event)}, "0.3", request_id=None)
    guarded: Final = await proxy_logging_obj.post_call_success_hook(
        data=_guardrail_request(context, key),
        response=LiteLLMSendMessageResponse.from_dict(as_03),
        user_api_key_dict=key.model_copy(update={"request_route": f"/a2a/{context.agent_id}"}),
    )
    result: Final = (
        guarded.result
        if isinstance(guarded, LiteLLMSendMessageResponse)
        else (as_str_mapping(guarded) or {}).get("result")
    )
    if not is_str_keyed_dict(result):
        raise HTTPException(status_code=400, detail="Invalid A2A notification after guardrails")
    served: Final = normalize_stream_event({"result": result}, context.served_version, request_id=None)
    return json.dumps(served.get("result")).encode()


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
        async with client.stream(
            "POST", url, content=body, headers=headers, follow_redirects=False, timeout=30.0
        ) as response:
            return response.status_code
    except httpx.HTTPError as e:
        verbose_proxy_logger.warning("A2A push: client webhook unreachable: %s", e)
        return None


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
    if target is None or target.context.agent_id != agent_id:
        raise HTTPException(status_code=401, detail="Invalid push notification token")
    key: Final = await _admitted_key(target)
    body: Final = await _guarded_body(target.context, key, await request.body())
    status: Final = await _deliver(lambda: _post_to_client(target, body), _RETRY_DELAYS_SECONDS)
    delivered: Final = status is not None and 200 <= status < 300
    verbose_proxy_logger.info(
        "A2A push: agent %s -> client webhook %s, status %s", agent_id, urlparse(target.url).hostname, status
    )
    return JSONResponse(
        _PushDelivery(delivered=delivered).model_dump(mode="json"), status_code=200 if delivered else 502
    )
