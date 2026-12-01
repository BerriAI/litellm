from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable, Mapping
from typing import TYPE_CHECKING, Final, TypeVar

from mcp.types import CallToolResult, InputRequiredResult

import litellm
from litellm._internal_context import service_target
from litellm.caching.base_cache import BaseCache
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.caching.redis_cache import RedisCache
from litellm.proxy.mcp_server.catalog import (
    _configuration_identity,  # pyright: ignore[reportPrivateUsage]  # shared MCP config identity
)
from litellm.proxy.mcp_server.tool_fallbacks import virtual_tool_call
from litellm.types.mcp import MCPAuth

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

_Result = TypeVar("_Result", bound=CallToolResult | InputRequiredResult)
_LOCAL_CACHE: Final = InMemoryCache()
_CACHE_TARGET: Final = "mcp_tool_response"


def _backend() -> BaseCache:
    from litellm.proxy.proxy_server import redis_usage_cache

    configured: Final = litellm.cache.cache if litellm.cache is not None else None
    if isinstance(configured, RedisCache):
        return configured
    if redis_usage_cache is not None:
        return redis_usage_cache
    return configured if isinstance(configured, InMemoryCache) else _LOCAL_CACHE


def cache_enabled(server: MCPServer, tool: str) -> bool:
    config: Final = server.tool_response_cache
    return (
        config is not None
        and not server.allow_sampling
        and not server.allow_elicitation
        and (config.tools is None or tool in config.tools)
    )


def _key(
    server: MCPServer,
    tool: str,
    arguments: Mapping[str, object],
    auth: UserAPIKeyAuth | None,
    credential: object,
    caller_specific: bool,
) -> str | None:
    private: Final = (
        caller_specific
        or server.is_byok
        or server.is_client_forwarded_token
        or server.auth_type in (MCPAuth.oauth2_token_exchange, MCPAuth.oauth2_id_jag)
        or (server.auth_type == MCPAuth.oauth2 and not server.has_client_credentials)
    )
    identity: Final = None if not private or auth is None else (auth.user_id or auth.api_key, auth.team_id, auth.org_id)
    if private and (identity is None or identity[0] is None):
        return None
    virtual: Final = virtual_tool_call.get()
    group: Final = (
        virtual
        if virtual is not None and virtual.server_id == server.server_id and virtual.candidate.tool == tool
        else None
    )
    if group is not None and group.candidate.map_arguments(group.arguments) != arguments:
        return None
    try:
        material: Final = json.dumps(
            (server.server_id, _configuration_identity(server), tool, arguments, identity, credential)
            if group is None
            else (
                server.server_id,
                (_configuration_identity(server), group.candidate.model_dump(mode="json")),
                group.name,
                group.arguments,
                identity,
                credential,
            ),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError):
        return None
    return "mcp:tool-response:v1:" + hashlib.sha256(material.encode()).hexdigest()


async def cached_tool_response(
    call: Callable[[], Awaitable[_Result]],
    *,
    server: MCPServer,
    tool: str,
    arguments: Mapping[str, object],
    auth: UserAPIKeyAuth | None,
    credential: object,
    caller_specific: bool,
    logging: Logging | None,
    bypass: bool = False,
) -> CallToolResult | _Result:
    config: Final = server.tool_response_cache
    if bypass or config is None or not cache_enabled(server, tool):
        return await call()
    key: Final = _key(server, tool, arguments, auth, credential, caller_specific)
    if key is None:
        return await call()

    try:
        backend: Final = _backend()
        with service_target(_CACHE_TARGET):
            entry: Final = await backend.async_get_cache(key)  # pyright: ignore[reportUnknownMemberType]  # legacy cache interface
        hit: Final = None if entry is None else CallToolResult.model_validate(entry)
    except Exception:  # noqa: BLE001  # cache failures and stale payloads must not prevent tool execution
        return await call()
    if hit is not None and not hit.is_error:
        if logging is not None:
            details: Final = logging.model_call_details
            details["cache_hit"] = True
        return hit

    result: Final = await call()
    if isinstance(result, CallToolResult) and not result.is_error:
        try:
            with service_target(_CACHE_TARGET):
                await backend.async_set_cache(  # pyright: ignore[reportUnknownMemberType]  # legacy cache interface
                    key, result.model_dump(mode="json", by_alias=True), ttl=config.ttl
                )
        except Exception:  # noqa: BLE001  # backend failure cannot turn an executed tool into a retry
            return result
    return result
