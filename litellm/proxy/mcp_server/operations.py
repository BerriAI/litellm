"""Shared MCP operation policy and dispatch."""

import asyncio
import time
import traceback
import types
import uuid
from collections.abc import Awaitable, Callable, Generator, Iterable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import datetime
from functools import partial, reduce
from types import EllipsisType
from typing import TYPE_CHECKING, Final, NoReturn, Protocol, TypeAlias, overload
from urllib.parse import urlsplit

import anyio
from fastapi import HTTPException
from mcp import MCPError, ReadResourceResult, Resource
from mcp.types import (
    METHOD_NOT_FOUND,
    CallToolRequest,
    CallToolRequestParams,
    CallToolResult,
    DiscoverRequest,
    DiscoverResult,
    GetPromptRequest,
    GetPromptRequestParams,
    GetPromptResult,
    InputRequiredResult,
    InputResponses,
    ListPromptsRequest,
    ListPromptsResult,
    ListResourcesRequest,
    ListResourcesResult,
    ListResourceTemplatesRequest,
    ListResourceTemplatesResult,
    ListToolsRequest,
    ListToolsResult,
    PaginatedRequestParams,
    Prompt,
    PromptsCapability,
    ReadResourceRequest,
    ReadResourceRequestParams,
    ResourcesCapability,
    ResourceTemplate,
    ServerCapabilities,
    TextContent,
    ToolsCapability,
)
from mcp.types import Tool as MCPTool
from pydantic import AnyUrl, BaseModel, ConfigDict, Field, JsonValue, SecretStr, TypeAdapter
from typing_extensions import ReadOnly, TypedDict, Unpack, assert_never

from litellm._logging import verbose_logger
from litellm.constants import (
    MAXIMUM_TRACEBACK_LINES_TO_LOG,
    MCP_SPEND_LOG_MODEL_PREFIX,
    MCP_TOOL_LISTING_TIMEOUT,
    UNSAFE_PROXY_RESPONSE_HEADERS,
)
from litellm.integrations.custom_guardrail import MCP_SERVER_GUARDRAILS_KEY, guardrail_log_entries
from litellm.integrations.lens.policy import LENS_LOGGING_POLICY_PARAM, lens_policy_for_auth
from litellm.litellm_core_utils.core_helpers import as_str_mapping, get_metadata_variable_name_from_kwargs
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.provider_affinity import sent_session_kwargs
from litellm.litellm_core_utils.redact_messages import mcp_tool_log_settings, redacted_mcp_tool_error
from litellm.proxy._types import (
    UserAPIKeyAuth,
)
from litellm.proxy.common_utils.cache_invalidation_pubsub import (
    publish_cache_invalidation,
)
from litellm.proxy.common_utils.openai_error_payload import sendable_headers
from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError
from litellm.proxy.guardrails.guardrail_hooks.mcp_jwt_signer.mcp_jwt_signer import signing_listings_as_tool_call
from litellm.proxy.litellm_pre_call_utils import (
    LiteLLMProxyRequestSetup,
    get_chain_id_from_headers,
)
from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import (
    MCPRequestHandler,
    shares_entitlement_reads,
)
from litellm.proxy.mcp_server.auth_profile_selection import (
    ProfileUnavailable,
    UnusableProfile,
    raise_unusable_profile,
    resolve_effective_servers,
    resolve_usable_server,
    unusable_profile_status,
    verify_profile_token,
)
from litellm.proxy.mcp_server.byok_credential_cache import (
    byok_credential_cache,
    byok_credential_cache_key,
    cache_byok_credential,
    get_cached_byok_credential,
)
from litellm.proxy.mcp_server.capabilities import (
    build_discovery,
    configured_versions,
    disabled_capabilities,
    enabled_gateway_operations,
)
from litellm.proxy.mcp_server.catalog import catalog_operation, global_manager
from litellm.proxy.mcp_server.contracts import (
    AuthorizedToolCall,
    OperationContext,
    ProgressCallback,
    ToolCallLoggingData,
)
from litellm.proxy.mcp_server.db import OAuthCredentialPayload
from litellm.proxy.mcp_server.exceptions import (
    MCPToolResultError,
    MCPUpstreamAuthError,
)
from litellm.proxy.mcp_server.faults.list_outcomes import (
    AggregateToolListing,
    ServerListFault,
    ServerListOk,
    ServerOutcome,
    classify_list_exception,
    outcome_wire_value,
)
from litellm.proxy.mcp_server.interactions import (
    BoundInputRequiredResult,
    ContinuationState,
    InteractionOperation,
    open_continuation,
    seal_continuation,
    target_digest,
)
from litellm.proxy.mcp_server.legacy_callbacks import get_scope_response
from litellm.proxy.mcp_server.mcp_debug import MCPCallbackResponseHeaders, active_callback_response_headers
from litellm.proxy.mcp_server.mcp_server_manager import (  # noqa: F401  # legacy module exports
    MCPServerManager,
    ResourceListingFailed,
    _caller_authorization_fans_out,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    _client_forwarded_authorization_headers,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    _resolve_openapi_tool_auth,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    _should_strip_caller_authorization,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    caller_authorization_fans_out,
    client_forwarded_authorization_headers,
    global_mcp_server_manager,
    listed_tools_caller_for,
    resolve_openapi_tool_auth,
    should_strip_caller_authorization,
)
from litellm.proxy.mcp_server.oauth_utils import (  # noqa: F401  # legacy module exports
    _redact_mcp_resource_url,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    get_byok_www_authenticate,
    redact_mcp_resource_url,
)
from litellm.proxy.mcp_server.openapi_to_mcp_generator import (  # noqa: F401  # legacy module exports
    _request_auth_header,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    _request_extra_headers,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    _request_resolved_auth_headers,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    request_auth_header,
    request_extra_headers,
    request_resolved_auth_headers,
)
from litellm.proxy.mcp_server.result_conversion import (
    WireCompat,
    complete_call_tool_result,
    handler_outcome,
    is_url_elicitation_required,
    to_call_tool_result,
    url_elicitation_as_error_result,
)
from litellm.proxy.mcp_server.stdio_gate import is_mcp_stdio_blocked
from litellm.proxy.mcp_server.tool_catalog_guard import record_mcp_guardrail_evaluations
from litellm.proxy.mcp_server.tool_registry import (
    global_mcp_tool_registry,
)
from litellm.proxy.mcp_server.utils import (
    MCP_TOOL_PREFIX_SEPARATOR,
    MCPMissingUserEnvVarsError,
    add_server_prefix_to_name,
    build_synthetic_mcp_request,
    extract_mcp_tool_result_error_message,
    get_server_prefix,
    is_tool_name_prefixed,
    iter_known_server_prefixes,
    logging_safe_mcp_headers,
    match_known_tool_name,
    normalize_server_name,
    split_server_prefix_from_name,
    strip_known_server_prefix,
)
from litellm.proxy.mcp_server.utils import (
    server_answers_to as _server_answers_to,
)
from litellm.types.mcp import (
    DEFAULT_CREDENTIAL_HEADER,
    MCP_LEGACY_VERSIONS,
    MCPAuth,
    MCPTransport,
    without_header,
)
from litellm.types.mcp_server.mcp_server_manager import MCPInfo, MCPServer
from litellm.types.utils import CallTypes, StandardLoggingMCPToolCall
from litellm.utils import Rules, client, function_setup

if TYPE_CHECKING:
    from litellm.proxy.utils import ProxyLogging

__all__ = (
    "_MCP_CREDENTIAL_REQUEST_FIELDS",
    "ListMCPToolsRestAPIResponseObject",
    "MCPInfo",
    "MCPServer",
    "_McpDeniedDetail",
    "_aggregate_server_key",
    "_build_virtual_call_logging_obj",
    "_check_byok_credential",
    "_client_has_passthrough_authorization",
    "_client_has_per_server_auth_header",
    "_dispatch_virtual_mcp_tool",
    "_fire_mcp_tool_call_logging",
    "_get_allowed_mcp_servers",
    "_get_allowed_mcp_servers_from_mcp_server_names",
    "_get_byok_credential",
    "_get_prompts_from_mcp_servers",
    "_get_resource_templates_from_mcp_servers",
    "_get_resources_from_mcp_servers",
    "_get_standard_logging_mcp_tool_call",
    "_get_tools_from_mcp_servers",
    "_get_user_oauth_extra_headers_from_db",
    "_handle_local_mcp_tool",
    "_handle_managed_mcp_tool",
    "_http_detail_message",
    "_invalidate_byok_cred_cache",
    "_list_mcp_prompts",
    "_list_mcp_resource_templates",
    "_list_mcp_resources",
    "_list_mcp_tools",
    "_list_tools_before_first_call",
    "_mcp_session_id_from_headers",
    "_merge_gateway_initialize_instructions",
    "_prefetch_oauth_creds_for_user",
    "_prepare_mcp_server_headers",
    "_raise_if_initialize_grants_no_mcp_servers",
    "_resolve_display_name_to_original",
    "_run_post_mcp_call_guardrails",
    "_server_answers_to",
    "_tool_name_matches",
    "apply_display_name_overrides",
    "call_mcp_tool",
    "execute_mcp_tool",
    "filter_tools_by_allowed_tools",
    "filter_tools_by_key_team_permissions",
    "fire_mcp_tool_call_failure_logging",
    "mcp_get_prompt",
    "mcp_read_resource",
    "raise_denied_scoped_mcp_access",
    "raise_generic_mcp_access_denial",
)


async def _invalidate_byok_cred_cache(user_id: str, server_id: str) -> None:
    """Drop a stored-or-deleted BYOK credential from this worker's cache and from every peer worker's."""
    cache_key: Final = byok_credential_cache_key(user_id, server_id)
    byok_credential_cache.delete_cache(cache_key)
    await publish_cache_invalidation(cache_key=cache_key)


def _mcp_session_id_from_headers(
    raw_headers: dict[str, str] | None,
) -> str | None:
    """The ``mcp-session-id`` of a stateful MCP session, read case-insensitively
    from the request headers. ``None`` for stateless calls (no such header)."""
    if not raw_headers:
        return None
    for key, value in raw_headers.items():
        if isinstance(key, str) and key.lower() == "mcp-session-id":
            return value or None
    return None


class ListMCPToolsRestAPIResponseObject(MCPTool):
    """
    Object returned by the /tools/list REST API route.
    """

    mcp_info: MCPInfo | None = Field(default=None, alias="mcp_info")
    model_config = ConfigDict(arbitrary_types_allowed=True)


class ServerToolsResponse(BaseModel, frozen=True):
    tools: Sequence[ListMCPToolsRestAPIResponseObject]


@dataclass(frozen=True, slots=True)
class _MCPServerRateLimitAdmission:
    admitted_servers: tuple[MCPServer, ...]
    rejected_servers: tuple[tuple[MCPServer, ProxyRateLimitError], ...]


@dataclass(frozen=True, slots=True)
class _ResourceOwnerRateLimited:
    error: ProxyRateLimitError


@dataclass(frozen=True, slots=True)
class _ResourceOwnerMissing:
    pass


@dataclass(frozen=True, slots=True)
class _ResourceOwnerAmbiguous:
    server_names: tuple[str, ...]


_ResourceOwnerFailure: TypeAlias = (
    _ResourceOwnerRateLimited | ResourceListingFailed | _ResourceOwnerMissing | _ResourceOwnerAmbiguous
)


def _resource_uri_without_query(uri: str) -> tuple[str, str, str, str] | None:
    try:
        parts: Final = urlsplit(uri)
    except ValueError:
        return None
    if not parts.scheme:
        return None
    return parts.scheme, parts.netloc, parts.path, parts.fragment


def _resolve_resource_path_owner(
    listings: Sequence[tuple[MCPServer, tuple[Resource, ...]]], requested_uri: str
) -> MCPServer | _ResourceOwnerAmbiguous | None:
    if not any(server.resource_uri_match == "path_only" for server, _ in listings):
        return None
    requested: Final = _resource_uri_without_query(requested_uri)
    if requested is None:
        return None
    owners: Final = tuple(
        server
        for server, listing in listings
        if any(_resource_uri_without_query(str(resource.uri)) == requested for resource in listing)
    )
    if len(owners) == 1:
        return owners[0] if owners[0].resource_uri_match == "path_only" else None
    if any(owner.resource_uri_match == "path_only" for owner in owners):
        return _ResourceOwnerAmbiguous(server_names=tuple(owner.name for owner in owners))
    return None


def _withhold_fanned_out_caller_authorization(
    server: MCPServer, extra_headers: dict[str, str] | None, scope_servers: Sequence[MCPServer]
) -> dict[str, str] | None:
    """Drop the caller's request-wide Authorization from a gateway-selected read when another server in
    scope also consumes it. ``_prepare_mcp_server_headers`` already withholds it from client-forwarded
    servers, but legacy oauth2 delegates and OAuth pass-through servers still carry it, and an aggregate
    read must not replay one caller token to servers the gateway picked."""
    if extra_headers and caller_authorization_fans_out(server, scope_servers):
        return without_header(extra_headers, DEFAULT_CREDENTIAL_HEADER)
    return extra_headers


def _raise_resource_owner_failure(failure: _ResourceOwnerFailure, url: AnyUrl | str) -> NoReturn:
    match failure:
        case _ResourceOwnerRateLimited(error=error):
            raise error
        case ResourceListingFailed(server_name=server_name):
            raise HTTPException(
                status_code=502,
                detail=f"Unable to list resources from MCP server '{server_name}'; resource owner is unknown.",
            )
        case _ResourceOwnerMissing():
            raise HTTPException(status_code=404, detail=f"Resource '{url}' not found on any allowed MCP server.")
        case _ResourceOwnerAmbiguous(server_names=server_names):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Resource URI '{url}' is ambiguous across MCP servers: {', '.join(server_names)}. "
                    "Use /{server_name}/mcp or x-mcp-servers to select one server."
                ),
            )
        case _:
            assert_never(failure)


_mcp_server_admission_memo: Final[ContextVar[dict[str, asyncio.Task[ProxyRateLimitError | None]] | None]] = ContextVar(
    "mcp_server_admission_memo", default=None
)


_mcp_listing_credential_scope: Final[ContextVar[tuple[MCPServer, ...]]] = ContextVar(
    "mcp_listing_credential_scope", default=()
)


@contextmanager
def shared_mcp_listing(servers: Sequence[MCPServer]) -> Generator[None]:
    """Treat every listing made inside the block as one discovery over ``servers``: each server's rate
    limit is charged once, and the caller's request-wide Authorization is withheld as if all of them
    were listed together."""
    credential_scope: Final = _mcp_listing_credential_scope.set((*_mcp_listing_credential_scope.get(), *servers))
    admission: Final = _mcp_server_admission_memo.set({}) if _mcp_server_admission_memo.get() is None else None
    try:
        yield
    finally:
        if admission is not None:
            _mcp_server_admission_memo.reset(admission)
        _mcp_listing_credential_scope.reset(credential_scope)


async def _enforce_mcp_server_rate_limit(
    user_api_key_auth: UserAPIKeyAuth | None,
    server: MCPServer,
) -> None:
    from litellm.proxy.proxy_server import proxy_logging_obj

    if proxy_logging_obj is not None:
        await proxy_logging_obj.enforce_mcp_server_rate_limits(user_api_key_auth, server)


async def _admit_mcp_servers(
    servers: Sequence[MCPServer],
    user_api_key_auth: UserAPIKeyAuth | None,
) -> _MCPServerRateLimitAdmission:
    memo: Final = _mcp_server_admission_memo.get()

    async def _server_rate_limit_error(server: MCPServer) -> ProxyRateLimitError | None:
        try:
            await _enforce_mcp_server_rate_limit(user_api_key_auth, server)
        except ProxyRateLimitError as error:
            return error
        return None

    async def _admit_server(server: MCPServer) -> tuple[MCPServer, ProxyRateLimitError | None]:
        if memo is None:
            return server, await _server_rate_limit_error(server)
        admission_task: Final = memo.get(server.server_id)
        if admission_task is not None:
            return server, await admission_task
        created_task: Final = asyncio.create_task(_server_rate_limit_error(server))
        memo[server.server_id] = created_task
        return server, await created_task

    results: Final = await asyncio.gather(*(_admit_server(server) for server in servers))
    return _MCPServerRateLimitAdmission(
        admitted_servers=tuple(server for server, error in results if error is None),
        rejected_servers=tuple((server, error) for server, error in results if error is not None),
    )


async def _mcp_server_rate_limit_rejection(
    server: MCPServer,
    user_api_key_auth: UserAPIKeyAuth | None,
) -> ProxyRateLimitError | None:
    admission: Final = await _admit_mcp_servers((server,), user_api_key_auth)
    return admission.rejected_servers[0][1] if admission.rejected_servers else None


def _alert_if_tool_call_hangs(name: str, user_api_key_auth: UserAPIKeyAuth | None) -> AbstractAsyncContextManager[None]:
    from litellm.proxy.proxy_server import proxy_logging_obj

    return proxy_logging_obj.alert_if_tool_call_hangs(f"{MCP_SPEND_LOG_MODEL_PREFIX}{name}", user_api_key_auth)


async def _build_virtual_call_logging_obj(
    name: str,
    arguments: dict[str, object],
    user_api_key_auth: UserAPIKeyAuth,
    logging_auth: UserAPIKeyAuth | None = None,
    raw_headers: Mapping[str, str] | None = None,
    client_ip: str | None = None,
) -> LiteLLMLoggingObj | None:
    """Run the pre-call pipeline (guardrails + logging setup) for a virtual
    mcp_tool_call so the SSE path spend-logs like the REST path."""
    from litellm.proxy.common_request_processing import (
        ProxyBaseLLMRequestProcessing,
    )
    from litellm.proxy.proxy_server import (
        general_settings,
        proxy_config,
        proxy_logging_obj,
    )

    request: Final = build_synthetic_mcp_request(
        path="/mcp/tools/call",
        raw_headers=raw_headers,
        client_ip=client_ip,
    )
    async with _alert_if_tool_call_hangs(name, user_api_key_auth):
        pre_call_result: Final = await ProxyBaseLLMRequestProcessing(
            data={"name": name, "arguments": arguments}
        ).common_processing_pre_call_logic(
            request=request,
            user_api_key_dict=user_api_key_auth,
            proxy_config=proxy_config,
            route_type=CallTypes.call_mcp_tool.value,
            proxy_logging_obj=proxy_logging_obj,
            general_settings=general_settings,
            logging_auth=logging_auth,
        )
    _, logging_candidate = TypeAdapter(tuple[dict[str, object], object]).validate_python(pre_call_result)
    if not isinstance(logging_candidate, LiteLLMLoggingObj):
        verbose_logger.warning("MCP request processing did not return a logging object")
        return None
    virtual_logging_obj: Final = logging_candidate
    return virtual_logging_obj


async def _log_virtual_mcp_tool_failure(
    *,
    logging_obj: LiteLLMLoggingObj | None,
    exc: Exception,
    call_start: datetime,
    name: str,
    arguments: dict[str, object] | None,
    user_api_key_auth: UserAPIKeyAuth,
    raw_headers: Mapping[str, str] | None,
    client_ip: str | None,
) -> None:
    try:
        failure_logging_obj: Final = (
            logging_obj
            if logging_obj is not None
            else await _build_virtual_call_logging_obj(
                name=name,
                arguments=arguments or {},
                user_api_key_auth=user_api_key_auth,
                raw_headers=raw_headers,
                client_ip=client_ip,
            )
        )
        if failure_logging_obj is None:
            return
        from litellm.proxy.proxy_server import proxy_logging_obj as request_logging_obj

        failure_end: Final = datetime.now()  # noqa: DTZ005  # matches the logging pipeline start time
        failure_traceback: Final = traceback.format_exc(limit=MAXIMUM_TRACEBACK_LINES_TO_LOG)
        failure_logging_obj.failure_handler(exc, failure_traceback, call_start, failure_end, async_handler_follows=True)
        await failure_logging_obj.async_failure_handler(exc, failure_traceback, call_start, failure_end)
        if isinstance(exc, MCPUpstreamAuthError):
            return
        failure_hook: Final = TypeAdapter(Callable[..., Awaitable[HTTPException | None]]).validate_python(
            request_logging_obj.post_call_failure_hook
        )
        await failure_hook(
            request_data={
                "name": name,
                "arguments": arguments,
                "litellm_logging_obj": failure_logging_obj,
            },
            original_exception=exc,
            user_api_key_dict=user_api_key_auth,
            route="/mcp/call_tool",
            traceback_str=failure_traceback,
        )
    except Exception:  # noqa: BLE001  # failure logging must not mask the tool call error
        verbose_logger.exception("Error logging failed MCP proxy tool call")


async def _dispatch_virtual_mcp_tool(
    name: str,
    arguments: dict[str, object] | None,
    user_api_key_auth: UserAPIKeyAuth | None,
    client_ip: str | None,
    mcp_servers: list[str] | None = None,
    mcp_auth_header: str | None = None,
    mcp_server_auth_headers: dict[str, dict[str, str]] | None = None,
    oauth2_headers: dict[str, str] | None = None,
    raw_headers: dict[str, str] | None = None,
    mcp_proxy_mode: bool = False,
    incoming_bearer_token: SecretStr | None | EllipsisType = ...,
) -> CallToolResult | None:
    """Handle the mcp_tool_search / mcp_tool_call virtual tools.

    Returns a CallToolResult when ``name`` is a virtual tool, else ``None`` so
    the caller falls through to normal tool routing.
    """
    from litellm.llms.litellm_proxy.skills.skill_search import DEFAULT_SKILL_SEARCH_TOP_K
    from litellm.proxy.mcp_server.tool_search import (
        AGENT_SEARCH_TOOL_NAME,
        DEFAULT_AGENT_SEARCH_TOP_K,
        MCP_PROXY_CALL_TOOL_NAME,
        MCP_PROXY_TOOL_NAMES,
        MCP_TOOL_SEARCH_TOOL_NAME,
        SKILL_SEARCH_TOOL_NAME,
        VIRTUAL_TOOL_NAMES,
        coerce_top_k,
        handle_agent_search,
        handle_mcp_proxy_tool,
        handle_mcp_tool_call,
        handle_mcp_tool_search,
        handle_skill_search,
    )

    if mcp_proxy_mode and name not in MCP_PROXY_TOOL_NAMES:
        return CallToolResult(
            content=[TextContent(type="text", text=f"Tool {name} is unavailable on /mcp/proxy")],
            is_error=True,
        )

    if mcp_proxy_mode and name in MCP_PROXY_TOOL_NAMES:
        assert user_api_key_auth is not None
        proxy_call_start: Final = datetime.now()  # noqa: DTZ005  # logging pipeline uses naive datetimes
        proxy_arguments: Final = arguments or {}
        proxy_arguments_json: Final = TypeAdapter(dict[str, JsonValue]).validate_python(proxy_arguments)
        proxy_tool_id: Final = proxy_arguments.get("tool_id")
        try:
            proxy_target_tool: Final = (
                await find_mcp_proxy_tool(
                    tool_id=proxy_tool_id,
                    user_api_key_auth=user_api_key_auth,
                    mcp_servers=mcp_servers,
                    client_ip=client_ip,
                    mcp_auth_header=mcp_auth_header,
                    mcp_server_auth_headers=mcp_server_auth_headers,
                    oauth2_headers=oauth2_headers,
                    raw_headers=raw_headers,
                )
                if name == MCP_PROXY_CALL_TOOL_NAME and isinstance(proxy_tool_id, str)
                else None
            )
            proxy_guardrail_auth: Final = (
                await MCPRequestHandler.billing_auth_for_tool_call(
                    user_api_key_auth,
                    tool_name=proxy_target_tool.name,
                    mcp_servers=mcp_servers,
                    client_ip=client_ip,
                )
                if proxy_target_tool is not None
                else user_api_key_auth
            )
        except Exception as exc:
            await _log_virtual_mcp_tool_failure(
                logging_obj=None,
                exc=exc,
                call_start=proxy_call_start,
                name=name,
                arguments=arguments,
                user_api_key_auth=user_api_key_auth,
                raw_headers=raw_headers,
                client_ip=client_ip,
            )
            raise
        async with (
            _alert_if_tool_call_hangs(proxy_target_tool.name if proxy_target_tool else name, user_api_key_auth)
            if name == MCP_PROXY_CALL_TOOL_NAME
            else nullcontext()
        ):
            proxy_logging_obj: Final = (
                await _build_virtual_call_logging_obj(
                    name=name,
                    arguments=proxy_arguments,
                    user_api_key_auth=user_api_key_auth,
                    logging_auth=proxy_guardrail_auth,
                    raw_headers=raw_headers,
                    client_ip=client_ip,
                )
                if name == MCP_PROXY_CALL_TOOL_NAME
                else None
            )
            try:
                proxy_result: Final = await handle_mcp_proxy_tool(
                    name=name,
                    arguments=proxy_arguments_json,
                    user_api_key_dict=user_api_key_auth,
                    client_ip=client_ip,
                    mcp_servers=mcp_servers,
                    mcp_auth_header=mcp_auth_header,
                    mcp_server_auth_headers=mcp_server_auth_headers,
                    oauth2_headers=oauth2_headers,
                    raw_headers=raw_headers,
                    litellm_logging_obj=proxy_logging_obj,
                    incoming_bearer_token=incoming_bearer_token,
                    guardrail_auth=proxy_guardrail_auth,
                    resolved_tool=proxy_target_tool if name == MCP_PROXY_CALL_TOOL_NAME else ...,
                )
            except Exception as exc:
                if proxy_logging_obj is not None:
                    await _log_virtual_mcp_tool_failure(
                        logging_obj=proxy_logging_obj,
                        exc=exc,
                        call_start=proxy_call_start,
                        name=name,
                        arguments=arguments,
                        user_api_key_auth=proxy_guardrail_auth,
                        raw_headers=raw_headers,
                        client_ip=client_ip,
                    )
                raise
            if proxy_logging_obj is not None:
                return await _fire_mcp_tool_call_logging(
                    logging_obj=proxy_logging_obj,
                    result=proxy_result,
                    start_time=proxy_call_start,
                    end_time=datetime.now(),  # noqa: DTZ005  # matches the logging pipeline start time
                    user_api_key_auth=proxy_guardrail_auth,
                    request_data=types.MappingProxyType({"name": name, "arguments": proxy_arguments}),
                )
            return proxy_result

    if name not in VIRTUAL_TOOL_NAMES:
        return None

    if not getattr(
        getattr(user_api_key_auth, "object_permission", None),
        "mcp_tool_search_enabled",
        False,
    ):
        return CallToolResult(
            content=[
                TextContent(
                    type="text",
                    text=f"Tool {name} requires mcp_tool_search_enabled on the key",
                )
            ],
            is_error=True,
        )

    assert user_api_key_auth is not None  # guaranteed by the flag check above
    args: Final = arguments or {}
    if name == MCP_TOOL_SEARCH_TOOL_NAME:
        return await handle_mcp_tool_search(
            query=TypeAdapter(str).validate_python(args.get("query", "")),
            top_k=coerce_top_k(args.get("top_k", 5)),
            user_api_key_dict=user_api_key_auth,
            client_ip=client_ip,
            mcp_servers=mcp_servers,
            mcp_auth_header=mcp_auth_header,
            mcp_server_auth_headers=mcp_server_auth_headers,
            oauth2_headers=oauth2_headers,
            raw_headers=raw_headers,
        )

    if name == AGENT_SEARCH_TOOL_NAME:
        return await handle_agent_search(
            query=str(args.get("query", "")),
            top_k=coerce_top_k(args.get("top_k", DEFAULT_AGENT_SEARCH_TOP_K), default=DEFAULT_AGENT_SEARCH_TOP_K),
            user_api_key_dict=user_api_key_auth,
        )
    if name == SKILL_SEARCH_TOOL_NAME:
        return await handle_skill_search(
            query=str(args.get("query", "")),
            top_k=coerce_top_k(args.get("top_k", DEFAULT_SKILL_SEARCH_TOP_K), default=DEFAULT_SKILL_SEARCH_TOP_K),
            user_api_key_dict=user_api_key_auth,
        )
    tool_request: Final = TypeAdapter(CallToolRequestParams).validate_python(
        {"name": args.get("tool_name", ""), "arguments": args.get("arguments") or {}}
    )
    async with _alert_if_tool_call_hangs(tool_request.name, user_api_key_auth):
        tool_guardrail_auth: Final = await MCPRequestHandler.billing_auth_for_tool_call(
            user_api_key_auth,
            tool_name=tool_request.name,
            mcp_servers=mcp_servers,
            client_ip=client_ip,
        )
        virtual_logging_obj: Final = await _build_virtual_call_logging_obj(
            name=tool_request.name,
            arguments=tool_request.arguments or {},
            user_api_key_auth=user_api_key_auth,
            logging_auth=tool_guardrail_auth,
            raw_headers=raw_headers,
            client_ip=client_ip,
        )
        return await handle_mcp_tool_call(
            tool_name=tool_request.name,
            arguments=tool_request.arguments or {},
            user_api_key_dict=user_api_key_auth,
            client_ip=client_ip,
            mcp_servers=mcp_servers,
            mcp_auth_header=mcp_auth_header,
            mcp_server_auth_headers=mcp_server_auth_headers,
            oauth2_headers=oauth2_headers,
            raw_headers=raw_headers,
            litellm_logging_obj=virtual_logging_obj,
            incoming_bearer_token=incoming_bearer_token,
            guardrail_auth=tool_guardrail_auth,
        )


def _exact_id_first(servers: Sequence[MCPServer], name: str) -> tuple[MCPServer, ...]:
    return tuple(sorted(servers, key=lambda server: server.server_id != name))


async def _get_allowed_mcp_servers_from_mcp_server_names(
    mcp_servers: Sequence[str] | None,
    allowed_mcp_servers: list[MCPServer],
) -> list[MCPServer]:
    """
    Get the filtered MCP servers from the MCP server names.

    Fails closed when ``mcp_servers`` is explicitly provided (path- or
    header-derived) but none of the names resolve to a server alias or
    access group the caller can access. The previous behavior returned
    the full ``allowed_mcp_servers`` set, which silently widened scope
    when a client targeted ``/mcp/<unknown>/`` and made URL/header
    namespacing appear to work when it did not.
    """

    filtered_server: Final[dict[str, MCPServer]] = {}
    # Filter servers based on mcp_servers parameter if provided
    if mcp_servers is not None:
        for server_or_group in mcp_servers:
            server_name_matched = False

            for server in _exact_id_first(allowed_mcp_servers, server_or_group):
                if server and _server_answers_to(server, server_or_group):
                    filtered_server[server.server_id] = server
                    server_name_matched = True
                    break

            if not server_name_matched:
                try:
                    access_group_server_ids = await MCPRequestHandler.get_mcp_servers_from_access_groups(
                        [server_or_group]
                    )
                    # Only include servers that the user has access to
                    for server_id in access_group_server_ids:
                        for server in allowed_mcp_servers:
                            if server_id == server.server_id:
                                filtered_server[server.server_id] = server
                except Exception as e:
                    verbose_logger.debug("Could not resolve '%s' as access group: %s", server_or_group, e)

    if filtered_server:
        return list(filtered_server.values())

    if mcp_servers is not None:
        # Caller asked for a specific scope but nothing resolved. Fail
        # closed so URL/header namespacing cannot silently fall back to
        # the caller's full allowed-server set.
        verbose_logger.debug(
            "MCP scope filter resolved to no servers for requested names %s; returning empty list (fail-closed).",
            mcp_servers,
        )
        return []

    return allowed_mcp_servers


def _http_detail_message(detail: object) -> str:
    return str(detail.get("error")) if isinstance(detail, dict) and detail.get("error") else str(detail)


_GENERAL_SETTINGS_ADAPTER: Final = TypeAdapter(Mapping[str, object])


def raise_if_unscoped_aggregate_request(
    mcp_servers: Sequence[str] | None,
    user_api_key_auth: UserAPIKeyAuth | None,
    toolset_id: str | None,
) -> None:
    from litellm.proxy import proxy_server  # noqa: PLC0415  # proxy import cycle

    raw_settings: Final[object] = getattr(proxy_server, "general_settings", None)
    if not raw_settings:
        return
    settings: Final = _GENERAL_SETTINGS_ADAPTER.validate_python(raw_settings)
    if not settings.get("mcp_require_explicit_server_scope", False):
        return
    if mcp_servers or toolset_id is not None:
        return
    if user_api_key_auth is not None and user_api_key_auth.mcp_session_resource_server_ids is not None:
        return
    raise HTTPException(
        status_code=400,
        detail={
            "error": "mcp_server_scope_required",
            "message": (
                "This gateway requires an explicit MCP server scope: connect to /mcp/<server_name> "
                "or send the x-mcp-servers header."
            ),
        },
    )


async def raise_denied_scoped_mcp_access(
    requested_names: Sequence[str],
    user_api_key_auth: UserAPIKeyAuth | None,
    client_ip: str | None = None,
) -> None:
    """A scoped request (``/mcp/<name>`` path or ``x-mcp-servers`` header) resolved to zero
    allowed servers, so the denial must be loud: a silent 200 with no tools reads as a healthy
    server with no tools. Unknown, unauthorized, and access-group names all share one generic
    error so scoping cannot probe which servers exist; the agent variant fires only when the
    same request resolves once the agent binding is stripped, proving the binding caused the veto."""
    agent_id: Final = user_api_key_auth.agent_id if user_api_key_auth else None
    if user_api_key_auth is not None and agent_id:
        resolved_without_agent: Final = await _get_allowed_mcp_servers(
            user_api_key_auth=user_api_key_auth.model_copy(update=types.MappingProxyType({"agent_id": None})),
            mcp_servers=requested_names,
            client_ip=client_ip,
        )

        def _resolved_to_server(name: str) -> bool:
            return any(_server_answers_to(server, name) for server in resolved_without_agent)

        vetoed_server: Final = next((name for name in requested_names if _resolved_to_server(name)), None)
        if vetoed_server is not None:
            agent_denial: Final[_McpDeniedDetail] = {
                "error": (
                    f"MCP server '{vetoed_server}' is not available to this key: the key is bound to "
                    f"agent '{agent_id}', whose MCP grants do not include this server. Add the server "
                    f"to the agent's object_permission.mcp_servers (edit the agent in the Admin UI or "
                    f"PATCH /v1/agents/{agent_id}), or use a key that is not bound to the agent."
                )
            }
            raise HTTPException(status_code=403, detail=agent_denial)
        vetoed_group: Final = next(
            (
                name
                for name in requested_names
                if not _resolved_to_server(name)
                and any(name in (server.access_groups or ()) for server in resolved_without_agent)
            ),
            None,
        )
        if vetoed_group is not None:
            group_denial: Final[_McpDeniedDetail] = {
                "error": (
                    f"MCP access group '{vetoed_group}' is not available to this key: the key is bound to "
                    f"agent '{agent_id}', whose MCP grants do not include it. Add the group to the "
                    f"agent's object_permission.mcp_access_groups (edit the agent in the Admin UI or "
                    f"PATCH /v1/agents/{agent_id}), or use a key that is not bound to the agent."
                )
            }
            raise HTTPException(status_code=403, detail=group_denial)
    raise_generic_mcp_access_denial(requested_names)


def raise_generic_mcp_access_denial(requested_names: Sequence[str]) -> NoReturn:
    generic_denial: Final[_McpDeniedDetail] = {
        "error": (
            f"The key is not allowed to access the requested MCP servers: {', '.join(dict.fromkeys(requested_names))}"
        )
    }
    raise HTTPException(status_code=403, detail=generic_denial)


def _tool_name_matches(tool_name: str, filter_list: list[str], mcp_server: MCPServer) -> bool:
    """
    Check if a tool name matches any name in the filter list.

    Reads the same owner the server-level permission checks use, so discovery hides
    exactly what dispatch refuses. ``mcp_server`` is required: guessing the boundary
    at the first separator mismatches every tool on a server whose prefix contains
    the separator.
    """
    bare_name: Final = strip_known_server_prefix(tool_name, mcp_server)
    return match_known_tool_name(bare_name, mcp_server, filter_list) is not None


def filter_tools_by_allowed_tools(
    tools: list[MCPTool],
    mcp_server: MCPServer,
) -> list[MCPTool]:
    """
    Filter tools by allowed/disallowed tools configuration.

    If allowed_tools is set, only tools in that list are returned.
    If disallowed_tools is set, tools in that list are excluded.
    Tool names are matched with and without server prefixes for flexibility.

    Args:
        tools: List of tools to filter
        mcp_server: Server configuration with allowed_tools/disallowed_tools

    Returns:
        Filtered list of tools
    """
    from litellm.proxy.mcp_server.utils import (
        is_tool_allowed_for_server,
        server_applies_tool_allowlist,
    )

    if not server_applies_tool_allowlist(mcp_server) and not mcp_server.disallowed_tools:
        return tools
    return [
        tool
        for tool in tools
        if is_tool_allowed_for_server(strip_known_server_prefix(tool.name, mcp_server), mcp_server)
    ]


def apply_display_name_overrides(
    tools: list[MCPTool],
    mcp_server: MCPServer,
) -> list[MCPTool]:
    """Apply admin-configured display name overrides, keyed by the unprefixed tool name like allowed_tools."""
    display_name_map: Final = mcp_server.tool_name_to_display_name or {}
    if not display_name_map:
        return tools

    for tool in tools:
        unprefixed = strip_known_server_prefix(tool.name, mcp_server)
        lookup_key = unprefixed or tool.name
        if lookup_key in display_name_map:
            tool.name = display_name_map[lookup_key]
    return tools


@catalog_operation(lambda: global_mcp_server_manager)
async def _get_allowed_mcp_servers(
    user_api_key_auth: UserAPIKeyAuth | None,
    mcp_servers: Sequence[str] | None,
    client_ip: str | None = None,
) -> list[MCPServer]:
    """Return allowed MCP servers for a request after applying filters.

    Args:
        user_api_key_auth: The authenticated user's API key info.
        mcp_servers: Optional list of server names to filter to.
        client_ip: Client IP for IP-based access control. If None, falls back to
                  auth context. Pass explicitly from request handlers for safety.
    Note: If client_ip is None and auth context is not set, IP filtering is skipped.
          This is intentional for internal callers but may indicate a bug if called
          from a request handler without proper context setup.
    """
    allowed_mcp_server_ids = await global_mcp_server_manager.get_allowed_mcp_servers(user_api_key_auth)
    (
        allowed_mcp_server_ids,
        _ip_blocked,
    ) = global_mcp_server_manager.filter_server_ids_by_ip_with_info(allowed_mcp_server_ids, client_ip)
    verbose_logger.debug(
        "MCP IP filter: client_ip=%s, allowed_server_ids=%s",
        client_ip,
        allowed_mcp_server_ids,
    )
    if _ip_blocked > 0:
        verbose_logger.debug(
            "MCP IP filtering: %d server(s) are not accessible from client IP %s "
            "because they are restricted to internal networks. "
            "No tools from those servers will be returned. "
            "To expose a server externally, set 'available_on_public_internet: true' "
            "in its configuration.",
            _ip_blocked,
            client_ip,
        )
    allowed_mcp_servers: list[MCPServer] = []
    for allowed_mcp_server_id in allowed_mcp_server_ids:
        mcp_server = global_mcp_server_manager.get_mcp_server_by_id(allowed_mcp_server_id)
        if mcp_server is not None:
            # Apply the request-time oauth2_flow backstop for legacy null rows.
            mcp_server = MCPServerManager.resolve_oauth2_flow_for_request(mcp_server)
            allowed_mcp_servers.append(mcp_server)

    if mcp_servers is not None:
        allowed_mcp_servers = await _get_allowed_mcp_servers_from_mcp_server_names(
            mcp_servers=mcp_servers,
            allowed_mcp_servers=allowed_mcp_servers,
        )

    return allowed_mcp_servers


async def get_usable_mcp_servers(
    user_api_key_auth: UserAPIKeyAuth | None,
    mcp_servers: Sequence[str] | None,
    client_ip: str | None = None,
    *,
    preflight_token: bool = True,
) -> Sequence[MCPServer]:
    allowed: Final = await _get_allowed_mcp_servers(
        user_api_key_auth=user_api_key_auth, mcp_servers=mcp_servers, client_ip=client_ip
    )
    return list(
        (
            await resolve_effective_servers(allowed, user_api_key_auth, preflight_token=preflight_token)
        ).usable_or_refuse()
    )


def _client_has_per_server_auth_header(
    server: MCPServer,
    mcp_server_auth_headers: dict[str, dict[str, str]] | None,
) -> bool:
    """True if the request carries a per-server ``x-mcp-{alias}-authorization``
    header for this server. This is the multi-server binding: it names one
    upstream, so it is unambiguously the caller's upstream token regardless of
    auth mode (never the LiteLLM admission credential).

    Resolves through the same ``lookup_mcp_server_auth_in_headers`` egress uses, so
    the connect gate and egress agree on which per-server header names match: a
    dashboard client sends ``x-mcp-{sanitize_mcp_alias_for_header(alias)}-authorization``,
    and matching only the raw alias here would 401 a token egress would forward.
    """
    if not mcp_server_auth_headers:
        return False
    from litellm.proxy.mcp_server.utils import (
        lookup_mcp_server_auth_in_headers,
    )

    server_headers: Final = lookup_mcp_server_auth_in_headers(
        mcp_server_auth_headers,
        alias=server.alias,
        server_name=server.server_name,
        access_groups=server.access_groups,
    )
    if isinstance(server_headers, str):
        return bool(server_headers.strip())
    if isinstance(server_headers, dict):
        return any(isinstance(hk, str) and hk.lower() == "authorization" for hk in server_headers)
    return False


def _client_has_passthrough_authorization(
    server: MCPServer,
    oauth2_headers: dict[str, str] | None,
    mcp_server_auth_headers: dict[str, dict[str, str]] | None,
) -> bool:
    """True if the incoming request already carries an ``Authorization``
    header the gateway will forward to this pass-through server.

    The client may supply the bearer as either the top-level
    ``Authorization`` header (surfaced via ``oauth2_headers``) or a
    per-server ``x-mcp-auth-<alias>`` style header (surfaced via
    ``mcp_server_auth_headers``). Either form skips the pre-emptive 401.
    """
    if oauth2_headers:
        for k in oauth2_headers:
            if k.lower() == "authorization":
                return True
    return _client_has_per_server_auth_header(server, mcp_server_auth_headers)


async def _get_user_oauth_extra_headers_from_db(
    server: MCPServer,
    user_api_key_auth: UserAPIKeyAuth | None,
    prefetched_creds: 'Mapping[str, "OAuthCredentialPayload"] | None' = None,
) -> dict[str, str] | None:
    """Stored OAuth2 token for (user, server) as an ``Authorization: Bearer`` header, or None.

    Thin wrapper over ``resolve_user_oauth_access_token`` (Redis cache, else DB + refresh);
    ``prefetched_creds`` skips the per-server Redis/DB lookups for the batch path.
    """
    if server.auth_type != MCPAuth.oauth2 or user_api_key_auth is None:
        return None
    from litellm.proxy.mcp_server.db import (  # noqa: PLC0415
        resolve_user_oauth_access_token,
    )

    token: Final = await resolve_user_oauth_access_token(
        getattr(user_api_key_auth, "user_id", None), server, prefetched_creds
    )
    return {"Authorization": f"Bearer {token}"} if token else None


async def _prefetch_oauth_creds_for_user(
    user_api_key_auth: UserAPIKeyAuth | None,
) -> dict[str, "OAuthCredentialPayload"]:
    """Fetch all OAuth2 credentials for the user in one DB query.

    Returns a dict keyed by server_id to avoid N+1 queries in asyncio.gather loops.
    """
    user_id: Final[str | None] = getattr(user_api_key_auth, "user_id", None) if user_api_key_auth else None
    if not user_id:
        return {}
    try:
        from litellm.proxy.mcp_server.db import (  # noqa: PLC0415
            list_user_oauth_credentials,
        )
        from litellm.proxy.utils import get_prisma_client_or_throw  # noqa: PLC0415

        prisma_client: Final = get_prisma_client_or_throw(
            "Database not connected. Connect a database to use OAuth2 MCP tools."
        )
        creds: Final = await list_user_oauth_credentials(prisma_client, user_id)
        return {c["server_id"]: c for c in creds if "server_id" in c}
    except Exception:
        verbose_logger.warning("_prefetch_oauth_creds_for_user: failed to prefetch OAuth credentials")
        return {}


def _prepare_mcp_server_headers(
    server: MCPServer,
    mcp_server_auth_headers: dict[str, dict[str, str]] | None,
    mcp_auth_header: str | None,
    oauth2_headers: dict[str, str] | None,
    raw_headers: dict[str, str] | None,
    user_api_key_auth: UserAPIKeyAuth | None = None,
    scope_servers: Sequence[MCPServer] | None = None,
) -> tuple[dict[str, str] | str | None, dict[str, str] | None]:
    """Build auth and extra headers for a server.

    ``scope_servers`` is the full server list a fan-out handler iterates. Passing it lets the
    client-forwarded token modes withhold the caller's request-wide ``Authorization`` when
    another server in the scope would also receive it (``_caller_authorization_fans_out``);
    explicitly-addressed operations leave it None. Per-server ``x-mcp-{alias}-authorization``
    headers are unaffected — they bind one token to one server and are the multi-server shape.
    """
    server_auth_header: dict[str, str] | str | None = None
    if mcp_server_auth_headers:
        from litellm.proxy.mcp_server.utils import (
            lookup_mcp_server_auth_in_headers,
        )

        server_auth_header = lookup_mcp_server_auth_in_headers(
            mcp_server_auth_headers,
            alias=server.alias,
            server_name=server.server_name,
            access_groups=server.access_groups,
        )

    extra_headers: dict[str, str] | None = None
    is_client_forwarded_mode: Final = server.is_client_forwarded_token
    # In a multi-server listing scope the request-wide Authorization can only carry one token,
    # so it is withheld from a client-forwarded server when another server in scope also consumes
    # it (RFC 9700 cross-resource replay); such scopes must bind per-server via
    # x-mcp-{alias}-authorization. The decision is computed once so BOTH the forwarding branch and
    # the extra_headers copy loop below honor it — otherwise a server that lists Authorization in
    # extra_headers would re-copy the withheld bearer from raw_headers and replay it anyway.
    withhold_forwarded_authorization: Final = is_client_forwarded_mode and caller_authorization_fans_out(
        server, None if scope_servers is None else (*scope_servers, *_mcp_listing_credential_scope.get())
    )
    if server.auth_type == MCPAuth.oauth2:
        # For OAuth2 M2M servers, upstream Authorization must come from
        # client_credentials token fetch, never from caller headers.
        if server.has_client_credentials:
            extra_headers = None
        else:
            # Copy to avoid mutating the original dict (important for parallel fetching)
            extra_headers = oauth2_headers.copy() if oauth2_headers else None
            # Migrated authorization_code: the v2 resolver injects the stored per-user
            # token, so drop the caller-forwarded Authorization (apply-if-absent would
            # otherwise let it shadow the resolved token). Delegate keeps it. Centralized
            # via _should_strip_caller_authorization to match _call_regular_mcp_tool.
            if extra_headers and should_strip_caller_authorization(
                mcp_server=server,
                raw_headers=raw_headers,
                user_api_key_auth=user_api_key_auth,
            ):
                extra_headers = without_header(extra_headers, DEFAULT_CREDENTIAL_HEADER)
    elif is_client_forwarded_mode:
        if not withhold_forwarded_authorization:
            extra_headers = (  # rebind-ok: pre-existing rebinding on a rename-only line
                client_forwarded_authorization_headers(
                    mcp_server=server,
                    oauth2_headers=oauth2_headers,
                    raw_headers=raw_headers,
                    user_api_key_auth=user_api_key_auth,
                )
            )

    if server.extra_headers and raw_headers:
        if extra_headers is None:
            extra_headers = {}

        normalized_raw_headers: Final = {str(k).lower(): v for k, v in raw_headers.items() if isinstance(k, str)}

        # Centralized strip decision shared with
        # ``MCPServerManager._call_regular_mcp_tool`` so the two
        # code paths cannot drift on this security-sensitive choice.
        # See ``_should_strip_caller_authorization`` for the rules.
        strip_caller_authorization: Final = should_strip_caller_authorization(
            mcp_server=server,
            raw_headers=raw_headers,
            user_api_key_auth=user_api_key_auth,
        )

        for header in server.extra_headers:
            if not isinstance(header, str):
                continue
            if header.lower() == "authorization" and (strip_caller_authorization or withhold_forwarded_authorization):
                continue
            header_value = normalized_raw_headers.get(header.lower())
            if header_value is None:
                continue
            extra_headers[header] = header_value

    # Reset to None if no headers were actually added
    if extra_headers is not None and len(extra_headers) == 0:
        extra_headers = None

    if server_auth_header is None:
        server_auth_header = mcp_auth_header

    return server_auth_header, extra_headers


def _merge_gateway_initialize_instructions(
    allowed_mcp_servers: Sequence[MCPServer],
) -> str | None:
    """YAML/DB override, else upstream text (prefetch on init, or list_tools / health_check / call_tool cache)."""
    if not allowed_mcp_servers:
        return None

    texts: Final[list[tuple[str, str]]] = []
    for server in allowed_mcp_servers:
        label = server.alias or server.server_name or server.name or server.server_id or "mcp"
        if server.instructions and server.instructions.strip():
            texts.append((label, server.instructions.strip()))
            continue
        if server.spec_path or server.uses_auth_profile:
            continue
        cached = global_mcp_server_manager._upstream_initialize_instructions_by_server_id.get(server.server_id)
        if cached and cached.strip():
            texts.append((label, cached.strip()))

    if not texts:
        return None
    if len(texts) == 1:
        return texts[0][1]
    return "\n\n---\n\n".join(f"[{lbl}]\n{txt}" for lbl, txt in texts)


async def _raise_if_initialize_grants_no_mcp_servers(
    allowed: Sequence[MCPServer],
    user_api_key_auth: UserAPIKeyAuth | None,
    mcp_servers: Sequence[str] | None,
    client_ip: str | None,
) -> None:
    if allowed or user_api_key_auth is None or not user_api_key_auth.api_key:
        return
    if mcp_servers:
        await raise_denied_scoped_mcp_access(
            requested_names=mcp_servers,
            user_api_key_auth=user_api_key_auth,
            client_ip=client_ip,
        )
    from litellm.proxy.mcp_server.artifact_tools import granted_artifact_tools

    if await granted_artifact_tools(user_api_key_auth):
        return
    no_servers_denial: Final[_McpDeniedDetail] = {
        "error": (
            "The key has no MCP servers granted, or none of its granted servers is loaded and allowed for "
            "this client IP. Grant servers or access groups to the key, its team, or its organization "
            "(object_permission.mcp_servers), check the server's allowed IPs, and reconnect."
        )
    }
    raise HTTPException(status_code=403, detail=no_servers_denial)


def _aggregate_server_key(server: MCPServer) -> str:
    """The client-visible key for a server in listing outcomes and spend metadata: the same
    display prefix (alias, or the short prefix when that mode is enabled) the caller already
    sees on the tool names. Canonical internal server names never key a caller-readable
    surface; when the display naming deliberately hides them, the outcome keys must too."""
    return get_server_prefix(server) or "unknown"


def unusable_profile_list_outcomes(
    left_out: Sequence[tuple[MCPServer, UnusableProfile]],
) -> Mapping[str, ServerOutcome]:
    return types.MappingProxyType(
        {
            _aggregate_server_key(server): ServerListFault(
                tag="internal", status_code=unusable_profile_status(unusable)
            )
            for server, unusable in left_out
        }
    )


_proxy_tool_lookups: Final[set[asyncio.Task[MCPTool | None]]] = set()  # mutable-ok: refs until teardown ends


def _release_proxy_tool_lookup(lookup: asyncio.Task[MCPTool | None]) -> None:
    _proxy_tool_lookups.discard(lookup)
    if not lookup.cancelled() and lookup.exception() is not None:
        verbose_logger.debug("MCP proxy tool lookup failed: %s", lookup.exception())


@catalog_operation(lambda: global_mcp_server_manager)
@shares_entitlement_reads
async def find_mcp_proxy_tool(
    tool_id: str,
    user_api_key_auth: UserAPIKeyAuth,
    mcp_servers: Sequence[str] | None,
    client_ip: str | None,
    mcp_auth_header: str | None,
    mcp_server_auth_headers: Mapping[str, Mapping[str, str]] | None,
    oauth2_headers: Mapping[str, str] | None,
    raw_headers: Mapping[str, str] | None,
) -> MCPTool | None:
    """Resolve an /mcp/proxy tool_id against the caller's catalog, returning as soon as the
    server that owns it has listed instead of waiting for every allowed server."""
    from litellm.proxy.mcp_server.catalog import get_filtered_server_tools
    from litellm.proxy.mcp_server.tool_search import mcp_proxy_tool_id

    authorized_mcp_servers: Final = await _get_allowed_mcp_servers(
        user_api_key_auth=user_api_key_auth,
        mcp_servers=mcp_servers,
        client_ip=client_ip,
    )
    allowed_mcp_servers: Final = list(
        (
            await resolve_effective_servers(authorized_mcp_servers, user_api_key_auth, preflight_token=False)
        ).usable_or_refuse()
    )
    if mcp_servers and not allowed_mcp_servers:
        await raise_denied_scoped_mcp_access(
            requested_names=mcp_servers,
            user_api_key_auth=user_api_key_auth,
            client_ip=client_ip,
        )
    admission: Final = await _admit_mcp_servers(allowed_mcp_servers, user_api_key_auth)
    if not admission.admitted_servers and admission.rejected_servers:
        raise admission.rejected_servers[0][1]
    prefetched_oauth_creds: Final = (
        await _prefetch_oauth_creds_for_user(user_api_key_auth)
        if any(server.auth_type == MCPAuth.oauth2 for server in allowed_mcp_servers)
        else {}
    )
    context: Final = OperationContext(
        _caller=user_api_key_auth,
        mcp_auth_header=mcp_auth_header,
        mcp_servers=tuple(mcp_servers) if mcp_servers is not None else None,
        mcp_server_auth_headers=mcp_server_auth_headers,
        oauth2_headers=oauth2_headers,
        raw_headers=raw_headers,
        client_ip=client_ip,
        mcp_proxy_mode=True,
    )

    async def _owned_tool(server: MCPServer) -> MCPTool | None:
        page, _ = await get_filtered_server_tools(
            server,
            context=context,
            allowed_mcp_servers=authorized_mcp_servers,
            prefetched_oauth_creds=prefetched_oauth_creds,
            use_tool_list_cache=False,
        )
        return next((tool for tool in page.tools if mcp_proxy_tool_id(tool) == tool_id), None)

    lookups: Final = tuple(asyncio.create_task(_owned_tool(server)) for server in admission.admitted_servers)
    for lookup in lookups:
        _proxy_tool_lookups.add(lookup)
        lookup.add_done_callback(_release_proxy_tool_lookup)
    try:
        for lookup in asyncio.as_completed(lookups):
            if (tool := await lookup) is not None:
                return tool
        return None
    finally:
        for lookup in lookups:
            lookup.cancel()


async def _log_tool_listing_success(
    logging_obj: LiteLLMLoggingObj, tools: Sequence[object], start_time: datetime, end_time: datetime
) -> None:
    await logging_obj.async_success_handler(
        result=[tool.model_dump(mode="json") if isinstance(tool, MCPTool) else tool for tool in tools],
        start_time=start_time,
        end_time=end_time,
    )


@catalog_operation(lambda: global_mcp_server_manager)
async def _get_tools_from_mcp_servers(
    user_api_key_auth: UserAPIKeyAuth | None,
    mcp_auth_header: str | None,
    mcp_servers: list[str] | None,
    mcp_server_auth_headers: dict[str, dict[str, str]] | None = None,
    oauth2_headers: dict[str, str] | None = None,
    raw_headers: dict[str, str] | None = None,
    log_list_tools_to_spendlogs: bool = False,
    list_tools_log_source: str | None = None,
    litellm_trace_id: str | None = None,
    request_tags: list[str] | None = None,
    client_ip: str | None = None,
    mcp_proxy_mode: bool = False,
    params: PaginatedRequestParams | None = None,
    protocol_version: str | None = None,
    *,
    record_listing: bool = False,
    request_trace_id: str | None = None,
    enforce_rate_limits: bool = True,
    use_tool_list_cache: bool = True,
) -> AggregateToolListing:
    """
    Helper method to fetch tools from MCP servers based on server filtering criteria.

    Args:
        user_api_key_auth: User authentication info for access control
        mcp_auth_header: Optional auth header for MCP server (deprecated)
        mcp_servers: Optional list of server names/aliases to filter by
        mcp_server_auth_headers: Optional dict of server-specific auth headers
        oauth2_headers: Optional dict of oauth2 headers
        record_listing: Record each served catalog into the caller's listed-tools slot; only a
            listing actually served to the caller sets it

    Returns:
        AggregateToolListing: Combined tools from filtered servers plus each server's
        classified listing outcome
    """

    list_tools_start_time: Final = datetime.now()
    litellm_logging_obj: LiteLLMLoggingObj | None = None
    list_tools_request_data: dict[str, object] = {}
    spend_logs_metadata: Final[dict[str, object]] = {"mcp_operation": "list_tools"}

    if log_list_tools_to_spendlogs:
        # This is intentionally minimal: only async_success_handler / post_call_failure_hook
        rules_obj: Final = Rules()
        list_tools_call_id: Final = str(uuid.uuid4())
        # Derive trace_id from raw_headers when not explicitly passed (same as A2A / MCP call_tool)
        effective_litellm_trace_id: Final = litellm_trace_id or get_chain_id_from_headers(raw_headers)
        if isinstance(list_tools_log_source, str):
            spend_logs_metadata["source"] = list_tools_log_source
        if isinstance(mcp_servers, list):
            spend_logs_metadata["requested_mcp_servers"] = mcp_servers

        list_tools_request_data = {
            "model": "MCP: list_tools",
            "call_type": CallTypes.list_mcp_tools.value,
            "litellm_call_id": list_tools_call_id,
            "litellm_trace_id": effective_litellm_trace_id,
            "metadata": {
                "spend_logs_metadata": spend_logs_metadata,
                "headers": logging_safe_mcp_headers(raw_headers),
                **({"tags": request_tags} if request_tags else {}),
                **({"existing_trace_id": request_trace_id} if request_trace_id else {}),
            },
            # Provide a small input payload for standard logging
            "input": [
                {
                    "role": "system",
                    "content": {
                        "mcp_operation": "list_tools",
                        "requested_mcp_servers": mcp_servers,
                    },
                }
            ],
        }

        # Attach user identifiers using the standard helper
        if user_api_key_auth is not None:
            LiteLLMProxyRequestSetup.add_user_api_key_auth_to_request_metadata(
                data=list_tools_request_data,
                user_api_key_dict=user_api_key_auth,
                _metadata_variable_name="metadata",
            )

            user_identifier: Final = getattr(user_api_key_auth, "end_user_id", None) or getattr(
                user_api_key_auth, "user_id", None
            )
            if user_identifier:
                list_tools_request_data["user"] = user_identifier

        try:
            litellm_logging_obj, _ = function_setup(
                original_function="list_mcp_tools",
                is_async_call=False,
                rules_obj=rules_obj,
                start_time=list_tools_start_time,
                **list_tools_request_data,
            )
            if litellm_logging_obj:
                litellm_logging_obj.call_type = CallTypes.list_mcp_tools.value
                litellm_logging_obj.model = "MCP: list_tools"
        except Exception as logging_error:
            verbose_logger.debug("Failed to initialize logging for MCP list_tools: %s", logging_error)
            litellm_logging_obj = None

    try:
        all_allowed_servers: Final = await _get_allowed_mcp_servers(
            user_api_key_auth=user_api_key_auth,
            mcp_servers=mcp_servers,
            client_ip=client_ip,
        )
        if mcp_servers and not all_allowed_servers:
            await raise_denied_scoped_mcp_access(
                requested_names=mcp_servers,
                user_api_key_auth=user_api_key_auth,
                client_ip=client_ip,
            )
        resolutions: Final = await resolve_effective_servers(
            all_allowed_servers,
            user_api_key_auth,
            preflight_token=False,
        )
        allowed_mcp_servers: Final = resolutions.usable
        left_out_outcomes: Final = unusable_profile_list_outcomes(resolutions.left_out)

        # Pre-fetch OAuth credentials only when at least one server uses OAuth2,
        # to avoid an unnecessary DB round-trip on requests with no OAuth2 MCP servers.
        _has_oauth2_server = any(getattr(s, "auth_type", None) == MCPAuth.oauth2 for s in allowed_mcp_servers)
        _prefetched_oauth_creds: Final = (
            await _prefetch_oauth_creds_for_user(user_api_key_auth) if _has_oauth2_server else {}
        )

        from litellm.proxy.mcp_server.catalog import get_filtered_server_tools

        context: Final = OperationContext(
            _caller=user_api_key_auth,
            mcp_auth_header=mcp_auth_header,
            mcp_servers=tuple(mcp_servers) if mcp_servers is not None else None,
            mcp_server_auth_headers=mcp_server_auth_headers,
            oauth2_headers=oauth2_headers,
            raw_headers=raw_headers,
            client_ip=client_ip,
            mcp_proxy_mode=mcp_proxy_mode,
            protocol_version=protocol_version,
        )

        async def _fetch_and_filter_server_tools(server: MCPServer) -> tuple[Sequence[MCPTool], ServerOutcome]:
            try:
                await verify_profile_token(server, user_api_key_auth)
            except HTTPException as error:
                return (), classify_list_exception(error)
            page, outcome = await get_filtered_server_tools(
                server,
                context=context,
                allowed_mcp_servers=all_allowed_servers,
                prefetched_oauth_creds=_prefetched_oauth_creds,
                record_listing=record_listing,
                use_tool_list_cache=use_tool_list_cache,
            )
            return page.tools, outcome

        if params is None:
            server_admission: Final = (
                await _admit_mcp_servers(allowed_mcp_servers, user_api_key_auth)
                if enforce_rate_limits
                else _MCPServerRateLimitAdmission(tuple(allowed_mcp_servers), ())
            )
            if not server_admission.admitted_servers and server_admission.rejected_servers:
                raise server_admission.rejected_servers[0][1]
            admitted_servers: Final = server_admission.admitted_servers
            results: Final = await asyncio.gather(
                *(_fetch_and_filter_server_tools(server) for server in admitted_servers)
            )
            aggregated = AggregateToolListing(
                tools=[tool for tools, _ in results for tool in tools],
                outcomes={
                    _aggregate_server_key(server): outcome for server, (_, outcome) in zip(admitted_servers, results)
                }
                | {
                    _aggregate_server_key(server): classify_list_exception(error)
                    for server, error in server_admission.rejected_servers
                }
                | dict(left_out_outcomes),
            )
        else:
            from litellm.proxy.mcp_server.catalog import aggregate_gateway_tools

            raw_aggregated: Final = await aggregate_gateway_tools(
                context,
                params,
                allowed_mcp_servers,
                _prefetched_oauth_creds,
                record_listing=record_listing,
                enforce_rate_limits=enforce_rate_limits,
                use_tool_list_cache=use_tool_list_cache,
            )
            aggregated = (
                AggregateToolListing(
                    tools=raw_aggregated.tools,
                    outcomes={**raw_aggregated.outcomes, **left_out_outcomes},
                    next_cursor=raw_aggregated.next_cursor,
                    ttl_ms=0,
                )
                if left_out_outcomes
                else raw_aggregated
            )
        all_tools: Final = aggregated.tools
        server_outcomes: Final = aggregated.outcomes

        # If logging is enabled, enrich spend_logs_metadata with counts
        if litellm_logging_obj:
            per_server_tool_counts: Final = {
                key: outcome.tool_count if isinstance(outcome, ServerListOk) else 0
                for key, outcome in server_outcomes.items()
            }

            spend_logs_metadata["allowed_server_count"] = len(allowed_mcp_servers)
            spend_logs_metadata["tool_count_total"] = len(all_tools)
            spend_logs_metadata["per_server_tool_counts"] = per_server_tool_counts
            spend_logs_metadata["per_server_list_outcomes"] = {
                key: outcome_wire_value(outcome) for key, outcome in server_outcomes.items()
            }

            end_time: Final = datetime.now()
            try:
                await _log_tool_listing_success(litellm_logging_obj, all_tools, list_tools_start_time, end_time)
            except Exception as log_exc:  # noqa: BLE001  # logging failure must not discard the listing
                verbose_logger.warning("MCP list_tools success logging failed (continuing): %s", log_exc)

        verbose_logger.info("Successfully fetched %s tools total from all MCP servers", len(all_tools))

        return aggregated
    except Exception as e:
        # Only fire failure hook if logging was requested for this list-tools execution
        if log_list_tools_to_spendlogs and user_api_key_auth is not None:
            try:
                from litellm.proxy.proxy_server import proxy_logging_obj

                if proxy_logging_obj:
                    traceback_str: Final = traceback.format_exc(limit=MAXIMUM_TRACEBACK_LINES_TO_LOG)
                    await proxy_logging_obj.post_call_failure_hook(
                        request_data=list_tools_request_data or {},
                        original_exception=e,
                        user_api_key_dict=user_api_key_auth,
                        route="/mcp/list_tools",
                        traceback_str=traceback_str,
                    )
            except Exception:
                verbose_logger.debug("Failed to log MCP list_tools failure via post_call_failure_hook")
        raise


async def _get_prompts_from_mcp_servers(
    user_api_key_auth: UserAPIKeyAuth | None,
    mcp_auth_header: str | None,
    mcp_servers: list[str] | None,
    mcp_server_auth_headers: dict[str, dict[str, str]] | None = None,
    oauth2_headers: dict[str, str] | None = None,
    raw_headers: dict[str, str] | None = None,
    client_ip: str | None = None,
) -> list[Prompt]:
    """
    Helper method to fetch prompt from MCP servers based on server filtering criteria.

    Args:
        user_api_key_auth: User authentication info for access control
        mcp_auth_header: Optional auth header for MCP server (deprecated)
        mcp_servers: Optional list of server names/aliases to filter by
        mcp_server_auth_headers: Optional dict of server-specific auth headers
        oauth2_headers: Optional dict of oauth2 headers

    Returns:
        List[Prompt]: Combined list of prompts from filtered servers
    """

    allowed_mcp_servers: Final = await get_usable_mcp_servers(
        user_api_key_auth=user_api_key_auth,
        mcp_servers=mcp_servers,
        client_ip=client_ip,
    )

    # Get prompts from each allowed server
    all_prompts: Final[list[Prompt]] = []
    for server in allowed_mcp_servers:
        if server is None:
            continue

        server_auth_header, extra_headers = _prepare_mcp_server_headers(
            server=server,
            mcp_server_auth_headers=mcp_server_auth_headers,
            mcp_auth_header=mcp_auth_header,
            oauth2_headers=oauth2_headers,
            raw_headers=raw_headers,
            user_api_key_auth=user_api_key_auth,
            scope_servers=allowed_mcp_servers,
        )

        try:
            prompts = await global_mcp_server_manager.get_prompts_from_server(
                server=server,
                user_api_key_auth=user_api_key_auth,
                mcp_auth_header=server_auth_header,
                extra_headers=extra_headers,
                add_prefix=True,  # Always add server prefix
                raw_headers=raw_headers,
                client_ip=client_ip,
            )

            all_prompts.extend(prompts)

            verbose_logger.debug("Successfully fetched %s prompts from server %s", len(prompts), server.name)
        except Exception as e:
            verbose_logger.exception("Error getting prompts from server %s: %s", server.name, e)
            # Continue with other servers instead of failing completely

    verbose_logger.info("Successfully fetched %s prompts total from all MCP servers", len(all_prompts))

    return all_prompts


async def _get_resources_from_mcp_servers(
    user_api_key_auth: UserAPIKeyAuth | None,
    mcp_auth_header: str | None,
    mcp_servers: list[str] | None,
    mcp_server_auth_headers: dict[str, dict[str, str]] | None = None,
    oauth2_headers: dict[str, str] | None = None,
    raw_headers: dict[str, str] | None = None,
    client_ip: str | None = None,
) -> list[Resource]:
    """Fetch resources from allowed MCP servers."""

    allowed_mcp_servers: Final = await get_usable_mcp_servers(
        user_api_key_auth=user_api_key_auth,
        mcp_servers=mcp_servers,
        client_ip=client_ip,
    )

    all_resources: Final[list[Resource]] = []
    for server in allowed_mcp_servers:
        if server is None:
            continue

        server_auth_header, extra_headers = _prepare_mcp_server_headers(
            server=server,
            mcp_server_auth_headers=mcp_server_auth_headers,
            mcp_auth_header=mcp_auth_header,
            oauth2_headers=oauth2_headers,
            raw_headers=raw_headers,
            user_api_key_auth=user_api_key_auth,
            scope_servers=allowed_mcp_servers,
        )

        try:
            resources = await global_mcp_server_manager.get_resources_from_server(
                server=server,
                user_api_key_auth=user_api_key_auth,
                mcp_auth_header=server_auth_header,
                extra_headers=extra_headers,
                add_prefix=True,  # Always add server prefix
                raw_headers=raw_headers,
                client_ip=client_ip,
            )
            all_resources.extend(resources)

            verbose_logger.debug("Successfully fetched %s resources from server %s", len(resources), server.name)
        except Exception as e:
            verbose_logger.exception("Error getting resources from server %s: %s", server.name, e)

    verbose_logger.info("Successfully fetched %s resources total from all MCP servers", len(all_resources))

    return all_resources


async def _get_resource_templates_from_mcp_servers(
    user_api_key_auth: UserAPIKeyAuth | None,
    mcp_auth_header: str | None,
    mcp_servers: list[str] | None,
    mcp_server_auth_headers: dict[str, dict[str, str]] | None = None,
    oauth2_headers: dict[str, str] | None = None,
    raw_headers: dict[str, str] | None = None,
    client_ip: str | None = None,
) -> list[ResourceTemplate]:
    """Fetch resource templates from allowed MCP servers."""

    allowed_mcp_servers: Final = await get_usable_mcp_servers(
        user_api_key_auth=user_api_key_auth,
        mcp_servers=mcp_servers,
        client_ip=client_ip,
    )

    all_resource_templates: Final[list[ResourceTemplate]] = []
    for server in allowed_mcp_servers:
        if server is None:
            continue

        server_auth_header, extra_headers = _prepare_mcp_server_headers(
            server=server,
            mcp_server_auth_headers=mcp_server_auth_headers,
            mcp_auth_header=mcp_auth_header,
            oauth2_headers=oauth2_headers,
            raw_headers=raw_headers,
            user_api_key_auth=user_api_key_auth,
            scope_servers=allowed_mcp_servers,
        )

        try:
            resource_templates = await global_mcp_server_manager.get_resource_templates_from_server(
                server=server,
                user_api_key_auth=user_api_key_auth,
                mcp_auth_header=server_auth_header,
                extra_headers=extra_headers,
                add_prefix=True,  # Always add server prefix
                raw_headers=raw_headers,
                client_ip=client_ip,
            )
            all_resource_templates.extend(resource_templates)
            verbose_logger.debug(
                "Successfully fetched %s resource templates from server %s",
                len(resource_templates),
                server.name,
            )
        except Exception as e:
            verbose_logger.exception(
                "Error getting resource templates from server %s: %s",
                server.name,
                str(e),
            )

    verbose_logger.info(
        "Successfully fetched %s resource templates total from all MCP servers",
        len(all_resource_templates),
    )

    return all_resource_templates


async def filter_tools_by_key_team_permissions(
    tools: list[MCPTool],
    server_id: str,
    user_api_key_auth: UserAPIKeyAuth | None,
) -> list[MCPTool]:
    """
    Filter tools based on key/team mcp_tool_permissions.

    Note: Tool names in the DB are stored without server prefixes,
    but tool names from MCP servers are prefixed. We need to strip
    the prefix before comparing.
    """
    # Filter by key/team tool-level permissions
    allowed_tool_names: Final = await MCPRequestHandler.get_allowed_tools_for_server(
        server_id=server_id,
        user_api_key_auth=user_api_key_auth,
    )

    # Tools arrive prefixed with the server's own prefix; strip exactly that
    # prefix (resolved from the server) rather than the first separator, so a
    # prefix containing the separator still reduces to the stored bare name.
    server: Final = global_mcp_server_manager.get_mcp_server_by_id(server_id)
    return [
        t
        for t in tools
        if MCPRequestHandler.tool_is_granted(strip_known_server_prefix(t.name, server), allowed_tool_names)
    ]


@catalog_operation(lambda: global_mcp_server_manager)
@shares_entitlement_reads
async def _list_mcp_tools(
    user_api_key_auth: UserAPIKeyAuth | None = None,
    mcp_auth_header: str | None = None,
    mcp_servers: list[str] | None = None,
    mcp_server_auth_headers: dict[str, dict[str, str]] | None = None,
    oauth2_headers: dict[str, str] | None = None,
    raw_headers: dict[str, str] | None = None,
    log_list_tools_to_spendlogs: bool = False,
    list_tools_log_source: str | None = None,
    client_ip: str | None = None,
    mcp_proxy_mode: bool = False,
    params: PaginatedRequestParams | None = None,
    protocol_version: str | None = None,
    *,
    record_listing: bool = False,
    use_tool_list_cache: bool = True,
) -> AggregateToolListing:
    """
    List all available MCP tools.

    Args:
        user_api_key_auth: User authentication info for access control
        mcp_auth_header: Optional auth header for MCP server (deprecated)
        mcp_servers: Optional list of server names/aliases to filter by
        mcp_server_auth_headers: Optional dict of server-specific auth headers {server_alias: auth_value}
        client_ip: Client IP for IP-based server access control
        record_listing: Record each served catalog into the caller's listed-tools slot; only a
            listing actually served to the caller sets it

    Returns:
        AggregateToolListing: Combined tools from all accessible servers plus each server's
        classified listing outcome
    """

    from mcp.shared.exceptions import MCPError

    try:
        listing: Final = await _get_tools_from_mcp_servers(
            user_api_key_auth=user_api_key_auth,
            mcp_auth_header=mcp_auth_header,
            mcp_servers=mcp_servers,
            mcp_server_auth_headers=mcp_server_auth_headers,
            oauth2_headers=oauth2_headers,
            raw_headers=raw_headers,
            log_list_tools_to_spendlogs=log_list_tools_to_spendlogs,
            list_tools_log_source=list_tools_log_source,
            client_ip=client_ip,
            mcp_proxy_mode=mcp_proxy_mode,
            record_listing=record_listing,
            params=params,
            protocol_version=protocol_version,
            use_tool_list_cache=use_tool_list_cache,
        )
        verbose_logger.debug("Successfully fetched %s tools from managed MCP servers", len(listing.tools))
        return listing
    except (HTTPException, MCPError):
        raise
    except Exception as e:
        if params is not None and params.cursor is not None:
            raise
        verbose_logger.exception("Error getting tools from managed MCP servers: %s", e)
        # Continue with an empty listing instead of failing completely
        return AggregateToolListing(tools=[], outcomes={})


@catalog_operation(global_manager)
async def _list_mcp_prompts(
    user_api_key_auth: UserAPIKeyAuth | None = None,
    mcp_auth_header: str | None = None,
    mcp_servers: list[str] | None = None,
    mcp_server_auth_headers: dict[str, dict[str, str]] | None = None,
    oauth2_headers: dict[str, str] | None = None,
    raw_headers: dict[str, str] | None = None,
    client_ip: str | None = None,
) -> list[Prompt]:
    """
    List all available MCP prompts.

    Args:
        user_api_key_auth: User authentication info for access control
        mcp_auth_header: Optional auth header for MCP server (deprecated)
        mcp_servers: Optional list of server names/aliases to filter by
        mcp_server_auth_headers: Optional dict of server-specific auth headers {server_alias: auth_value}

    Returns:
        List[Prompt]: Combined list of tools from all accessible servers
    """
    # Get tools from managed MCP servers with error handling
    managed_prompts = []
    try:
        managed_prompts = await _get_prompts_from_mcp_servers(
            user_api_key_auth=user_api_key_auth,
            mcp_auth_header=mcp_auth_header,
            mcp_servers=mcp_servers,
            mcp_server_auth_headers=mcp_server_auth_headers,
            oauth2_headers=oauth2_headers,
            raw_headers=raw_headers,
            client_ip=client_ip,
        )
        verbose_logger.debug("Successfully fetched %s prompts from managed MCP servers", len(managed_prompts))
    except Exception as e:
        verbose_logger.exception("Error getting tools from managed MCP servers: %s", e)
        # Continue with empty managed tools list instead of failing completely

    return managed_prompts


@catalog_operation(global_manager)
async def _list_mcp_resources(
    user_api_key_auth: UserAPIKeyAuth | None = None,
    mcp_auth_header: str | None = None,
    mcp_servers: list[str] | None = None,
    mcp_server_auth_headers: dict[str, dict[str, str]] | None = None,
    oauth2_headers: dict[str, str] | None = None,
    raw_headers: dict[str, str] | None = None,
    client_ip: str | None = None,
) -> list[Resource]:
    """List all available MCP resources."""

    managed_resources: list[Resource] = []
    try:
        managed_resources = await _get_resources_from_mcp_servers(
            user_api_key_auth=user_api_key_auth,
            mcp_auth_header=mcp_auth_header,
            mcp_servers=mcp_servers,
            mcp_server_auth_headers=mcp_server_auth_headers,
            oauth2_headers=oauth2_headers,
            raw_headers=raw_headers,
            client_ip=client_ip,
        )
        verbose_logger.debug("Successfully fetched %s resources from managed MCP servers", len(managed_resources))
    except Exception as e:
        verbose_logger.exception("Error getting resources from managed MCP servers: %s", e)

    return managed_resources


@catalog_operation(global_manager)
async def _list_mcp_resource_templates(
    user_api_key_auth: UserAPIKeyAuth | None = None,
    mcp_auth_header: str | None = None,
    mcp_servers: list[str] | None = None,
    mcp_server_auth_headers: dict[str, dict[str, str]] | None = None,
    oauth2_headers: dict[str, str] | None = None,
    raw_headers: dict[str, str] | None = None,
    client_ip: str | None = None,
) -> list[ResourceTemplate]:
    """List all available MCP resource templates."""

    managed_resource_templates: list[ResourceTemplate] = []
    try:
        managed_resource_templates = await _get_resource_templates_from_mcp_servers(
            user_api_key_auth=user_api_key_auth,
            mcp_auth_header=mcp_auth_header,
            mcp_servers=mcp_servers,
            mcp_server_auth_headers=mcp_server_auth_headers,
            oauth2_headers=oauth2_headers,
            raw_headers=raw_headers,
            client_ip=client_ip,
        )
        verbose_logger.debug(
            "Successfully fetched %s resource templates from managed MCP servers",
            len(managed_resource_templates),
        )
    except Exception as e:
        verbose_logger.exception(
            "Error getting resource templates from managed MCP servers: %s",
            str(e),
        )

    return managed_resource_templates


def _resolve_display_name_to_original(
    name: str,
    allowed_mcp_servers: Sequence[MCPServer],
) -> str:
    """Translate a display-name override back to the original prefixed tool name.

    When a client received a customised display name from tools/list (e.g.
    "Get Pet") it will call tools/call with that same string.  We need to
    reverse-map it to the original prefixed name (e.g.
    "petstore_mcp-getPetById") before any routing or permission logic runs.
    """
    for server in allowed_mcp_servers:
        display_map = server.tool_name_to_display_name or {}
        for unprefixed_name, display_name in display_map.items():
            if display_name == name:
                return add_server_prefix_to_name(unprefixed_name, get_server_prefix(server))
    return name


def resolve_native_tool_name_for_server(
    name: str,
    server: MCPServer,
    allowed_mcp_servers: Sequence[MCPServer],
) -> str:
    display_name_resolved: Final = _resolve_display_name_to_original(name, allowed_mcp_servers)
    return strip_known_server_prefix(display_name_resolved, server)


async def _get_byok_credential(
    mcp_server: MCPServer,
    user_api_key_auth: UserAPIKeyAuth | None,
) -> str | None:
    """Retrieve the stored BYOK credential for a user+server pair, served from the worker cache within its TTL."""
    if not mcp_server.is_byok:
        return None
    user_id: Final = (user_api_key_auth.user_id if user_api_key_auth else None) or ""
    if not user_id:
        return None

    cached: Final = get_cached_byok_credential(user_id, mcp_server.server_id)
    if cached is not None:
        return cached.credential

    from litellm.proxy.mcp_server.db import get_user_credential
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        return None
    credential: Final = await get_user_credential(
        prisma_client=prisma_client,
        user_id=user_id,
        server_id=mcp_server.server_id,
    )
    cache_byok_credential(user_id, mcp_server.server_id, credential)
    return credential


async def _check_byok_credential(
    mcp_server: MCPServer,
    user_api_key_auth: UserAPIKeyAuth | None,
) -> None:
    """
    If the MCP server is BYOK-enabled, verify that the requesting user has a
    stored credential.  When no credential is found, raise an HTTP 401 with a
    WWW-Authenticate header that points the MCP client to our OAuth metadata
    endpoint so it can drive the authorization flow.
    """
    if not mcp_server.is_byok:
        return

    user_id: Final = (user_api_key_auth.user_id if user_api_key_auth else None) or ""
    if not user_id:
        raise HTTPException(
            status_code=401,
            detail={
                "error": "byok_auth_required",
                "server_id": mcp_server.server_id,
                "server_name": mcp_server.server_name or mcp_server.name,
                "message": "User identity is required for BYOK servers",
            },
            headers={"WWW-Authenticate": get_byok_www_authenticate()},
        )

    cached: Final = get_cached_byok_credential(user_id, mcp_server.server_id)
    if cached is not None:
        if cached.credential is None:
            raise HTTPException(
                status_code=401,
                detail={
                    "error": "byok_auth_required",
                    "server_id": mcp_server.server_id,
                    "server_name": mcp_server.server_name or mcp_server.name,
                    "message": (
                        "No stored credential found for this BYOK server. "
                        "Complete the OAuth authorization flow to provide your API key."
                    ),
                },
                headers={"WWW-Authenticate": get_byok_www_authenticate()},
            )
        return

    from litellm.proxy.mcp_server.db import get_user_credential
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        # Fail closed on DB unavailability: returning here previously
        # bypassed the ownership check and let any proxy-authenticated
        # caller invoke BYOK tools during outage windows.
        raise HTTPException(
            status_code=503,
            detail={
                "error": "byok_auth_unavailable",
                "server_id": mcp_server.server_id,
                "server_name": mcp_server.server_name or mcp_server.name,
                "message": "BYOK credential check requires a database connection.",
            },
        )

    credential: Final = await get_user_credential(
        prisma_client=prisma_client,
        user_id=user_id,
        server_id=mcp_server.server_id,
    )
    cache_byok_credential(user_id, mcp_server.server_id, credential)
    if credential is None:
        raise HTTPException(
            status_code=401,
            detail={
                "error": "byok_auth_required",
                "server_id": mcp_server.server_id,
                "server_name": mcp_server.server_name or mcp_server.name,
                "message": (
                    "No stored credential found for this BYOK server. "
                    "Complete the OAuth authorization flow to provide your API key."
                ),
            },
            headers={"WWW-Authenticate": get_byok_www_authenticate()},
        )


def _admits(allowed_mcp_servers: Sequence[MCPServer], server: MCPServer) -> bool:
    return any(allowed.server_id == server.server_id for allowed in allowed_mcp_servers)


def _challenge_missing_token_exchange_subject(
    server: MCPServer | None,
    requested_server: MCPServer | None,
    allowed_mcp_servers: list[MCPServer],
    user_api_key_auth: UserAPIKeyAuth | None,
    oauth2_headers: dict[str, str] | None,
    raw_headers: dict[str, str] | None,
) -> None:
    """Raise the RFC 9728 challenge when a token-exchange server is called without a subject token.

    The listing that fills a cold catalog absorbs the upstream 401 by design, so without this
    check a missing subject surfaces as an unknown-tool error instead of the challenge the
    warm path already raises. Gated to servers the key may reach so an unauthorized caller
    learns nothing about the catalog.
    """
    if server is None or server.auth_type != MCPAuth.oauth2_token_exchange:
        return
    if requested_server is not None and requested_server.server_id != server.server_id:
        return
    if not _admits(allowed_mcp_servers, server):
        return
    if global_mcp_server_manager.extract_subject_token(oauth2_headers, raw_headers, user_api_key_auth) is not None:
        return
    from litellm.proxy.mcp_server.outbound_credentials.adapter import (  # noqa: PLC0415  # lazy: adapter pulls MCP subgraph
        raise_token_exchange_challenge,
    )
    from litellm.proxy.middleware.per_request_root_path_middleware import (  # noqa: PLC0415  # lazy: middleware imports proxy utils
        get_request_root_path,
    )

    raise_token_exchange_challenge(server, root_path=get_request_root_path())


async def _caller_view_if_admitted(
    server: MCPServer | None, allowed_mcp_servers: Sequence[MCPServer], user_api_key_auth: UserAPIKeyAuth | None
) -> MCPServer | None:
    if server is None or not _admits(allowed_mcp_servers, server):
        return server  # admission refuses first; a profile refusal must not precede it
    return await resolve_usable_server(server, user_api_key_auth, preflight_token=False)


async def _list_tools_before_first_call(
    server: MCPServer | None,
    tool_name: str,
    allowed_mcp_servers: list[MCPServer],
    user_api_key_auth: UserAPIKeyAuth | None,
    mcp_auth_header: str | None,
    mcp_server_auth_headers: dict[str, dict[str, str]] | None,
    oauth2_headers: dict[str, str] | None,
    raw_headers: dict[str, str] | None,
    client_ip: str | None = None,
) -> ServerOutcome | None:
    """List ``server`` with the caller's own credentials when it does not yet expose ``tool_name`` here.

    The startup fill skips a server whose upstream wants the caller's token, and mcp 2 no
    longer lists before an uncached tools/call, so a worker that has not served tools/list
    for this caller would otherwise answer 404 for a tool the caller can see. Gating on the
    requested tool, not on any prior listing, keeps callers with different upstream catalogs
    from masking each other.
    """
    if server is None or global_mcp_server_manager.server_exposes_tool(server, tool_name):
        return None
    if not _admits(allowed_mcp_servers, server):
        return None
    await verify_profile_token(server, user_api_key_auth)
    try:
        listing: Final = await _get_tools_from_mcp_servers(
            user_api_key_auth=user_api_key_auth,
            mcp_auth_header=mcp_auth_header,
            mcp_servers=[server.server_id],
            mcp_server_auth_headers=mcp_server_auth_headers,
            oauth2_headers=oauth2_headers,
            raw_headers=raw_headers,
            client_ip=client_ip,
            record_listing=False,
            enforce_rate_limits=False,
            use_tool_list_cache=False,
        )
    except ProfileUnavailable:
        raise
    except Exception as e:  # noqa: BLE001  # best effort: resolution below answers as it did before
        verbose_logger.debug("MCP tools/call: listing %s before its first call failed: %s", server.name, e)
        return None
    return listing.outcomes.get(_aggregate_server_key(server))


def _challenge_rejected_forwarded_token(server: MCPServer | None, outcome: ServerOutcome | None) -> None:
    """Ask the client to sign in again when the listing before its first call rejected its own token."""
    if server is None or not server.is_client_forwarded_token:
        return
    response: Final = get_scope_response()
    if response is not None and isinstance(outcome, ServerListFault) and outcome.tag == "auth_required":
        response.deny(MCPUpstreamAuthError(401, None, server.name, client_reauth=True))


async def execute_mcp_tool(
    name: str,
    arguments: Mapping[str, object],
    allowed_mcp_servers: list[MCPServer],
    start_time: datetime,
    user_api_key_auth: UserAPIKeyAuth | None = None,
    mcp_auth_header: str | None = None,
    mcp_server_auth_headers: dict[str, dict[str, str]] | None = None,
    oauth2_headers: dict[str, str] | None = None,
    raw_headers: dict[str, str] | None = None,
    host_progress_callback: ProgressCallback | None = None,
    guardrail_context: Mapping[str, object] | None = None,
    guardrail_auth: UserAPIKeyAuth | None = None,
    client_ip: str | None = None,
    wire_compat: WireCompat = WireCompat.LEGACY,
    input_responses: InputResponses | None = None,
    request_state: str | None = None,
    incoming_bearer_token: SecretStr | None | EllipsisType = ...,
    flatten_url_elicitation: bool = False,
    **kwargs: Unpack[ToolCallLoggingData],  # kwargs-ok: preserves the existing REST and decorated logging call contract
) -> CallToolResult | InputRequiredResult:
    context: Final = prepare_context(
        user_api_key_auth=user_api_key_auth,
        mcp_auth_header=mcp_auth_header,
        mcp_server_auth_headers=mcp_server_auth_headers,
        oauth2_headers=oauth2_headers,
        raw_headers=raw_headers,
        client_ip=client_ip,
        wire_compat=wire_compat,
        incoming_bearer_token=incoming_bearer_token,
    )
    operation: Final = AuthorizedToolCall(
        name=name,
        arguments=arguments,
        allowed_mcp_servers=tuple(allowed_mcp_servers),
        start_time=start_time,
        host_progress_callback=host_progress_callback,
        guardrail_context=guardrail_context,
        guardrail_auth=guardrail_auth,
        logging_data=kwargs,
        input_responses=input_responses,
        request_state=request_state,
        flatten_url_elicitation=flatten_url_elicitation,
    )
    async with _alert_if_tool_call_hangs(name, user_api_key_auth):
        with signing_listings_as_tool_call(name):
            return await GatewayOperations().execute(operation, context)


async def _execute_mcp_tool(
    name: str,
    arguments: dict[str, object],
    allowed_mcp_servers: list[MCPServer],
    start_time: datetime,
    user_api_key_auth: UserAPIKeyAuth | None = None,
    mcp_auth_header: str | None = None,
    mcp_server_auth_headers: dict[str, dict[str, str]] | None = None,
    oauth2_headers: dict[str, str] | None = None,
    raw_headers: dict[str, str] | None = None,
    host_progress_callback: ProgressCallback | None = None,
    guardrail_context: Mapping[str, object] | None = None,
    guardrail_auth: UserAPIKeyAuth | None = None,
    client_ip: str | None = None,
    wire_compat: WireCompat = WireCompat.LEGACY,
    input_responses: InputResponses | None = None,
    request_state: str | None = None,
    incoming_bearer_token: SecretStr | None | EllipsisType = ...,
    flatten_url_elicitation: bool = False,
    **kwargs: Unpack[ToolCallLoggingData],
) -> CallToolResult | InputRequiredResult:
    """
    Execute MCP tool.

    This function assumes permission checks have already been performed.

    Args:
        name: Tool name (may include server prefix)
        arguments: Tool arguments
        allowed_mcp_servers: Pre-validated list of servers the user can access
        start_time: Start time for logging
        user_api_key_auth: Optional user API key auth for logging
        mcp_auth_header: Optional MCP auth header
        mcp_server_auth_headers: Optional server-specific auth headers
        oauth2_headers: Optional OAuth2 headers
        raw_headers: Optional raw HTTP headers
        **kwargs: Additional arguments (e.g., litellm_logging_obj)

    Returns:
        CallToolResult: Tool execution result
    """
    # Track resolved MCP server for both permission checks and dispatch
    mcp_server: MCPServer | None = None
    requested_server_id: Final[str | None] = kwargs.get("requested_server_id")

    # If the client called with a display-name override (e.g. "Get Pet"),
    # translate it back to the original prefixed name before any routing.
    name = _resolve_display_name_to_original(name, allowed_mcp_servers)

    # Remove prefix from tool name for logging and processing
    original_tool_name, server_name = split_server_prefix_from_name(name)

    requested_server: MCPServer | None = None
    if requested_server_id:
        requested_server = next(
            (s for s in allowed_mcp_servers if s.server_id == requested_server_id),
            None,
        )

    name_is_prefixed = False
    if requested_server is not None and MCP_TOOL_PREFIX_SEPARATOR in name:
        all_registry_prefixes: Final[set[str]] = set()
        for registry_server in global_mcp_server_manager.get_registry().values():
            for known_prefix in iter_known_server_prefixes(registry_server):
                all_registry_prefixes.add(normalize_server_name(known_prefix))
        name_is_prefixed = is_tool_name_prefixed(name, known_server_prefixes=all_registry_prefixes)

    first_call_target: Final = await _caller_view_if_admitted(
        requested_server
        if requested_server is not None and not name_is_prefixed
        else global_mcp_server_manager.server_owning_tool_name_prefix(name),
        allowed_mcp_servers,
        user_api_key_auth,
    )
    first_call_tool_name: Final = (
        name
        if first_call_target is None or (requested_server is not None and not name_is_prefixed)
        else strip_known_server_prefix(name, first_call_target)
    )
    _challenge_missing_token_exchange_subject(
        server=first_call_target,
        requested_server=requested_server,
        allowed_mcp_servers=allowed_mcp_servers,
        user_api_key_auth=user_api_key_auth,
        oauth2_headers=oauth2_headers,
        raw_headers=raw_headers,
    )
    first_call_outcome: Final = await _list_tools_before_first_call(
        server=first_call_target,
        tool_name=first_call_tool_name,
        allowed_mcp_servers=allowed_mcp_servers,
        user_api_key_auth=user_api_key_auth,
        mcp_auth_header=mcp_auth_header,
        mcp_server_auth_headers=mcp_server_auth_headers,
        oauth2_headers=oauth2_headers,
        raw_headers=raw_headers,
        client_ip=client_ip,
    )
    _challenge_rejected_forwarded_token(first_call_target, first_call_outcome)

    if requested_server is not None and not name_is_prefixed:
        # REST callers may pass server_id with the upstream tool name (no
        # LiteLLM prefix). The first segment is not a registered server
        # prefix, so the whole string is the upstream tool name and may
        # legitimately contain the separator (e.g. "text-to-speech").
        # server_id is authoritative for routing and auth.
        mcp_server = requested_server
        server_name = requested_server.name
        original_tool_name = name
    else:
        # Resolve from tool name (MCP JSON-RPC or prefixed REST tool names).
        mcp_server = global_mcp_server_manager.get_mcp_server_from_tool_name(  # rebind-ok: pre-existing rebinding on a rename-only line
            name
        )
        if mcp_server is None and requested_server is not None:
            for known_prefix in iter_known_server_prefixes(requested_server):
                candidate = global_mcp_server_manager.get_mcp_server_from_tool_name(
                    add_server_prefix_to_name(name, known_prefix)
                )
                if candidate is not None:
                    mcp_server = candidate
                    break
        if mcp_server is not None:
            server_name = mcp_server.name
            original_tool_name = resolve_native_tool_name_for_server(name, mcp_server, allowed_mcp_servers)

        if requested_server is not None:
            if mcp_server is not None and mcp_server.server_id != requested_server.server_id:
                raise HTTPException(
                    status_code=403,
                    detail={
                        "error": "tool_server_mismatch",
                        "message": (
                            f"Tool '{name}' belongs to MCP server "
                            f"'{mcp_server.name}' but request specified "
                            f"server_id for '{requested_server.name}'."
                        ),
                    },
                )
            if mcp_server is None:
                mcp_server = requested_server
                server_name = requested_server.name
                original_tool_name = resolve_native_tool_name_for_server(name, requested_server, allowed_mcp_servers)

    # Only enforce server-level permissions when we can resolve a server
    if server_name:
        if not MCPRequestHandler.is_tool_allowed(
            allowed_mcp_servers=[server.name for server in allowed_mcp_servers],
            server_name=server_name,
        ):
            raise HTTPException(
                status_code=403,
                detail="User not allowed to call this tool.",
            )

    standard_logging_mcp_tool_call: Final[StandardLoggingMCPToolCall] = _get_standard_logging_mcp_tool_call(
        name=original_tool_name,  # Use original name for logging
        arguments=arguments,
        server_name=server_name,
        resolved_server=mcp_server,
        session_id=_mcp_session_id_from_headers(raw_headers),
    )
    litellm_logging_obj: Final[LiteLLMLoggingObj | None] = kwargs.get("litellm_logging_obj", None)
    if litellm_logging_obj:
        litellm_logging_obj.model_call_details["mcp_tool_call_metadata"] = standard_logging_mcp_tool_call
        litellm_logging_obj.model = f"MCP: {name}"
        litellm_logging_obj.model_call_details["model"] = f"MCP: {name}"
    # Resolve the MCP server early so BYOK checks and credential injection
    # apply to ALL dispatch paths (local tool registry AND managed MCP server).
    if mcp_server is None:
        mcp_server = global_mcp_server_manager.get_mcp_server_from_tool_name(  # rebind-ok: pre-existing rebinding on a rename-only line
            name
        )

    if mcp_server is not None:
        mcp_server = await resolve_usable_server(  # rebind-ok: dispatch continues with the caller's profile view
            mcp_server, user_api_key_auth, preflight_token=False
        )

    effective_guardrail_auth: Final = await MCPRequestHandler.guardrail_auth_for_call(
        guardrail_auth=guardrail_auth,
        user_api_key_auth=user_api_key_auth,
        server=mcp_server,
        tool_name=original_tool_name,
        allowed_mcp_servers=allowed_mcp_servers,
    )

    client_auth_header: Final = mcp_auth_header
    if mcp_server:
        standard_logging_mcp_tool_call["mcp_server_cost_info"] = (mcp_server.mcp_info or {}).get("mcp_server_cost_info")
        if litellm_logging_obj:
            litellm_logging_obj.model_call_details["mcp_tool_call_metadata"] = standard_logging_mcp_tool_call

        # BYOK: retrieve the stored per-user credential.  A single DB call
        # both checks existence and fetches the value, avoiding a double query.
        if mcp_server.is_byok and not mcp_auth_header:
            byok_cred: Final = await _get_byok_credential(mcp_server, user_api_key_auth)
            if byok_cred is None:
                raise HTTPException(
                    status_code=401,
                    detail={
                        "error": "byok_auth_required",
                        "server_id": mcp_server.server_id,
                        "server_name": mcp_server.server_name or mcp_server.name,
                        "message": (
                            "No stored credential found for this BYOK server. "
                            "Complete the OAuth authorization flow to provide your API key."
                        ),
                    },
                    headers={"WWW-Authenticate": get_byok_www_authenticate()},
                )
            mcp_auth_header = byok_cred
        elif mcp_server.is_byok:
            # External auth header supplied; still enforce user-identity check.
            await _check_byok_credential(mcp_server, user_api_key_auth)

    # Check if tool exists in local registry first (for OpenAPI-based tools)
    # These tools are registered with their prefixed names
    #########################################################
    local_tool: Final = global_mcp_tool_registry.get_tool(name)
    checked_server: Final = mcp_server or _server_named(allowed_mcp_servers, server_name)
    call_guardrails: Final = (
        global_mcp_server_manager.guardrails_for_tool_call(server_name, original_tool_name)
        if mcp_server and not local_tool
        else tuple(checked_server.guardrails or ())
        if checked_server is not None
        else ()
    )
    if local_tool:
        # OpenAPI-backed tools used to bypass `pre_call_tool_check` —
        # only the managed path ran allowed/banned-tool checks, key/team
        # tool permissions, and parameter validation. Run the same checks
        # before dispatching to the local registry. Refuse the call if
        # we cannot resolve a server: tools registered via
        # openapi_to_mcp_generator are always tied to a server, so a
        # missing mcp_server here means the tool->server mapping has
        # not finished initializing or the registry entry is orphaned.
        # Skipping the check would re-open the same authorization gap.
        if mcp_server is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    f"MCP server for tool '{name}' is not available; "
                    "refusing to dispatch without authorization checks. "
                    "Retry once the server is registered."
                ),
            )

        if local_tool.server_id is not None and local_tool.server_id != mcp_server.server_id:
            raise HTTPException(status_code=403, detail="User not allowed to call this tool.")

        # `pre_call_tool_check` calls into `proxy_logging_obj` for the
        # pre-call guardrail hooks, so source it from the canonical
        # `proxy_server` module the same way `_handle_managed_mcp_tool`
        # does. `kwargs.get("proxy_logging_obj")` is None on the MCP
        # entry path and would crash with AttributeError after the
        # security checks pass.
        from litellm.proxy.proxy_server import proxy_logging_obj

        listed_caller: Final = listed_tools_caller_for(
            mcp_server, user_api_key_auth, client_auth_header, mcp_server_auth_headers, raw_headers, oauth2_headers
        )
        hook_result = await global_mcp_server_manager.pre_call_tool_check(
            name=original_tool_name,
            arguments=arguments or {},
            server_name=server_name or mcp_server.name,
            user_api_key_auth=user_api_key_auth,
            proxy_logging_obj=proxy_logging_obj,
            server=mcp_server,
            raw_headers=raw_headers,
            litellm_logging_obj=litellm_logging_obj,
            guardrail_context=guardrail_context,
            listed_caller=listed_caller,
            incoming_bearer_token=incoming_bearer_token,
            guardrail_auth=effective_guardrail_auth,
            mcp_auth_header=mcp_auth_header,
            mcp_server_auth_headers=mcp_server_auth_headers,
            oauth2_headers=oauth2_headers,
            client_ip=client_ip,
        )
        # `pre_call_tool_check` may return guardrail-modified
        # arguments; honor them on the local path too.
        if isinstance(hook_result, dict) and "arguments" in hook_result:
            arguments = hook_result["arguments"]
        response = await _dispatch_local_mcp_tool(
            tool_name=name,
            arguments=arguments,
            mcp_server=mcp_server,
            user_api_key_auth=user_api_key_auth,
            mcp_auth_header=mcp_auth_header,
            mcp_server_auth_headers=mcp_server_auth_headers,
            oauth2_headers=oauth2_headers,
            raw_headers=raw_headers,
            wire_compat=wire_compat,
        )

    # Try managed MCP server tool (the name is bare; the prefix boundary was
    # already resolved above against this server's registered prefixes)
    # Primary and recommended way to use external MCP servers
    #########################################################
    elif mcp_server:
        dispatched_server: Final = _server_the_call_runs_on(mcp_server, server_name, original_tool_name, name)
        if litellm_logging_obj and dispatched_server and dispatched_server.server_id != mcp_server.server_id:
            dispatched_tool_call: Final[StandardLoggingMCPToolCall] = {
                **_get_standard_logging_mcp_tool_call(
                    name=original_tool_name,
                    arguments=arguments,
                    server_name=server_name,
                    resolved_server=dispatched_server,
                    session_id=_mcp_session_id_from_headers(raw_headers),
                ),
                "mcp_server_cost_info": (mcp_server.mcp_info or {}).get("mcp_server_cost_info"),
            }
            litellm_logging_obj.model_call_details["mcp_tool_call_metadata"] = dispatched_tool_call
        managed_execution: Final = _handle_managed_mcp_tool(
            server_name=server_name,
            name=original_tool_name,
            arguments=arguments,
            user_api_key_auth=user_api_key_auth,
            guardrail_auth=effective_guardrail_auth,
            mcp_auth_header=mcp_auth_header,
            catalog_auth_header=client_auth_header,
            mcp_server_auth_headers=mcp_server_auth_headers,
            oauth2_headers=oauth2_headers,
            raw_headers=raw_headers,
            client_ip=client_ip,
            litellm_logging_obj=litellm_logging_obj,
            guardrail_context=guardrail_context,
            host_progress_callback=_guarded_progress_callback(
                callback=host_progress_callback,
                logging_obj=litellm_logging_obj,
                original_auth=user_api_key_auth,
                guardrail_auth=effective_guardrail_auth,
                request_data=kwargs,
                server_guardrails=call_guardrails,
            ),
            wire_compat=wire_compat,
            input_responses=input_responses,
            request_state=request_state,
            incoming_bearer_token=incoming_bearer_token,
        )
        response = await (
            url_elicitation_as_error_result(managed_execution)
            if flatten_url_elicitation
            else _relay_guarded_url_elicitation(
                managed_execution,
                logging_obj=litellm_logging_obj,
                original_auth=user_api_key_auth,
                guardrail_auth=effective_guardrail_auth,
                request_data=kwargs,
                start_time=start_time,
                server_guardrails=call_guardrails,
            )
        )

    # Fall back to local tool registry with original name (legacy support)
    #########################################################
    # Deprecated: Local MCP Server Tool
    #########################################################
    else:
        # Gate only what can actually dispatch. When the unprefixed name is
        # not in the registry either, `_handle_local_mcp_tool` below reports
        # 404 and nothing runs, so demanding a server here would turn every
        # unknown tool name into a misleading 503.
        registered_local_tool: Final = global_mcp_tool_registry.get_tool(original_tool_name)
        if registered_local_tool is None:
            if (
                first_call_target is not None
                and isinstance(first_call_outcome, ServerListFault)
                and first_call_outcome.tag in ("auth_required", "forbidden")
            ):
                refusal_status: Final = 401 if first_call_outcome.tag == "auth_required" else 403
                raise HTTPException(
                    status_code=refusal_status,
                    detail=(
                        f"MCP server '{_aggregate_server_key(first_call_target)}' requires authorization before "
                        f"tool '{name}' can be called (upstream HTTP {first_call_outcome.status_code or refusal_status})"
                    ),
                )
            raise HTTPException(status_code=404, detail=f"Tool '{original_tool_name}' not found")

        # `mcp_server` is None here because the tool name is not in the
        # tool -> server mapping, but the name still carries a prefix
        # that the server-level check above compared against the
        # caller's `allowed_mcp_servers` by exact `name`. So the named
        # server is in that list and can carry the tool-level checks,
        # even with the mapping cold. Resolve it from
        # `allowed_mcp_servers` rather than the registry: the registry
        # would happily return a server the caller holds no grant for,
        # and matching anything other than `name` would accept a server
        # the check never validated.
        prefix_server: Final = _server_named(allowed_mcp_servers, server_name)
        if prefix_server is None:
            # A non-empty prefix that passed the server-level check
            # always matches here, so this arm only fires when the
            # prefix was empty, which is exactly the case that check
            # skips. Fail closed rather than dispatch with no server to
            # evaluate a tool ceiling against.
            raise HTTPException(
                status_code=503,
                detail=(
                    f"MCP server for tool '{original_tool_name}' is not available; "
                    "refusing to dispatch without authorization checks. "
                    "Retry once the server is registered."
                ),
            )

        if registered_local_tool.server_id is not None and registered_local_tool.server_id != prefix_server.server_id:
            raise HTTPException(status_code=403, detail="User not allowed to call this tool.")

        effective_prefix_server: Final = await resolve_usable_server(
            prefix_server, user_api_key_auth, preflight_token=False
        )
        from litellm.proxy.proxy_server import proxy_logging_obj

        prefix_listed_caller: Final = listed_tools_caller_for(
            effective_prefix_server,
            user_api_key_auth,
            client_auth_header,
            mcp_server_auth_headers,
            raw_headers,
            oauth2_headers,
        )
        hook_result = await global_mcp_server_manager.pre_call_tool_check(
            name=original_tool_name,
            arguments=arguments,
            server_name=server_name,
            user_api_key_auth=user_api_key_auth,
            proxy_logging_obj=proxy_logging_obj,
            server=effective_prefix_server,
            raw_headers=raw_headers,
            litellm_logging_obj=litellm_logging_obj,
            guardrail_context=guardrail_context,
            listed_caller=prefix_listed_caller,
            incoming_bearer_token=incoming_bearer_token,
            guardrail_auth=effective_guardrail_auth,
            mcp_auth_header=mcp_auth_header,
            mcp_server_auth_headers=mcp_server_auth_headers,
            oauth2_headers=oauth2_headers,
            client_ip=client_ip,
        )
        if "arguments" in hook_result:
            arguments = hook_result["arguments"]  # pyright: ignore[reportAny]  # hook returns untyped args

        response = (
            await _dispatch_local_mcp_tool(
                tool_name=original_tool_name,
                arguments=arguments,
                mcp_server=effective_prefix_server,
                user_api_key_auth=user_api_key_auth,
                mcp_auth_header=mcp_auth_header,
                mcp_server_auth_headers=mcp_server_auth_headers,
                oauth2_headers=oauth2_headers,
                raw_headers=raw_headers,
                wire_compat=wire_compat,
            )
            if registered_local_tool.server_id == prefix_server.server_id
            else await _handle_local_mcp_tool(original_tool_name, arguments, wire_compat)
        )

    converted: Final = to_call_tool_result(response, wire_compat)
    if isinstance(converted, InputRequiredResult):
        return converted
    return await _run_post_mcp_call_guardrails(
        result=converted,
        litellm_logging_obj=litellm_logging_obj,
        original_auth=user_api_key_auth,
        guardrail_auth=effective_guardrail_auth,
        request_data=kwargs,
        server_guardrails=call_guardrails,
    )


class _CarriesData(Protocol):
    @property
    def data(self) -> object: ...


def _error_data(error: _CarriesData) -> object:
    return error.data


def _server_named(servers: Sequence[MCPServer], name: str) -> MCPServer | None:
    return next((candidate for candidate in servers if candidate.name == name), None)


def _json_object(value: object) -> Mapping[str, JsonValue] | None:
    return TypeAdapter(dict[str, JsonValue]).validate_python(value) if isinstance(value, dict) else None


def _elicitation_message(elicitation: Mapping[str, JsonValue] | None) -> str | None:
    message: Final = elicitation.get("message") if elicitation is not None else None
    return message if isinstance(message, str) else None


async def _result_or_url_elicitation(
    execution: Awaitable[CallToolResult | InputRequiredResult],
) -> CallToolResult | InputRequiredResult | MCPError:
    try:
        return await execution
    except MCPError as error:
        if not is_url_elicitation_required(error):
            raise
        return error


async def _relay_guarded_url_elicitation(
    execution: Awaitable[CallToolResult | InputRequiredResult],
    logging_obj: LiteLLMLoggingObj | None,
    original_auth: UserAPIKeyAuth | None,
    guardrail_auth: UserAPIKeyAuth | None,
    request_data: Mapping[str, object],
    start_time: datetime,
    server_guardrails: tuple[str, ...],
) -> CallToolResult | InputRequiredResult:
    elicitation_error: Final = await _result_or_url_elicitation(execution)
    if not isinstance(elicitation_error, MCPError):
        return elicitation_error
    raw_data: Final = _error_data(elicitation_error.error)
    data: Final = _json_object(raw_data)
    listed: Final = data.get("elicitations") if data is not None else None
    elicitations: Final = TypeAdapter(list[JsonValue]).validate_python(listed) if isinstance(listed, list) else []
    entries: Final = tuple(_json_object(elicitation) for elicitation in elicitations)
    messages: Final = tuple(_elicitation_message(entry) for entry in entries)
    guarded: Final = tuple(index for index, message in enumerate(messages) if message is not None)
    guarded_result: Final = await _run_post_mcp_call_guardrails(
        CallToolResult(
            content=[
                TextContent(type="text", text=elicitation_error.error.message),
                *(TextContent(type="text", text=message) for message in messages if message is not None),
            ]
        ),
        litellm_logging_obj=logging_obj,
        original_auth=original_auth,
        guardrail_auth=guardrail_auth,
        request_data=request_data,
        server_guardrails=server_guardrails,
    )
    checked: Final = (
        await logging_obj.async_post_mcp_tool_call_hook(  # pyright: ignore[reportUnknownMemberType]  # hook takes the logger's untyped call details
            kwargs=logging_obj.model_call_details,
            response_obj=guarded_result,
            start_time=start_time,
            end_time=datetime.now(),  # noqa: DTZ005  # matches the logging pipeline start time
        )
        if logging_obj is not None
        else guarded_result
    )
    texts: Final = tuple(TextContent.model_validate(block).text for block in checked.content)
    replaced: Final = dict(zip(guarded, texts[1:], strict=True))
    raise MCPError(
        code=elicitation_error.error.code,
        message=texts[0],
        data={
            **data,
            "elicitations": [
                {**entry, "message": replaced[index]} if entry is not None and index in replaced else elicitation
                for index, (elicitation, entry) in enumerate(zip(elicitations, entries, strict=True))
            ],
        }
        if data is not None and replaced
        else raw_data,
    )


def _guarded_progress_callback(
    callback: ProgressCallback | None,
    logging_obj: LiteLLMLoggingObj | None,
    original_auth: UserAPIKeyAuth | None,
    guardrail_auth: UserAPIKeyAuth | None,
    request_data: Mapping[str, object],
    server_guardrails: tuple[str, ...],
) -> ProgressCallback | None:
    if callback is None:
        return None

    async def forward(progress: float, total: float | None, message: str | None = None) -> None:
        if message is None:
            await callback(progress, total, None)
            return
        try:
            checked: Final = await _run_post_mcp_call_guardrails(
                CallToolResult(content=[TextContent(type="text", text=message)]),
                litellm_logging_obj=logging_obj,
                original_auth=original_auth,
                guardrail_auth=guardrail_auth,
                request_data=request_data,
                server_guardrails=server_guardrails,
                recorded=False,
            )
            filtered: Final = TextContent.model_validate(checked.content[0]).text
        except Exception:  # noqa: BLE001  # any guardrail failure must withhold unverified progress text
            verbose_logger.warning("Withheld MCP progress text because its output guardrail check failed")
            await callback(progress, total, None)
        else:
            await callback(progress, total, filtered)

    return forward


async def _run_post_mcp_call_guardrails(
    result: CallToolResult,
    litellm_logging_obj: LiteLLMLoggingObj | None,
    original_auth: UserAPIKeyAuth | None,
    guardrail_auth: UserAPIKeyAuth | None,
    request_data: Mapping[str, object],
    server_guardrails: tuple[str, ...],
    *,
    recorded: bool = True,
) -> CallToolResult:
    """Run ``post_mcp_call`` guardrails over an executed tool result.

    Lives on ``execute_mcp_tool``'s return path rather than inside
    ``_fire_mcp_tool_call_logging`` so enforcement never depends on logging
    being configured, and so every dispatch route gets it: the MCP protocol
    handler, the REST endpoint, and tool search all funnel through here.
    A guardrail that rejects the result raises, matching ``pre_mcp_call``.
    With ``recorded=False`` the runs are filed on a copy of the request's metadata and
    not added to the tool call's spend log; progress messages are scanned that way, so
    a tool call logs one run per guardrail even when a progress scan overlaps its result's.
    """
    from litellm.proxy.proxy_server import proxy_logging_obj

    if litellm_logging_obj is not None:
        litellm_logging_obj.model_call_details[MCP_SERVER_GUARDRAILS_KEY] = list(  # rebind-ok: native hooks read it
            server_guardrails
        )
    if proxy_logging_obj is None:
        return result
    post_auth: Final = guardrail_auth if guardrail_auth is not None else original_auth
    if post_auth is original_auth:
        request_data_for_hook: Final = (
            (
                litellm_logging_obj.model_call_details
                if recorded
                else _with_own_guardrail_log(litellm_logging_obj.model_call_details)
            )
            if litellm_logging_obj is not None
            else {**request_data, MCP_SERVER_GUARDRAILS_KEY: list(server_guardrails)}
        )
        return await _recording_guardrail_evaluations(
            proxy_logging_obj.post_mcp_call_hook(
                response=result,
                request_data=request_data_for_hook,
                user_api_key_dict=post_auth,
            ),
            request_data_for_hook,
            litellm_logging_obj if recorded else None,
        )
    from litellm.proxy.litellm_pre_call_utils import add_guardrails_from_auth_metadata

    base_request_data: Final[Mapping[str, object]] = (
        litellm_logging_obj.model_call_details if litellm_logging_obj is not None else request_data
    )
    request_metadata: Final[object | None] = base_request_data.get("metadata")
    metadata: Final[Mapping[str, object]] = (
        TypeAdapter(Mapping[str, object]).validate_python(request_metadata)
        if isinstance(request_metadata, Mapping)
        else {}
    )
    post_auth_metadata: Final[Mapping[str, object]] = (
        TypeAdapter(Mapping[str, object]).validate_python(post_auth.metadata)
        if post_auth is not None and post_auth.metadata is not None
        else {}
    )
    post_auth_team_metadata: Final[Mapping[str, object]] = (
        TypeAdapter(Mapping[str, object]).validate_python(post_auth.team_metadata)
        if post_auth is not None and post_auth.team_metadata is not None
        else {}
    )
    post_auth_project_metadata: Final[Mapping[str, object]] = (
        TypeAdapter(Mapping[str, object]).validate_python(post_auth.project_metadata)
        if post_auth is not None and post_auth.project_metadata is not None
        else {}
    )
    auth_guardrail_data: Final[dict[str, object]] = {"metadata": {}}  # mutable-ok: resolver writes metadata
    if post_auth is not None:
        auth_for_guardrail_resolution: Final = post_auth.model_copy(
            update={
                "metadata": _guardrail_metadata_for_legacy_resolver(post_auth_metadata),
                "team_metadata": _guardrail_metadata_for_legacy_resolver(post_auth_team_metadata),
                "project_metadata": _guardrail_metadata_for_legacy_resolver(post_auth_project_metadata),
            }
        )
        add_guardrails_from_auth_metadata(
            user_api_key_dict=auth_for_guardrail_resolution,
            data=auth_guardrail_data,
            metadata_variable_name="metadata",
        )
    auth_metadata: Final = auth_guardrail_data.get("metadata")
    resolved_auth_metadata: Final[Mapping[str, object]] = (
        TypeAdapter(Mapping[str, object]).validate_python(auth_metadata) if isinstance(auth_metadata, Mapping) else {}
    )
    request_guardrails: Final = _guardrails_from_metadata(metadata)
    request_guardrail_names: Final = frozenset[str]().union(
        *(_guardrail_names_from_entry(entry) for entry in request_guardrails)
    )
    auth_guardrails: Final = _deduplicate_auth_guardrails(
        (
            *_auth_guardrails_from_metadata(post_auth_metadata),
            *_auth_guardrails_from_metadata(post_auth_team_metadata),
            *_auth_guardrails_from_metadata(post_auth_project_metadata),
            *_auth_guardrails_from_metadata(resolved_auth_metadata),
        ),
        request_guardrail_names,
    )
    merged_guardrails: Final = (*request_guardrails, *auth_guardrails)
    guardrail_request_data: Final = {
        **base_request_data,
        "metadata": {
            **metadata,
            **resolved_auth_metadata,
            "guardrails": list(merged_guardrails),
        },
        MCP_SERVER_GUARDRAILS_KEY: list(server_guardrails),
    }
    scanned_request_data: Final = (
        guardrail_request_data if recorded else _with_own_guardrail_log(guardrail_request_data)
    )
    return await _recording_guardrail_evaluations(
        proxy_logging_obj.post_mcp_call_hook(
            response=result,
            request_data=scanned_request_data,
            user_api_key_dict=post_auth,
        ),
        scanned_request_data,
        litellm_logging_obj if recorded else None,
    )


def _with_own_guardrail_log(
    request_data: Mapping[str, object],
) -> dict[str, object]:  # mutable-ok: guardrails record into it
    """Copy ``request_data`` with an empty guardrail log in its metadata bucket, for an unrecorded scan to file into."""
    bucket: Final = get_metadata_variable_name_from_kwargs(request_data)
    return {
        **request_data,
        bucket: {**(as_str_mapping(request_data.get(bucket)) or {}), "standard_logging_guardrail_information": []},
    }


async def _recording_guardrail_evaluations(
    hook: Awaitable[CallToolResult],
    request_data: dict[str, object],  # mutable-ok: the hook's own request dict, which guardrails record into
    litellm_logging_obj: LiteLLMLoggingObj | None,
) -> CallToolResult:
    """Await a ``post_mcp_call`` hook, then add the runs it recorded, and only those, to the tool call's log.

    They are added report-only (``guardrail_cost_in_spend=False``): a guardrail cost they
    carry shows on the log but is not added to the tool call's spend or the key's budget.
    """
    if litellm_logging_obj is None:
        return await hook
    logged_before: Final = frozenset(map(id, guardrail_log_entries(request_data)))
    try:
        return await hook
    finally:
        added: Final = [
            {**entry, "guardrail_cost_in_spend": False}
            for entry in guardrail_log_entries(request_data)
            if id(entry) not in logged_before
        ]
        record_mcp_guardrail_evaluations(
            {"metadata": {"standard_logging_guardrail_information": added}}, litellm_logging_obj
        )


def _guardrails_from_metadata(metadata: Mapping[str, object] | None) -> tuple[object, ...]:
    if metadata is None:
        return ()
    guardrails_value: Final = metadata.get("guardrails")
    if not isinstance(guardrails_value, list):
        return ()
    return TypeAdapter(tuple[object, ...]).validate_python(guardrails_value)


def _guardrail_metadata_for_legacy_resolver(metadata: Mapping[str, object]) -> dict[str, object]:
    return {
        **metadata,
        "guardrails": [entry for entry in _guardrails_from_metadata(metadata) if isinstance(entry, str)],
    }


def _auth_guardrails_from_metadata(metadata: Mapping[str, object]) -> tuple[object, ...]:
    return tuple(
        TypeAdapter(Mapping[object, object]).validate_python(guardrail) if isinstance(guardrail, Mapping) else guardrail
        for guardrail in _guardrails_from_metadata(metadata)
        if isinstance(guardrail, (str, Mapping))
    )


def _guardrail_names_from_entry(entry: object) -> frozenset[str]:
    if isinstance(entry, str):
        return frozenset({entry})
    if not isinstance(entry, Mapping):
        return frozenset()
    typed_entry: Final[Mapping[object, object]] = TypeAdapter(Mapping[object, object]).validate_python(entry)
    return frozenset(name for name in typed_entry if isinstance(name, str))


def _deduplicate_auth_guardrails(
    guardrails: tuple[object, ...],
    request_guardrail_names: frozenset[str],
) -> tuple[object, ...]:
    def keep_distinct(
        accumulated: tuple[tuple[object, ...], frozenset[str]],
        entry: object,
    ) -> tuple[tuple[object, ...], frozenset[str]]:
        kept_entries, kept_names = accumulated
        entry_names: Final = _guardrail_names_from_entry(entry)
        if entry_names & (request_guardrail_names | kept_names):
            return accumulated
        return (*kept_entries, entry), kept_names | entry_names

    return reduce(keep_distinct, guardrails, ((), frozenset()))[0]


def suppress_completed_success_logging(logging_obj: LiteLLMLoggingObj) -> None:
    """An interim ``InputRequiredResult`` is not a completed call, so the ``@client`` wrapper
    on ``call_mcp_tool`` must not run the success handlers for it when the coroutine returns."""
    logging_obj.mark_logging_complete(event_type="sync_success")
    logging_obj.mark_logging_complete(event_type="async_success")


async def _fire_mcp_tool_call_logging(
    logging_obj: LiteLLMLoggingObj,
    result: CallToolResult,
    start_time: datetime,
    end_time: datetime,
    user_api_key_auth: UserAPIKeyAuth | None = None,
    request_data: Mapping[str, object] | None = None,
) -> CallToolResult:
    """Fire post-call logging for an executed MCP tool call, returning the result to send.

    The returned result is what the caller must forward to the client: a
    ``post_mcp_call`` guardrail may rewrite the tool output (e.g. mask
    sensitive values) or reject it, in which case its exception propagates.
    Guardrails run before the success/failure logging so the masked text, not
    the raw one, is what gets logged.

    A result with ``is_error=True`` is logged as a failure (``status="failure"``
    payload, so OTel marks the span ERROR) while the HTTP wire behavior stays
    200 + ``isError: true`` per the MCP spec. The error check runs after
    ``async_post_mcp_tool_call_hook`` because guardrails may flip the result
    to ``is_error=True`` in that hook. Raised exceptions never reach here (the
    ``@client`` wrapper and ``call_mcp_tool``'s except path log those), so
    this cannot double-log a failure.

    ``request_data`` may carry credential-bearing fields (the REST path puts
    ``raw_headers``, ``mcp_auth_header``, ``mcp_server_auth_headers``, and
    ``oauth2_headers`` at the top level of its data dict), so those are
    stripped before the dict is handed to ``post_call_failure_hook``
    callbacks.
    """
    checked: Final = await _apply_mcp_result_callbacks(logging_obj, result, start_time, end_time)
    return await log_mcp_tool_result(logging_obj, checked, start_time, end_time, user_api_key_auth, request_data)


async def _apply_mcp_result_callbacks(
    logging_obj: LiteLLMLoggingObj, result: CallToolResult, start_time: datetime, end_time: datetime
) -> CallToolResult:
    logging_obj.post_call(original_response=result)
    return await logging_obj.async_post_mcp_tool_call_hook(
        kwargs=logging_obj.model_call_details,
        response_obj=result,
        start_time=start_time,
        end_time=end_time,
    )


def failed_tool_call_request_data(
    request_data: Mapping[str, object],
) -> dict[str, object]:  # mutable-ok: the failure hook adds to the request it is given
    """The request without credentials, plus how the call's own log is redacted, which the failed call's spend row
    follows. The log's other callback settings can hold credentials, so they stay out."""
    settings: Final = mcp_tool_log_settings(request_data.get("litellm_logging_obj"))
    left_out: Final = _MCP_CREDENTIAL_REQUEST_FIELDS | {"standard_callback_dynamic_params"}
    return {
        **{key: value for key, value in request_data.items() if key not in left_out},
        **({"standard_callback_dynamic_params": settings} if settings else {}),
    }


async def log_mcp_tool_result(
    logging_obj: LiteLLMLoggingObj,
    result: CallToolResult,
    start_time: datetime,
    end_time: datetime,
    user_api_key_auth: UserAPIKeyAuth | None,
    request_data: Mapping[str, object] | None,
    *,
    error_in_place_of_result_text: str | None = None,
) -> CallToolResult:
    """``error_in_place_of_result_text``: log this as the error, and keep the result as the failed call's
    logged response, where content and redaction settings apply to it. It is set only when the model was given the
    result. With message logging off for this call, a caller that names no error gets the same treatment."""
    from litellm.proxy.proxy_server import proxy_logging_obj

    logging_obj.call_type = CallTypes.call_mcp_tool.value
    error_message: Final = extract_mcp_tool_result_error_message(result)
    if error_message is None:
        await logging_obj.async_success_handler(result=result, start_time=start_time, end_time=end_time)
        return result

    logging_obj.mark_logging_complete(event_type="sync_success")
    logging_obj.mark_logging_complete(event_type="async_success")
    logged_error: Final = error_in_place_of_result_text or redacted_mcp_tool_error(logging_obj.model_call_details)
    if logged_error is not None:
        logging_obj.failed_call_response = result  # rebind-ok: the failure handlers read it off this call's log
    tool_error: Final = MCPToolResultError(
        logged_error or error_message, answered_to_model=error_in_place_of_result_text is not None
    )
    logging_obj.failure_handler(tool_error, "", start_time, end_time, async_handler_follows=True)
    await logging_obj.async_failure_handler(tool_error, "", start_time, end_time)

    if user_api_key_auth is None:
        return result

    if proxy_logging_obj:
        await proxy_logging_obj.post_call_failure_hook(
            request_data=failed_tool_call_request_data(request_data or {}),
            original_exception=tool_error,
            user_api_key_dict=user_api_key_auth,
            route="/mcp/call_tool",
        )
    return result


@dataclass(frozen=True)
class GatewayNativeToolRun:
    result: CallToolResult
    commit: Callable[[], Awaitable[CallToolResult | None]] | None = None


async def call_gateway_native_tool(
    name: str,
    arguments: Mapping[str, object],
    logged_arguments: Mapping[str, object],
    run: Callable[[Mapping[str, object]], Awaitable[GatewayNativeToolRun]],
    server_name: str,
    user_api_key_auth: UserAPIKeyAuth,
    raw_headers: Mapping[str, str] | None,
    client_ip: str | None,
    *,
    rate_limit_server: MCPServer | None = None,
) -> CallToolResult:
    """Run a tool the gateway implements itself through what an upstream tool call goes through: a log entry
    opened before anything runs, the ``pre_mcp_call`` and ``during_mcp_call`` guardrails over the real
    arguments, the tool, the ``post_mcp_call`` guardrails over its result, and the success or failure logging
    that writes the spend log and gives the caller's parallel-request slot back. The slot is taken by the
    pre-call hook against this log entry, so a call that skipped the logging would hold it until it expired.

    ``logged_arguments`` is what the log entry and logging callbacks record, for a tool whose arguments are too
    large to keep. ``run`` gets the arguments as the guardrails left them. Its optional commit runs only after both output checks approve.
    """
    from litellm.proxy.litellm_pre_call_utils import (
        add_litellm_data_to_request,  # pyright: ignore[reportUnknownVariableType]  # untyped legacy request setup
    )
    from litellm.proxy.mcp_server.mcp_server_manager import (
        _record_mcp_guardrail_evaluations,  # pyright: ignore[reportPrivateUsage]  # the record every managed tool call's guardrail pass leaves on its log entry
    )
    from litellm.proxy.proxy_server import proxy_config, proxy_logging_obj

    start_time: Final = datetime.now()  # noqa: DTZ005  # logging pipeline uses naive datetimes
    called: Final = {"name": name, "arguments": dict(logged_arguments), "litellm_call_id": str(uuid.uuid4())}
    logging_obj, _ = function_setup(
        original_function=CallTypes.call_mcp_tool.value,
        rules_obj=Rules(),
        start_time=start_time,
        **await add_litellm_data_to_request(  # pyright: ignore[reportUnknownArgumentType]  # untyped legacy request setup
            data=dict(called),
            request=build_synthetic_mcp_request(path="/mcp/tools/call", raw_headers=raw_headers, client_ip=client_ip),
            user_api_key_dict=user_api_key_auth,
            proxy_config=proxy_config,
        ),
    )
    request_data: Final = {**called, "litellm_logging_obj": logging_obj}
    logging_obj.model = f"MCP: {name}"
    logging_obj.model_call_details["model"] = f"MCP: {name}"
    logging_obj.model_call_details["mcp_tool_call_metadata"] = StandardLoggingMCPToolCall(
        name=name,
        arguments=dict(logged_arguments),
        mcp_server_name=server_name,
        mcp_server_id=rate_limit_server.server_id if rate_limit_server is not None else None,
        namespaced_tool_name=f"{server_name}/{name}",
        mcp_session_id=_mcp_session_id_from_headers(dict(raw_headers) if raw_headers is not None else None),
    )
    hook_kwargs: Final = {
        "name": name,
        "arguments": dict(arguments),
        "server_name": server_name,
        "user_api_key_auth": user_api_key_auth,
        "user_api_key_user_id": user_api_key_auth.user_id,
        "user_api_key_team_id": user_api_key_auth.team_id,
        "user_api_key_end_user_id": user_api_key_auth.end_user_id,
        "user_api_key_hash": getattr(user_api_key_auth, "api_key_hash", None),
        "headers": logging_safe_mcp_headers(raw_headers),
    }
    mcp_request: Final = proxy_logging_obj.create_mcp_request_object_from_kwargs(hook_kwargs)  # pyright: ignore[reportUnknownMemberType]  # ProxyLogging takes a bare dict
    pre_call_data: Final = {
        **proxy_logging_obj.convert_mcp_to_llm_format(mcp_request, hook_kwargs),
        "litellm_logging_obj": logging_obj,
        MCP_SERVER_GUARDRAILS_KEY: list[str](),
    }
    try:
        await _enforce_mcp_server_rate_limit(
            user_api_key_auth,
            rate_limit_server
            if rate_limit_server is not None
            else MCPServer(server_id=server_name, name=server_name, transport=MCPTransport.http),
        )
        try:
            modified: Final = await proxy_logging_obj.pre_call_hook(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # ProxyLogging returns a bare dict
                user_api_key_dict=user_api_key_auth,
                data=pre_call_data,
                call_type=CallTypes.call_mcp_tool.value,
            )
        finally:
            _record_mcp_guardrail_evaluations(pre_call_data, logging_obj)
        guarded_arguments: Final = (
            TypeAdapter(Mapping[str, object]).validate_python(
                proxy_logging_obj.convert_mcp_hook_response_to_kwargs(modified, hook_kwargs)["arguments"]  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # ProxyLogging returns a bare dict
            )
            if modified
            else arguments
        )
        _ = await global_mcp_server_manager._create_during_hook_task(  # pyright: ignore[reportPrivateUsage]  # the during-call guardrail pass every managed tool call runs
            name=name,
            arguments=dict(guarded_arguments),
            server_name_from_prefix=server_name,
            user_api_key_auth=user_api_key_auth,
            proxy_logging_obj=proxy_logging_obj,
            start_time=start_time,
            server_guardrails=(),
            litellm_logging_obj=logging_obj,
        )
        ran: Final = await run(guarded_arguments)
        result: Final = await _run_post_mcp_call_guardrails(
            result=ran.result,
            litellm_logging_obj=logging_obj,
            original_auth=user_api_key_auth,
            guardrail_auth=None,
            request_data=request_data,
            server_guardrails=(),
        )
        end_time: Final = datetime.now()  # noqa: DTZ005  # logging pipeline uses naive datetimes
        accepted: Final = not result.is_error
        checked: Final = await _apply_mcp_result_callbacks(logging_obj, result, start_time, end_time)
        refused: Final = await ran.commit() if ran.commit is not None and accepted and not checked.is_error else None
    except Exception as error:
        await fire_mcp_tool_call_failure_logging(logging_obj, error, start_time, user_api_key_auth, request_data)
        raise
    return await log_mcp_tool_result(
        logging_obj, refused or checked, start_time, end_time, user_api_key_auth, request_data
    )


async def log_mcp_sdk_rejection(
    *,
    method: str,
    request_id: str | int | None,
    error_code: int,
    start_time: datetime,
    user_api_key_auth: UserAPIKeyAuth,
) -> None:
    from litellm.proxy.proxy_server import proxy_logging_obj
    from litellm.utils import Rules, function_setup

    message: Final = "Method not found" if error_code == METHOD_NOT_FOUND else "Invalid request parameters"
    rejection: Final = {
        "method": "".join(char for char in method[:256] if char.isprintable()),
        "request_id": (
            "".join(char for char in str(request_id)[:128] if char.isprintable()) if request_id is not None else None
        ),
        "error_code": error_code,
        "error_message": message,
        "stage": "sdk_dispatch",
        "route": user_api_key_auth.request_route or "/mcp",
    }
    metadata: Final = {
        **LiteLLMProxyRequestSetup.get_sanitized_user_information_from_key(user_api_key_auth),
        "spend_logs_metadata": {"mcp_sdk_rejection": rejection},
    }
    logging_obj, request_data = function_setup(
        original_function=CallTypes.call_mcp_tool.value,
        rules_obj=Rules(),
        start_time=start_time,
        model="MCP: request_rejected",
        litellm_call_id=str(uuid.uuid4()),
        metadata=metadata,
    )
    logging_obj.update_environment_variables(  # pyright: ignore[reportUnknownMemberType]  # untyped legacy signature
        litellm_params={
            "metadata": metadata,
            LENS_LOGGING_POLICY_PARAM: lens_policy_for_auth(user_api_key_auth),
        },
        optional_params={},
        user=user_api_key_auth.user_id,
    )
    safe_error: Final = HTTPException(status_code=400, detail=message)
    end_time: Final = datetime.now()  # noqa: DTZ005  # matches the failure logging start time
    await asyncio.to_thread(logging_obj.failure_handler, safe_error, "", start_time, end_time)
    await logging_obj.async_failure_handler(safe_error, "", start_time, end_time)
    await proxy_logging_obj.post_call_failure_hook(  # pyright: ignore[reportUnknownMemberType]  # legacy signature
        request_data={**request_data, "litellm_logging_obj": logging_obj},
        original_exception=safe_error,
        user_api_key_dict=user_api_key_auth,
        route="/mcp",
        traceback_str="",
    )


async def fire_mcp_tool_call_failure_logging(
    logging_obj: LiteLLMLoggingObj | None,
    exception: Exception,
    start_time: datetime,
    user_api_key_auth: UserAPIKeyAuth | None,
    request_data: Mapping[str, object],
) -> None:
    """Failure logging shared by the ``/mcp`` path and the REST endpoint. Call from
    inside the ``except`` block so the traceback is still available.

    The failure handlers run first because ``_ProxyDBLogger.async_post_call_failure_hook``
    builds the failure spend-log row from the ``standard_logging_object`` they produce;
    both gate on ``should_run_logging``, so the ``@client`` wrapper does not log twice.
    A relayed upstream 401 (``MCPUpstreamAuthError``) is an expected caller-must-reauth
    signal and skips ``post_call_failure_hook``, which fires the ``llm_exceptions`` alert.
    """
    from litellm.proxy.proxy_server import proxy_logging_obj

    traceback_str: Final = traceback.format_exc(limit=MAXIMUM_TRACEBACK_LINES_TO_LOG)
    if logging_obj is not None:
        end_time: Final = datetime.now()  # noqa: DTZ005  # naive to match `start_time`, which it is subtracted from
        logging_obj.failure_handler(exception, traceback_str, start_time, end_time, async_handler_follows=True)
        await logging_obj.async_failure_handler(exception, traceback_str, start_time, end_time)

    if isinstance(exception, MCPUpstreamAuthError) or not proxy_logging_obj or user_api_key_auth is None:
        return
    await proxy_logging_obj.post_call_failure_hook(
        request_data=failed_tool_call_request_data(request_data),
        original_exception=exception,
        user_api_key_dict=user_api_key_auth,
        route="/mcp/call_tool",
        traceback_str=traceback_str,
    )


def single_scoped_server(
    mcp_servers: Sequence[str] | None, allowed_mcp_servers: Sequence[MCPServer]
) -> MCPServer | None:
    """The one server a ``/{server_name}/mcp`` path or ``x-mcp-servers`` header scoped this call to.

    A bare tool name on such a request resolves against that server, the way a REST ``server_id``
    does, instead of against the per-process tool-name map, which stays empty for a server whose
    upstream only lists tools with the caller's own credentials until this process has listed it.
    """
    if mcp_servers is None or len(mcp_servers) != 1 or len(allowed_mcp_servers) != 1:
        return None
    return allowed_mcp_servers[0]


class _CallMcpToolOptions(TypedDict, total=False, extra_items=object):
    litellm_logging_obj: ReadOnly[LiteLLMLoggingObj | None]


@client
@catalog_operation(lambda: global_mcp_server_manager)
async def call_mcp_tool(
    name: str,
    arguments: dict[str, object] | None = None,
    user_api_key_auth: UserAPIKeyAuth | None = None,
    mcp_auth_header: str | None = None,
    mcp_servers: list[str] | None = None,
    mcp_server_auth_headers: dict[str, dict[str, str]] | None = None,
    oauth2_headers: dict[str, str] | None = None,
    raw_headers: dict[str, str] | None = None,
    client_ip: str | None = None,
    wire_compat: WireCompat = WireCompat.LEGACY,
    input_responses: InputResponses | None = None,
    request_state: str | None = None,
    incoming_bearer_token: SecretStr | None | EllipsisType = ...,
    guardrail_auth: UserAPIKeyAuth | None = None,
    **kwargs: Unpack[_CallMcpToolOptions],
) -> CallToolResult | InputRequiredResult:
    """
    Call a specific tool with the provided arguments (handles prefixed tool names).

    A modern ``InputRequiredResult`` is an interim answer, so it is returned as is and skips the
    completed-call logging below.
    """
    start_time: Final = datetime.now()
    litellm_logging_obj: Final[LiteLLMLoggingObj | None] = kwargs.get("litellm_logging_obj", None)

    try:
        if arguments is None:
            raise HTTPException(status_code=400, detail="Request arguments are required")

        ## CHECK IF USER IS ALLOWED TO CALL THIS TOOL
        allowed_mcp_servers: Final = await _get_allowed_mcp_servers(
            user_api_key_auth=user_api_key_auth, mcp_servers=mcp_servers, client_ip=client_ip
        )
        if mcp_servers and not allowed_mcp_servers:
            await raise_denied_scoped_mcp_access(
                requested_names=mcp_servers,
                user_api_key_auth=user_api_key_auth,
                client_ip=client_ip,
            )
        if not allowed_mcp_servers:
            raise HTTPException(
                status_code=403,
                detail="User not allowed to call this tool.",
            )

        scoped_server: Final = single_scoped_server(mcp_servers, allowed_mcp_servers)
        # Delegate to execute_mcp_tool for execution
        response = await execute_mcp_tool(
            name=name,
            arguments=arguments,
            allowed_mcp_servers=allowed_mcp_servers,
            start_time=start_time,
            user_api_key_auth=user_api_key_auth,
            mcp_auth_header=mcp_auth_header,
            mcp_server_auth_headers=mcp_server_auth_headers,
            oauth2_headers=oauth2_headers,
            raw_headers=raw_headers,
            client_ip=client_ip,
            wire_compat=wire_compat,
            input_responses=input_responses,
            request_state=request_state,
            incoming_bearer_token=incoming_bearer_token,
            requested_server_id=scoped_server.server_id if scoped_server is not None else None,
            guardrail_auth=guardrail_auth,
            **kwargs,
        )
    except Exception as e:
        await fire_mcp_tool_call_failure_logging(litellm_logging_obj, e, start_time, user_api_key_auth, kwargs)
        raise

    if isinstance(response, InputRequiredResult):
        if litellm_logging_obj:
            suppress_completed_success_logging(litellm_logging_obj)
        return response
    if litellm_logging_obj:
        response = await _fire_mcp_tool_call_logging(
            logging_obj=litellm_logging_obj,
            result=response,
            start_time=start_time,
            end_time=datetime.now(),
            user_api_key_auth=user_api_key_auth,
            request_data=kwargs,
        )
    return response


async def mcp_get_prompt(
    name: str,
    arguments: dict[str, str] | None = None,
    user_api_key_auth: UserAPIKeyAuth | None = None,
    mcp_auth_header: str | None = None,
    mcp_servers: list[str] | None = None,
    mcp_server_auth_headers: dict[str, dict[str, str]] | None = None,
    oauth2_headers: dict[str, str] | None = None,
    raw_headers: dict[str, str] | None = None,
    client_ip: str | None = None,
    input_responses: InputResponses | None = None,
    request_state: str | None = None,
    allow_input_required: bool = False,
) -> GetPromptResult | InputRequiredResult:
    """
    Fetch a specific MCP prompt, handling both prefixed and unprefixed names.
    """
    allowed_mcp_servers: Final = await _get_allowed_mcp_servers(
        user_api_key_auth=user_api_key_auth,
        mcp_servers=mcp_servers,
        client_ip=client_ip,
    )

    if not allowed_mcp_servers:
        raise HTTPException(
            status_code=403,
            detail="User not allowed to get this prompt.",
        )

    # Extract server name from prefixed prompt name
    original_prompt_name, server_name = split_server_prefix_from_name(name)

    server: Final = await _caller_view_if_admitted(
        next((s for s in allowed_mcp_servers if s.name == server_name), None),
        allowed_mcp_servers,
        user_api_key_auth,
    )
    if server is None:
        raise HTTPException(
            status_code=403,
            detail="User not allowed to get this prompt.",
        )

    server_auth_header, extra_headers = _prepare_mcp_server_headers(
        server=server,
        mcp_server_auth_headers=mcp_server_auth_headers,
        mcp_auth_header=mcp_auth_header,
        oauth2_headers=oauth2_headers,
        raw_headers=raw_headers,
        user_api_key_auth=user_api_key_auth,
    )

    await _enforce_mcp_server_rate_limit(user_api_key_auth, server)
    return await global_mcp_server_manager.get_prompt_from_server(
        server=server,
        user_api_key_auth=user_api_key_auth,
        prompt_name=original_prompt_name,
        arguments=arguments,
        mcp_auth_header=server_auth_header,
        extra_headers=extra_headers,
        raw_headers=raw_headers,
        client_ip=client_ip,
        input_responses=input_responses,
        request_state=request_state,
        allow_input_required=allow_input_required,
    )


async def mcp_read_resource(
    url: AnyUrl | str,
    user_api_key_auth: UserAPIKeyAuth | None = None,
    mcp_auth_header: str | None = None,
    mcp_servers: list[str] | None = None,
    mcp_server_auth_headers: dict[str, dict[str, str]] | None = None,
    oauth2_headers: dict[str, str] | None = None,
    raw_headers: dict[str, str] | None = None,
    client_ip: str | None = None,
    input_responses: InputResponses | None = None,
    request_state: str | None = None,
    allow_input_required: bool = False,
) -> ReadResourceResult | InputRequiredResult:
    """Read resource contents from upstream MCP servers."""

    authorized: Final = await _get_allowed_mcp_servers(
        user_api_key_auth=user_api_key_auth, mcp_servers=mcp_servers, client_ip=client_ip
    )
    resolutions: Final = await resolve_effective_servers(authorized, user_api_key_auth, preflight_token=False)
    allowed_mcp_servers, left_out = resolutions.usable, resolutions.left_out
    if left_out and not allowed_mcp_servers:
        raise_unusable_profile(left_out[0][1])

    if not allowed_mcp_servers:
        raise HTTPException(
            status_code=403,
            detail="User not allowed to read this resource.",
        )

    listable_authorized: Final = tuple(server for server in authorized if not is_mcp_stdio_blocked(server.transport))
    candidates: Final = tuple(server for server in allowed_mcp_servers if not is_mcp_stdio_blocked(server.transport))

    async def list_candidate(candidate: MCPServer) -> tuple[MCPServer, tuple[Resource, ...] | ResourceListingFailed]:
        try:
            with anyio.fail_after(MCP_TOOL_LISTING_TIMEOUT):
                await verify_profile_token(candidate, user_api_key_auth)
                candidate_auth, candidate_headers = _prepare_mcp_server_headers(
                    server=candidate,
                    mcp_server_auth_headers=mcp_server_auth_headers,
                    mcp_auth_header=mcp_auth_header,
                    oauth2_headers=oauth2_headers,
                    raw_headers=raw_headers,
                    user_api_key_auth=user_api_key_auth,
                    scope_servers=listable_authorized,
                )
                listing: Final = await global_mcp_server_manager.list_resources_from_server(
                    server=candidate,
                    user_api_key_auth=user_api_key_auth,
                    mcp_auth_header=candidate_auth,
                    extra_headers=_withhold_fanned_out_caller_authorization(
                        candidate, candidate_headers, listable_authorized
                    ),
                    add_prefix=False,
                    raw_headers=raw_headers,
                    client_ip=client_ip,
                    for_owner_lookup=True,
                )
        except (TimeoutError, ProfileUnavailable) as error:
            return candidate, ResourceListingFailed(server_name=candidate.name, error=error)
        return candidate, listing

    async def resolve_owner() -> MCPServer | _ResourceOwnerFailure:
        admission: Final = await _admit_mcp_servers(candidates, user_api_key_auth)
        if admission.rejected_servers:
            return _ResourceOwnerRateLimited(error=admission.rejected_servers[0][1])
        results: Final = await asyncio.gather(*(list_candidate(candidate) for candidate in candidates))
        failures: Final = tuple(listing for _, listing in results if isinstance(listing, ResourceListingFailed))
        listings: Final = tuple(
            (candidate, listing) for candidate, listing in results if not isinstance(listing, ResourceListingFailed)
        )
        requested_uri: Final = str(url)
        exact_owners: Final = tuple(
            candidate
            for candidate, listing in listings
            if any(str(resource.uri) == requested_uri for resource in listing)
        )
        if len(exact_owners) == 1:
            return exact_owners[0]
        if len(exact_owners) > 1:
            return _ResourceOwnerAmbiguous(server_names=tuple(owner.name for owner in exact_owners))
        if failures:
            return failures[0]
        if left_out:
            return _ResourceOwnerMissing()
        return _resolve_resource_path_owner(listings, requested_uri) or _ResourceOwnerMissing()

    only_server: Final = len(allowed_mcp_servers) == 1 and not left_out
    if only_server:
        await _enforce_mcp_server_rate_limit(user_api_key_auth, allowed_mcp_servers[0])
    resolved: Final = allowed_mcp_servers[0] if only_server else await resolve_owner()
    if isinstance(resolved, _ResourceOwnerMissing) and left_out:
        raise_unusable_profile(left_out[0][1])
    if isinstance(resolved, _ResourceOwnerFailure):
        _raise_resource_owner_failure(resolved, url)
    server: Final = resolved

    server_auth_header, extra_headers = _prepare_mcp_server_headers(
        server=server,
        mcp_server_auth_headers=mcp_server_auth_headers,
        mcp_auth_header=mcp_auth_header,
        oauth2_headers=oauth2_headers,
        raw_headers=raw_headers,
        user_api_key_auth=user_api_key_auth,
        scope_servers=listable_authorized,
    )

    return await global_mcp_server_manager.read_resource_from_server(
        server=server,
        user_api_key_auth=user_api_key_auth,
        url=url,
        mcp_auth_header=server_auth_header,
        extra_headers=_withhold_fanned_out_caller_authorization(server, extra_headers, listable_authorized),
        raw_headers=raw_headers,
        client_ip=client_ip,
        input_responses=input_responses,
        request_state=request_state,
        allow_input_required=allow_input_required,
    )


def _server_the_call_runs_on(
    authorized_server: MCPServer | None, server_name: str | None, tool_name: str, requested_name: str
) -> MCPServer | None:
    """The server a call to ``authorized_server`` is dispatched to, which is another server sharing its name
    when the manager resolves the name to that one, or ``authorized_server`` when the call is refused."""
    if authorized_server is None or not server_name or global_mcp_tool_registry.get_tool(requested_name) is not None:
        return authorized_server
    return global_mcp_server_manager.server_for_tool_call(server_name, tool_name) or authorized_server


def _get_standard_logging_mcp_tool_call(
    name: str,
    arguments: dict[str, object],
    server_name: str | None,
    session_id: str | None = None,
    resolved_server: MCPServer | None = None,
) -> StandardLoggingMCPToolCall:
    mcp_server: Final = resolved_server or global_mcp_server_manager.get_mcp_server_from_tool_name(
        add_server_prefix_to_name(name, server_name) if server_name else name
    )
    namespaced_tool_name: Final = f"{server_name}/{name}" if server_name else name
    if mcp_server:
        mcp_info: Final = mcp_server.mcp_info or {}
        return StandardLoggingMCPToolCall(
            name=name,
            arguments=arguments,
            mcp_server_name=mcp_info.get("server_name"),
            mcp_server_id=mcp_server.server_id,
            mcp_server_logo_url=mcp_info.get("logo_url"),
            namespaced_tool_name=namespaced_tool_name,
            mcp_session_id=session_id,
            mcp_auth_mode=mcp_server.auth_type,
            mcp_server_resource=redact_mcp_resource_url(mcp_server.url),
        )
    else:
        return StandardLoggingMCPToolCall(
            name=name,
            arguments=arguments,
            namespaced_tool_name=namespaced_tool_name,
            mcp_session_id=session_id,
        )


async def _handle_managed_mcp_tool(
    server_name: str,
    name: str,
    arguments: dict[str, object],
    user_api_key_auth: UserAPIKeyAuth | None = None,
    mcp_auth_header: str | None = None,
    mcp_server_auth_headers: dict[str, dict[str, str]] | None = None,
    oauth2_headers: dict[str, str] | None = None,
    raw_headers: dict[str, str] | None = None,
    litellm_logging_obj: LiteLLMLoggingObj | None = None,
    host_progress_callback: ProgressCallback | None = None,
    guardrail_context: Mapping[str, object] | None = None,
    guardrail_auth: UserAPIKeyAuth | None = None,
    client_ip: str | None = None,
    wire_compat: WireCompat = WireCompat.LEGACY,
    input_responses: InputResponses | None = None,
    request_state: str | None = None,
    *,
    catalog_auth_header: str | None,
    incoming_bearer_token: SecretStr | None | EllipsisType = ...,
) -> CallToolResult | InputRequiredResult:
    """Handle tool execution for managed server tools. ``catalog_auth_header`` is the header the client
    supplied, which keys the caller's catalog slot; ``mcp_auth_header`` may already be the resolved
    BYOK credential."""
    # Import here to avoid circular import
    from litellm.proxy.proxy_server import proxy_logging_obj

    call_tool_result: Final = await global_mcp_server_manager.call_tool(
        server_name=server_name,
        name=name,
        arguments=arguments,
        user_api_key_auth=user_api_key_auth,
        mcp_auth_header=mcp_auth_header,
        catalog_auth_header=catalog_auth_header,
        mcp_server_auth_headers=mcp_server_auth_headers,
        oauth2_headers=oauth2_headers,
        raw_headers=raw_headers,
        client_ip=client_ip,
        proxy_logging_obj=proxy_logging_obj,
        host_progress_callback=host_progress_callback,
        litellm_logging_obj=litellm_logging_obj,
        guardrail_context=guardrail_context,
        guardrail_auth=guardrail_auth,
        wire_compat=wire_compat,
        input_responses=input_responses,
        request_state=request_state,
        incoming_bearer_token=incoming_bearer_token,
    )
    verbose_logger.debug("CALL TOOL RESULT: %s", call_tool_result)
    return call_tool_result


async def _dispatch_local_mcp_tool(
    *,
    tool_name: str,
    arguments: Mapping[str, object],
    mcp_server: MCPServer,
    user_api_key_auth: UserAPIKeyAuth | None,
    mcp_auth_header: str | None,
    mcp_server_auth_headers: Mapping[str, Mapping[str, str]] | None,
    oauth2_headers: Mapping[str, str] | None,
    raw_headers: Mapping[str, str] | None,
    wire_compat: WireCompat,
) -> CallToolResult:
    await verify_profile_token(mcp_server, user_api_key_auth)
    verbose_logger.debug("Executing local registry tool: %s", tool_name)
    # The credential rides ContextVars because the tool function has its
    # headers baked into the closure at registration time.
    per_server_headers: Final = (
        {k: dict(v) for k, v in mcp_server_auth_headers.items()} if mcp_server_auth_headers is not None else None
    )
    raw_header_dict: Final = dict(raw_headers) if raw_headers is not None else None
    oauth2_header_dict: Final = dict(oauth2_headers) if oauth2_headers is not None else None
    auth_header_value, openapi_forwarded_headers, upstream_credential = resolve_openapi_tool_auth(
        mcp_server=mcp_server,
        mcp_auth_header=mcp_auth_header,
        mcp_server_auth_headers=per_server_headers,
        raw_headers=raw_header_dict,
        user_api_key_auth=user_api_key_auth,
    )
    resolved_auth_headers, forwarded_headers = await global_mcp_server_manager.resolve_openapi_upstream_auth(
        mcp_server=mcp_server,
        oauth2_headers=oauth2_header_dict,
        raw_headers=raw_header_dict,
        mcp_auth_header=upstream_credential,
        user_api_key_auth=user_api_key_auth,
        forwarded_headers=openapi_forwarded_headers,
        authorization=auth_header_value,
    )
    _auth_token: Final = request_auth_header.set(auth_header_value)
    _extra_token: Final = request_extra_headers.set(forwarded_headers)
    _resolved_token: Final = request_resolved_auth_headers.set(resolved_auth_headers)
    try:
        return await _handle_local_mcp_tool(tool_name, dict(arguments), wire_compat)
    finally:
        request_auth_header.reset(_auth_token)
        request_extra_headers.reset(_extra_token)
        request_resolved_auth_headers.reset(_resolved_token)


async def _handle_local_mcp_tool(
    name: str, arguments: dict[str, object], wire_compat: WireCompat = WireCompat.LEGACY
) -> CallToolResult:
    """Execute a local-registry tool and report whether it succeeded.

    Returns the result rather than bare content because the verdict is part of it: the content
    alone cannot say whether the handler failed, so callers used to stamp is_error=False on every
    outcome and an upstream rejection was served as tool output.

    A failure is reported as ``is_error=True`` here rather than raised, because the REST surface
    turns an unrecognized exception into a 500 and an upstream 403 or 429 is not a gateway crash.
    ``MCPUpstreamAuthError`` is the exception: it propagates so the caller is told to
    re-authenticate, which both renderers already know how to say.

    Note: Local tools don't use prefixes, so we use the original name
    """
    import inspect

    tool: Final = global_mcp_tool_registry.get_tool(name)
    if not tool:
        raise HTTPException(status_code=404, detail=f"Tool '{name}' not found")
    server: Final = (
        global_mcp_server_manager.get_mcp_server_by_id(tool.server_id)
        if tool.server_id is not None
        else global_mcp_server_manager.server_owning_tool_name_prefix(name)
    )
    if tool.server_id is not None and server is None:
        raise HTTPException(status_code=503, detail="MCP server configuration changed; retry the operation")
    if server is not None:
        global_mcp_server_manager.catalog.assert_current(server)

    try:
        if inspect.iscoroutinefunction(tool.handler):
            result = await tool.handler(**arguments)
        else:
            result = tool.handler(**arguments)
    except MCPUpstreamAuthError:
        raise
    except Exception as e:
        verbose_logger.exception("Error executing local tool %s: %s", name, e)
        return CallToolResult(
            content=[TextContent(text=f"Error: {e}", type="text")],
            is_error=True,
        )
    return complete_call_tool_result(handler_outcome(result), wire_compat)


_MCP_CREDENTIAL_REQUEST_FIELDS: Final = frozenset(
    {
        "raw_headers",
        "mcp_auth_header",
        "mcp_server_auth_headers",
        "oauth2_headers",
        "user_api_key_auth",
    }
)


class _McpDeniedDetail(TypedDict):
    error: ReadOnly[str]


async def _append_fallback_artifact_tools(
    result: ListToolsResult,
    user_api_key_auth: UserAPIKeyAuth | None,
    mcp_servers: Sequence[str] | None,
    params: PaginatedRequestParams,
) -> ListToolsResult:
    from litellm.proxy.mcp_server.artifact_tools import (
        ARTIFACTS_MCP_ID,
        BuiltinArtifactsServer,
        artifact_tool_definitions,
    )

    if isinstance(global_mcp_server_manager.get_mcp_server_by_id(ARTIFACTS_MCP_ID), BuiltinArtifactsServer):
        return result
    native: Final = await artifact_tool_definitions(user_api_key_auth, mcp_servers)
    if not native:
        return result
    names: Final = frozenset(tool.name for tool in native)
    upstream: Final = (tool for tool in result.tools if tool.name not in names)
    return result.model_copy(update={"tools": [*(native if params.cursor is None else ()), *upstream]})


async def _execute_handle_list_tools(
    context: OperationContext,
    params: PaginatedRequestParams,
    host_progress_callback: ProgressCallback | None = None,
    *,
    log_list_tools_to_spendlogs: bool = True,
) -> ListToolsResult:
    from mcp.shared.exceptions import MCPError
    from mcp.types import INVALID_PARAMS

    try:
        user_api_key_auth: Final = context.user_api_key_auth
        mcp_servers: Final = context.mcp_servers
        mcp_server_auth_headers: Final = context.mcp_server_auth_headers
        verbose_logger.debug("MCP list_tools - User API Key Auth from context: %s", user_api_key_auth)
        verbose_logger.debug("MCP list_tools - MCP servers from context: %s", mcp_servers)
        verbose_logger.debug(
            "MCP list_tools - MCP server auth headers: %s",
            list(mcp_server_auth_headers.keys()) if mcp_server_auth_headers else None,
        )
        from mcp.types import Tool

        from litellm.proxy.mcp_server.artifact_tools import artifact_tool_definitions
        from litellm.proxy.mcp_server.memory_tools import memory_definitions
        from litellm.proxy.mcp_server.tool_search import (
            get_mcp_proxy_tool_definitions,
            get_virtual_tool_definitions,
        )

        if context.mcp_proxy_mode:
            if params.cursor is not None:
                raise MCPError(code=INVALID_PARAMS, message="Invalid pagination cursor; start a fresh listing")
            return ListToolsResult(tools=[Tool.model_validate(d) for d in get_mcp_proxy_tool_definitions()])
        if getattr(
            getattr(user_api_key_auth, "object_permission", None),
            "mcp_tool_search_enabled",
            False,
        ):
            if params.cursor is not None:
                raise MCPError(code=INVALID_PARAMS, message="Invalid pagination cursor; start a fresh listing")
            return ListToolsResult(
                tools=[
                    *(await artifact_tool_definitions(user_api_key_auth, mcp_servers)),
                    *(await memory_definitions(user_api_key_auth, mcp_servers)),
                    *(Tool.model_validate(d) for d in get_virtual_tool_definitions()),
                ]
            )

        from litellm.proxy.mcp_server.catalog import list_gateway_catalog
        from litellm.proxy.mcp_server.server_resolution import MCPServerTargetCatalog

        catalog: Final = MCPServerTargetCatalog(
            global_mcp_server_manager,
            listing=partial(list_gateway_catalog, log_list_tools_to_spendlogs=log_list_tools_to_spendlogs),
        )
        result: Final = await catalog.list(context, ListToolsRequest(params=params))
        assert isinstance(result, ListToolsResult)
        return await _append_fallback_artifact_tools(result, user_api_key_auth, mcp_servers, params)
    except MCPError:
        raise
    except HTTPException as e:
        from mcp.types import INVALID_REQUEST

        raise MCPError(code=INVALID_REQUEST, message=_http_detail_message(e.detail)) from e
    except Exception as e:
        if params.cursor is not None:
            raise MCPError(
                code=INVALID_PARAMS, message="Catalog continuation unavailable; start a fresh listing"
            ) from e
        verbose_logger.exception("Error in list_tools endpoint: %s", e)
        # Return empty list instead of failing completely
        # This prevents the HTTP stream from failing and allows the client to get a response
        return ListToolsResult(tools=[])


async def _discover_tools_listing(
    context: OperationContext, host_progress_callback: ProgressCallback | None
) -> ListToolsResult:
    from litellm.proxy.mcp_server.catalog import ToolListingFailedOutright

    try:
        return await _execute_handle_list_tools(
            context, PaginatedRequestParams(), host_progress_callback, log_list_tools_to_spendlogs=False
        )
    except ToolListingFailedOutright:
        return ListToolsResult(tools=[])


async def _record_callback_response_headers(
    holder: MCPCallbackResponseHeaders | None,
    context: OperationContext,
    params: CallToolRequestParams,
    proxy_logging: "ProxyLogging",
) -> None:
    if holder is None:
        return
    headers: Final = await proxy_logging.post_call_response_headers_hook(  # pyright: ignore[reportUnknownMemberType]  # the hook takes a bare dict
        data={
            **(holder.data or {"name": params.name, "arguments": params.arguments}),
            "model": f"MCP: {params.name}",
        },
        user_api_key_dict=context.user_api_key_auth or UserAPIKeyAuth(),
        response=holder.response,
        request_headers=dict(context.raw_headers or {}),
    )
    holder.record_headers(_relayable_callback_headers(headers.items()))


def _relayable_callback_headers(returned: Iterable[tuple[object, object]]) -> Mapping[str, str]:
    latest_per_name: Final = {
        name.lower(): (name, value)
        for name, value in returned
        if isinstance(name, str) and name.isascii() and name.lower() not in UNSAFE_PROXY_RESPONSE_HEADERS
    }
    return sendable_headers(dict(latest_per_name.values()))


async def _call_tool_with_callback_response_headers(
    context: OperationContext,
    params: CallToolRequestParams,
    host_progress_callback: ProgressCallback | None,
    proxy_logging: "ProxyLogging",
) -> CallToolResult | InputRequiredResult:
    try:
        result: Final = await _execute_mcp_server_tool_call(context, params, host_progress_callback)
    except Exception:
        await _record_callback_response_headers(active_callback_response_headers(), context, params, proxy_logging)
        raise
    await _record_callback_response_headers(active_callback_response_headers(), context, params, proxy_logging)
    return result


async def _execute_mcp_server_tool_call(
    context: OperationContext, params: CallToolRequestParams, host_progress_callback: ProgressCallback | None = None
) -> CallToolResult | InputRequiredResult:
    from mcp.types import CallToolResult

    from litellm.exceptions import BlockedPiiEntityError, GuardrailRaisedException
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request
    from litellm.proxy.proxy_server import proxy_config

    (
        user_api_key_auth,
        mcp_auth_header,
        mcp_servers,
        mcp_server_auth_headers,
        oauth2_headers,
        raw_headers,
        _client_ip,
    ) = context.legacy_auth()
    verbose_logger.debug(
        "MCP mcp_server_tool_call - user_api_key_auth=%s, user_role=%s",
        user_api_key_auth,
        getattr(user_api_key_auth, "user_role", "N/A"),
    )

    verbose_logger.debug("MCP mcp_server_tool_call - User API Key Auth from context: %s", user_api_key_auth)

    callback_headers: Final = active_callback_response_headers() or MCPCallbackResponseHeaders()
    try:
        # Inside this try so virtual-tool errors convert to isError
        # CallToolResult instead of raising out of the protocol handler.
        if not context.mcp_proxy_mode:
            from litellm.proxy.mcp_server.artifact_tools import dispatch_artifact_tool
            from litellm.proxy.mcp_server.memory_tools import dispatch_memory_tool

            for dispatch in (dispatch_artifact_tool, dispatch_memory_tool):
                native_result = await dispatch(
                    params.name,
                    params.arguments,
                    user_api_key_auth,
                    scoped_to=mcp_servers,
                    raw_headers=raw_headers,
                    client_ip=_client_ip,
                )
                if native_result is not None:
                    callback_headers.response = native_result
                    return native_result

        virtual_tool_result: Final = await _dispatch_virtual_mcp_tool(
            name=params.name,
            arguments=params.arguments,
            user_api_key_auth=user_api_key_auth,
            client_ip=_client_ip,
            mcp_servers=mcp_servers,
            mcp_auth_header=mcp_auth_header,
            mcp_server_auth_headers=mcp_server_auth_headers,
            oauth2_headers=oauth2_headers,
            raw_headers=raw_headers,
            mcp_proxy_mode=context.mcp_proxy_mode,
            incoming_bearer_token=context.incoming_bearer_token,
        )
        if virtual_tool_result is not None:
            callback_headers.response = virtual_tool_result
            return virtual_tool_result

        # Set trace/session id from raw_headers so spend logs and logging_obj stay consistent (same as A2A)
        chain_id: Final = get_chain_id_from_headers(raw_headers)
        chain_ids: Final = {
            "litellm_trace_id": chain_id,
            "litellm_session_id": chain_id,
            **sent_session_kwargs({"metadata": {"headers": raw_headers}}),
        }
        body_data: Final = {"name": params.name, "arguments": params.arguments, **(chain_ids if chain_id else {})}

        request: Final = build_synthetic_mcp_request(
            path="/mcp/tools/call",
            raw_headers=raw_headers,
            client_ip=_client_ip,
        )
        guardrail_auth: Final = (
            await MCPRequestHandler.billing_auth_for_tool_call(
                user_api_key_auth,
                tool_name=params.name,
                mcp_servers=mcp_servers,
                client_ip=_client_ip,
            )
            if user_api_key_auth is not None
            else None
        )
        if guardrail_auth is not None:
            data = await add_litellm_data_to_request(
                data=body_data,
                request=request,
                # Bill a team-derived call to the team that granted it. A keyless admitted
                # subject carries no team_id, so spend skipped team updates entirely and
                # charged the user's PRIMARY org — the granting team's budget never
                # accumulated (so it could never begin to block) and, cross-org, the wrong
                # organization was charged. This is the ACCOUNTING half; the enforcement
                # half (an already-over-budget team stops granting) lives in the source gate.
                # Authorization is unaffected: it ran before this, and the union is resolved
                # from the untouched auth object passed to call_mcp_tool below.
                user_api_key_dict=guardrail_auth,
                proxy_config=proxy_config,
            )
        else:
            data = body_data

        callback_headers.data = data
        response: Final = await call_mcp_tool(
            user_api_key_auth=user_api_key_auth,
            mcp_auth_header=mcp_auth_header,
            mcp_servers=mcp_servers,
            mcp_server_auth_headers=mcp_server_auth_headers,
            oauth2_headers=oauth2_headers,
            raw_headers=raw_headers,
            client_ip=_client_ip,
            host_progress_callback=host_progress_callback,
            wire_compat=context.wire_compat,
            input_responses=params.input_responses,
            request_state=params.request_state,
            incoming_bearer_token=context.incoming_bearer_token,
            guardrail_auth=guardrail_auth,
            **data,  # for logging
        )
    except MCPMissingUserEnvVarsError as e:
        verbose_logger.info(
            "MCP mcp_server_tool_call missing per-user env vars: server_id=%s missing=%s",
            e.server_id,
            e.missing,
        )
        return CallToolResult(
            content=[TextContent(text=str(e), type="text")],
            is_error=True,
        )
    except BlockedPiiEntityError as e:
        verbose_logger.error("BlockedPiiEntityError in MCP tool call: %s", e)
        return CallToolResult(
            content=[
                TextContent(
                    text=f"Error: Blocked PII entity detected - {e}",
                    type="text",
                )
            ],
            is_error=True,
        )
    except GuardrailRaisedException as e:
        verbose_logger.error("GuardrailRaisedException in MCP tool call: %s", e)
        return CallToolResult(
            content=[TextContent(text=f"Error: Guardrail violation - {e}", type="text")],
            is_error=True,
        )
    except HTTPException as e:
        verbose_logger.error("HTTPException in MCP tool call: %s", e)
        return CallToolResult(
            content=[TextContent(text=f"Error: {_http_detail_message(e.detail)}", type="text")],
            is_error=True,
        )
    except MCPUpstreamAuthError as e:
        scope_response: Final = get_scope_response()
        if scope_response is not None:
            scope_response.deny(e)
        # The request-owned response adapter relays managed scope challenges before
        # Streamable HTTP headers commit. Other auth failures retain the existing
        # explicit tool error, including failures after streaming has begun.
        verbose_logger.info("Upstream auth failure calling MCP tool: HTTP %s", e.status_code)
        return CallToolResult(
            content=[
                TextContent(
                    text=f"Error: upstream authentication required (HTTP {e.status_code})",
                    type="text",
                )
            ],
            is_error=True,
        )
    except Exception as e:
        if is_url_elicitation_required(e):
            raise
        verbose_logger.exception("MCP mcp_server_tool_call - error: %s", e)
        return CallToolResult(
            content=[TextContent(text=f"Error: {e}", type="text")],
            is_error=True,
        )

    callback_headers.response = response
    return response


async def _execute_list_prompts(
    context: OperationContext, params: PaginatedRequestParams, host_progress_callback: ProgressCallback | None = None
) -> ListPromptsResult:
    from mcp.shared.exceptions import MCPError
    from mcp.types import INVALID_PARAMS, INVALID_REQUEST

    from litellm.proxy.mcp_server.catalog import list_gateway_catalog
    from litellm.proxy.mcp_server.server_resolution import MCPServerTargetCatalog

    if context.mcp_proxy_mode:
        _reject_mcp_proxy_operation()
    if "prompts" in disabled_capabilities():
        return ListPromptsResult(prompts=[])
    try:
        catalog: Final = MCPServerTargetCatalog(global_mcp_server_manager, listing=list_gateway_catalog)
        result: Final = await catalog.list(context, ListPromptsRequest(params=params))
        assert isinstance(result, ListPromptsResult)
        return result
    except MCPError:
        raise
    except HTTPException as error:
        raise MCPError(code=INVALID_REQUEST, message=_http_detail_message(error.detail)) from error
    except Exception as error:
        if params.cursor is not None:
            raise MCPError(
                code=INVALID_PARAMS, message="Catalog continuation unavailable; start a fresh listing"
            ) from error
        return ListPromptsResult(prompts=[])


async def _execute_get_prompt(
    context: OperationContext, params: GetPromptRequestParams, host_progress_callback: ProgressCallback | None = None
) -> GetPromptResult | InputRequiredResult:
    if context.mcp_proxy_mode:
        _reject_mcp_proxy_operation()
    if "prompts" in disabled_capabilities():
        _reject_disabled_capability("prompts")
    (
        user_api_key_auth,
        mcp_auth_header,
        mcp_servers,
        mcp_server_auth_headers,
        oauth2_headers,
        raw_headers,
        _client_ip,
    ) = context.legacy_auth()

    verbose_logger.debug("MCP mcp_server_tool_call - User API Key Auth from context: %s", user_api_key_auth)
    return await mcp_get_prompt(
        name=params.name,
        arguments=params.arguments,
        user_api_key_auth=user_api_key_auth,
        mcp_auth_header=mcp_auth_header,
        mcp_servers=mcp_servers,
        mcp_server_auth_headers=mcp_server_auth_headers,
        oauth2_headers=oauth2_headers,
        raw_headers=raw_headers,
        client_ip=_client_ip,
        input_responses=params.input_responses,
        request_state=params.request_state,
        allow_input_required=context.wire_compat is WireCompat.MODERN,
    )


async def _execute_list_resources(
    context: OperationContext, params: PaginatedRequestParams, host_progress_callback: ProgressCallback | None = None
) -> ListResourcesResult:
    from mcp.shared.exceptions import MCPError
    from mcp.types import INVALID_PARAMS, INVALID_REQUEST

    from litellm.proxy.mcp_server.catalog import list_gateway_catalog
    from litellm.proxy.mcp_server.server_resolution import MCPServerTargetCatalog

    if context.mcp_proxy_mode:
        _reject_mcp_proxy_operation()
    if "resources" in disabled_capabilities():
        return ListResourcesResult(resources=[])
    try:
        catalog: Final = MCPServerTargetCatalog(global_mcp_server_manager, listing=list_gateway_catalog)
        result: Final = await catalog.list(context, ListResourcesRequest(params=params))
        assert isinstance(result, ListResourcesResult)
        return result
    except MCPError:
        raise
    except HTTPException as error:
        raise MCPError(code=INVALID_REQUEST, message=_http_detail_message(error.detail)) from error
    except Exception as error:
        if params.cursor is not None:
            raise MCPError(
                code=INVALID_PARAMS, message="Catalog continuation unavailable; start a fresh listing"
            ) from error
        return ListResourcesResult(resources=[])


async def _execute_list_resource_templates(
    context: OperationContext, params: PaginatedRequestParams, host_progress_callback: ProgressCallback | None = None
) -> ListResourceTemplatesResult:
    from mcp.shared.exceptions import MCPError
    from mcp.types import INVALID_PARAMS, INVALID_REQUEST

    from litellm.proxy.mcp_server.catalog import list_gateway_catalog
    from litellm.proxy.mcp_server.server_resolution import MCPServerTargetCatalog

    if context.mcp_proxy_mode:
        _reject_mcp_proxy_operation()
    if "resources" in disabled_capabilities():
        return ListResourceTemplatesResult(resource_templates=[])
    try:
        catalog: Final = MCPServerTargetCatalog(global_mcp_server_manager, listing=list_gateway_catalog)
        result: Final = await catalog.list(context, ListResourceTemplatesRequest(params=params))
        assert isinstance(result, ListResourceTemplatesResult)
        return result
    except MCPError:
        raise
    except HTTPException as error:
        raise MCPError(code=INVALID_REQUEST, message=_http_detail_message(error.detail)) from error
    except Exception as error:
        if params.cursor is not None:
            raise MCPError(
                code=INVALID_PARAMS, message="Catalog continuation unavailable; start a fresh listing"
            ) from error
        return ListResourceTemplatesResult(resource_templates=[])


async def _execute_read_resource(
    context: OperationContext, params: ReadResourceRequestParams, host_progress_callback: ProgressCallback | None = None
) -> ReadResourceResult | InputRequiredResult:
    if context.mcp_proxy_mode:
        _reject_mcp_proxy_operation()
    if "resources" in disabled_capabilities():
        _reject_disabled_capability("resources")
    (
        user_api_key_auth,
        mcp_auth_header,
        mcp_servers,
        mcp_server_auth_headers,
        oauth2_headers,
        raw_headers,
        _client_ip,
    ) = context.legacy_auth()

    from mcp.shared.exceptions import MCPError
    from mcp.types import INVALID_REQUEST

    try:
        return await mcp_read_resource(
            url=params.uri,
            user_api_key_auth=user_api_key_auth,
            mcp_auth_header=mcp_auth_header,
            mcp_servers=mcp_servers,
            mcp_server_auth_headers=mcp_server_auth_headers,
            oauth2_headers=oauth2_headers,
            raw_headers=raw_headers,
            client_ip=_client_ip,
            input_responses=params.input_responses,
            request_state=params.request_state,
            allow_input_required=context.wire_compat is WireCompat.MODERN,
        )
    except MCPError:
        raise
    except HTTPException as error:
        raise MCPError(code=INVALID_REQUEST, message=_http_detail_message(error.detail)) from error


def _reject_mcp_proxy_operation() -> NoReturn:
    from mcp.shared.exceptions import MCPError
    from mcp.types import METHOD_NOT_FOUND

    raise MCPError(code=METHOD_NOT_FOUND, message="Operation unavailable on /mcp/proxy")


def _reject_disabled_capability(capability: str) -> NoReturn:
    from mcp.shared.exceptions import MCPError
    from mcp.types import METHOD_NOT_FOUND

    raise MCPError(code=METHOD_NOT_FOUND, message=f"MCP {capability} are disabled on this gateway")


def prepare_context(
    user_api_key_auth: UserAPIKeyAuth | None = None,
    mcp_auth_header: str | None = None,
    mcp_servers: Sequence[str] | None = None,
    mcp_server_auth_headers: Mapping[str, Mapping[str, str]] | None = None,
    oauth2_headers: Mapping[str, str] | None = None,
    raw_headers: Mapping[str, str] | None = None,
    client_ip: str | None = None,
    mcp_proxy_mode: bool = False,
    wire_compat: WireCompat = WireCompat.LEGACY,
    protocol_version: str | None = None,
    incoming_bearer_token: SecretStr | None | EllipsisType = ...,
) -> OperationContext:
    return OperationContext(
        _caller=user_api_key_auth,
        mcp_auth_header=mcp_auth_header,
        mcp_servers=tuple(mcp_servers) if mcp_servers is not None else None,
        mcp_server_auth_headers=mcp_server_auth_headers,
        oauth2_headers=oauth2_headers,
        raw_headers=raw_headers,
        client_ip=client_ip,
        mcp_proxy_mode=mcp_proxy_mode,
        wire_compat=wire_compat,
        protocol_version=protocol_version,
        incoming_bearer_token=incoming_bearer_token,
    )


GatewayOperation: TypeAlias = (
    AuthorizedToolCall
    | DiscoverRequest
    | ListToolsRequest
    | CallToolRequest
    | ListPromptsRequest
    | GetPromptRequest
    | ListResourcesRequest
    | ListResourceTemplatesRequest
    | ReadResourceRequest
)
GatewayResult: TypeAlias = (
    DiscoverResult
    | ListToolsResult
    | CallToolResult
    | InputRequiredResult
    | ListPromptsResult
    | GetPromptResult
    | ListResourcesResult
    | ListResourceTemplatesResult
    | ReadResourceResult
)


async def validate_continuation(operation: InteractionOperation, context: OperationContext) -> ContinuationState | None:
    state: Final = open_continuation(operation, context, now=int(time.time()))
    if state is not None:
        target: Final = global_mcp_server_manager.get_mcp_server_by_id(state.target_id)
        effective: Final = (
            await resolve_usable_server(target, context.user_api_key_auth, preflight_token=False)
            if target is not None
            else None
        )
        if effective is None or target_digest(effective) != state.target_digest:
            raise MCPError(code=-32602, message="MCP continuation target changed; start a fresh request")
        if set(operation.params.input_responses or {}) & set(state.gateway_responses or {}):
            raise MCPError(code=-32602, message="Cannot replace gateway input responses")
    return state


class GatewayOperations:
    def __init__(self, host_progress_callback: ProgressCallback | None = None) -> None:
        self._host_progress_callback = host_progress_callback

    @overload
    async def execute(self, operation: DiscoverRequest, context: OperationContext) -> DiscoverResult: ...

    @overload
    async def execute(
        self, operation: AuthorizedToolCall, context: OperationContext
    ) -> CallToolResult | InputRequiredResult: ...

    @overload
    async def execute(self, operation: ListToolsRequest, context: OperationContext) -> ListToolsResult: ...

    @overload
    async def execute(
        self, operation: CallToolRequest, context: OperationContext
    ) -> CallToolResult | InputRequiredResult: ...

    @overload
    async def execute(self, operation: ListPromptsRequest, context: OperationContext) -> ListPromptsResult: ...

    @overload
    async def execute(
        self, operation: GetPromptRequest, context: OperationContext
    ) -> GetPromptResult | InputRequiredResult: ...

    @overload
    async def execute(self, operation: ListResourcesRequest, context: OperationContext) -> ListResourcesResult: ...

    @overload
    async def execute(
        self, operation: ListResourceTemplatesRequest, context: OperationContext
    ) -> ListResourceTemplatesResult: ...

    @overload
    async def execute(
        self, operation: ReadResourceRequest, context: OperationContext
    ) -> ReadResourceResult | InputRequiredResult: ...

    @catalog_operation(lambda: global_mcp_server_manager)
    async def execute(self, operation: GatewayOperation, context: OperationContext) -> GatewayResult:
        if not isinstance(operation, (CallToolRequest, GetPromptRequest, ReadResourceRequest)):
            return await self._execute(operation, context)
        if context.wire_compat is not WireCompat.MODERN:
            if operation.params.request_state is not None or operation.params.input_responses:
                raise MCPError(code=-32602, message="Continuations require the modern MCP protocol")
            return await self._execute(operation, context)
        state: Final = await validate_continuation(operation, context)
        upstream: Final = operation.model_copy(
            update={
                "params": operation.params.model_copy(
                    update={
                        "request_state": state.upstream_state if state is not None else None,
                        "input_responses": {
                            **(state.gateway_responses or {}),
                            **(operation.params.input_responses or {}),
                        }
                        if state is not None
                        else None,
                    }
                )
            }
        )
        dispatch_context: Final = replace(context, mcp_servers=(state.target_id,)) if state is not None else context
        result: Final = await self._execute(upstream, dispatch_context)
        if isinstance(result, BoundInputRequiredResult):
            return seal_continuation(result, operation, context, now=int(time.time()), previous=state)
        if isinstance(result, InputRequiredResult):
            raise MCPError(code=-32602, message="MCP continuation target is unavailable")
        return result

    async def _execute(self, operation: GatewayOperation, context: OperationContext) -> GatewayResult:
        match operation:
            case DiscoverRequest():
                deadline: Final = time.monotonic() + MCP_TOOL_LISTING_TIMEOUT
                disabled: Final = disabled_capabilities()
                listings: Final = (
                    ()
                    if context.mcp_proxy_mode
                    else (
                        *(() if "prompts" in disabled else (ListPromptsRequest(),)),
                        *(() if "resources" in disabled else (ListResourcesRequest(), ListResourceTemplatesRequest())),
                    )
                )
                memo_token: Final = _mcp_server_admission_memo.set({})
                tasks: Final = (
                    asyncio.create_task(_discover_tools_listing(context, self._host_progress_callback)),
                    *(asyncio.create_task(self.execute(listing, context)) for listing in listings),
                )
                try:
                    results: Final = await asyncio.gather(*tasks)
                    from litellm.proxy.mcp_server.subscriptions import subscription_capabilities

                    async def discover_notifications() -> tuple[frozenset[str], ServerCapabilities]:
                        remaining: Final = deadline - time.monotonic()
                        if context.protocol_version == "2026-07-28" and not context.mcp_proxy_mode and remaining > 0:
                            # Optional probes share the catalog budget, including target preparation.
                            with anyio.move_on_after(remaining):
                                return await subscription_capabilities(context)
                        return frozenset(MCP_LEGACY_VERSIONS), ServerCapabilities()

                    upstream_versions, notifications = await discover_notifications()
                finally:
                    try:
                        for task in tasks:
                            task.cancel()
                        await asyncio.gather(*tasks, return_exceptions=True)
                    finally:
                        _mcp_server_admission_memo.reset(memo_token)
                return build_discovery(
                    configured=configured_versions(),
                    revision=context.protocol_version or "2025-11-25",
                    transport=MCPTransport.http,
                    authorized_operations=enabled_gateway_operations(disabled),
                    upstream_versions=upstream_versions,
                    capabilities=ServerCapabilities(
                        tools=notifications.tools
                        or (
                            ToolsCapability()
                            if any(isinstance(result, ListToolsResult) and result.tools for result in results)
                            else None
                        ),
                        prompts=notifications.prompts
                        or (
                            PromptsCapability()
                            if any(isinstance(result, ListPromptsResult) and result.prompts for result in results)
                            else None
                        ),
                        resources=notifications.resources
                        or (
                            ResourcesCapability()
                            if any(
                                (isinstance(result, ListResourcesResult) and result.resources)
                                or (isinstance(result, ListResourceTemplatesResult) and result.resource_templates)
                                for result in results
                            )
                            else None
                        ),
                    ),
                )
            case AuthorizedToolCall():
                auth, token, _servers, server_headers, oauth_headers, headers, _client_ip = context.legacy_auth()
                return await _execute_mcp_tool(
                    name=operation.name,
                    arguments=dict(operation.arguments),
                    allowed_mcp_servers=list(operation.allowed_mcp_servers),
                    start_time=operation.start_time,
                    user_api_key_auth=auth,
                    mcp_auth_header=token,
                    mcp_server_auth_headers=server_headers,
                    oauth2_headers=oauth_headers,
                    raw_headers=headers,
                    client_ip=_client_ip,
                    host_progress_callback=operation.host_progress_callback,
                    guardrail_context=operation.guardrail_context,
                    guardrail_auth=operation.guardrail_auth,
                    wire_compat=context.wire_compat,
                    input_responses=operation.input_responses,
                    request_state=operation.request_state,
                    incoming_bearer_token=context.incoming_bearer_token,
                    flatten_url_elicitation=operation.flatten_url_elicitation,
                    **operation.logging_data,
                )
            case ListToolsRequest(params=params):
                return await _execute_handle_list_tools(
                    context, params or PaginatedRequestParams(), self._host_progress_callback
                )
            case CallToolRequest(params=params):
                from litellm.proxy.proxy_server import proxy_logging_obj

                return await _call_tool_with_callback_response_headers(
                    context, params, self._host_progress_callback, proxy_logging_obj
                )
            case ListPromptsRequest(params=params):
                return await _execute_list_prompts(
                    context, params or PaginatedRequestParams(), self._host_progress_callback
                )
            case GetPromptRequest(params=params):
                return await _execute_get_prompt(context, params, self._host_progress_callback)
            case ListResourcesRequest(params=params):
                return await _execute_list_resources(
                    context, params or PaginatedRequestParams(), self._host_progress_callback
                )
            case ListResourceTemplatesRequest(params=params):
                return await _execute_list_resource_templates(
                    context, params or PaginatedRequestParams(), self._host_progress_callback
                )
            case ReadResourceRequest(params=params):
                return await _execute_read_resource(context, params, self._host_progress_callback)
            case _:
                return assert_never(operation)
