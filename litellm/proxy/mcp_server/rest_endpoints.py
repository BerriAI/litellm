import asyncio
import importlib
import json
import sys
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import chain
from traceback import walk_tb
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, TypedDict
from uuid import uuid4

import anyio
import httpx
import httpx2
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from pydantic import TypeAdapter, ValidationError
from starlette.datastructures import Headers
from typing_extensions import Never, ReadOnly

from litellm._logging import verbose_logger
from litellm.constants import MCP_CLIENT_TIMEOUT, MCP_TOOL_LISTING_TIMEOUT, UNSAFE_PROXY_RESPONSE_HEADERS
from litellm.cost.shared.guardrail_cost import is_str_keyed_dict
from litellm.exceptions import (
    BlockedPiiEntityError,
    GuardrailRaisedException,
    ModifyResponseException,
)
from litellm.integrations.custom_guardrail import MCP_SERVER_GUARDRAILS_KEY
from litellm.litellm_core_utils.core_helpers import unpackable_mapping
from litellm.proxy._types import (
    LitellmUserRoles,
    UserAPIKeyAuth,
    user_api_key_has_admin_view,
)
from litellm.proxy.auth.ip_address_utils import IPAddressUtils
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError
from litellm.proxy.management.roles.authorize import may, role_route
from litellm.proxy.management.roles.permissions import Permission
from litellm.proxy.mcp_server.auth_profile_selection import (
    ProfileUnavailable,
    resolve_effective_servers,
    resolve_usable_server,
    verify_profile_token,
)
from litellm.proxy.mcp_server.catalog import catalog_operation, global_manager
from litellm.proxy.mcp_server.exceptions import (
    MCPOAuthEndpointRefused,
    MCPServerListError,
    MCPServerURLCredentialsError,
    MCPUpstreamAuthError,
)
from litellm.proxy.mcp_server.faults.list_outcomes import (
    ServerListFault,
    ServerListOk,
    ServerOutcome,
    classify_list_exception,
    list_fault_http_status,
    outcome_wire_value,
)
from litellm.proxy.mcp_server.faults.traversal import iter_exception_tree
from litellm.proxy.mcp_server.oauth_utils import (  # noqa: F401  # legacy module exports
    _redact_mcp_resource_url,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    redact_mcp_resource_url,
)
from litellm.proxy.mcp_server.result_conversion import WireCompat, complete_call_tool_result
from litellm.proxy.mcp_server.role_view import info_for_role, name_for_role, upstream_reason
from litellm.proxy.mcp_server.role_writes import check_role_tests
from litellm.proxy.mcp_server.ui_session_utils import (
    acting_user_auth,
    build_effective_auth_contexts,
)
from litellm.proxy.mcp_server.upstream import checks_forwarded_token
from litellm.proxy.mcp_server.utils import (
    MCPMissingUserEnvVarsError,
    add_server_prefix_to_name,
    get_server_prefix,
    merge_mcp_headers,
)
from litellm.responses.mcp.request_context import MCPRequestContext

if TYPE_CHECKING:
    from mcp.types import CallToolResult, InputRequiredResult

    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
    from litellm.proxy.mcp_server.db import OAuthCredentialPayload
    from litellm.proxy.utils import ProxyLogging
from litellm.proxy.common_utils.http_parsing_utils import (  # noqa: F401  # legacy module exports
    _safe_get_request_headers,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    read_json_route_body,
    safe_get_request_headers,
)
from litellm.proxy.common_utils.openai_error_payload import sendable_headers
from litellm.types.mcp import MCPAuth
from litellm.types.mcp_server.mcp_server_manager import resolve_test_oauth2_flow
from litellm.types.utils import CallTypes, StandardLoggingMCPToolCall


class _MCPModelMetadata(TypedDict):
    model_group: ReadOnly[str]


def _stamp_mcp_tool_metadata(logging_obj: "LiteLLMLoggingObj | None", server_id: str, tool_name: str) -> None:
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    if logging_obj is None:
        return
    server: Final = global_mcp_server_manager.get_mcp_server_by_id(
        server_id
    ) or global_mcp_server_manager.get_mcp_server_by_name(server_id)
    metadata: Final[StandardLoggingMCPToolCall] = {
        "name": tool_name,
        "mcp_server_name": server.name if server is not None else server_id,
        "mcp_server_id": server.server_id if server is not None else None,
    }
    logging_obj.model_call_details["mcp_tool_call_metadata"] = metadata


MCP_AVAILABLE: bool = True
try:
    importlib.import_module("mcp")
except ImportError as e:
    verbose_logger.debug("MCP module not found: %s", e)
    MCP_AVAILABLE = False


router: Final = APIRouter(
    prefix="/mcp-rest",
    tags=["mcp"],
)

_MCP_GUARDRAIL_REJECTIONS: Final = (
    BlockedPiiEntityError,
    GuardrailRaisedException,
    ModifyResponseException,
    HTTPException,
)

_CLIENT_FORWARDED_TOKEN_AUTH_TYPES: Final = frozenset((MCPAuth.true_passthrough, MCPAuth.oauth_delegate))

_NO_TOOL_ARGUMENTS: Final[Mapping[str, Never]] = MappingProxyType({})

_NO_REQUEST_METADATA: Final[Mapping[str, object]] = MappingProxyType({})

_DECODED_JSON: Final = TypeAdapter(object)


def _connection_error_message(exc: BaseException, url: str | None, timeout_seconds: float) -> str:
    reference: Final = uuid4().hex
    verbose_logger.error(
        "MCP connection test failed (reference=%s): %s",
        reference,
        tuple(
            (
                type(cause).__name__,
                tuple(
                    (frame.f_code.co_filename, lineno, frame.f_code.co_name)
                    for frame, lineno in walk_tb(cause.__traceback__)
                ),
            )
            for cause in iter_exception_tree(exc)
        ),
    )
    return next(
        (
            message
            for cause in iter_exception_tree(exc)
            if (message := _known_connection_error_message(cause, url, timeout_seconds)) is not None
        ),
        "An unexpected error occurred while testing the MCP connection. "
        f"Retry; if it persists, share reference {reference} with your gateway administrator.",
    )


def _known_connection_error_message(exc: BaseException, url: str | None, timeout_seconds: float) -> str | None:
    if isinstance(exc, MCPServerURLCredentialsError):
        return str(exc.detail)
    if isinstance(exc, TimeoutError):
        return (
            "Failed to connect to MCP server: no valid MCP response received from "
            f"{redact_mcp_resource_url(url) or 'the server'} "
            f"within {timeout_seconds:.0f}s. Check that the LiteLLM proxy can reach this URL "
            "from its network (DNS, egress rules, firewalls) and that the server answers MCP requests."
        )
    if isinstance(exc, (httpx.LocalProtocolError, httpx2.LocalProtocolError)):
        return (
            "Failed to connect to MCP server: a request header is malformed. "
            "Check static headers for leading/trailing spaces or illegal characters."
        )
    if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx2.ConnectError, httpx2.ConnectTimeout)):
        return (
            "Failed to connect to MCP server: the server is unreachable. Check the URL and that the server is running."
        )
    if isinstance(exc, (httpx.TimeoutException, httpx2.TimeoutException)):
        return "Failed to connect to MCP server: the connection timed out."
    if isinstance(exc, (httpx.HTTPStatusError, httpx2.HTTPStatusError)):
        return f"Failed to connect to MCP server: it returned HTTP {exc.response.status_code}."
    if isinstance(
        exc,
        (
            httpx.NetworkError,
            httpx.RemoteProtocolError,
            httpx2.NetworkError,
            httpx2.RemoteProtocolError,
            ConnectionError,
        ),
    ):
        return (
            "Failed to connect to MCP server: the connection was interrupted. "
            "Check the server and network connection, then retry."
        )
    if isinstance(exc, ValueError) and str(exc).startswith("Unexpected content type:"):
        return (
            "Failed to connect to MCP server: the endpoint returned an unsupported content type. "
            "Check that the URL is an MCP endpoint, not a web page, and matches the selected transport."
        )
    if isinstance(exc, ValidationError) and exc.title in ("JSONRPCMessage", "InitializeResult", "ListToolsResult"):
        return (
            "Failed to connect to MCP server: the endpoint returned invalid JSON or an invalid MCP response. "
            "Check the MCP endpoint URL and the server's protocol implementation."
        )
    if MCP_AVAILABLE and isinstance(exc, MCPError):
        if exc.error.message.startswith("Unexpected content type:"):
            return (
                "Failed to connect to MCP server: the endpoint returned an unsupported content type. "
                "Check that the URL is an MCP endpoint, not a web page, and matches the selected transport."
            )
        if exc.error.code == -32700 or exc.error.message.startswith("Failed to parse"):
            return (
                f"Failed to connect to MCP server: the endpoint returned invalid JSON or an invalid MCP response "
                f"(JSON-RPC code {exc.error.code}). "
                "Check the MCP endpoint URL and the server's protocol implementation."
            )
        if exc.error.code == -32000 and exc.error.message == "Connection closed":
            return (
                "Failed to connect to MCP server: the connection was closed before the request completed. "
                "Check that the server stays running and returns a complete MCP response, then retry."
            )
        if exc.error.code == 32600 and exc.error.message == "Session terminated":
            return (
                "Failed to connect to MCP server: the MCP session was terminated. "
                "Check that the URL points to an MCP endpoint and matches the selected transport, "
                "then retry to start a new session."
            )
        return (
            f"Failed to connect to MCP server: the MCP request failed (JSON-RPC code {exc.error.code}). "
            "Check that the endpoint supports MCP initialization and tool listing, and check the upstream server logs."
        )
    return None


def _relayable_callback_headers(returned: Iterable[tuple[object, object]]) -> Mapping[str, str]:
    return sendable_headers(
        {
            name: value
            for name, value in returned
            if isinstance(name, str) and name.lower() not in UNSAFE_PROXY_RESPONSE_HEADERS
        }
    )


if MCP_AVAILABLE:
    from mcp.shared.exceptions import MCPError
    from mcp.types import Tool as MCPTool

    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.llms.litellm_proxy.skills.skill_search import (
        DEFAULT_SKILL_SEARCH_TOP_K,
    )
    from litellm.mcp_client.client import MCPClient, as_mcp_read_timeout
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import (
        MCPRequestHandler,
        shares_additive_entitlement_reads,
    )
    from litellm.proxy.mcp_server.auth_profile_store import refuse_accounts
    from litellm.proxy.mcp_server.mcp_server_manager import (  # noqa: F401  # legacy module exports
        _UPSTREAM_OAUTH_DISCOVERY_AUTH_TYPES,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
        UPSTREAM_OAUTH_DISCOVERY_AUTH_TYPES,
        ListedToolsCaller,
        caller_authorization_fans_out,
        client_forwarded_authorization_headers,
        global_mcp_server_manager,
    )
    from litellm.proxy.mcp_server.oauth_utils import (
        get_request_base_url,
    )
    from litellm.proxy.mcp_server.operations import (
        ListMCPToolsRestAPIResponseObject,
        MCPInfo,
        MCPServer,
        _aggregate_server_key,
        _fire_mcp_tool_call_logging,
        _get_byok_credential,
        execute_mcp_tool,
        filter_tools_by_allowed_tools,
        filter_tools_by_key_team_permissions,
        fire_mcp_tool_call_failure_logging,
        resolve_native_tool_name_for_server,
        unusable_profile_list_outcomes,
    )
    from litellm.proxy.mcp_server.server import (  # noqa: F401  # legacy module exports
        _apply_toolset_scope,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
        apply_toolset_scope,
        reject_disallowed_mcp_client,
    )
    from litellm.proxy.mcp_server.tool_catalog_guard import (
        apply_description_overrides,
        scan_tool_descriptions,
    )
    from litellm.types.mcp_server.mcp_server_manager import PinnedMCPTool

    ########################################################
    ############ MCP Server REST API Routes #################
    async def _safe_fire_mcp_tool_call_logging(
        logging_obj: "LiteLLMLoggingObj | None",
        result: "CallToolResult",
        start_time: datetime,
        end_time: datetime,
        user_api_key_auth: UserAPIKeyAuth | None = None,
        request_data: Mapping[str, object] | None = None,
    ) -> "CallToolResult":
        """Fire post-call logging, returning the tool result to send to the client.

        ``post_mcp_call`` guardrails already ran on ``execute_mcp_tool``'s return
        path, so the result arriving here is the guardrailed one. A guardrail
        rejection raised by a native ``async_post_mcp_tool_call_hook`` is still
        re-raised rather than swallowed as a logging failure, which would return
        the unguarded result.
        """
        if logging_obj is None:
            return result
        logging_results: Final = await asyncio.gather(
            _fire_mcp_tool_call_logging(
                logging_obj,
                result,
                start_time,
                end_time,
                user_api_key_auth=user_api_key_auth,
                request_data=request_data,
            ),
            return_exceptions=True,
        )
        outcome: Final = logging_results[0]
        if isinstance(outcome, (asyncio.CancelledError, *_MCP_GUARDRAIL_REJECTIONS)):
            raise outcome
        if isinstance(outcome, BaseException):
            verbose_logger.warning("MCP tool call logging failed (continuing): %s", outcome)
            return result
        return outcome

    async def _safe_fire_mcp_tool_call_failure_logging(
        logging_obj: "LiteLLMLoggingObj | None",
        exception: Exception,
        start_time: datetime,
        user_api_key_auth: UserAPIKeyAuth,
        request_data: Mapping[str, object],
    ) -> None:
        try:
            await fire_mcp_tool_call_failure_logging(
                logging_obj, exception, start_time, user_api_key_auth, request_data
            )
        except Exception as logging_error:
            verbose_logger.warning("MCP tool call failure logging failed (continuing): %s", logging_error)

    def _relay_upstream_auth_http_exception(e: MCPUpstreamAuthError, request: Request) -> HTTPException:
        """Convert a client-forwarded pass-through upstream 401 into an HTTPException that preserves the
        upstream WWW-Authenticate, so a standards-compliant MCP client can run the upstream OAuth flow
        instead of the generic 500 the endpoint catch-all would return."""
        return e.to_http_exception(
            base_url=get_request_base_url(request),
            request_path=request.scope.get("_original_path") or request.url.path,
        )

    async def _handle_virtual_mcp_tool(
        request: Request,
        data: dict[str, Any],
        tool_name: str,
        user_api_key_dict: UserAPIKeyAuth,
    ) -> "CallToolResult":
        """Handle the virtual ``mcp_tool_search`` / ``mcp_tool_call`` REST tools (gated on
        ``mcp_tool_search_enabled``). Kept out of ``call_tool_rest_api`` so that endpoint stays a single
        dispatch. An upstream 401 raised by the virtual ``mcp_tool_call`` propagates unhandled to the
        caller's ``except MCPUpstreamAuthError`` relay, the same as the direct call path."""
        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
        from litellm.proxy.mcp_server.tool_search import (
            AGENT_SEARCH_TOOL_NAME,
            DEFAULT_AGENT_SEARCH_TOP_K,
            MCP_TOOL_SEARCH_TOOL_NAME,
            SKILL_SEARCH_TOOL_NAME,
            coerce_top_k,
            handle_agent_search,
            handle_mcp_tool_call,
            handle_mcp_tool_search,
            handle_skill_search,
            non_object_tool_arguments_error,
        )
        from litellm.proxy.proxy_server import general_settings, proxy_config, proxy_logging_obj

        if not getattr(getattr(user_api_key_dict, "object_permission", None), "mcp_tool_search_enabled", False):
            raise HTTPException(
                status_code=403,
                detail={"error": "forbidden", "message": f"{tool_name} requires mcp_tool_search_enabled on the key"},
            )
        arguments_error: Final = non_object_tool_arguments_error(data.get("arguments"))
        if arguments_error is not None:
            raise arguments_error
        tool_arguments: Final = data.get("arguments") or _NO_TOOL_ARGUMENTS
        if tool_name == AGENT_SEARCH_TOOL_NAME:
            return await handle_agent_search(
                query=str(tool_arguments.get("query", "")),
                top_k=coerce_top_k(
                    tool_arguments.get("top_k", DEFAULT_AGENT_SEARCH_TOP_K), default=DEFAULT_AGENT_SEARCH_TOP_K
                ),
                user_api_key_dict=user_api_key_dict,
            )
        if tool_name == SKILL_SEARCH_TOOL_NAME:
            return await handle_skill_search(
                query=str(tool_arguments.get("query", "")),
                top_k=coerce_top_k(
                    tool_arguments.get("top_k", DEFAULT_SKILL_SEARCH_TOP_K), default=DEFAULT_SKILL_SEARCH_TOP_K
                ),
                user_api_key_dict=user_api_key_dict,
            )
        rest_client_ip: Final = IPAddressUtils.get_mcp_client_ip(request)
        (
            virtual_mcp_auth_header,
            virtual_mcp_server_auth_headers,
            virtual_raw_headers,
            virtual_oauth2_headers,
        ) = _extract_mcp_headers_from_request(request, user_api_key_dict)
        if tool_name == MCP_TOOL_SEARCH_TOOL_NAME:
            return await handle_mcp_tool_search(
                query=tool_arguments.get("query", ""),
                top_k=coerce_top_k(tool_arguments.get("top_k", 5)),
                user_api_key_dict=user_api_key_dict,
                client_ip=rest_client_ip,
                mcp_auth_header=virtual_mcp_auth_header,
                mcp_server_auth_headers=virtual_mcp_server_auth_headers,
                oauth2_headers=virtual_oauth2_headers,
                raw_headers=virtual_raw_headers,
            )
        # MCP_TOOL_CALL_TOOL_NAME: run the same pre-call pipeline as the normal path so the tool
        # execution is spend-logged and guardrail-checked.
        virtual_processor: Final = ProxyBaseLLMRequestProcessing(data=data)
        _request_start_time: Final = datetime.now()  # noqa: DTZ005  # naive to match the tool start time below
        async with proxy_logging_obj.alert_if_tool_call_hangs(
            f"MCP: {tool_arguments.get('tool_name', '')}", user_api_key_dict
        ):
            try:
                (virtual_data, virtual_logging_obj) = await virtual_processor.common_processing_pre_call_logic(
                    request=request,
                    user_api_key_dict=user_api_key_dict,
                    proxy_config=proxy_config,
                    route_type=CallTypes.call_mcp_tool.value,
                    proxy_logging_obj=proxy_logging_obj,
                    general_settings=general_settings,
                )
                _tool_start_time: Final = datetime.now()
                result: Final = await handle_mcp_tool_call(
                    tool_name=tool_arguments.get("tool_name", ""),
                    arguments=tool_arguments.get("arguments") or {},
                    user_api_key_dict=user_api_key_dict,
                    client_ip=rest_client_ip,
                    mcp_auth_header=virtual_mcp_auth_header,
                    mcp_server_auth_headers=virtual_mcp_server_auth_headers,
                    oauth2_headers=virtual_oauth2_headers,
                    raw_headers=virtual_raw_headers,
                    litellm_logging_obj=virtual_logging_obj,
                    guardrail_context=MCPRequestContext.resolve_guardrail_context(virtual_data),
                    incoming_bearer_token=MCPRequestHandler.get_guardrail_bearer_token(
                        request.headers, user_api_key_dict
                    ),
                    flatten_url_elicitation=True,
                )
            except Exception as e:
                virtual_request_data: Final = virtual_processor.data
                await _safe_fire_mcp_tool_call_failure_logging(
                    virtual_request_data.get("litellm_logging_obj"),
                    e,
                    _request_start_time,
                    user_api_key_dict,
                    virtual_request_data,
                )
                raise
            return await _safe_fire_mcp_tool_call_logging(
                virtual_logging_obj,
                result,
                _tool_start_time,
                datetime.now(),
                user_api_key_auth=user_api_key_dict,
                request_data=data,
            )

    def _get_server_auth_header(
        server: MCPServer,
        mcp_server_auth_headers: dict[str, dict[str, str]] | None,
        mcp_auth_header: str | None,
    ) -> dict[str, str] | str | None:
        """Helper function to get server-specific auth header with case-insensitive matching."""
        from litellm.proxy.mcp_server.utils import (
            lookup_mcp_server_auth_in_headers,
        )

        if mcp_server_auth_headers:
            server_auth: Final = lookup_mcp_server_auth_in_headers(
                mcp_server_auth_headers,
                alias=server.alias,
                server_name=server.server_name,
                access_groups=server.access_groups,
            )
            if server_auth is not None:
                return server_auth
        return mcp_auth_header

    def _is_v1_resolved_oauth2_server(server: MCPServer | None) -> bool:
        """Whether this server's per-user OAuth2 token is still resolved by v1.

        A server the v2 resolver owns reads its stored token from the resolver at connect
        time and drops any Authorization built for it here, so the v1 lookup would be a DB
        round-trip whose result is discarded. Mirrors the same guard on the protocol listing
        path and in ``_resolve_oauth2_headers_for_tool_call``.
        """
        from litellm.proxy.mcp_server.outbound_credentials.adapter import (
            to_server_spec,
        )

        if server is None or getattr(server, "auth_type", None) != MCPAuth.oauth2:
            return False
        return to_server_spec(server) is None

    def _v1_resolved_oauth2_server_ids(allowed_server_ids: Sequence[str]) -> set[str]:
        """Return the subset of *allowed_server_ids* whose per-user OAuth2 token is still
        resolved by v1.

        Used as a cheap pre-flight check to skip bulk credential fetching when no such
        server is involved in the current request.
        """
        return {
            sid
            for sid in allowed_server_ids
            if _is_v1_resolved_oauth2_server(global_mcp_server_manager.get_mcp_server_by_id(sid))
        }

    def _checked_caller_headers(
        server: MCPServer,
        caller_oauth2_headers: Mapping[str, str] | None,
        raw_headers: Mapping[str, str],
        user_api_key_dict: UserAPIKeyAuth,
        scope_servers: Sequence[MCPServer] | None = None,
    ) -> dict[str, str] | None:  # mutable-ok: extra_headers keeps the plain-dict header contract
        if not caller_oauth2_headers or not checks_forwarded_token(server):
            return None
        if caller_authorization_fans_out(server, scope_servers):
            return None
        exact_authorization: Final = next(
            (v for k, v in raw_headers.items() if k.lower() == "authorization" and v), None
        )
        if exact_authorization is None:
            return None
        return client_forwarded_authorization_headers(
            server, {"Authorization": exact_authorization}, dict(raw_headers), user_api_key_dict
        )

    async def _get_user_oauth_extra_headers(
        server: MCPServer,
        user_api_key_dict: UserAPIKeyAuth,
        prefetched_creds: dict[str, "OAuthCredentialPayload"] | None = None,
    ) -> dict[str, str] | None:
        """
        For OAuth2 servers, look up the user's stored access token and return it
        as extra_headers {"Authorization": "Bearer <token>"} so that it reaches
        the MCP server the same way the admin "Add MCP / Authorize and Fetch" flow does.
        Returns None for non-OAuth2 servers or when no credential is stored.

        A server the v2 resolver owns is skipped; see ``_is_v1_resolved_oauth2_server``.

        Args:
            prefetched_creds: Optional dict keyed by server_id with credential payloads.
                              When provided, avoids a per-server DB round-trip.
        """
        if not _is_v1_resolved_oauth2_server(server):
            return None
        user_id: Final[str | None] = getattr(user_api_key_dict, "user_id", None)
        server_id: Final[str | None] = getattr(server, "server_id", None)
        if not user_id or not server_id:
            return None
        try:
            from litellm.proxy.mcp_server.db import (
                get_user_oauth_credential,
                resolve_valid_user_oauth_token,
            )

            prisma_client = None
            if prefetched_creds is not None:
                cred = prefetched_creds.get(server_id)
            else:
                from litellm.proxy.utils import get_prisma_client_or_throw

                prisma_client = get_prisma_client_or_throw(
                    "Database not connected. Connect a database to use OAuth2 MCP tools."
                )
                cred = await get_user_oauth_credential(prisma_client, user_id, server_id)
            cred = await resolve_valid_user_oauth_token(
                user_id=user_id,
                server=server,
                cred=cred,
                prisma_client=prisma_client,
            )
            if cred and cred.get("access_token"):
                return {"Authorization": f"Bearer {cred['access_token']}"}
        except Exception as e:
            verbose_logger.warning(
                "_get_user_oauth_extra_headers: failed to retrieve credential for user=%s server=%s: %s",
                user_id,
                server_id,
                e,
            )
        return None

    async def _prefetch_user_oauth_creds(
        user_api_key_dict: UserAPIKeyAuth,
    ) -> dict[str, "OAuthCredentialPayload"]:
        """Fetch all OAuth2 credentials for the user in a single DB query.

        Returns a dict keyed by server_id. Used to avoid N+1 DB queries when
        iterating over multiple OAuth2 MCP servers.
        """
        user_id: Final[str | None] = getattr(user_api_key_dict, "user_id", None)
        if not user_id:
            return {}
        try:
            from litellm.proxy.mcp_server.db import (
                list_user_oauth_credentials,
            )
            from litellm.proxy.utils import get_prisma_client_or_throw

            prisma_client: Final = get_prisma_client_or_throw(
                "Database not connected. Connect a database to use OAuth2 MCP tools."
            )
            creds: Final = await list_user_oauth_credentials(prisma_client, user_id)
            return {c["server_id"]: c for c in creds if "server_id" in c}
        except Exception as e:
            verbose_logger.warning("_prefetch_user_oauth_creds: failed to prefetch for user=%s: %s", user_id, e)
            return {}

    def _create_tool_response_objects(tools: Sequence[MCPTool], server: MCPServer):
        """Helper function to create tool response objects.

        Enriches the server's ``mcp_info`` with ``server_id`` and ``alias`` so
        REST clients can map the internal ``server_name`` to the user-facing
        alias without needing access to the ``mcp_routes``-gated server listing.
        """
        enriched_mcp_info: Final[MCPInfo] = {
            **(server.mcp_info or {}),
            "server_id": server.server_id,
            "alias": server.alias,
        }
        return [
            ListMCPToolsRestAPIResponseObject.model_validate(
                {**tool.model_dump(by_alias=True, exclude={"mcp_info"}), "mcp_info": enriched_mcp_info}
            )
            for tool in tools
        ]

    def _extract_mcp_headers_from_request(
        request: Request,
        user_api_key_dict: UserAPIKeyAuth,
    ) -> tuple[  # mutable-ok: preserve the existing plain-dict header contract for MCP helpers
        str | None,
        dict[str, dict[str, str]] | None,
        dict[str, str],
        dict[str, str] | None,
    ]:
        """
        Extract MCP auth headers from HTTP request.

        Returns:
            Tuple of (mcp_auth_header, mcp_server_auth_headers, raw_headers, oauth2_headers)
        """
        from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import (
            OPTIONAL_STRING_ADAPTER,
            MCPRequestHandler,
        )
        from litellm.proxy.proxy_server import general_settings

        headers: Final = request.headers
        custom_key_header_name: Final = OPTIONAL_STRING_ADAPTER.validate_python(
            general_settings.get("litellm_key_header_name")
        )
        admitted_credential: Final = MCPRequestHandler.caller_admission_credential(
            headers,
            user_api_key_dict,
            custom_key_header_name=custom_key_header_name,
        )
        oauth2_headers_from_request: Final = MCPRequestHandler.get_oauth2_headers_from_headers(headers)
        (
            scrubbed_oauth2_headers,
            raw_headers,
            mcp_auth_header,
            mcp_server_auth_headers,
        ) = MCPRequestHandler.scrub_gateway_admission_credentials(
            admitted=False,
            admitted_credential=admitted_credential,
            oauth2_headers=oauth2_headers_from_request,
            raw_headers=dict(headers),
            mcp_auth_header=MCPRequestHandler.get_mcp_auth_header_from_headers(headers),
            mcp_server_auth_headers=MCPRequestHandler.get_mcp_server_auth_headers_from_headers(headers),
        )
        return mcp_auth_header, mcp_server_auth_headers, raw_headers, scrubbed_oauth2_headers

    def _resolve_mcp_server_id_for_rest(
        server_id: str,
        allowed_server_ids: set[str] | list[str],
        client_ip: str | None = None,
    ) -> str:
        """
        Map REST ``server_id`` (UUID, server_name, or alias) to canonical server_id.

        tools/list already did this; tools/call must match so clients can pass
        server names like ``order_status_mcp`` instead of only UUIDs.
        """
        allowed: Final = set(allowed_server_ids)
        if server_id in allowed:
            return server_id
        by_name: Final = global_mcp_server_manager.get_mcp_server_by_name(server_id, client_ip=client_ip)
        if by_name is not None and by_name.server_id in allowed:
            return by_name.server_id
        return server_id

    async def _resolve_allowed_mcp_servers_with_ip_filter(
        request: Request,
        user_api_key_dict: UserAPIKeyAuth,
        server_id: str,
    ) -> tuple[list[MCPServer], str]:
        """
        Resolve allowed MCP servers for a tool call with IP filtering.

        Args:
            request: The HTTP request object
            user_api_key_dict: The user's API key auth object
            server_id: The server ID to validate access for

        Returns:
            Tuple of (allowed MCPServer objects, canonical server_id)

        Raises:
            HTTPException: If the server_id is not allowed or not found
        """
        # Get all auth contexts
        auth_contexts: Final = await build_effective_auth_contexts(user_api_key_dict)

        # Collect allowed server IDs from all contexts, then apply IP filtering
        _rest_client_ip: Final = IPAddressUtils.get_mcp_client_ip(request)
        allowed_server_ids_set: set[str] = set()
        for auth_context in auth_contexts:
            servers = await global_mcp_server_manager.get_allowed_mcp_servers(
                user_api_key_auth=auth_context,
            )
            allowed_server_ids_set.update(servers)

        allowed_server_ids_set = set(
            global_mcp_server_manager.filter_server_ids_by_ip(list(allowed_server_ids_set), _rest_client_ip)
        )

        canonical_server_id: Final = _resolve_mcp_server_id_for_rest(server_id, allowed_server_ids_set, _rest_client_ip)

        if canonical_server_id not in allowed_server_ids_set:
            _server: Final = global_mcp_server_manager.get_mcp_server_by_id(
                server_id
            ) or global_mcp_server_manager.get_mcp_server_by_name(server_id)
            if (
                _server is not None
                and _rest_client_ip is not None
                and not global_mcp_server_manager.is_server_accessible_from_ip(_server, _rest_client_ip)
            ):
                raise HTTPException(
                    status_code=403,
                    detail={
                        "error": "ip_filtering",
                        "message": (
                            f"MCP server '{server_id}' is not accessible from your IP address "
                            f"({_rest_client_ip}). This server is restricted to internal "
                            "networks only. To make it externally accessible, set "
                            "'available_on_public_internet: true' in the server configuration."
                        ),
                    },
                )
            if _server is None:
                raise HTTPException(
                    status_code=404,
                    detail={
                        "error": "server_not_found",
                        "message": f"MCP server '{server_id}' was not found",
                    },
                )
            raise HTTPException(
                status_code=403,
                detail={
                    "error": "access_denied",
                    "message": f"The key is not allowed to access server {server_id}",
                },
            )

        # Build allowed_mcp_servers list (only include allowed servers)
        allowed_mcp_servers: Final[list[MCPServer]] = []
        for allowed_server_id in allowed_server_ids_set:
            server = global_mcp_server_manager.get_mcp_server_by_id(allowed_server_id)
            if server is not None:
                allowed_mcp_servers.append(server)

        return allowed_mcp_servers, canonical_server_id

    async def _list_server_tools(
        server: MCPServer,
        server_auth_header: dict[str, str] | str | None,
        raw_headers: dict[str, str] | None,
        user_api_key_auth: UserAPIKeyAuth | None,
        extra_headers: dict[str, str] | None,
        client_ip: str | None,
        proxy_logging_obj: "ProxyLogging | None",
        *,
        record_listing: bool,
        use_tool_list_cache: bool,
        register_tool_names: bool = True,
    ) -> list[MCPTool]:
        mcp_auth_header: Final = (
            server_auth_header
            if server_auth_header is not None or not checks_forwarded_token(server)
            else await _get_byok_credential(server, user_api_key_auth)
        )
        return list(
            await global_mcp_server_manager.get_tools_from_server(
                server=server,
                mcp_auth_header=mcp_auth_header,
                extra_headers=extra_headers,
                add_prefix=False,
                raw_headers=raw_headers,
                client_ip=client_ip,
                user_api_key_auth=user_api_key_auth,
                proxy_logging_obj=proxy_logging_obj,
                record_listing=record_listing,
                use_tool_list_cache=use_tool_list_cache,
                register_tool_names=register_tool_names,
            )
        )

    async def _get_tools_for_single_server(
        server: MCPServer,
        server_auth_header: dict[str, str] | str | None,
        raw_headers: dict[str, str] | None = None,
        user_api_key_auth: UserAPIKeyAuth | None = None,
        extra_headers: dict[str, str] | None = None,
        apply_tool_filters: bool = True,
        client_ip: str | None = None,
    ):
        """Helper function to get tools for a single server.

        When ``apply_tool_filters`` is False the raw server catalog is returned
        without the allowed_tools/disallowed_tools gate or the per-key tool
        permissions. This is the admin-only configuration view; every runtime
        path keeps the default True so callable tools stay filtered.
        """
        from litellm.proxy.proxy_server import proxy_logging_obj

        if apply_tool_filters and proxy_logging_obj is not None:
            await proxy_logging_obj.enforce_mcp_server_rate_limits(user_api_key_auth, server)
        with anyio.fail_after(MCP_TOOL_LISTING_TIMEOUT):
            if (
                server.uses_auth_profile
                and server.auth_type == MCPAuth.oauth2
                and isinstance(server.auth_profile_id, str)
            ):
                global_mcp_server_manager.catalog.assert_current(server)
            await verify_profile_token(server, user_api_key_auth)
        listed_generation: Final = global_mcp_server_manager.listed_tools_generation(server.server_id)
        tools: Final = await _list_server_tools(
            server,
            server_auth_header,
            raw_headers,
            user_api_key_auth,
            extra_headers,
            client_ip,
            proxy_logging_obj,
            record_listing=False,
            use_tool_list_cache=apply_tool_filters,
        )

        server_filtered: Final = filter_tools_by_allowed_tools(tools, server) if apply_tool_filters else tools
        served_tools: Final = (
            await filter_tools_by_key_team_permissions(
                tools=server_filtered,
                server_id=server.server_id,
                user_api_key_auth=user_api_key_auth,
            )
            if apply_tool_filters and user_api_key_auth
            else server_filtered
        )
        if apply_tool_filters:
            # Only a listing shaped for the caller's runtime view may set their
            # listed-tools slot; the admin-only unfiltered configuration view
            # must not warm it.
            global_mcp_server_manager.record_listed_tools(
                server,
                served_tools,
                ListedToolsCaller(
                    user_api_key_auth=user_api_key_auth,
                    mcp_auth_header=server_auth_header,
                    raw_headers=raw_headers,
                ),
                listed_generation,
                proxy_logging_obj=proxy_logging_obj,
            )

        return _create_tool_response_objects(served_tools, server)

    async def list_server_tools_for_management(
        registered: MCPServer, request: Request, user_api_key_dict: UserAPIKeyAuth, include_disabled_tools: bool
    ) -> Sequence[ListMCPToolsRestAPIResponseObject]:
        """The tools a server serves, whatever the caller's own grants, for someone who manages servers.

        Built-in servers narrow their definitions to a caller's grants, so they are asked for no caller. Looking at a
        server leaves tool routing as it was.
        """
        from litellm.proxy.proxy_server import proxy_logging_obj
        from litellm.types.mcp_server.mcp_server_manager import BuiltinToolServer

        server: Final = await resolve_usable_server(registered, user_api_key_dict)
        mcp_auth_header, mcp_server_auth_headers, raw_headers, caller_oauth2_headers = (
            _extract_mcp_headers_from_request(request, user_api_key_dict)
        )
        try:
            with anyio.fail_after(MCP_TOOL_LISTING_TIMEOUT):
                tools: Final = await _list_server_tools(
                    server,
                    _get_server_auth_header(server, mcp_server_auth_headers, mcp_auth_header),
                    raw_headers,
                    None if isinstance(server, BuiltinToolServer) else user_api_key_dict,
                    await _get_user_oauth_extra_headers(server, user_api_key_dict)
                    or _checked_caller_headers(server, caller_oauth2_headers, raw_headers, user_api_key_dict),
                    IPAddressUtils.get_mcp_client_ip(request),
                    proxy_logging_obj,
                    record_listing=False,
                    use_tool_list_cache=False,
                    register_tool_names=False,
                )
        except MCPUpstreamAuthError as e:
            raise HTTPException(
                status_code=e.status_code, detail={"error": "The MCP server did not authorize the tool listing."}
            ) from e
        except Exception as e:
            fault: Final = classify_list_exception(e)
            verbose_logger.warning(
                "Could not list tools of MCP server %s for management: %s", server.server_id, fault.tag
            )
            said: Final = ("The MCP server did not list its tools.", upstream_reason(str(e)))
            raise HTTPException(
                status_code=list_fault_http_status(fault),
                detail={"error": " ".join(filter(None, said))},
            ) from e
        shown: Final = tools if include_disabled_tools else filter_tools_by_allowed_tools(tools, server)
        visible: Final = (
            server
            if user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN
            else server.model_copy(
                update={"mcp_info": info_for_role(server), "alias": name_for_role(server.alias, server)}
            )
        )
        return _create_tool_response_objects(shown, visible)

    async def fetch_pinnable_tool_catalog(
        server: MCPServer, request: Request, user_api_key_dict: UserAPIKeyAuth
    ) -> dict[str, PinnedMCPTool]:
        from litellm.proxy.proxy_server import proxy_logging_obj

        mcp_auth_header, mcp_server_auth_headers, raw_headers, caller_oauth2_headers = (
            _extract_mcp_headers_from_request(request, user_api_key_dict)
        )
        try:
            upstream: Final = await _list_server_tools(
                server.model_copy(update={"pinned_tools": None, "tool_name_to_description": None}),
                _get_server_auth_header(server, mcp_server_auth_headers, mcp_auth_header),
                raw_headers,
                user_api_key_dict,
                await _get_user_oauth_extra_headers(server, user_api_key_dict)
                or _checked_caller_headers(server, caller_oauth2_headers, raw_headers, user_api_key_dict),
                IPAddressUtils.get_mcp_client_ip(request),
                None,
                record_listing=False,
                use_tool_list_cache=False,
            )
        except MCPUpstreamAuthError as e:
            if not checks_forwarded_token(server):
                raise
            raise _relay_upstream_auth_http_exception(e, request) from e
        scan: Final = await scan_tool_descriptions(
            apply_description_overrides(upstream, server),
            server,
            proxy_logging_obj,
            user_api_key_dict,
            raw_headers,
        )
        pinnable: Final = frozenset(tool.name for tool in scan.served)
        return {
            tool.name: PinnedMCPTool(description=tool.description or "", input_schema=tool.input_schema)
            for tool in upstream
            if tool.name in pinnable
        }

    async def _list_tools_for_single_server(
        server_id: str,
        allowed_server_ids: Sequence[str],
        rest_client_ip: str | None,
        mcp_server_auth_headers: dict[str, dict[str, str]],
        mcp_auth_header: str | None,
        raw_headers_from_request: dict[str, str],
        user_api_key_dict: UserAPIKeyAuth,
        apply_tool_filters: bool = True,
        caller_oauth2_headers: Mapping[str, str] | None = None,
    ) -> dict[str, object]:
        """Handle tool listing for a single server_id request."""
        # Resolve a server name to its UUID if needed
        _name_resolved = None
        if server_id not in allowed_server_ids:
            _name_resolved = global_mcp_server_manager.get_mcp_server_by_name(server_id)
            if _name_resolved is not None and _name_resolved.server_id in set(allowed_server_ids):
                server_id = _name_resolved.server_id

        if server_id not in allowed_server_ids:
            _server: Final = global_mcp_server_manager.get_mcp_server_by_id(server_id) or _name_resolved
            if (
                _server is not None
                and rest_client_ip is not None
                and not global_mcp_server_manager.is_server_accessible_from_ip(_server, rest_client_ip)
            ):
                raise HTTPException(
                    status_code=403,
                    detail={
                        "error": "ip_filtering",
                        "message": (
                            f"MCP server '{server_id}' is not accessible from your IP address "
                            f"({rest_client_ip}). This server is restricted to internal "
                            "networks only. To make it externally accessible, set "
                            "'available_on_public_internet: true' in the server configuration."
                        ),
                    },
                )
            raise HTTPException(
                status_code=403,
                detail={
                    "error": "access_denied",
                    "message": f"The key is not allowed to access server {server_id}",
                },
            )
        registered_server: Final = global_mcp_server_manager.get_mcp_server_by_id(server_id)
        if registered_server is None:
            return {
                "tools": [],
                "error": "server_not_found",
                "message": f"Server with id {server_id} not found",
            }
        server: Final = await resolve_usable_server(registered_server, user_api_key_dict, preflight_token=False)

        server_auth_header: Final = _get_server_auth_header(server, mcp_server_auth_headers, mcp_auth_header)
        user_oauth_extra_headers: Final = await _get_user_oauth_extra_headers(server, user_api_key_dict)

        try:
            list_tools_result: Final = await _get_tools_for_single_server(
                server,
                server_auth_header,
                raw_headers_from_request,
                user_api_key_dict,
                extra_headers=user_oauth_extra_headers
                or _checked_caller_headers(server, caller_oauth2_headers, raw_headers_from_request, user_api_key_dict),
                apply_tool_filters=apply_tool_filters,
                client_ip=rest_client_ip,
            )
        except MCPUpstreamAuthError:
            # Surface the upstream 401/403 to the caller so it can emit the
            # matching status code and WWW-Authenticate challenge; that is what
            # lets standards-compliant MCP clients run the upstream OAuth flow.
            raise
        except ProxyRateLimitError:
            raise
        except ProfileUnavailable:
            raise
        except MCPServerListError as e:
            refusal: Final = next(
                (cause for cause in iter_exception_tree(e) if isinstance(cause, MCPOAuthEndpointRefused)), None
            )
            if refusal is not None:
                detail: Final = (
                    f"OAuth {refusal.field} was refused. "
                    "Ask an admin to verify the saved URL and, if its host is trusted, add it to user_url_allowed_hosts."
                )
                raise HTTPException(
                    status_code=401,
                    detail=detail,
                    headers={"WWW-Authenticate": f"Bearer error_description={json.dumps(detail)}"},
                ) from e
            fault: Final = classify_list_exception(e)
            verbose_logger.info("Listing tools from %s failed with a %s fault", server.name, fault.tag)
            raise HTTPException(
                status_code=list_fault_http_status(fault),
                detail={
                    "error": fault.tag,
                    "message": fault.public_message or f"Failed to list tools from server {get_server_prefix(server)}",
                },
            ) from e
        except Exception as e:
            verbose_logger.exception("Error getting tools from %s: %s", server.name, e)
            return {
                "tools": [],
                "error": "server_error",
                "message": f"Failed to get tools from server {server.name}: {e}",
            }
        return {
            "tools": list_tools_result,
            "error": None,
            "message": "Successfully retrieved tools",
        }

    def _as_query_str(value: object) -> str | None:
        """Coerce an Optional[str] Query param to str|None, dropping unresolved FastAPI defaults."""
        return value if isinstance(value, str) else None

    async def _resolve_acting_auth(
        toolset_name: str | None,
        user_api_key_dict: UserAPIKeyAuth,
    ) -> UserAPIKeyAuth:
        """The one credential this tools request acts as.

        A toolset name pins the acting principal to that toolset through ``_apply_toolset_scope``,
        which itself swaps a dashboard session for its admitted subject; otherwise the swap happens
        here so both shapes resolve as the same identity."""
        if not toolset_name:
            return await acting_user_auth(user_api_key_dict)

        from litellm.proxy.utils import get_prisma_client_or_throw

        prisma_client: Final = get_prisma_client_or_throw("Database not available. Connect a database to your proxy")
        toolset: Final = await global_mcp_server_manager.get_toolset_by_name_cached(prisma_client, toolset_name)
        if toolset is None:
            raise HTTPException(
                status_code=404,
                detail=f"Toolset '{toolset_name}' not found",
            )
        return await apply_toolset_scope(user_api_key_dict, toolset.toolset_id)

    async def permitted_mcp_server_ids(request: Request, auth: UserAPIKeyAuth) -> tuple[tuple[str, ...], int]:
        contexts: Final = await build_effective_auth_contexts(auth)
        grants: Final = tuple(
            [await global_mcp_server_manager.get_allowed_mcp_servers(user_api_key_auth=context) for context in contexts]
        )
        allowed, blocked = global_mcp_server_manager.filter_server_ids_by_ip_with_info(
            list(dict.fromkeys(chain.from_iterable(grants))), IPAddressUtils.get_mcp_client_ip(request)
        )
        return tuple(allowed), blocked

    @router.get("/tools/list", dependencies=[Depends(user_api_key_auth)])
    @catalog_operation(global_manager)
    @shares_additive_entitlement_reads
    async def list_tool_rest_api(
        request: Request,
        server_id: str | None = Query(None, description="The server id to list tools for"),
        mcp_server_name: str | None = Query(None, description="Filter tools to a single MCP server by name or alias"),
        toolset_name: str | None = Query(None, description="Filter tools to a single toolset by name"),
        include_disabled_tools: bool = Query(
            False,
            description=(
                "Admin only. Return the full server tool catalog without the "
                "allowed_tools filter or per-key tool permissions, so the MCP "
                "settings UI can configure the allowlist. Ignored for non-admins."
            ),
        ),
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    ) -> dict[str, object]:
        """
        List all available tools with information about the server they belong to.

        Example response:
        {
            "tools": [
                {
                    "name": "create_zap",
                    "description": "Create a new zap",
                    "inputSchema": "tool_input_schema",
                    "mcp_info": {
                        "server_name": "zapier",
                        "logo_url": "https://www.zapier.com/logo.png",
                        "server_id": "a1b2c3d4-...",
                        "alias": "zapier_prod",
                    }
                }
            ],
            "error": null,
            "message": "Successfully retrieved tools"
        }
        """
        reject_disallowed_mcp_client(request.headers, user_api_key_dict)
        try:
            mcp_server_name = _as_query_str(mcp_server_name)
            toolset_name = _as_query_str(toolset_name)
            user_api_key_dict = await _resolve_acting_auth(toolset_name, user_api_key_dict)

            # The full catalog (allowlist filter skipped) is admin-only so the
            # REST endpoint can't be used to enumerate deliberately-disabled tools.
            apply_tool_filters: Final = not (include_disabled_tools and user_api_key_has_admin_view(user_api_key_dict))

            if server_id is None:
                server_id = mcp_server_name

            if (
                apply_tool_filters
                and server_id is None
                and toolset_name is None
                and getattr(
                    getattr(user_api_key_dict, "object_permission", None),
                    "mcp_tool_search_enabled",
                    False,
                )
            ):
                from litellm.proxy.mcp_server.tool_search import (
                    get_virtual_tool_definitions,
                )

                return {
                    "tools": get_virtual_tool_definitions(),
                    "error": None,
                    "message": "Successfully retrieved tools",
                }

            mcp_auth_header, mcp_server_auth_headers, raw_headers_from_request, caller_oauth2_headers = (
                _extract_mcp_headers_from_request(request, user_api_key_dict)
            )

            _rest_client_ip: Final = IPAddressUtils.get_mcp_client_ip(request)
            allowed_server_ids, _ip_blocked_count = await permitted_mcp_server_ids(request, user_api_key_dict)

            # If server_id is specified, only query that specific server
            if server_id:
                return await _list_tools_for_single_server(
                    server_id=server_id,
                    allowed_server_ids=allowed_server_ids,
                    rest_client_ip=_rest_client_ip,
                    mcp_server_auth_headers=mcp_server_auth_headers or {},
                    mcp_auth_header=mcp_auth_header,
                    raw_headers_from_request=raw_headers_from_request,
                    user_api_key_dict=user_api_key_dict,
                    apply_tool_filters=apply_tool_filters,
                    caller_oauth2_headers=caller_oauth2_headers,
                )
            else:
                if not allowed_server_ids:
                    if _ip_blocked_count > 0:
                        raise HTTPException(
                            status_code=403,
                            detail={
                                "error": "ip_filtering",
                                "message": (
                                    f"No MCP tools are available for your IP address ({_rest_client_ip}). "
                                    f"{_ip_blocked_count} server(s) are restricted to internal networks only. "
                                    "To make servers externally accessible, set "
                                    "'available_on_public_internet: true' in the server configuration."
                                ),
                            },
                        )
                    raise HTTPException(
                        status_code=403,
                        detail={
                            "error": "access_denied",
                            "message": "The key is not allowed to access any MCP servers.",
                        },
                    )

                # Pre-fetch OAuth credentials only when at least one allowed server uses OAuth2,
                # to avoid an unnecessary DB round-trip on requests with no OAuth2 MCP servers.
                prefetched_oauth_creds: Final = (
                    await _prefetch_user_oauth_creds(user_api_key_dict)
                    if _v1_resolved_oauth2_server_ids(allowed_server_ids)
                    else {}
                )

                async def list_server(
                    server: MCPServer,
                ) -> tuple[Sequence[ListMCPToolsRestAPIResponseObject], ServerOutcome]:
                    server_auth_header: Final = _get_server_auth_header(
                        server, mcp_server_auth_headers, mcp_auth_header
                    )
                    user_oauth_extra_headers: Final = await _get_user_oauth_extra_headers(
                        server,
                        user_api_key_dict,
                        prefetched_creds=prefetched_oauth_creds,
                    )
                    try:
                        tools_result: Final = await _get_tools_for_single_server(
                            server,
                            server_auth_header,
                            raw_headers_from_request,
                            user_api_key_dict,
                            extra_headers=user_oauth_extra_headers
                            or _checked_caller_headers(
                                server,
                                caller_oauth2_headers,
                                raw_headers_from_request,
                                user_api_key_dict,
                                scope_servers=queried_servers,
                            ),
                            apply_tool_filters=apply_tool_filters,
                            client_ip=_rest_client_ip,
                        )
                    except ProfileUnavailable as e:
                        return (), ServerListFault(tag="internal", status_code=e.status_code)
                    except Exception as e:
                        verbose_logger.warning(
                            "Error getting tools from %s: %s", server.name, classify_list_exception(e).tag
                        )
                        return (), classify_list_exception(e)
                    return tools_result, ServerListOk(tool_count=len(tools_result))

                from litellm.proxy.mcp_server.artifact_tools import is_hidden_builtin_artifacts

                registered_servers: Final = tuple(
                    server
                    for server in map(global_mcp_server_manager.get_mcp_server_by_id, allowed_server_ids)
                    if server is not None and not is_hidden_builtin_artifacts(server)
                )
                resolutions: Final = await resolve_effective_servers(
                    registered_servers, user_api_key_dict, preflight_token=False
                )
                queried_servers: Final = resolutions.usable
                listings: Final = tuple([await list_server(server) for server in queried_servers])
                list_tools_result: Final = [tool for tools, _ in listings for tool in tools]
                server_outcomes: Final = MappingProxyType(
                    {
                        **{
                            _aggregate_server_key(server): outcome
                            for server, (_, outcome) in zip(queried_servers, listings)
                        },
                        **unusable_profile_list_outcomes(resolutions.left_out),
                    }
                )
                errors: Final = tuple(
                    f"{key}: {outcome.tag}" for key, outcome in server_outcomes.items() if outcome.tag != "ok"
                )
                error_message: Final = (
                    "Failed to get tools from servers: " + "; ".join(errors)
                    if errors and not list_tools_result
                    else None
                )
                return {
                    "tools": list_tools_result,
                    "error": "partial_failure" if error_message else None,
                    "message": (error_message if error_message else "Successfully retrieved tools"),
                    "server_outcomes": {key: outcome_wire_value(outcome) for key, outcome in server_outcomes.items()},
                }

        except MCPUpstreamAuthError as e:
            # Surface upstream pass-through 401/403 challenges to the client so
            # standards-compliant MCP clients can run the upstream OAuth flow.
            raise e.to_http_exception(
                base_url=get_request_base_url(request),
                request_path=request.scope.get("_original_path") or request.url.path,
            )
        except HTTPException as http_exc:
            if http_exc.status_code == status.HTTP_404_NOT_FOUND or server_id:
                # Single-server requests relay the truthful status (a 502/504 upstream fault must
                # not masquerade as a 200 empty-success body); only the multi-server aggregate
                # keeps the legacy error-dict response shape below.
                raise
            # Internal access/IP 403s keep the legacy error-dict response shape
            # so the existing contract stays intact.
            verbose_logger.exception("HTTPException in list_tool_rest_api: %s", str(http_exc))
            return {
                "tools": [],
                "error": "unexpected_error",
                "message": (f"An unexpected error occurred: {http_exc.detail}"),
            }
        except Exception as e:
            verbose_logger.exception("Unexpected error in list_tool_rest_api: %s", str(e))
            return {
                "tools": [],
                "error": "unexpected_error",
                "message": f"An unexpected error occurred: {e}",
            }

    async def _execute_rest_mcp_tool(
        request: Request,
        tool_name: str,
        tool_arguments: object,
        allowed_mcp_servers: Sequence[MCPServer],
        canonical_server_id: str,
        target_server: MCPServer | None,
        user_api_key_dict: UserAPIKeyAuth,
        data: Mapping[str, object],
        logging_obj: "LiteLLMLoggingObj | None",
        guardrail_auth: UserAPIKeyAuth,
    ) -> "tuple[CallToolResult | InputRequiredResult, datetime]":
        from litellm.proxy.mcp_server.tool_search import non_object_tool_arguments_error

        (
            mcp_auth_header,
            mcp_server_auth_headers,
            raw_headers_from_request,
            caller_oauth2_headers_from_request,
        ) = _extract_mcp_headers_from_request(request, user_api_key_dict)
        typed_data: Final = TypeAdapter(dict[str, object]).validate_python(data)
        request_metadata: Final = TypeAdapter(dict[str, object]).validate_python(typed_data.get("metadata") or {})
        user_api_key_auth_from_metadata: Final = request_metadata.get("user_api_key_auth")
        request_auth: Final = (
            {"user_api_key_auth": TypeAdapter(UserAPIKeyAuth).validate_python(user_api_key_auth_from_metadata)}
            if user_api_key_auth_from_metadata is not None
            else {}
        )
        request_headers: Final = {
            **({"mcp_auth_header": mcp_auth_header} if mcp_auth_header else {}),
            **({"mcp_server_auth_headers": mcp_server_auth_headers} if mcp_server_auth_headers else {}),
            "raw_headers": raw_headers_from_request,
        }
        execution_data: Final = MappingProxyType({**typed_data, **request_auth, **request_headers})
        _stamp_mcp_tool_metadata(logging_obj, canonical_server_id, tool_name)
        user_oauth_extra_headers: Final = (
            await _get_user_oauth_extra_headers(target_server, user_api_key_dict) if target_server is not None else None
        )
        caller_oauth2_headers: Final = (
            caller_oauth2_headers_from_request
            if target_server is not None and target_server.auth_type in _CLIENT_FORWARDED_TOKEN_AUTH_TYPES
            else None
        )
        arguments_error: Final = non_object_tool_arguments_error(tool_arguments)
        if arguments_error is not None:
            raise arguments_error
        tool_start_time: Final = datetime.now()
        executed: Final = await execute_mcp_tool(
            name=tool_name,
            arguments=TypeAdapter(dict[str, object]).validate_python(tool_arguments),
            allowed_mcp_servers=list(allowed_mcp_servers),
            start_time=tool_start_time,
            user_api_key_auth=TypeAdapter(UserAPIKeyAuth | None).validate_python(
                execution_data.get("user_api_key_auth")
            ),
            mcp_auth_header=TypeAdapter(str | None).validate_python(execution_data.get("mcp_auth_header")),
            mcp_server_auth_headers=TypeAdapter(dict[str, dict[str, str]] | None).validate_python(
                execution_data.get("mcp_server_auth_headers")
            ),
            oauth2_headers=user_oauth_extra_headers or caller_oauth2_headers,
            raw_headers=TypeAdapter(dict[str, str] | None).validate_python(execution_data.get("raw_headers")),
            client_ip=IPAddressUtils.get_mcp_client_ip(request),
            litellm_logging_obj=logging_obj,
            guardrail_context=MCPRequestContext.resolve_guardrail_context(execution_data),
            requested_server_id=canonical_server_id,
            incoming_bearer_token=MCPRequestHandler.get_guardrail_bearer_token(request.headers, user_api_key_dict),
            guardrail_auth=guardrail_auth,
            flatten_url_elicitation=True,
        )
        return executed, tool_start_time

    async def _rest_tool_call_server_and_auth(
        user_api_key_auth: UserAPIKeyAuth,
        allowed_mcp_servers: Sequence[MCPServer],
        canonical_server_id: str,
        tool_name: str,
    ) -> tuple[MCPServer | None, UserAPIKeyAuth]:

        target_server: Final = next(
            (server for server in allowed_mcp_servers if server.server_id == canonical_server_id),
            None,
        )
        if target_server is None:
            return None, user_api_key_auth
        native_tool_name: Final = resolve_native_tool_name_for_server(
            tool_name,
            target_server,
            allowed_mcp_servers,
        )
        billing_tool_name: Final = add_server_prefix_to_name(
            native_tool_name,
            get_server_prefix(target_server),
        )
        guardrail_auth: Final = await MCPRequestHandler.billing_auth_for_tool_call(
            user_api_key_auth,
            tool_name=billing_tool_name,
            scoped_server=target_server,
            native_tool_name=native_tool_name,
            allowed_mcp_servers=allowed_mcp_servers,
        )
        return target_server, guardrail_auth

    @router.post("/tools/call", dependencies=[Depends(user_api_key_auth)], response_model=None)
    @catalog_operation(global_manager)
    async def call_tool_rest_api(
        request: Request,
        response: Response,
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    ) -> "CallToolResult":
        """
        REST API to call a specific MCP tool with the provided arguments
        """
        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
        from litellm.proxy.proxy_server import proxy_logging_obj

        processor: Final = ProxyBaseLLMRequestProcessing(data={})

        async def callback_headers(result: object) -> Mapping[str, str]:
            headers: Final = await proxy_logging_obj.post_call_response_headers_hook(
                data=processor.data,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # the processor holds a bare dict
                user_api_key_dict=user_api_key_dict,
                response=result,
                request_headers=dict(request.headers),
            )
            return _relayable_callback_headers(headers.items())

        try:
            result: Final = await _call_tool_rest(request, user_api_key_dict, processor)
        except HTTPException as e:
            failure_headers: Final = await callback_headers(None)
            if not failure_headers:
                raise
            existing_headers: Final = Headers(e.headers or {})
            raise HTTPException(
                status_code=e.status_code,
                detail=e.detail,
                headers={
                    **{name: value for name, value in failure_headers.items() if name not in existing_headers},
                    **(e.headers or {}),
                },
            ) from e
        response.headers.update(await callback_headers(result))
        return result

    @catalog_operation(global_manager)
    async def call_tool_without_response_headers(
        request: Request, user_api_key_dict: UserAPIKeyAuth
    ) -> "CallToolResult":
        from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing

        return await _call_tool_rest(request, user_api_key_dict, ProxyBaseLLMRequestProcessing(data={}))

    async def _call_tool_rest(
        request: Request,
        user_api_key_dict: UserAPIKeyAuth,
        proxy_base_llm_response_processor: "ProxyBaseLLMRequestProcessing",
    ) -> "CallToolResult":
        from fastapi import HTTPException

        from litellm.exceptions import BlockedPiiEntityError, GuardrailRaisedException
        from litellm.proxy.proxy_server import (
            general_settings,
            proxy_config,
            proxy_logging_obj,
        )

        reject_disallowed_mcp_client(request.headers, user_api_key_dict)
        raw_body: Final = await read_json_route_body(request)
        try:
            user_api_key_dict = await acting_user_auth(user_api_key_dict)
            body: Final = json.loads(raw_body)

            tool_name: Final[str | None] = body.get("name")
            decoded_body: Final = _DECODED_JSON.validate_python(body)
            data = decoded_body if is_str_keyed_dict(decoded_body) else {**unpackable_mapping(decoded_body)}
            proxy_base_llm_response_processor.data = data  # rebind-ok: the endpoint reads it for response headers
            tool_arguments: Final[object] = data.get("arguments") or {}

            from litellm.proxy.mcp_server.tool_search import VIRTUAL_TOOL_NAMES

            if tool_name in VIRTUAL_TOOL_NAMES:
                body_without_server_guardrails: Final = {
                    key: value for key, value in data.items() if key != MCP_SERVER_GUARDRAILS_KEY
                }
                return await _handle_virtual_mcp_tool(
                    request, body_without_server_guardrails, tool_name, user_api_key_dict
                )

            # Validate required parameters early
            server_id: Final[str | None] = body.get("server_id")
            if not server_id:
                raise HTTPException(
                    status_code=400,
                    detail={
                        "error": "missing_parameter",
                        "message": "server_id is required in request body",
                    },
                )

            if not tool_name:
                raise HTTPException(
                    status_code=400,
                    detail={
                        "error": "missing_parameter",
                        "message": "name is required in request body",
                    },
                )

            data["model"] = f"MCP: {tool_name}"
            model_metadata: Final[_MCPModelMetadata] = {
                **unpackable_mapping(data.get("metadata") or _NO_REQUEST_METADATA),
                "model_group": f"MCP: {tool_name}",
            }
            data["metadata"] = model_metadata
            _request_start_time: Final = datetime.now()  # noqa: DTZ005  # naive to match the tool start time below
            async with proxy_logging_obj.alert_if_tool_call_hangs(f"MCP: {tool_name}", user_api_key_dict):
                try:
                    (
                        allowed_mcp_servers,
                        canonical_server_id,
                    ) = await _resolve_allowed_mcp_servers_with_ip_filter(request, user_api_key_dict, server_id)
                except Exception as access_error:
                    try:
                        failure_pre_call_result: Final = (
                            await proxy_base_llm_response_processor.common_processing_pre_call_logic(
                                request=request,
                                user_api_key_dict=user_api_key_dict,
                                proxy_config=proxy_config,
                                route_type=CallTypes.call_mcp_tool.value,
                                proxy_logging_obj=proxy_logging_obj,
                                general_settings=general_settings,
                                skip_guardrails=True,
                                logging_auth=user_api_key_dict,
                            )
                        )
                        failure_data, failure_logging_candidate = TypeAdapter(
                            tuple[dict[str, object], object]
                        ).validate_python(failure_pre_call_result)
                        if isinstance(failure_logging_candidate, LiteLLMLoggingObj):
                            _stamp_mcp_tool_metadata(failure_logging_candidate, server_id, tool_name)
                            await _safe_fire_mcp_tool_call_failure_logging(
                                failure_logging_candidate,
                                access_error,
                                _request_start_time,
                                user_api_key_dict,
                                failure_data,
                            )
                        else:
                            verbose_logger.warning("MCP request processing did not return a logging object")
                    except Exception as logging_error:  # noqa: BLE001  # logging failures must not mask the access error
                        verbose_logger.warning("MCP tool call access-failure logging failed: %s", logging_error)
                    raise
                target_server, guardrail_auth = await _rest_tool_call_server_and_auth(
                    user_api_key_dict,
                    allowed_mcp_servers,
                    canonical_server_id,
                    tool_name,
                )
                try:
                    pre_call_result: Final = await proxy_base_llm_response_processor.common_processing_pre_call_logic(
                        request=request,
                        user_api_key_dict=user_api_key_dict,
                        proxy_config=proxy_config,
                        route_type=CallTypes.call_mcp_tool.value,
                        proxy_logging_obj=proxy_logging_obj,
                        general_settings=general_settings,
                        skip_guardrails=True,
                        logging_auth=guardrail_auth,
                    )
                    data, logging_candidate = TypeAdapter(tuple[dict[str, object], object]).validate_python(
                        pre_call_result
                    )
                    logging_obj: Final[LiteLLMLoggingObj | None] = (
                        logging_candidate if isinstance(logging_candidate, LiteLLMLoggingObj) else None
                    )
                    if logging_obj is None:
                        verbose_logger.warning("MCP request processing did not return a logging object")

                    executed, _tool_start_time = await _execute_rest_mcp_tool(
                        request=request,
                        tool_name=tool_name,
                        tool_arguments=tool_arguments,
                        allowed_mcp_servers=allowed_mcp_servers,
                        canonical_server_id=canonical_server_id,
                        target_server=target_server,
                        user_api_key_dict=user_api_key_dict,
                        data=data,
                        logging_obj=logging_obj,
                        guardrail_auth=guardrail_auth,
                    )
                    result: Final = complete_call_tool_result(executed, WireCompat.LEGACY)
                finally:
                    failure: Final = sys.exc_info()[1]
                    if isinstance(failure, Exception):
                        request_data: Final[Mapping[str, object]] = TypeAdapter(Mapping[str, object]).validate_python(
                            proxy_base_llm_response_processor.data
                        )
                        request_logging_obj_candidate: Final = request_data.get("litellm_logging_obj")
                        request_logging_obj: Final[LiteLLMLoggingObj | None] = (
                            request_logging_obj_candidate
                            if isinstance(request_logging_obj_candidate, LiteLLMLoggingObj)
                            else None
                        )
                        await _safe_fire_mcp_tool_call_failure_logging(
                            request_logging_obj,
                            failure,
                            _request_start_time,
                            guardrail_auth,
                            request_data,
                        )
                return await _safe_fire_mcp_tool_call_logging(
                    logging_obj,
                    result,
                    _tool_start_time,
                    datetime.now(),
                    user_api_key_auth=guardrail_auth,
                    request_data=data,
                )
        except MCPMissingUserEnvVarsError as e:
            verbose_logger.info(
                "MCP tool call missing per-user env vars: server_id=%s missing=%s",
                e.server_id,
                e.missing,
            )
            raise HTTPException(
                status_code=412,
                detail={
                    "error": "missing_user_env_vars",
                    "message": str(e),
                    "server_id": e.server_id,
                    "server_name": e.server_name,
                    "missing": e.missing,
                    "setup_url": e.setup_url,
                },
            )
        except BlockedPiiEntityError as e:
            verbose_logger.error("BlockedPiiEntityError in MCP tool call: %s", e)
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "blocked_pii_entity",
                    "message": str(e),
                    "entity_type": getattr(e, "entity_type", None),
                    "guardrail_name": getattr(e, "guardrail_name", None),
                },
            )
        except (GuardrailRaisedException, ModifyResponseException) as e:
            verbose_logger.error("Guardrail violation in MCP tool call: %s", e)
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "guardrail_violation",
                    "message": str(e),
                    "guardrail_name": getattr(e, "guardrail_name", None),
                },
            )
        except MCPUpstreamAuthError as e:
            # A client-forwarded pass-through upstream 401 from either the direct or the virtual call
            # branch. Relay it as a 401 + WWW-Authenticate so the MCP client can re-run upstream OAuth,
            # and log at info: an expected caller-must-reauth signal, not an operator-actionable error.
            verbose_logger.info("MCP tool call relaying upstream HTTP %s", e.status_code)
            raise _relay_upstream_auth_http_exception(e, request)
        except HTTPException as e:
            # Locally generated denials (tool/server permission, IP filtering, BYOK) stay at error level
            # so restriction probing keeps full monitoring visibility; the relayed upstream 401 above is
            # the only status demoted to info.
            verbose_logger.error("HTTPException in MCP tool call: %s", e)
            raise e
        except Exception as e:
            verbose_logger.exception("Unexpected error in MCP tool call: %s", e)
            raise HTTPException(
                status_code=500,
                detail={
                    "error": "internal_server_error",
                    "message": f"An unexpected error occurred: {e}",
                },
            )

    ########################################################
    # MCP Connection testing routes
    # /health -> Test if we can connect to the MCP server
    # /health/tools/list -> List tools from MCP server
    # For these routes users will dynamically pass the MCP connection params, they don't need to be on the MCP registry
    ########################################################
    from litellm.proxy.management_endpoints.mcp_management_endpoints import (  # noqa: F401  # legacy module exports
        NewMCPServerRequest,
        _inherit_credentials_from_existing_server,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
        inherit_credentials_from_existing_server,
    )

    def _extract_credentials(
        request: NewMCPServerRequest,
    ) -> tuple[str | None, str | None, list[str] | None]:
        """
        Extract OAuth credentials from the nested ``request.credentials`` dict.

        Returns:
            (client_id, client_secret, scopes) — any value may be ``None``.
        """
        creds: Final = request.credentials if isinstance(request.credentials, dict) else {}
        client_id: Final[str | None] = creds.get("client_id")
        client_secret: Final[str | None] = creds.get("client_secret")
        scopes_raw: Final = creds.get("scopes")
        scopes: Final[list[str] | None] = scopes_raw if isinstance(scopes_raw, list) else None
        return client_id, client_secret, scopes

    _STAGED_AUTH_VALUE_AUTH_TYPES: Final = frozenset(
        (MCPAuth.api_key, MCPAuth.bearer_token, MCPAuth.basic, MCPAuth.authorization, MCPAuth.token)
    )

    @dataclass(frozen=True, slots=True)
    class _StagedServerTest:
        request: NewMCPServerRequest
        mcp_auth_header: str | None
        oauth2_headers: dict[str, str] | None

    def _preview_origin(url: str | None) -> tuple[str, str, int | None] | None:
        if not url:
            return None
        try:
            parsed: Final = httpx.URL(url)
        except httpx.InvalidURL:
            return None
        if parsed.scheme not in ("http", "https") or not parsed.host:
            return None
        return parsed.scheme, parsed.host, parsed.port

    def _stage_server_test(new_mcp_server_request: NewMCPServerRequest, headers: Headers) -> _StagedServerTest:
        """
        Resolve the credentials a not-yet-saved server config carries for a preview call.

        Both preview endpoints (``/test/connection`` and ``/test/tools/list``) must hand the
        temporary client the same credentials, or a server that the saved connection reaches
        fine fails one of them.
        """
        from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import (
            MCPRequestHandler,
        )

        # A test on the default credential would look like it tried the accounts.
        refuse_accounts(new_mcp_server_request.auth_profiles)

        saved_server: Final = (
            global_mcp_server_manager.get_mcp_server_by_id(new_mcp_server_request.server_id)
            if new_mcp_server_request.server_id
            else None
        )
        saved_origin: Final = _preview_origin(saved_server.url) if saved_server else None
        preview_origin: Final = _preview_origin(new_mcp_server_request.url)
        may_inherit: Final = new_mcp_server_request.auth_type not in _STAGED_AUTH_VALUE_AUTH_TYPES or (
            saved_origin is not None and saved_origin == preview_origin
        )
        request: Final = (
            inherit_credentials_from_existing_server(new_mcp_server_request) if may_inherit else new_mcp_server_request
        )
        mcp_auth_header: Final = (
            request.credentials.get("auth_value")
            if request.auth_type in _STAGED_AUTH_VALUE_AUTH_TYPES and isinstance(request.credentials, dict)
            else None
        )
        # Authorization doubles as the admission fallback (LITELLM_API_KEY_HEADER_NAME_SECONDARY):
        # when the primary x-litellm-api-key header is absent, the Authorization value is the
        # caller's LiteLLM key, not an upstream token, and must never be forwarded upstream.
        oauth2_headers: Final = (
            MCPRequestHandler.get_oauth2_headers_from_headers(headers)
            if request.auth_type in UPSTREAM_OAUTH_DISCOVERY_AUTH_TYPES
            and headers.get(MCPRequestHandler.LITELLM_API_KEY_HEADER_NAME_PRIMARY)
            else None
        )
        preview_request: Final = (
            request.model_copy(
                update={"mcp_info": {**(request.mcp_info or {}), "protocol_version": saved_server.protocol_version}}
            )
            if saved_server is not None and "protocol_version" not in (request.mcp_info or {})
            else request
        )
        return _StagedServerTest(
            request=preview_request, mcp_auth_header=mcp_auth_header, oauth2_headers=oauth2_headers
        )

    async def _list_tools_within(client: MCPClient, deadline: float) -> list[MCPTool] | None:
        with anyio.move_on_after(deadline):
            return await client.list_tools(raise_on_error=True)
        return None

    async def _execute_with_mcp_client(
        request: NewMCPServerRequest,
        operation: Callable[..., Awaitable[Mapping[str, object]]],
        mcp_auth_header: str | dict[str, str] | None = None,
        oauth2_headers: dict[str, str] | None = None,
        raw_headers: dict[str, str] | None = None,
        timeout_seconds: float = MCP_TOOL_LISTING_TIMEOUT,
    ) -> Mapping[str, object]:
        """
        Create a temporary MCP client from *request*, run *operation*, and return the result.

        For M2M OAuth servers (those with ``client_id``, ``client_secret``, and
        ``token_url``), the incoming ``oauth2_headers`` are dropped so that
        ``resolve_mcp_auth`` can auto-fetch a token via ``client_credentials``.

        Args:
            request: MCP server configuration submitted by the UI.
            operation: Async callable that receives the created client and returns a result dict.
            mcp_auth_header: Pre-resolved credential header (API-key / bearer token).
            oauth2_headers: Headers extracted from the incoming request (may contain the
                litellm API key — must NOT be forwarded for M2M servers).
            raw_headers: Raw request headers forwarded for stdio env construction.
            timeout_seconds: Cap on OAuth discovery, connect, handshake, and *operation*
                combined. Defaults to ``MCP_TOOL_LISTING_TIMEOUT`` (30s, below common LB
                timeouts) so an unreachable upstream yields this endpoint's JSON error
                instead of an opaque load-balancer 504 with an empty body.

        Returns:
            The dict returned by *operation*, or an error dict on failure.
        """
        try:
            client_id, client_secret, scopes = _extract_credentials(request)

            _oauth2_flow: Final = resolve_test_oauth2_flow(
                oauth2_flow=request.oauth2_flow,
                token_url=request.token_url,
                client_id=client_id,
                client_secret=client_secret,
            )

            # Static previews inherit credentials before this step, but must not resolve back to
            # the saved record during client creation and discard the edited connection settings.
            preview_server_id: Final = (
                ""
                if request.auth_type in _STAGED_AUTH_VALUE_AUTH_TYPES or request.auth_type in (None, MCPAuth.none)
                else request.server_id or ""
            )
            server_model: Final = MCPServer(
                server_id=preview_server_id,
                name=request.alias or request.server_name or "",
                url=request.url,
                transport=request.transport,
                auth_type=request.auth_type,
                mcp_info=request.mcp_info,
                timeout=request.timeout,
                command=request.command,
                args=request.args,
                env=request.env,
                static_headers=request.static_headers,
                client_id=client_id,
                client_secret=client_secret,
                issuer=request.issuer,
                token_url=request.token_url,
                scopes=scopes,
                authorization_url=request.authorization_url,
                registration_url=request.registration_url,
                oauth2_flow=_oauth2_flow,
                instructions=request.instructions,
            )

            stdio_env: Final = global_mcp_server_manager.build_stdio_env(server_model, raw_headers)

            # For M2M OAuth servers, drop the incoming Authorization header so that
            # resolve_mcp_auth can auto-fetch a token via client_credentials.
            effective_oauth2_headers: Final = None if server_model.has_client_credentials else oauth2_headers

            # Interactive authorization_code tools preview: the operator holds a just-authorized
            # token but it is not persisted yet. Resolve it through the v2 resolver via a one-shot
            # presented store - the same path runtime uses for the stored token - rather than the
            # caller-override path _create_mcp_client refuses for authorization_code. The bare token
            # becomes the upstream credential, so it is not also forwarded as a caller header. Gated
            # to the v2-mapped oauth2 case (to_server_spec non-None); M2M (client_credentials),
            # delegate/passthrough, and token-exchange are unaffected.
            from litellm.proxy.mcp_server.outbound_credentials import (  # noqa: PLC0415
                UpstreamCredentialProvider,
            )
            from litellm.proxy.mcp_server.outbound_credentials.adapter import (  # noqa: PLC0415
                to_server_spec,
            )
            from litellm.proxy.mcp_server.outbound_credentials.oauth_token_store import (  # noqa: PLC0415
                OAuthToken,
            )
            from litellm.proxy.mcp_server.outbound_credentials.presented_token_store import (  # noqa: PLC0415
                PresentedOAuthTokenStore,
            )

            forwarded_authorization: Final = (
                effective_oauth2_headers.get("Authorization") if effective_oauth2_headers else None
            )
            preview_cred_provider: Final = (
                UpstreamCredentialProvider(
                    oauth_token_store=PresentedOAuthTokenStore(
                        OAuthToken(
                            access_token=forwarded_authorization[7:]
                            if forwarded_authorization[:7].lower() == "bearer "
                            else forwarded_authorization
                        )
                    )
                )
                if (
                    server_model.auth_type == MCPAuth.oauth2
                    and forwarded_authorization is not None
                    and to_server_spec(server_model) is not None
                )
                else None
            )

            merged_headers: Final = merge_mcp_headers(
                extra_headers=(None if preview_cred_provider else effective_oauth2_headers),
                static_headers=request.static_headers,
            )

            with anyio.fail_after(timeout_seconds):
                client: Final = await global_mcp_server_manager.create_mcp_client(
                    server=server_model,
                    mcp_auth_header=mcp_auth_header,
                    extra_headers=merged_headers,
                    stdio_env=stdio_env,
                    cred_provider=preview_cred_provider,
                    protocol_version_override=server_model.protocol_version,
                )

                return await operation(client)

        except (KeyboardInterrupt, SystemExit, asyncio.CancelledError):
            raise
        except BaseException as e:
            effective_timeout: Final = (
                min(request.timeout if request.timeout is not None else MCP_CLIENT_TIMEOUT, timeout_seconds)
                if any(
                    isinstance(cause, MCPError) and as_mcp_read_timeout(cause) is not None
                    for cause in iter_exception_tree(e)
                )
                else timeout_seconds
            )
            return {
                "status": "error",
                "error": True,
                "message": _connection_error_message(e, request.url, effective_timeout),
            }

    async def _preview_openapi_tools(spec_path: str) -> dict[str, object]:
        """Generate tool previews from an OpenAPI spec without creating a server."""
        from litellm.proxy.mcp_server.openapi_to_mcp_generator import (
            OPENAPI_TOOL_NAME_MAX_LEN,
            build_input_schema,
            load_openapi_spec_async,
            resolve_operation_params,
            sanitize_openapi_tool_name,
        )

        try:
            spec: Final = await load_openapi_spec_async(spec_path)
            paths: Final = spec.get("paths", {})
            components: Final = spec.get("components", {})
            tools: Final[list[dict[str, object]]] = []
            used_names: Final[set[str]] = set()
            for path, path_item in paths.items():
                for method in ("get", "post", "put", "delete", "patch"):
                    operation = path_item.get(method)
                    if operation is None:
                        continue

                    resolved_op = resolve_operation_params(operation, path_item, components)

                    raw_op_id = operation.get("operationId", f"{method}_{path}")
                    # Match what register_tools_from_openapi does so the preview
                    # the user sees in the dashboard equals the names that get
                    # registered (and shipped to LLM providers, which enforce
                    # ^[a-zA-Z0-9_-]+$). See sanitize_openapi_tool_name docstring.
                    op_id = sanitize_openapi_tool_name(raw_op_id)

                    unique = op_id
                    n = 1
                    while unique in used_names:
                        n += 1
                        suffix = f"_{n}"
                        unique = op_id[: OPENAPI_TOOL_NAME_MAX_LEN - len(suffix)] + suffix
                    op_id = unique
                    used_names.add(op_id)
                    summary = operation.get("summary", "")
                    description = operation.get("description", summary)
                    input_schema = build_input_schema(resolved_op)
                    tools.append(
                        {
                            "name": op_id,
                            "description": description or summary or f"{method.upper()} {path}",
                            "inputSchema": input_schema,
                        }
                    )
            return {
                "tools": tools,
                "error": None,
                "message": f"Found {len(tools)} tools from OpenAPI spec",
            }
        except Exception as e:
            verbose_logger.error("Error previewing OpenAPI tools: %s", e, exc_info=True)
            return {
                "tools": [],
                "error": True,
                "message": f"Failed to load OpenAPI spec: {e}",
            }

    def _test_answer(result: Mapping[str, object], caller: UserAPIKeyAuth) -> Mapping[str, object]:
        """A role tests any address the gateway can reach, so only a proxy admin reads what answered it with an error."""
        said: Final = result.get("message")
        if caller.user_role == LitellmUserRoles.PROXY_ADMIN or not result.get("error") or not isinstance(said, str):
            return result
        return {**result, "message": upstream_reason(said)}

    @router.post("/test/connection", dependencies=[Depends(user_api_key_auth)])
    @role_route(Permission.MCP_SERVER_CREATE)
    async def test_connection(
        request: Request,
        new_mcp_server_request: NewMCPServerRequest,
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    ):
        """
        Test if we can connect to the provided MCP server before adding it
        """
        if not may(user_api_key_dict, Permission.MCP_SERVER_CREATE):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={
                    "error": "User does not have permission to test MCP server connections. Only PROXY_ADMIN users can perform this action."
                },
            )

        check_role_tests(new_mcp_server_request, user_api_key_dict)

        staged: Final = _stage_server_test(new_mcp_server_request, request.headers)

        async def _test_connection_operation(client: MCPClient):
            async def _noop(session: object):
                return "ok"

            await client.run_with_session(_noop)
            return {"status": "ok"}

        result: Final = await _execute_with_mcp_client(
            staged.request,
            _test_connection_operation,
            mcp_auth_header=staged.mcp_auth_header,
            oauth2_headers=staged.oauth2_headers,
            raw_headers=safe_get_request_headers(request),
        )
        return _test_answer(result, user_api_key_dict)

    @router.post("/test/tools/list", dependencies=[Depends(user_api_key_auth)])
    @role_route(Permission.MCP_SERVER_CREATE)
    async def test_tools_list(
        request: Request,
        new_mcp_server_request: NewMCPServerRequest,
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    ):
        """
        Preview tools available from MCP server before adding it
        """
        if not may(user_api_key_dict, Permission.MCP_SERVER_CREATE):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={
                    "error": "User does not have permission to test MCP server tools. Only PROXY_ADMIN users can perform this action."
                },
            )

        check_role_tests(new_mcp_server_request, user_api_key_dict)

        staged: Final = _stage_server_test(new_mcp_server_request, request.headers)

        # For OpenAPI spec servers, generate tools from the spec directly
        if staged.request.spec_path:
            return await _preview_openapi_tools(staged.request.spec_path)

        async def _list_tools_operation(client: MCPClient):
            # Bound the whole pagination walk: without this the preview is limited only by the
            # per-request timeout times the page cap. max() keeps the pre-pagination guarantee
            # that a single slow page within the client timeout still succeeds, and a
            # per-server timeout above the global default extends the deadline with it.
            listing_deadline: Final = max(
                getattr(client, "timeout", MCP_CLIENT_TIMEOUT) or MCP_CLIENT_TIMEOUT,
                MCP_TOOL_LISTING_TIMEOUT,
            )
            list_tools_result: Final = await _list_tools_within(client, listing_deadline)
            if list_tools_result is None:
                verbose_logger.warning(
                    "MCP tools/list preview timed out after %s seconds while paginating upstream tools",
                    listing_deadline,
                )
                return {
                    "status": "error",
                    "error": True,
                    "message": f"Timed out listing tools after {listing_deadline} seconds. "
                    "The MCP server may be responding slowly or paginating excessively.",
                }
            model_dumped_tools: Final[list[dict[str, object]]] = [
                tool.model_dump(by_alias=True) for tool in list_tools_result
            ]
            return {
                "tools": model_dumped_tools,
                "error": None,
                "message": "Successfully retrieved tools",
            }

        result: Final = await _execute_with_mcp_client(
            staged.request,
            _list_tools_operation,
            mcp_auth_header=staged.mcp_auth_header,
            oauth2_headers=staged.oauth2_headers,
            raw_headers=safe_get_request_headers(request),
        )
        return _test_answer(result, user_api_key_dict)
