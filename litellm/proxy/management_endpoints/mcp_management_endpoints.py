"""
1. Allow proxy admin to perform create, update, and delete operations on MCP servers in the db.
2. Allows users to view the mcp servers they have access to.

Endpoints here:
- GET `/v1/mcp/server` - Returns all of the configured mcp servers in the db filtered by requestor's access
- GET `/v1/mcp/server/{server_id}` - Returns the the specific mcp server in the db given `server_id` filtered by requestor's access
- POST `/v1/mcp/server` - Add a new external mcp server.
- PUT `/v1/mcp/server` -  Edits an existing mcp server.
- DELETE `/v1/mcp/server/{server_id}` - Deletes the mcp server given `server_id`.
- GET `/v1/mcp/tools - lists all the tools available for a key
- GET `/v1/mcp/access_groups` - lists all available MCP access groups
- GET `/v1/mcp/discover` - Returns curated list of well-known MCP servers for discovery UI
- POST `/v1/mcp/server/install` - Add servers from that list by name
- GET `/v1/mcp/openapi-registry` - Returns well-known OpenAPI APIs with OAuth 2.0 metadata

"""

import functools
import importlib
import json
import os
from collections.abc import AsyncGenerator, Iterable, Mapping, Sequence, Set
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import partial
from itertools import chain
from typing import (
    TYPE_CHECKING,
    Annotated,
    Final,
    Literal,
    NoReturn,
    Protocol,
    TypeAlias,
    cast,  # noqa: TID251  # validated JSON values need explicit narrowing
)
from urllib.parse import urlparse

from fastapi import (
    APIRouter,
    Depends,
    Form,
    Header,
    HTTPException,
    Query,
    Request,
    Response,
    status,
)
from fastapi.responses import JSONResponse
from pydantic import TypeAdapter
from typing_extensions import ReadOnly, TypedDict

from litellm.proxy.mcp_server.catalog import catalog_operation, public_catalog_operation
from litellm.proxy.route_metadata import RouteCategory, route_category

try:
    from prisma.errors import RecordNotFoundError, UniqueViolationError
except ImportError:
    RecordNotFoundError = Exception
    UniqueViolationError = Exception

import litellm
from litellm._internal_context import with_service_target
from litellm._logging import verbose_logger, verbose_proxy_logger
from litellm._uuid import uuid
from litellm.constants import LITELLM_PROXY_ADMIN_NAME, MCP_GATEWAY_SESSION_ID_PREFIX_LENGTH
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy.common_utils.encrypt_decrypt_utils import (
    decrypt_value_helper,
    encrypt_value_helper,
)
from litellm.proxy.management.roles.authorize import held, may, role_route
from litellm.proxy.management.roles.feature_flag import RolesGatedRoute
from litellm.proxy.management.roles.permissions import Permission
from litellm.proxy.management_endpoints.sso.id_jag_assertion_capture import (
    id_jag_assertion_capture_gap,
)
from litellm.proxy.management_helpers.audit_logs import (
    get_audit_log_changed_by,
    is_audit_logging_enabled,
    role_author,
)
from litellm.proxy.mcp_server.role_toolsets import check_role_toolset, servers_open_to_roles
from litellm.proxy.mcp_server.role_view import server_shown, servers_shown, submission_shown
from litellm.proxy.mcp_server.role_writes import (
    check_role_adds,
    check_role_decides,
    check_role_deletes,
    check_role_deletes_accounts,
    prepare_role_edit,
    submission_changed,
)
from litellm.proxy.mcp_server.utils import (
    LITELLM_MCP_SERVER_DESCRIPTION,
    LITELLM_MCP_SERVER_NAME,
    MCP_SERVERS_TARGET,
    McpServerPayloadLike,
    build_env_var_setup_url,
    collect_env_var_references,
    get_server_prefix,
    parse_admin_env_vars,
)
from litellm.proxy.mcp_server.utils import (
    validate_and_normalize_mcp_server_payload as _base_validate_and_normalize_mcp_server_payload,
)
from litellm.repositories.table_repositories import (
    MCPServerRepository,
    MCPUserCredentialsRepository,
)

router: Final = APIRouter(prefix="/v1/mcp", tags=["mcp"])

MCP_AVAILABLE: bool = True

TEMPORARY_MCP_SERVER_TTL_SECONDS: Final = 300
TEMPORARY_MCP_SERVER_REDIS_KEY_PREFIX: Final = "litellm:mcp:temporary_server"


class _TemporaryServerCacheWriter(Protocol):
    async def async_set_cache(self, *, key: str, value: str, ttl: int) -> object: ...


class _TemporaryServerCacheReader(Protocol):
    async def async_get_cache(self, *, key: str) -> object: ...


def _session_cookie_claims(claims: Mapping[str, object]) -> Mapping[str, object]:
    return claims


DEFAULT_MCP_REGISTRY_VERSION: Final = "1.0.0"

if TYPE_CHECKING:
    from prisma import models as prisma_models

    from litellm.proxy.utils import PrismaClient

try:
    importlib.import_module("mcp")
except ImportError as e:
    verbose_logger.debug("MCP module not found: %s", e)
    MCP_AVAILABLE = False

if MCP_AVAILABLE:
    try:
        from mcp.shared.tool_name_validation import (
            validate_tool_name,  # pyright: ignore[reportAssignmentType]
        )
    except ImportError:
        from pydantic import Field

        from litellm.types.llms.base import LiteLLMBaseModel

        class _ToolNameValidationResult(LiteLLMBaseModel):
            is_valid: bool = True
            warnings: list[str] = Field(default=[])

        def validate_tool_name(name: str) -> _ToolNameValidationResult:
            return _ToolNameValidationResult()

    from litellm.proxy._types import (
        AdminNewMCPServerRequest,
        LiteLLM_MCPServerTable,
        LiteLLM_ObjectPermissionTable,
        LitellmUserRoles,
        MakeMCPServersPublicRequest,
        MCPApprovalStatus,
        MCPOAuthAuthorizationURL,
        MCPOAuthAuthorizationURLRequest,
        MCPOAuthUserCredentialRequest,
        MCPOAuthUserCredentialStatus,
        MCPServerUserCredentialListItem,
        MCPSubmissionsSummary,
        MCPTransport,
        MCPUserCredentialListItem,
        MCPUserCredentialRequest,
        MCPUserCredentialResponse,
        MCPUserEnvVarSpec,
        MCPUserEnvVarsRequest,
        MCPUserEnvVarsStatus,
        NewMCPServerRequest,
        RejectMCPServerRequest,
        SpecialMCPServerName,
        UpdateMCPServerRequest,
        UserAPIKeyAuth,
        UserMCPManagementMode,
        is_per_server_oauth_discovery_eligible,
    )
    from litellm.proxy.auth.user_api_key_auth import (  # noqa: F401  # legacy module exports
        _user_api_key_auth_builder,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
        user_api_key_auth,
        user_api_key_auth_builder,
    )
    from litellm.proxy.common_utils.http_parsing_utils import (  # noqa: F401  # legacy module exports
        _read_request_body,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
        populate_request_with_path_params,
        read_request_body,
    )
    from litellm.proxy.management_endpoints.common_utils import (  # noqa: F401  # legacy module exports
        _user_has_admin_view,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
        user_api_key_has_admin_view,
    )
    from litellm.proxy.management_endpoints.mcp_connector_import import (
        ConnectorConversionError,
        ConvertedConnector,
        MCPCatalogInstallRequest,
        MCPConnectorImportFailure,
        MCPConnectorImportRequest,
        MCPConnectorImportResponse,
        MCPConnectorImportResult,
        MCPConnectorImportSkipped,
        convert_catalog_entries,
        convert_connector_entries,
    )
    from litellm.proxy.management_helpers.access_group_member_sync import drop_mcp_server_from_access_groups
    from litellm.proxy.management_helpers.access_group_model_sync import RawExecutor
    from litellm.proxy.management_helpers.access_group_team_sync import invalidate_access_group_caches
    from litellm.proxy.management_helpers.utils import management_endpoint_wrapper
    from litellm.proxy.mcp_server.audit import audit_mcp_server, audit_mcp_toolset_change
    from litellm.proxy.mcp_server.auth_profile_store import (
        AccountsRefused,
        AccountsWrite,
        refuse_accounts,
        show_accounts,
    )
    from litellm.proxy.mcp_server.contracts import TargetCatalog
    from litellm.proxy.mcp_server.db import (
        McpIdentifierConflict,
        McpInvalidIdentityBinding,
        McpServerWriteFailure,
        approve_mcp_server,
        changed_meanwhile,
        create_draft_mcp_server,
        create_mcp_server_if_identifier_free,
        credential_satisfies_binding,
        decide_pending_mcp_server,
        delete_mcp_server,
        delete_user_credential,
        delete_user_env_vars,
        delete_user_oauth_credential_if_grant_matches,
        get_all_mcp_servers,
        get_draft_mcp_server,
        get_mcp_server,
        get_mcp_servers,
        get_mcp_submissions,
        get_user_env_vars,
        get_user_env_vars_bulk,
        get_user_oauth_credential,
        is_resubmitted_oauth_client,
        list_server_user_credentials,
        list_user_oauth_credentials,
        mcp_oauth_token_identity,
        merge_user_env_vars,
        oauth_credentials_for_upstream_edit,
        purge_user_oauth_credentials_for_server,
        reject_mcp_server,
        set_mcp_server_pinned_tools,
        stale_mcp_auth_fields,
        store_user_credential,
        store_user_oauth_credential,
        update_mcp_server,
    )
    from litellm.proxy.mcp_server.discoverable_endpoints import (  # noqa: F401  # legacy module exports
        EphemeralDcrClient,
        _raise_if_not_oauth2,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
        authorize_with_server,
        client_supplied_application_type,
        client_supplied_redirect_uris,
        exchange_token_with_server,
        get_request_base_url,
        raise_if_not_oauth2,
        redeem_passthrough_authorization_code,
        register_client_with_server,
        resolve_ephemeral_dcr_client,
        upstream_authorization_url,
    )
    from litellm.proxy.mcp_server.mcp_catalog import (
        CatalogPreset,
        auth_method_for_new_client,
        echoes_discovered_issuer,
        load_mcp_catalog,
        mcp_url_key,
        missing_client_detail,
        one_click_refusal,
    )
    from litellm.proxy.mcp_server.mcp_server_manager import (
        global_mcp_server_manager,
    )
    from litellm.proxy.mcp_server.oauth_utils import (
        ADMIN_CONFIGURED_OAUTH_URL_FIELDS,
        configured_proxy_base_url,
        stamp_admin_oauth_url_trust,
        strip_admin_oauth_url_trust,
    )
    from litellm.proxy.mcp_server.operations import ServerToolsResponse
    from litellm.proxy.mcp_server.server_resolution import (
        MCPServerTargetCatalog,
        ResolvedMCPServer,
        authorize_mcp_server,
        resolve_mcp_server,
    )
    from litellm.proxy.mcp_server.tool_call_logs import (
        ServerSpellings,
        ToolCallFilters,
        ToolCallPage,
        read_tool_calls,
    )
    from litellm.proxy.mcp_server.ui_session_utils import (
        admitted_user_context,
        build_effective_auth_contexts,
        granted_toolset_ids,
        is_ui_session_credential,
    )
    from litellm.types.mcp import (
        MCP_ADMIN_CONFIG_CREDENTIAL_KEYS,
        MCPAuth,
        MCPCredentials,
        MCPGatewaySessionsResponse,
        MCPGatewaySessionsTerminateResponse,
        MCPUpstreamProtocol,
        normalize_upstream_header_name,
        validate_mcp_protocol_transport,
    )
    from litellm.types.mcp_server.mcp_server_manager import MCPServer, PinnedMCPTool
    from litellm.types.proxy.auth.user_api_key_auth import MCPUnsignedCaller

    @dataclass
    class _TemporaryMCPServerEntry:
        server: MCPServer
        expires_at: datetime

    def _validate_mcp_server_name_fields(payload: McpServerPayloadLike) -> None:
        candidates: Final[list[tuple[str, str | None]]] = []

        server_name: Final = getattr(payload, "server_name", None)
        alias: Final = getattr(payload, "alias", None)

        if server_name:
            candidates.append(("server_name", server_name))
        if alias:
            candidates.append(("alias", alias))

        for field_name, value in candidates:
            if not value:
                continue

            validation_result = validate_tool_name(value)
            if validation_result.is_valid:
                continue

            error_messages_text = f"Invalid MCP tool prefix '{value}' provided via {field_name}"
            if validation_result.warnings:
                error_messages_text = error_messages_text + "\n" + "\n".join(validation_result.warnings)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"error": error_messages_text},
            )

    def _validate_upstream_token_header(payload: McpServerPayloadLike) -> None:
        credentials: Final = getattr(payload, "credentials", None)
        raw: Final = credentials.get("upstream_token_header") if isinstance(credentials, dict) else None
        if not isinstance(raw, str) or raw == "":
            return
        if normalize_upstream_header_name(raw) is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error": (
                        f"Invalid upstream_token_header {raw!r}: must be a valid HTTP header name "
                        "(RFC 7230 token, e.g. 'esb-oauth')"
                    )
                },
            )

    def validate_and_normalize_mcp_server_payload(payload: McpServerPayloadLike) -> None:
        _base_validate_and_normalize_mcp_server_payload(payload)
        _validate_mcp_server_name_fields(payload)
        _validate_upstream_token_header(payload)

    def mcp_identifier_conflict_message(conflict: McpIdentifierConflict) -> str:
        return (
            f"An MCP server with {conflict.field} '{conflict.value}' already exists "
            f"(server_id={conflict.server_id}). "
            "MCP server names and aliases must be unique, case-insensitive."
        )

    def raise_mcp_write_failure(failure: McpServerWriteFailure) -> NoReturn:
        detail: Final = (
            {"error": mcp_identifier_conflict_message(failure)}
            if isinstance(failure, McpIdentifierConflict)
            else failure.detail
        )
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=detail)

    def warn_if_id_jag_server_outruns_sso(server_id: str | None, auth_type: MCPAuth | str | None) -> None:
        """Registering an ``oauth2_id_jag`` server under an SSO provider that captures no IdP
        identity assertion is a dead configuration: nothing here fails, and then every ID-JAG call
        fails for every user with a message that only ever tells them to sign in again. Say it once,
        at the moment the admin can still act on it."""
        if auth_type != MCPAuth.oauth2_id_jag:
            return
        gap = id_jag_assertion_capture_gap()
        if gap is None:
            return
        verbose_proxy_logger.warning(
            "MCP server %s is registered with auth_type=oauth2_id_jag, but %s.",
            server_id,
            gap,
        )

    def stamp_omitted_oauth2_flow(payload: NewMCPServerRequest) -> None:
        """Fallback only: fill in oauth2_flow when an oauth2 create omits it.

        An explicit oauth2_flow from the caller (the dashboard's flow selector, a REST
        body, config.yaml) always wins and is never touched. The shape check below runs
        solely for oauth2 creates that leave the field unset, so those rows still
        persist a flow instead of relying on read-time inference.

        The create payload carries the plaintext credentials, so the M2M-vs-interactive
        decision is reliable here in a way it is not at read time (credentials are
        encrypted at rest and redacted in responses). The client_credentials shape
        mirrors the legacy inference in resolve_configured_oauth2_flow; every
        other oauth2 configuration is the authorization_code grant, including
        delegate_auth_to_upstream, where the client runs that grant upstream.
        """
        if payload.auth_type != MCPAuth.oauth2:
            return
        if payload.oauth2_flow:
            return
        credentials: Final = payload.credentials or {}
        has_m2m_shape: Final = bool(
            payload.token_url
            and credentials.get("client_id")
            and credentials.get("client_secret")
            and not payload.authorization_url
        )
        payload.oauth2_flow = "client_credentials" if has_m2m_shape else "authorization_code"

    _VALID_MCP_REQUIRED_FIELDS: Final[frozenset[str]] = frozenset(NewMCPServerRequest.model_fields) - {"auth_profiles"}

    def _validate_mcp_required_fields(payload: NewMCPServerRequest) -> None:
        """Validate submission payload against admin-configured mcp_required_fields."""
        from litellm.proxy.proxy_server import (
            general_settings as proxy_general_settings,
        )

        required_fields: Final[list[str] | None] = proxy_general_settings.get("mcp_required_fields")
        if not required_fields:
            return

        # Fail fast on unknown field names — a typo in the config would silently
        # block every submission with a confusing "missing fields" error.
        unknown: Final = [f for f in required_fields if f not in _VALID_MCP_REQUIRED_FIELDS]
        if unknown:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={
                    "error": f"mcp_required_fields contains unknown field names: {unknown}. "
                    "Check general_settings.mcp_required_fields in your proxy config."
                },
            )

        # Mirror the UI's compliance checks (MCPStandardsSettings.tsx FIELD_GROUPS):
        # auth_type requires a real value — "none" is treated as absent.
        _AUTH_TYPE_SENTINEL: Final = "none"

        def _field_present(field_name: str) -> bool:
            value: Final = getattr(payload, field_name, None)
            if value is None:
                return False
            # Treat empty string and empty list as absent (mirrors UI compliance check)
            if isinstance(value, (str, list)) and not value:
                return False
            if field_name == "auth_type" and value == _AUTH_TYPE_SENTINEL:
                return False
            return True

        missing: Final = [f for f in required_fields if not _field_present(f)]
        if missing:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error": f"Submission is missing required fields: {missing}. "
                    "Configure required fields via general_settings.mcp_required_fields."
                },
            )

    def _is_public_registry_enabled() -> bool:
        from litellm.proxy.proxy_server import (
            general_settings as proxy_general_settings,
        )

        return bool(proxy_general_settings.get("enable_mcp_registry"))

    def _build_registry_remote_url(base_url: str, path: str) -> str:
        normalized_base: Final = base_url.rstrip("/")
        normalized_path: Final = path if path.startswith("/") else f"/{path}"
        return f"{normalized_base}{normalized_path}"

    def _build_mcp_registry_server_name(server: MCPServer) -> str:
        if server.alias:
            return server.alias
        if server.server_name:
            return server.server_name
        return server.server_id

    class _McpRegistryRemote(TypedDict):
        type: ReadOnly[str]
        url: ReadOnly[str]

    class _McpRegistryEntry(TypedDict):
        name: ReadOnly[str]
        title: ReadOnly[str]
        description: ReadOnly[str]
        version: ReadOnly[str]
        remotes: ReadOnly[Sequence[_McpRegistryRemote]]

    def _build_mcp_registry_entry_for_server(server: MCPServer, base_url: str) -> _McpRegistryEntry:
        server_name: Final = _build_mcp_registry_server_name(server)
        title: Final = server.server_name or server_name
        stored_description: Final[object] = (server.mcp_info or {}).get("description")
        description: Final = (
            stored_description if isinstance(stored_description, str) and stored_description else server_name
        )
        version: Final = DEFAULT_MCP_REGISTRY_VERSION

        server_prefix: Final = get_server_prefix(server)
        if not server_prefix:
            raise ValueError("MCP server prefix is missing")
        remote_url: Final = _build_registry_remote_url(base_url, f"/{server_prefix}/mcp")

        return {
            "name": server_name,
            "title": title,
            "description": description,
            "version": version,
            "remotes": [
                {
                    "type": "streamable-http",
                    "url": remote_url,
                }
            ],
        }

    def _build_builtin_registry_entry(base_url: str) -> _McpRegistryEntry:
        remote_url: Final = _build_registry_remote_url(base_url, "/mcp")
        return {
            "name": LITELLM_MCP_SERVER_NAME,
            "title": LITELLM_MCP_SERVER_NAME,
            "description": LITELLM_MCP_SERVER_DESCRIPTION,
            "version": DEFAULT_MCP_REGISTRY_VERSION,
            "remotes": [
                {
                    "type": "streamable-http",
                    "url": remote_url,
                }
            ],
        }

    _temporary_mcp_servers: Final[dict[str, _TemporaryMCPServerEntry]] = {}

    def _prune_expired_temporary_mcp_servers() -> None:
        if not _temporary_mcp_servers:
            return

        now: Final = datetime.utcnow()
        expired_ids = [server_id for server_id, entry in _temporary_mcp_servers.items() if entry.expires_at <= now]
        for server_id in expired_ids:
            _temporary_mcp_servers.pop(server_id, None)

    def _cache_temporary_mcp_server(server: MCPServer, ttl_seconds: int) -> MCPServer:
        ttl_seconds = max(1, ttl_seconds)
        _prune_expired_temporary_mcp_servers()
        expires_at: Final = datetime.utcnow() + timedelta(seconds=ttl_seconds)
        _temporary_mcp_servers[server.server_id] = _TemporaryMCPServerEntry(
            server=server,
            expires_at=expires_at,
        )
        return server

    @with_service_target(MCP_SERVERS_TARGET)
    async def _cache_temporary_mcp_server_in_redis(server: MCPServer, ttl_seconds: int) -> None:
        """
        Best-effort write-through to Redis so temporary MCP OAuth sessions are
        shared across proxy instances. Keep local in-memory cache as fallback.
        """
        if litellm.cache is None or not hasattr(litellm.cache, "cache"):
            return
        cache_backend: Final[_TemporaryServerCacheWriter | None] = getattr(litellm.cache, "cache", None)
        if cache_backend is None or not hasattr(cache_backend, "async_set_cache"):
            return

        payload: Final[dict[str, object]] = server.model_dump(mode="json")
        payload_json: Final = json.dumps(payload)
        try:
            encrypted_payload: Final = encrypt_value_helper(payload_json)
        except Exception as e:
            verbose_proxy_logger.debug("Failed to encrypt temporary MCP server payload for Redis cache: %s", e)
            return

        if not isinstance(encrypted_payload, str):
            verbose_proxy_logger.debug("Encrypted temporary MCP payload is not a string; skipping Redis cache write")
            return

        try:
            await cache_backend.async_set_cache(
                key=f"{TEMPORARY_MCP_SERVER_REDIS_KEY_PREFIX}:{server.server_id}",
                value=encrypted_payload,
                ttl=max(1, ttl_seconds),
            )
        except Exception as e:
            verbose_proxy_logger.debug("Failed to write temporary MCP server to Redis cache: %s", e)

    _CACHED_VALUE: Final = TypeAdapter(object)

    @with_service_target(MCP_SERVERS_TARGET)
    async def _get_temporary_mcp_server_from_redis(
        server_id: str,
    ) -> MCPServer | None:
        """
        Best-effort read from Redis shared cache. Returns None on miss/errors.

        Values must be encrypted strings (same contract as _cache_temporary_mcp_server_in_redis);
        legacy plaintext dict payloads are rejected.
        """
        if litellm.cache is None or not hasattr(litellm.cache, "cache"):
            return None
        cache_backend: Final[_TemporaryServerCacheReader | None] = getattr(litellm.cache, "cache", None)
        if cache_backend is None or not hasattr(cache_backend, "async_get_cache"):
            return None

        try:
            cached_server: Final = _CACHED_VALUE.validate_python(
                await cache_backend.async_get_cache(key=f"{TEMPORARY_MCP_SERVER_REDIS_KEY_PREFIX}:{server_id}")
            )
        except Exception as e:
            verbose_proxy_logger.debug("Failed reading temporary MCP server from Redis cache: %s", e)
            return None

        if not isinstance(cached_server, str):
            verbose_proxy_logger.debug(
                "Temporary MCP Redis cache value must be an encrypted string; rejecting non-string payload"
            )
            return None

        decrypted_json: Final = decrypt_value_helper(
            value=cached_server,
            key="temporary_mcp_server",
            exception_type="debug",
        )
        if decrypted_json is None:
            return None
        try:
            loaded: Final = _CACHED_VALUE.validate_python(json.loads(decrypted_json))
        except Exception as e:
            verbose_proxy_logger.debug("Invalid decrypted temporary MCP payload in Redis cache: %s", e)
            return None
        payload_dict: Final = as_str_mapping(loaded)
        if payload_dict is None:
            return None

        try:
            return MCPServer.model_validate(payload_dict)
        except Exception as e:
            verbose_proxy_logger.debug("Invalid temporary MCP server payload in Redis cache: %s", e)
            return None

    def _get_prisma_client_or_none() -> "PrismaClient | None":
        """Non-throwing counterpart to ``get_prisma_client_or_throw`` for paths that degrade
        gracefully: a proxy configured without a database keeps the in-memory OAuth session."""
        from litellm.proxy.proxy_server import prisma_client

        return prisma_client

    async def _persist_draft_mcp_server(
        payload: NewMCPServerRequest,
        server_id: str,
        created_by: str,
    ) -> None:
        """Write the draft row that makes the OAuth session resolvable from any worker.

        A failure here is raised, not swallowed: without the shared row the flow degrades to
        the per-process cache and fails intermittently, which is the defect being fixed.
        """
        prisma_client: Final = _get_prisma_client_or_none()
        if prisma_client is None:
            return
        await create_draft_mcp_server(
            prisma_client,
            payload,
            created_by,
            ttl_seconds=TEMPORARY_MCP_SERVER_TTL_SECONDS,
            server_id=server_id,
        )

    async def _get_draft_mcp_server_as_mcp_server(server_id: str) -> MCPServer | None:
        """Resolve a database-backed draft, which is the only lookup that works across workers."""
        prisma_client: Final = _get_prisma_client_or_none()
        if prisma_client is None:
            return None
        draft: Final = await get_draft_mcp_server(
            prisma_client, server_id, ttl_seconds=TEMPORARY_MCP_SERVER_TTL_SECONDS
        )
        if draft is None:
            return None
        return await global_mcp_server_manager.build_mcp_server_from_table(draft)

    async def get_cached_temporary_mcp_server(
        server_id: str,
    ) -> MCPServer | None:
        _prune_expired_temporary_mcp_servers()
        entry: Final = _temporary_mcp_servers.get(server_id)
        if entry is not None:
            return entry.server

        # A miss here means either an expired session or, on a multi-worker or multi-replica
        # proxy, that a different process served /session. The draft row is shared, so it
        # resolves the second case; the in-memory hit above still serves single-process
        # deployments with no database configured.
        draft_server: Final = await _get_draft_mcp_server_as_mcp_server(server_id)
        if draft_server is not None:
            return draft_server

        redis_server: Final = await _get_temporary_mcp_server_from_redis(server_id)
        if redis_server is None:
            return None
        # Intentionally avoid repopulating local cache from Redis to prevent
        # extending effective lifetime beyond the remaining Redis TTL.
        return redis_server

    def _redact_mcp_credentials(
        mcp_server: LiteLLM_MCPServerTable,
    ) -> LiteLLM_MCPServerTable:
        """Return a copy with secret credentials removed, keeping only non-secret admin config so the
        admin form can show and clear it. Non-admin and virtual-key views strip the whole blob."""

        try:
            redacted_server = mcp_server.model_copy(deep=True)
        except AttributeError:
            redacted_server = mcp_server.copy(deep=True)

        if hasattr(redacted_server, "credentials"):
            setattr(redacted_server, "credentials", _preserved_admin_config_credentials(redacted_server.credentials))

        is_public: Final = global_mcp_server_manager.is_mcp_server_public(redacted_server.server_id)
        missing: Final = missing_client_detail(global_mcp_server_manager.get_registry().get(redacted_server.server_id))
        return redacted_server.model_copy(
            update={
                "needs_oauth_client": missing["catalog_name"] if missing else None,
                "mcp_info": {
                    **(strip_admin_oauth_url_trust(redacted_server.mcp_info) or {}),
                    "is_public": is_public,
                    "is_public_explicit": is_public and redacted_server.server_id in (litellm.public_mcp_servers or ()),
                },
            }
        )

    def _preserved_admin_config_credentials(
        credentials: "MCPCredentials | str | None",
    ) -> "dict[str, str | list[str]] | None":  # mutable-ok: API response payload
        """Keep non-secret admin-config keys and scopes, which are stored unencrypted so they lift out
        as plaintext; every secret and minted-token key is dropped.

        Total over every stored shape: a dict is read directly, a JSON-object string is parsed, and
        anything else (a malformed or non-object JSON string, a scalar, ``None``) falls back to full
        redaction rather than raising, because this runs on every admin list and get and one bad row
        must not fail them all."""
        parsed: object = credentials
        if isinstance(credentials, str):
            try:
                parsed = cast(object, json.loads(credentials))  # cast-ok: JSON parse result is validated below
            except (ValueError, TypeError):
                return None
        if not isinstance(parsed, dict):
            return None
        parsed_credentials: Final = cast(Mapping[str, object], parsed)  # cast-ok: dict shape validated above
        scopes: Final[object] = parsed_credentials.get("scopes")
        scopes_as_objects: Final = (
            cast(Sequence[object], scopes)  # cast-ok: list shape validated above
            if isinstance(scopes, list)
            else ()
        )
        preserved_scopes: Final = (
            {"scopes": cast(list[str], scopes_as_objects)}  # cast-ok: every scope is validated below
            if scopes_as_objects and all(isinstance(scope, str) and scope for scope in scopes_as_objects)
            else {}
        )
        preserved: Final = {
            **{
                key: value
                for key in MCP_ADMIN_CONFIG_CREDENTIAL_KEYS
                if isinstance((value := parsed_credentials.get(key)), str) and value
            },
            **preserved_scopes,
        }
        return preserved or None

    def _redact_mcp_credentials_list(
        mcp_servers: Iterable[LiteLLM_MCPServerTable],
    ) -> list[LiteLLM_MCPServerTable]:
        return [_redact_mcp_credentials(server) for server in mcp_servers]

    def _user_is_full_admin(user_api_key_dict: UserAPIKeyAuth) -> bool:
        """True only for ``PROXY_ADMIN``; ``PROXY_ADMIN_VIEW_ONLY`` returns False.

        Global env var secrets pre-fill the admin edit form, so a full admin
        must see them, but a read-only admin gets the same redacted view as
        any other non-managing caller.
        """
        return user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN

    def _resolve_credential_target_user_id(user_api_key_dict: UserAPIKeyAuth, requested_user_id: str | None) -> str:
        """The user whose stored MCP credential a request acts on.

        Defaults to the caller. Naming another user is a revocation and needs
        ``PROXY_ADMIN``; a read-only admin or a regular user gets 403.
        """
        caller_user_id: Final = user_api_key_dict.user_id or ""
        if requested_user_id is not None and requested_user_id != caller_user_id:
            if not _user_is_full_admin(user_api_key_dict):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail={
                        "error": "Proxy admin access required to revoke another user's MCP credential.",
                    },
                )
            return requested_user_id
        if not caller_user_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"error": "User ID not found in token"},
            )
        return caller_user_id

    def _is_restricted_virtual_key_request(user_api_key_dict: UserAPIKeyAuth) -> bool:
        """Best-effort detection for route-restricted virtual keys.

        We treat a requestor as a "restricted" virtual key if `allowed_routes`
        is a non-empty list. This matches the auth gate that blocks routes with
        the error: "Virtual key is not allowed to call this route...".
        """

        allowed_routes: Final = getattr(user_api_key_dict, "allowed_routes", None)
        return isinstance(allowed_routes, list) and len(allowed_routes) > 0

    def _sanitize_mcp_server_for_non_admin(
        mcp_server: LiteLLM_MCPServerTable,
    ) -> LiteLLM_MCPServerTable:
        """Strip credential-bearing fields for non-admin viewers.

        Non-admin users may legitimately need to discover MCP servers
        their team has access to (so they can pick one in the UI), but
        they must never see fields that can carry bearer tokens or
        upstream API keys. ``_redact_mcp_credentials`` already clears
        the explicit ``credentials`` field; this layers on top to catch
        the URL+headers+env vectors that the virtual-key sanitizer also
        strips. Reset values match each field's declared default on
        ``LiteLLM_MCPServerTable`` (``None`` for Optional fields,
        ``[]``/``{}`` for required list/dict fields).
        """
        sanitized: Final = _redact_mcp_credentials(mcp_server)
        sanitized.credentials = None
        sanitized.needs_oauth_client = None
        sanitized.pinned_tools = None
        # URL is the highest-impact vector: many MCP integrations embed
        # the upstream API key directly in the path. spec_path can carry
        # similar tokens in the OpenAPI spec URL.
        sanitized.url = None
        sanitized.spec_path = None
        sanitized.static_headers = None
        sanitized.extra_headers = []
        sanitized.env = {}
        sanitized.command = None
        sanitized.args = []
        sanitized.oauth_identity_binding = None
        sanitized.issuer = None
        sanitized.authorization_url = None
        sanitized.token_url = None
        sanitized.registration_url = None
        sanitized.token_exchange_endpoint = None
        sanitized.audience = None
        sanitized.subject_token_type = None
        sanitized.token_exchange_profile = None
        # Drop env vars entirely rather than only blanking global values: the
        # names alone (DB_PASSWORD, GITHUB_API_KEY, ...) leak what secrets the
        # admin configured. Non-admins get the per-user vars they must fill in
        # from the dedicated /user-env-vars/status endpoint instead.
        sanitized.env_vars = None
        return sanitized

    def _sanitize_mcp_server_list_for_non_admin(
        mcp_servers: Iterable[LiteLLM_MCPServerTable],
    ) -> list[LiteLLM_MCPServerTable]:
        return [_sanitize_mcp_server_for_non_admin(s) for s in mcp_servers]

    def _sanitize_mcp_server_for_virtual_key(
        mcp_server: LiteLLM_MCPServerTable,
    ) -> LiteLLM_MCPServerTable:
        """Return a minimally sufficient MCP server view for virtual keys.

        Security model:
        - Virtual keys should be able to *discover* accessible servers.
        - They should NOT receive sensitive configuration details like upstream
          URLs, env vars, headers, commands/args, access-group names, or
          credentials.
        """

        sanitized: Final = _redact_mcp_credentials(mcp_server)
        sanitized.credentials = None
        sanitized.needs_oauth_client = None
        sanitized.pinned_tools = None

        # Remove potentially sensitive config + identity fields.
        sanitized.url = None
        sanitized.static_headers = None
        sanitized.env = {}
        sanitized.command = None
        sanitized.args = []
        sanitized.extra_headers = []
        sanitized.allowed_tools = []
        sanitized.mcp_access_groups = []
        sanitized.teams = []
        sanitized.env_vars = None

        sanitized.oauth_identity_binding = None
        sanitized.issuer = None
        sanitized.authorization_url = None
        sanitized.token_url = None
        sanitized.registration_url = None
        sanitized.token_exchange_endpoint = None
        sanitized.audience = None
        sanitized.subject_token_type = None
        sanitized.token_exchange_profile = None

        sanitized.health_check_error = None
        sanitized.last_health_check = None

        sanitized.created_by = None
        sanitized.updated_by = None
        sanitized.created_at = None
        sanitized.updated_at = None

        # `mcp_info` is arbitrary metadata; keep only an explicit safe subset.
        sanitized.mcp_info = {
            "is_public": (sanitized.mcp_info or {}).get("is_public") is True,
            "is_public_explicit": (sanitized.mcp_info or {}).get("is_public_explicit") is True,
        }

        return sanitized

    def _sanitize_mcp_server_list_for_virtual_key(
        mcp_servers: Iterable[LiteLLM_MCPServerTable],
    ) -> list[LiteLLM_MCPServerTable]:
        return [_sanitize_mcp_server_for_virtual_key(server) for server in mcp_servers]

    # (server attribute, credentials key) a session server inherits from the server it derives from.
    # Declared as a table rather than a chain of ifs, which is how upstream_resource was missed.
    _INHERITED_CREDENTIAL_FIELDS: Final[tuple[tuple[str, str], ...]] = (
        ("authentication_token", "auth_value"),
        ("client_id", "client_id"),
        ("client_secret", "client_secret"),
        ("token_endpoint_auth_method", "token_endpoint_auth_method"),
        ("dcr_issuer", "dcr_issuer"),
        ("dcr_server_url", "dcr_server_url"),
        ("scopes", "scopes"),
        ("aws_access_key_id", "aws_access_key_id"),
        ("aws_secret_access_key", "aws_secret_access_key"),
        ("aws_session_token", "aws_session_token"),
        ("aws_region_name", "aws_region_name"),
        ("aws_service_name", "aws_service_name"),
        ("upstream_resource", "upstream_resource"),
        ("upstream_token_header", "upstream_token_header"),
    )

    def _has_non_admin_config_credentials(credentials: "MCPCredentials | None") -> bool:
        """Did the caller supply an actual credential? Admin config rides in the same blob but is not
        one, so a form that round-trips it must not read as "credentials supplied"."""
        if not credentials:
            return False
        as_dict: Final[dict[str, object]] = dict(credentials)
        return any(
            value for key, value in as_dict.items() if key not in MCP_ADMIN_CONFIG_CREDENTIAL_KEYS and key != "scopes"
        )

    def _oauth_session_changes_upstream(
        payload: NewMCPServerRequest, existing: MCPServer | LiteLLM_MCPServerTable
    ) -> bool:
        return existing.auth_type == MCPAuth.oauth2 and (
            payload.url != existing.url
            or ("issuer" in payload.model_fields_set and (payload.issuer or None) != existing.issuer)
            or (payload.auth_type is not None and payload.auth_type != existing.auth_type)
        )

    def inherit_credentials_from_existing_server(
        payload: NewMCPServerRequest,
    ) -> NewMCPServerRequest:
        if not payload.server_id:
            return payload

        existing_server: Final = global_mcp_server_manager.get_mcp_server_by_id(payload.server_id)
        if existing_server is None:
            return payload
        upstream_changed: Final = _oauth_session_changes_upstream(payload, existing_server)
        issuer_changed: Final = (
            "issuer" in payload.model_fields_set and (payload.issuer or None) != existing_server.issuer
        )
        cleared: Final = (
            stale_mcp_auth_fields(
                payload.model_dump(exclude_unset=True),
                lambda field: (
                    getattr(existing_server, f"configured_{field}", None) or getattr(existing_server, field, None)
                ),
            )
            if upstream_changed
            else {}
        )
        resolved_payload: Final = (
            payload.model_copy(update={**cleared, "oauth2_flow": payload.oauth2_flow}) if upstream_changed else payload
        )
        supplied: Final = dict(resolved_payload.credentials or {})
        existing_credentials: Final[dict[str, object]] = {
            credential_key: value
            for server_attr, credential_key in _INHERITED_CREDENTIAL_FIELDS
            if (value := getattr(existing_server, server_attr, None))
        }
        resubmitted_client: Final = is_resubmitted_oauth_client(supplied, existing_credentials)
        if _has_non_admin_config_credentials(resolved_payload.credentials) and not (
            upstream_changed and resubmitted_client
        ):
            return resolved_payload

        bound_credentials: Final = (
            oauth_credentials_for_upstream_edit(
                {**existing_credentials, **supplied},
                existing_server.issuer,
                existing_server.url,
                issuer_changed=issuer_changed
                or (resolved_payload.auth_type or existing_server.auth_type) != existing_server.auth_type,
            )
            if upstream_changed
            else existing_credentials
        )
        # The gate above guarantees anything still supplied is admin config, which the admin just
        # typed, so it wins over the stored value.
        inherited_credentials: Final = bound_credentials if upstream_changed else {**bound_credentials, **supplied}

        if not inherited_credentials:
            return resolved_payload.model_copy(update={"credentials": {}}) if upstream_changed else resolved_payload

        try:
            return resolved_payload.model_copy(update={"credentials": inherited_credentials})
        except AttributeError:
            pass

        payload_dict: dict[str, object]
        try:
            payload_dict = payload.model_dump()
        except AttributeError:
            payload_dict = payload.dict()
        payload_dict["credentials"] = inherited_credentials
        return NewMCPServerRequest.model_validate(payload_dict)

    _inherit_credentials_from_existing_server: Final = inherit_credentials_from_existing_server

    async def _resolve_session_server_id(payload: NewMCPServerRequest) -> str:
        """Decide the id an OAuth session runs under.

        A caller-supplied id is honoured only when it names a server that really exists, which is
        the edit form re-authorizing a saved server against its own id. Anything else gets a fresh
        id, so two concurrent sessions can never land on one id and silently adopt each other's
        URL or client credentials. Without a database there is nothing shared to collide over, so
        the supplied id is kept and behaviour is unchanged.
        """
        supplied: Final = payload.server_id
        if not supplied:
            return str(uuid.uuid4())
        registered: Final = global_mcp_server_manager.get_mcp_server_by_id(supplied)
        if registered is not None:
            return str(uuid.uuid4()) if _oauth_session_changes_upstream(payload, registered) else supplied
        prisma_client: Final = _get_prisma_client_or_none()
        if prisma_client is None:
            return supplied
        # A draft is another session's row, not a saved server, so re-supplying an id this
        # endpoint previously handed back must not let a later session adopt its configuration.
        existing: Final = await get_mcp_server(prisma_client, supplied)
        if (
            existing is None
            or existing.approval_status == MCPApprovalStatus.draft
            or _oauth_session_changes_upstream(payload, existing)
        ):
            return str(uuid.uuid4())
        return supplied

    def _build_temporary_mcp_server_record(
        payload: NewMCPServerRequest,
        created_by: str | None,
        server_id: str,
    ) -> LiteLLM_MCPServerTable:
        now: Final = datetime.utcnow()
        server_name: Final = payload.server_name or payload.alias or server_id
        return LiteLLM_MCPServerTable(
            server_id=server_id,
            server_name=server_name,
            alias=payload.alias,
            description=payload.description,
            url=payload.url,
            transport=payload.transport,
            auth_type=payload.auth_type,
            credentials=payload.credentials,
            created_at=now,
            updated_at=now,
            created_by=created_by,
            updated_by=created_by,
            teams=[],
            mcp_access_groups=payload.mcp_access_groups,
            allowed_tools=payload.allowed_tools or [],
            extra_headers=payload.extra_headers or [],
            mcp_info=payload.mcp_info,
            static_headers=payload.static_headers,
            command=payload.command,
            args=payload.args,
            env=payload.env,
            issuer=payload.issuer,
            authorization_url=payload.authorization_url,
            token_url=payload.token_url,
            registration_url=payload.registration_url,
            allow_all_keys=payload.allow_all_keys,
            available_on_public_internet=payload.available_on_public_internet,
            timeout=payload.timeout,
            max_concurrent_requests=payload.max_concurrent_requests,
            rpm=payload.rpm,
            events=payload.events,
        )

    def get_prisma_client_or_throw(message: str):
        from litellm.proxy.proxy_server import prisma_client

        if prisma_client is None:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={"error": message},
            )
        return prisma_client

    # Router to fetch all MCP tools available for the current key

    @router.get(
        "/tools",
        tags=["mcp"],
        dependencies=[Depends(user_api_key_auth)],
    )
    async def get_mcp_tools(
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    ):
        """
        Get all MCP tools available for the current key, including those from access groups
        """
        from litellm.proxy.mcp_server.server import _list_mcp_tools

        listing: Final = await _list_mcp_tools(
            user_api_key_auth=user_api_key_dict,
            mcp_auth_header=None,
            mcp_servers=None,
            mcp_server_auth_headers=None,
            record_listing=True,
        )
        tools: Final = listing.tools
        dumped_tools: Final = [tool.model_dump(by_alias=True) for tool in tools]

        return {"tools": dumped_tools}

    @router.get(
        "/access_groups",
        tags=["mcp"],
        dependencies=[Depends(user_api_key_auth)],
    )
    async def get_mcp_access_groups(
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    ):
        """
        Get all available MCP access groups from the database AND config
        """
        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )
        from litellm.proxy.proxy_server import prisma_client

        access_groups: Final = set[str]()

        # Get from config-loaded servers
        for server in global_mcp_server_manager.config_mcp_servers.values():
            if server.access_groups:
                access_groups.update(server.access_groups)

        # Get from DB
        if prisma_client is not None:
            try:
                mcp_servers: Final[Sequence[prisma_models.LiteLLM_MCPServerTable]] = await MCPServerRepository(
                    prisma_client
                ).table.find_many()
                for server in mcp_servers:
                    if hasattr(server, "mcp_access_groups") and server.mcp_access_groups:
                        access_groups.update(server.mcp_access_groups)
            except Exception as e:
                verbose_proxy_logger.debug("Error getting MCP access groups: %s", e)

        # Convert to sorted list
        access_groups_list: Final = sorted(list(access_groups))
        return {"access_groups": access_groups_list}

    @router.get(
        "/network/client-ip",
        openapi_extra=route_category(RouteCategory.DATAPLANE_LOCAL),
        tags=["mcp"],
        dependencies=[Depends(user_api_key_auth)],
        description="Returns the caller's IP address as seen by the proxy.",
    )
    async def get_client_ip(request: Request):
        from litellm.proxy.auth.ip_address_utils import IPAddressUtils

        client_ip: Final = IPAddressUtils.get_mcp_client_ip(request)
        return {"ip": client_ip}

    @router.get(
        "/registry.json",
        tags=["mcp"],
        description="MCP registry endpoint. Spec: https://github.com/modelcontextprotocol/registry",
    )
    @public_catalog_operation
    async def get_mcp_registry(request: Request):
        if not _is_public_registry_enabled():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="MCP registry is not enabled",
            )

        from litellm.proxy.auth.ip_address_utils import IPAddressUtils
        from litellm.proxy.mcp_server.artifact_tools import is_hidden_builtin_artifacts

        client_ip: Final = IPAddressUtils.get_mcp_client_ip(request)

        verbose_proxy_logger.debug("MCP registry request from IP=%s", client_ip)

        base_url: Final = get_request_base_url(request)
        registry_servers: Final[list[dict[str, _McpRegistryEntry]]] = []
        registry_servers.append({"server": _build_builtin_registry_entry(base_url)})

        # Centralized IP-based filtering: external callers only see public servers
        async with global_mcp_server_manager.catalog.operation():
            registered_servers: Final = sorted(
                (
                    server
                    for server in global_mcp_server_manager.get_filtered_registry(client_ip).values()
                    if not is_hidden_builtin_artifacts(server)
                ),
                key=_build_mcp_registry_server_name,
            )

        for server in registered_servers:
            try:
                entry = _build_mcp_registry_entry_for_server(server, base_url)
            except Exception as e:
                verbose_proxy_logger.debug(
                    "Skipping MCP server %s in registry: %s", getattr(server, "server_id", "unknown"), e
                )
                continue
            registry_servers.append({"server": entry})

        return {"servers": registry_servers}

    ## FastAPI Routes
    def _mcp_server_display_order(server: LiteLLM_MCPServerTable) -> tuple[str, str]:
        return ((server.server_name or server.alias or server.server_id).lower(), server.server_id)

    def _get_user_mcp_management_mode() -> UserMCPManagementMode:
        from litellm.proxy.proxy_server import (
            general_settings as proxy_general_settings,
        )

        mode: Final = proxy_general_settings.get("user_mcp_management_mode")
        if mode == "view_all":
            return "view_all"
        return "restricted"

    def _redacted_server_tables(server_ids: Iterable[str]) -> list[LiteLLM_MCPServerTable]:
        registered: Final = (global_mcp_server_manager.get_mcp_server_by_id(server_id) for server_id in server_ids)
        tables: Final = [
            global_mcp_server_manager.build_mcp_server_table(server) for server in registered if server is not None
        ]
        return _redact_mcp_credentials_list(tables)

    async def _granted_mcp_server_ids(
        object_permission_id: str | None,
        loaded: LiteLLM_ObjectPermissionTable | None,
    ) -> frozenset[str]:
        """Server ids an object_permission row grants directly, through access groups, tool permissions or
        toolsets, resolved by the same resolvers runtime MCP auth uses."""
        from litellm.proxy.auth.auth_checks import get_object_permission
        from litellm.proxy.management_helpers.object_permission_utils import (
            _resolve_team_allowed_mcp_servers,  # pyright: ignore[reportPrivateUsage]  # same resolver runtime MCP auth calls
        )
        from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

        if object_permission_id is None:
            return frozenset()
        object_permission: Final = loaded or await get_object_permission(
            object_permission_id=object_permission_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
        )
        if object_permission is None:
            return frozenset()
        toolset_grants: Final = await global_mcp_server_manager.resolve_toolset_tool_permissions(
            toolset_ids=list(object_permission.mcp_toolsets or [])
        )
        return frozenset(
            await _resolve_team_allowed_mcp_servers(
                team_object_permission=object_permission, prisma_client=prisma_client
            )
        ) | frozenset(toolset_grants)

    @catalog_operation(lambda: global_mcp_server_manager)
    async def _get_team_scoped_mcp_server_list(
        team_id: str,
    ) -> list[LiteLLM_MCPServerTable]:
        """
        Return MCP servers scoped to a team: team's allowed servers + allow_all_keys servers.
        Used by the Create Key UI to populate the MCP server dropdown.
        """
        from litellm.proxy.auth.auth_checks import get_team_object
        from litellm.proxy.management_helpers.object_permission_utils import (
            get_allow_all_keys_server_ids,
            get_team_allowed_mcp_servers,
        )
        from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

        team_obj: Final = await get_team_object(
            team_id=team_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            check_db_only=True,
        )

        team_server_ids: Final = await get_team_allowed_mcp_servers(team_obj)
        allow_all_server_ids: Final = get_allow_all_keys_server_ids()
        all_allowed_ids: Final = team_server_ids | allow_all_server_ids

        if not all_allowed_ids:
            return []

        return _redacted_server_tables(all_allowed_ids)

    @catalog_operation(lambda: global_mcp_server_manager)
    async def _get_user_scoped_mcp_server_list(
        user_id: str,
    ) -> Sequence[LiteLLM_MCPServerTable] | None:
        """
        Return MCP servers scoped to an internal user: the union of the team-scoped
        lists of every team the user belongs to plus the servers the user's own
        object_permission grants. Used by the Internal User and
        Virtual Key edit UIs to populate the MCP server dropdown. ``None`` when the
        user is in no team, so the caller falls back to the unscoped list.
        """
        from litellm.proxy.auth.auth_checks import TeamNotFoundError, get_user_object
        from litellm.proxy.proxy_server import prisma_client, user_api_key_cache
        from litellm.types.proxy.auth.auth_checks import UserNotFoundError

        try:
            user_obj: Final = await get_user_object(
                user_id=user_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                user_id_upsert=False,
                check_db_only=True,
            )
        except UserNotFoundError as e:
            raise HTTPException(status_code=404, detail={"error": str(e)}) from e
        if user_obj is None or not user_obj.teams:
            return None

        async def _team_servers(team_id: str) -> Sequence[LiteLLM_MCPServerTable] | None:
            try:
                return await _get_team_scoped_mcp_server_list(team_id)
            except TeamNotFoundError:
                return None

        per_team: Final = [await _team_servers(team_id) for team_id in user_obj.teams]
        existing_teams: Final = [servers for servers in per_team if servers is not None]
        if not existing_teams:
            return None
        own_grants: Final = _redacted_server_tables(
            await _granted_mcp_server_ids(user_obj.object_permission_id, user_obj.object_permission)
        )
        by_id: Final = {server.server_id: server for server in chain.from_iterable([*existing_teams, own_grants])}
        return list(by_id.values())

    def _hides_builtin_artifacts(server_id: str, caller: UserAPIKeyAuth) -> bool:
        if user_api_key_has_admin_view(caller):
            return False
        from litellm.proxy.mcp_server.artifact_tools import is_hidden_builtin_artifacts_server

        return is_hidden_builtin_artifacts_server(server_id)

    def _visible_servers_for_caller(
        servers: Iterable[LiteLLM_MCPServerTable],
        caller: UserAPIKeyAuth,
    ) -> tuple[LiteLLM_MCPServerTable, ...]:
        return tuple(server for server in servers if not _hides_builtin_artifacts(server.server_id, caller))

    @catalog_operation(lambda: global_mcp_server_manager)
    async def _resolve_accessible_mcp_servers(
        user_api_key_dict: UserAPIKeyAuth,
    ) -> list[LiteLLM_MCPServerTable]:
        """The server set the dashboard grid shows (GET /v1/mcp/server, no team
        filter), returned unredacted. Callers that surface this to a client must
        apply their own redaction; the per-user env-var status endpoint relies on
        the raw env_vars and only ever returns is_set booleans, never secrets.

        Sharing this resolution keeps the red "missing user fields" card status
        aligned with the cards actually rendered: an admin in view_all mode sees
        every server even when their key carries no per-server MCP grant.
        """
        if _get_user_mcp_management_mode() == "view_all" and not _is_restricted_virtual_key_request(user_api_key_dict):
            unfiltered: Final = await global_mcp_server_manager.get_all_mcp_servers_unfiltered()
            return list(_visible_servers_for_caller(unfiltered, user_api_key_dict))

        aggregated: Final[dict[str, LiteLLM_MCPServerTable]] = {}
        for auth_context in await build_effective_auth_contexts(user_api_key_dict):
            for server in await global_mcp_server_manager.get_all_allowed_mcp_servers(user_api_key_auth=auth_context):
                aggregated.setdefault(server.server_id, server)
        return list(_visible_servers_for_caller(aggregated.values(), user_api_key_dict))

    @catalog_operation(lambda: global_mcp_server_manager)
    async def _connected_app_reachable_server_ids(user_api_key_dict: UserAPIKeyAuth) -> frozenset[str]:
        """Server ids a connected app authorized by this dashboard user is served on the aggregate
        MCP endpoint, resolved through the one owner of the admitted subject so the page and the
        session cannot drift. Empty when that identity cannot be built, which is the true answer:
        the same user cannot open a gateway session either."""
        admitted: Final = await admitted_user_context(user_api_key_dict)
        if admitted is None:
            return frozenset()
        return frozenset(await global_mcp_server_manager.get_allowed_mcp_servers(admitted))

    async def _user_scoped_servers_for_request(
        user_api_key_dict: UserAPIKeyAuth,
        user_id: str | None,
    ) -> Sequence[LiteLLM_MCPServerTable] | None:
        """The user-scoped list for ``GET /v1/mcp/server?user_id=``, or ``None`` when no user
        scope applies (no user_id, or the user belongs to no team). Only admins may scope to
        another user, and restricted virtual keys may not use the filter at all."""
        if not isinstance(user_id, str) or not user_id.strip():
            return None
        if _is_restricted_virtual_key_request(user_api_key_dict):
            raise HTTPException(
                status_code=403,
                detail="Restricted virtual keys cannot query user-scoped MCP servers.",
            )
        sanitized_user_id: Final = user_id.strip()
        if not user_api_key_has_admin_view(user_api_key_dict) and sanitized_user_id != user_api_key_dict.user_id:
            raise HTTPException(
                status_code=403,
                detail="You do not have permission to view MCP servers for this user.",
            )
        return await _get_user_scoped_mcp_server_list(sanitized_user_id)

    @router.get(
        "/server",
        description="Returns the mcp server list with associated teams",
        dependencies=[Depends(user_api_key_auth)],
        response_model=list[LiteLLM_MCPServerTable],
    )
    @role_route(Permission.MCP_SERVER_READ, Permission.MCP_TOOLSET_CREATE, Permission.MCP_TOOLSET_UPDATE)
    @catalog_operation(lambda: global_mcp_server_manager)
    async def fetch_all_mcp_servers(
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
        team_id: str | None = Query(
            None,
            description="Filter MCP servers by team scope. When provided, returns only "
            "servers the team has access to plus globally available (allow_all_keys) servers. "
            "Used by the Create Key UI to show team-scoped MCP servers.",
        ),
        user_id: str | None = Query(
            None,
            description="Filter MCP servers by internal user scope. When provided (and team_id is "
            "not), returns the union of the servers each of the user's teams has access to plus "
            "globally available (allow_all_keys) servers. A user who belongs to no team gets the "
            "unscoped list. Used by the Internal User and Virtual Key edit UIs.",
        ),
        connected_app_view: bool = Query(
            False,
            description="Annotate each returned server with connected_app_reachable: whether a "
            "connected app authorized by the calling user (a gateway OAuth session) is served "
            "this server on the aggregate MCP endpoint.",
        ),
    ):
        """
        Get all of the configured mcp servers for the user in the db with their associated teams
        ```
        curl --location 'http://localhost:4000/v1/mcp/server' \
        --header 'Authorization: Bearer your_api_key_here'

        # Filter by team scope (for Create Key UI)
        curl --location 'http://localhost:4000/v1/mcp/server?team_id=team-123' \
        --header 'Authorization: Bearer your_api_key_here'

        # Filter by internal user scope (for User / Key edit UI)
        curl --location 'http://localhost:4000/v1/mcp/server?user_id=user-123' \
        --header 'Authorization: Bearer your_api_key_here'
        ```
        """

        # If team_id is provided, return team-scoped servers + allow_all_keys servers
        is_restricted_virtual_key: Final = _is_restricted_virtual_key_request(user_api_key_dict)
        if team_id is not None and isinstance(team_id, str) and team_id.strip():
            # Restricted virtual keys must not use the team_id filter to
            # bypass their own access limitations.
            if is_restricted_virtual_key:
                raise HTTPException(
                    status_code=403,
                    detail="Restricted virtual keys cannot query team-scoped MCP servers.",
                )

            # Only proxy admins may query another team's MCP servers.
            # Non-admins must belong to the requested team.
            sanitized_team_id: Final = team_id.strip()
            is_admin: Final = user_api_key_has_admin_view(user_api_key_dict)
            if not is_admin:
                from litellm.proxy.auth.auth_checks import get_team_object
                from litellm.proxy.proxy_server import (
                    prisma_client,
                    user_api_key_cache,
                )

                team_obj: Final = await get_team_object(
                    team_id=sanitized_team_id,
                    prisma_client=prisma_client,
                    user_api_key_cache=user_api_key_cache,
                    check_db_only=True,
                )
                user_in_team: Final = any(
                    m.user_id is not None and m.user_id == user_api_key_dict.user_id
                    for m in team_obj.members_with_roles
                )
                if not user_in_team:
                    raise HTTPException(
                        status_code=403,
                        detail="You do not have permission to view MCP servers for this team.",
                    )

            redacted_mcp_servers = sorted(
                await _get_team_scoped_mcp_server_list(sanitized_team_id), key=_mcp_server_display_order
            )
        else:
            user_scoped_servers: Final = await _user_scoped_servers_for_request(user_api_key_dict, user_id)
            servers: Final = (
                user_scoped_servers
                if user_scoped_servers is not None
                else _redact_mcp_credentials_list(await _resolve_accessible_mcp_servers(user_api_key_dict))
            )
            redacted_mcp_servers = sorted(servers, key=_mcp_server_display_order)

        visible_mcp_servers: Final = list(_visible_servers_for_caller(redacted_mcp_servers, user_api_key_dict))

        if connected_app_view is True and is_ui_session_credential(user_api_key_dict):
            reachable_ids: Final = await _connected_app_reachable_server_ids(user_api_key_dict)
            for server in visible_mcp_servers:
                server.connected_app_reachable = server.server_id in reachable_ids

        # Annotate has_user_credential for BYOK servers (single batched query)
        from litellm.proxy.proxy_server import prisma_client as _byok_prisma_client

        caller_user_id: Final = user_api_key_dict.user_id or ""
        if caller_user_id and _byok_prisma_client is not None:
            byok_server_ids: Final = [s.server_id for s in visible_mcp_servers if getattr(s, "is_byok", False)]
            if byok_server_ids:
                cred_rows: Final[
                    Sequence[prisma_models.LiteLLM_MCPUserCredentials]
                ] = await MCPUserCredentialsRepository(_byok_prisma_client).table.find_many(
                    where={"user_id": caller_user_id, "server_id": {"in": byok_server_ids}}
                )
                cred_set: Final = {r.server_id for r in cred_rows}
                for server in visible_mcp_servers:
                    if getattr(server, "is_byok", False):
                        server.has_user_credential = server.server_id in cred_set

        # Virtual keys only get a sanitized discovery view.
        if is_restricted_virtual_key:
            return _sanitize_mcp_server_list_for_virtual_key(visible_mcp_servers)

        # only a full PROXY_ADMIN sees credential-bearing fields; everyone else
        # goes through the non-admin sanitizer
        answer: Final = (
            visible_mcp_servers
            if _user_is_full_admin(user_api_key_dict)
            else await _non_admin_list(
                visible_mcp_servers,
                user_api_key_dict,
                # A filter asks what that team, user or connected app can call, and a role lets nobody call a server.
                filtered=connected_app_view is True
                or any(isinstance(value, str) and value.strip() for value in (team_id, user_id)),
            )
        )
        return await show_accounts(
            _byok_prisma_client, user_api_key_dict, answer, global_mcp_server_manager.config_mcp_servers
        )

    async def _non_admin_list(
        servers: Sequence[LiteLLM_MCPServerTable], caller: UserAPIKeyAuth, *, filtered: bool
    ) -> Sequence[LiteLLM_MCPServerTable]:
        """What a caller who is not a proxy admin sees: today's view, widened by what a role may read."""
        todays: Final = _sanitize_mcp_server_list_for_non_admin(servers)
        if filtered:
            return todays
        if not may(caller, Permission.MCP_SERVER_READ):
            return await _marked_for_toolsets(todays, caller)
        every: Final = _redact_mcp_credentials_list(
            _visible_servers_for_caller(
                await global_mcp_server_manager.get_all_mcp_servers_unfiltered(),
                caller,
            )
        )
        shown: Final = sorted(servers_shown(todays, every, held(caller)), key=_mcp_server_display_order)
        return await _marked_for_toolsets(shown, caller)

    async def _marked_for_toolsets(
        servers: Sequence[LiteLLM_MCPServerTable], caller: UserAPIKeyAuth
    ) -> Sequence[LiteLLM_MCPServerTable]:
        """For a caller who changes toolsets through a role, each server says whether a save would accept its tools.
        A read that fails leaves the list unmarked, and the save still refuses what the role may not add."""
        from litellm.proxy.proxy_server import prisma_client

        saves_toolsets: Final = may(caller, Permission.MCP_TOOLSET_CREATE) or may(caller, Permission.MCP_TOOLSET_UPDATE)
        if caller.user_role == LitellmUserRoles.PROXY_ADMIN or not saves_toolsets:
            return servers
        if prisma_client is None:
            return servers
        try:
            open_ids: Final = frozenset(
                await servers_open_to_roles(prisma_client, tuple(server.server_id for server in servers))
            )
        except Exception as exc:  # noqa: BLE001  # a role must not break the list the caller already had
            verbose_proxy_logger.warning("Could not tell which servers a toolset takes (%s)", type(exc).__name__)
            return servers
        return [server.model_copy(update={"can_add_to_toolset": server.server_id in open_ids}) for server in servers]

    def _mcp_health_status_for_response(
        health_status: Literal["healthy", "reachable", "unhealthy", "unknown"] | None,
        include_reachability: bool,
    ) -> Literal["healthy", "reachable", "unhealthy", "unknown"] | None:
        return "unknown" if health_status == "reachable" and not include_reachability else health_status

    @router.get(
        "/server/health",
        description="Health check for MCP servers",
        dependencies=[Depends(user_api_key_auth)],
    )
    @role_route(Permission.MCP_SERVER_HEALTH_RUN)
    @catalog_operation(lambda: global_mcp_server_manager)
    async def health_check_servers(
        server_ids: list[str] | None = Query(
            None,
            description="Server IDs to check. If not provided, checks all accessible servers.",
        ),
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
        include_reachability: Annotated[
            bool,
            Query(description="Allow the 'reachable' status for responding servers whose authentication is unchecked."),
        ] = False,
    ):
        """
        Perform health checks on one or more MCP servers.

        Parameters:
        - server_ids: Optional list of server IDs. If not provided, checks all accessible servers.

        Returns:
        - Health check results for requested servers

        ```
        # Check all accessible servers
        curl --location 'http://localhost:4000/v1/mcp/server/health' \
        --header 'Authorization: Bearer your_api_key_here'

        # Check specific servers
        curl --location 'http://localhost:4000/v1/mcp/server/health?server_ids=server-1&server_ids=server-2' \
        --header 'Authorization: Bearer your_api_key_here'
        ```
        """
        user_mcp_management_mode: Final = _get_user_mcp_management_mode()

        if user_mcp_management_mode == "view_all" and not _is_restricted_virtual_key_request(user_api_key_dict):
            servers = await global_mcp_server_manager.get_all_mcp_servers_with_health_unfiltered(server_ids=server_ids)
            return [
                {
                    "server_id": server.server_id,
                    "status": _mcp_health_status_for_response(server.status, include_reachability),
                }
                for server in _visible_servers_for_caller(servers, user_api_key_dict)
            ]

        auth_contexts: Final = await build_effective_auth_contexts(user_api_key_dict)

        server_status_map: Final[dict[str, Literal["healthy", "reachable", "unhealthy", "unknown"] | None]] = {}
        if Permission.MCP_SERVER_HEALTH_RUN in held(user_api_key_dict):
            # The caller's own servers follow, as a grant can name one that is not loaded.
            every: Final = await global_mcp_server_manager.get_all_mcp_servers_with_health_unfiltered(
                server_ids=server_ids
            )
            server_status_map.update({server.server_id: server.status for server in every})
        for auth_context in auth_contexts:
            servers = await global_mcp_server_manager.get_all_mcp_servers_with_health_and_teams(
                user_api_key_auth=auth_context,
                server_ids=server_ids,
                checked_server_ids=frozenset(server_status_map),
            )
            for server in servers:
                if server.server_id not in server_status_map:
                    server_status_map[server.server_id] = server.status

        return [
            {"server_id": server_id, "status": _mcp_health_status_for_response(status, include_reachability)}
            for server_id, status in server_status_map.items()
            if not _hides_builtin_artifacts(server_id, user_api_key_dict)
        ]

    @router.post(
        "/server/register",
        description="Submit a new MCP server for admin review (non-admin users). Mirrors POST /guardrails/register.",
        dependencies=[Depends(user_api_key_auth)],
        response_model=LiteLLM_MCPServerTable,
        status_code=status.HTTP_201_CREATED,
    )
    @management_endpoint_wrapper
    async def register_mcp_server(
        payload: NewMCPServerRequest,
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    ):
        """
        Allow team members to submit an MCP server for admin review.
        Creates the server with approval_status=pending_review.
        Requires a team-scoped API key.
        """
        if user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={
                    "error": "PROXY_ADMIN users should use POST /v1/mcp/server to create servers directly instead of the submission workflow."
                },
            )

        if not user_api_key_dict.team_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"error": "Registration requires an API key associated with a team. Use a team-scoped key."},
            )

        # stdio servers spawn a local subprocess on the proxy host with the
        # configured command + args, so accepting them from non-admin callers
        # would let a team member propose a server config that an admin could
        # rubber-stamp into local code execution. Restrict stdio submission to
        # the admin POST /v1/mcp/server path or to config.yaml.
        if payload.transport == MCPTransport.stdio:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error": (
                        "stdio MCP servers cannot be submitted via the user "
                        "registration workflow. Ask a proxy admin to add this "
                        "server via POST /v1/mcp/server or to declare it in "
                        "config.yaml."
                    )
                },
            )

        refuse_accounts(payload.auth_profiles)

        prisma_client: Final = get_prisma_client_or_throw("Database not connected. Connect a database to your proxy")

        validate_and_normalize_mcp_server_payload(payload)
        stamp_omitted_oauth2_flow(payload)
        _validate_mcp_required_fields(payload)

        payload.approval_status = MCPApprovalStatus.pending_review
        payload.submitted_by = user_api_key_dict.user_id
        payload.submitted_at = datetime.now(timezone.utc)
        payload.mcp_info = strip_admin_oauth_url_trust(payload.mcp_info)  # rebind-ok: stamp before save

        try:
            new_mcp_server: Final = await create_mcp_server_if_identifier_free(
                prisma_client,
                payload,
                touched_by=user_api_key_dict.user_id or user_api_key_dict.team_id,
                audit=audit_mcp_server("created", user_api_key_dict),
            )
        except Exception as e:
            verbose_proxy_logger.exception("Error registering mcp server: %s", e)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={"error": f"Error registering mcp server: {e}"},
            )
        if isinstance(new_mcp_server, McpServerWriteFailure):
            raise_mcp_write_failure(new_mcp_server)
        # Do NOT add to runtime registry — pending servers are not active
        return _redact_mcp_credentials(new_mcp_server)

    @router.get(
        "/sessions",
        description="Live stateful MCP gateway sessions on this proxy worker, grouped by AI client and by user.",
        dependencies=(Depends(user_api_key_auth),),
        response_model=MCPGatewaySessionsResponse,
    )
    @management_endpoint_wrapper
    async def get_mcp_gateway_sessions(
        user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    ) -> MCPGatewaySessionsResponse:
        if user_api_key_dict.user_role not in (
            LitellmUserRoles.PROXY_ADMIN,
            LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
        ):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={"error": "Admin access required to view MCP gateway sessions."},
            )
        from litellm.proxy.mcp_server.server import (
            get_mcp_gateway_sessions_report,
        )

        return get_mcp_gateway_sessions_report()

    @router.delete(
        "/sessions",
        description=(
            "Force-close live stateful MCP gateway sessions on this proxy worker, selected by session id prefix "
            "and/or by the LiteLLM user that opened them (proxy admin only)."
        ),
        dependencies=(Depends(user_api_key_auth),),
        response_model=MCPGatewaySessionsTerminateResponse,
    )
    @management_endpoint_wrapper
    async def delete_mcp_gateway_sessions(
        user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
        session_id_prefix: Annotated[str | None, Query(min_length=MCP_GATEWAY_SESSION_ID_PREFIX_LENGTH)] = None,
        user_id: Annotated[str | None, Query(min_length=1)] = None,
    ) -> MCPGatewaySessionsTerminateResponse:
        if not _user_is_full_admin(user_api_key_dict):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={
                    "error": "Proxy admin access required to terminate MCP gateway sessions.",
                },
            )
        if session_id_prefix is None and user_id is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error": "Provide session_id_prefix and/or user_id to select the sessions to terminate.",
                },
            )
        from litellm.proxy.mcp_server.server import (
            terminate_mcp_gateway_sessions,
        )

        return await terminate_mcp_gateway_sessions(session_id_prefix=session_id_prefix, user_id=user_id)

    @router.get(
        "/server/submissions",
        description="Returns all MCP servers submitted by non-admin users (admin review queue). Mirrors GET /guardrails/submissions.",
        dependencies=[Depends(user_api_key_auth)],
        response_model=MCPSubmissionsSummary,
    )
    @management_endpoint_wrapper
    @role_route(Permission.MCP_SUBMISSION_READ)
    async def get_mcp_server_submissions(
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    ):
        """
        Admin-only endpoint to view all user-submitted MCP servers pending review.
        """
        admin_view: Final = user_api_key_dict.user_role in (
            LitellmUserRoles.PROXY_ADMIN,
            LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
        )
        if not admin_view and Permission.MCP_SUBMISSION_READ not in held(user_api_key_dict):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={"error": "Admin access required to view MCP server submissions."},
            )

        prisma_client: Final = get_prisma_client_or_throw("Database not connected. Connect a database to your proxy")

        submissions: Final = await get_mcp_submissions(prisma_client)
        submissions.items = _redact_mcp_credentials_list(submissions.items)
        if not _user_is_full_admin(user_api_key_dict):
            submissions.items = [
                submission_shown(
                    item,
                    held(user_api_key_dict),
                    today=_sanitize_mcp_server_for_non_admin(item) if admin_view else None,
                )
                for item in submissions.items
            ]
        return submissions

    @router.post(
        "/server/{server_id}/pin",
        description=(
            "Pin the server's current upstream tool list, descriptions and input schemas (admin only). tools/list "
            "serves the pinned catalog from now on and an upstream change raises an mcp_pinned_tools_changed alert."
        ),
        dependencies=[Depends(user_api_key_auth)],
        response_model=dict[str, PinnedMCPTool],
    )
    @management_endpoint_wrapper
    async def pin_mcp_server_tools(
        server_id: str,
        request: Request,
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),  # noqa: B008  # FastAPI dependency injection
    ) -> dict[str, PinnedMCPTool]:
        if LitellmUserRoles.PROXY_ADMIN != user_api_key_dict.user_role:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={"error": "Admin access required to pin MCP server tools."},
            )
        prisma_client: Final = get_prisma_client_or_throw("Database not connected. Connect a database to your proxy")
        stored: Final = await get_mcp_server(prisma_client, server_id)
        server: Final = global_mcp_server_manager.get_mcp_server_by_id(server_id)
        if stored is None or server is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"error": f"MCP server '{server_id}' not found in the database."},
            )
        from litellm.proxy.mcp_server.rest_endpoints import fetch_pinnable_tool_catalog

        snapshot: Final = await fetch_pinnable_tool_catalog(server, request, user_api_key_dict)
        if not snapshot:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error": f"MCP server '{server_id}' exposes no tools that pass the guardrails; nothing to pin."
                },
            )
        await _store_pinned_tools(server_id, snapshot, user_api_key_dict)
        return snapshot

    @router.delete(
        "/server/{server_id}/pin",
        description="Unpin the server's tool list (admin only); tools/list serves the live upstream catalog again.",
        dependencies=[Depends(user_api_key_auth)],
    )
    @management_endpoint_wrapper
    async def unpin_mcp_server_tools(
        server_id: str,
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),  # noqa: B008  # FastAPI dependency injection
    ) -> dict[str, str]:
        if LitellmUserRoles.PROXY_ADMIN != user_api_key_dict.user_role:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={"error": "Admin access required to unpin MCP server tools."},
            )
        prisma_client: Final = get_prisma_client_or_throw("Database not connected. Connect a database to your proxy")
        stored: Final = await get_mcp_server(prisma_client, server_id)
        if stored is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"error": f"MCP server '{server_id}' not found in the database."},
            )
        await _store_pinned_tools(server_id, None, user_api_key_dict)
        return {"server_id": server_id, "status": "unpinned"}

    async def _store_pinned_tools(
        server_id: str, pinned_tools: Mapping[str, PinnedMCPTool] | None, user_api_key_dict: UserAPIKeyAuth
    ) -> None:
        prisma_client: Final = get_prisma_client_or_throw("Database not connected. Connect a database to your proxy")
        record: Final = await set_mcp_server_pinned_tools(
            prisma_client,
            server_id,
            pinned_tools,
            touched_by=user_api_key_dict.user_id or LITELLM_PROXY_ADMIN_NAME,
            audit=audit_mcp_server("updated", user_api_key_dict),
        )
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"error": f"MCP server '{server_id}' not found in the database."},
            )
        await global_mcp_server_manager.update_server(record)
        await global_mcp_server_manager.reload_servers_from_database()

    SeenUpdatedAt: TypeAlias = Annotated[
        str | None,
        Query(
            description="The submission's `updated_at` as you reviewed it. Required unless you are a proxy admin, "
            "and then the call answers 409 if the submission has changed since. Ignored for proxy admins."
        ),
    ]

    async def _decide_as_reviewer(
        server_id: str,
        decision: Literal[MCPApprovalStatus.active, MCPApprovalStatus.rejected],
        caller: UserAPIKeyAuth,
        seen_updated_at: str | None,
        review_notes: str | None = None,
    ) -> LiteLLM_MCPServerTable:
        """Decides only the submission the reviewer saw, so a second decision or a change in between answers 409."""
        prisma_client: Final = get_prisma_client_or_throw("Database not connected. Connect a database to your proxy")
        submitted: Final = await get_mcp_server(prisma_client, server_id, use_writer=True)
        if submitted is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"error": f"MCP server '{server_id}' not found."},
            )
        await check_role_decides(
            prisma_client,
            submitted,
            caller,
            approving=decision == MCPApprovalStatus.active,
            seen_updated_at=seen_updated_at,
        )
        decided: Final = await decide_pending_mcp_server(
            prisma_client,
            submitted,
            decision,
            touched_by=caller.user_id or "",
            review_notes=review_notes,
            audit=audit_mcp_server("updated", caller),
        )
        if decided is None:
            raise submission_changed()
        if decision == MCPApprovalStatus.active:
            await global_mcp_server_manager.invalidate_byom_submitted_servers_cache(decided.submitted_by)
            await global_mcp_server_manager.reload_servers_from_database()
        return submission_shown(decided, held(caller))

    @router.put(
        "/server/{server_id}/approve",
        description="Approve a pending MCP server submission, as a proxy admin or with mcp.submission.approve "
        "(roles are in beta and need `enable_custom_roles`). Mirrors PUT /guardrails/{id}/approve.",
        dependencies=[Depends(user_api_key_auth)],
        response_model=LiteLLM_MCPServerTable,
    )
    @management_endpoint_wrapper
    @role_route(Permission.MCP_SUBMISSION_APPROVE)
    async def approve_mcp_server_submission(
        server_id: str,
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
        expected_updated_at: SeenUpdatedAt = None,
    ):
        """
        Admin approves a pending or previously-rejected MCP server — sets approval_status=active and loads it into the runtime registry.
        """
        if not may(user_api_key_dict, Permission.MCP_SUBMISSION_APPROVE):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={"error": "Admin access required to approve MCP server submissions."},
            )
        if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
            return await _decide_as_reviewer(
                server_id, MCPApprovalStatus.active, user_api_key_dict, expected_updated_at
            )

        prisma_client: Final = get_prisma_client_or_throw("Database not connected. Connect a database to your proxy")

        existing: Final = await get_mcp_server(prisma_client, server_id)
        if existing is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"error": f"MCP server '{server_id}' not found."},
            )
        if existing.approval_status == MCPApprovalStatus.active:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"error": "MCP server is already active."},
            )

        approved: Final = await approve_mcp_server(
            prisma_client,
            server_id,
            touched_by=user_api_key_dict.user_id or LITELLM_PROXY_ADMIN_NAME,
            audit=audit_mcp_server("updated", user_api_key_dict),
        )
        await global_mcp_server_manager.invalidate_byom_submitted_servers_cache(approved.submitted_by)
        await global_mcp_server_manager.reload_servers_from_database()

        return _redact_mcp_credentials(approved)

    @router.put(
        "/server/{server_id}/reject",
        description="Reject a pending MCP server submission, as a proxy admin or with mcp.submission.approve "
        "(roles are in beta and need `enable_custom_roles`). Mirrors PUT /guardrails/{id}/reject.",
        dependencies=[Depends(user_api_key_auth)],
        response_model=LiteLLM_MCPServerTable,
    )
    @management_endpoint_wrapper
    @role_route(Permission.MCP_SUBMISSION_APPROVE)
    async def reject_mcp_server_submission(
        server_id: str,
        payload: RejectMCPServerRequest,
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
        expected_updated_at: SeenUpdatedAt = None,
    ):
        """
        Admin rejects a pending MCP server — sets approval_status=rejected with optional review_notes.
        """
        if not may(user_api_key_dict, Permission.MCP_SUBMISSION_APPROVE):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={"error": "Admin access required to reject MCP server submissions."},
            )
        if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
            return await _decide_as_reviewer(
                server_id, MCPApprovalStatus.rejected, user_api_key_dict, expected_updated_at, payload.review_notes
            )

        prisma_client: Final = get_prisma_client_or_throw("Database not connected. Connect a database to your proxy")

        existing: Final = await get_mcp_server(prisma_client, server_id)
        if existing is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"error": f"MCP server '{server_id}' not found."},
            )
        if existing.approval_status == MCPApprovalStatus.rejected:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"error": "MCP server is already rejected."},
            )

        was_active: Final = existing.approval_status == MCPApprovalStatus.active
        rejected: Final = await reject_mcp_server(
            prisma_client,
            server_id,
            touched_by=user_api_key_dict.user_id or LITELLM_PROXY_ADMIN_NAME,
            review_notes=payload.review_notes,
            audit=audit_mcp_server("updated", user_api_key_dict),
        )
        # Only evict from the runtime registry if the server was previously active
        if was_active:
            await global_mcp_server_manager.reload_servers_from_database()
        return _redact_mcp_credentials(rejected)

    async def _health_now(server_id: str, include_reachability: bool) -> Mapping[str, object]:
        """The health fields of a server, from a check run now."""
        try:
            health_result: Final = await global_mcp_server_manager.health_check_server(server_id)
            return {
                "status": _mcp_health_status_for_response(health_result.status, include_reachability) or "unknown",
                "last_health_check": health_result.last_health_check,
                "health_check_error": health_result.health_check_error,
            }
        except Exception as e:
            verbose_proxy_logger.debug("Error performing health check on server %s: %s", server_id, e)
            return {"status": "unknown", "last_health_check": datetime.now(), "health_check_error": str(e)}

    def _seen_by_role(server: LiteLLM_MCPServerTable, caller: UserAPIKeyAuth) -> bool:
        return (
            Permission.MCP_SERVER_READ in held(caller)
            and server.approval_status in (None, MCPApprovalStatus.active, "approved")
            and global_mcp_server_manager.get_mcp_server_by_id(server.server_id) is not None
        )

    async def _authorize_view(
        resolved: ResolvedMCPServer | None, caller: UserAPIKeyAuth, server_id: str
    ) -> ResolvedMCPServer:
        """403 or 404 unless the caller sees this server without roles."""
        return await authorize_mcp_server(
            resolved,
            caller,
            manager=global_mcp_server_manager,
            is_admin_view=user_api_key_has_admin_view(caller),
            not_found_detail={"error": f"MCP Server with id {server_id} not found"},
            forbidden_detail={
                "error": (
                    f"User does not have permission to view mcp server with id {server_id}. "
                    "You can only view mcp servers that you have access to."
                )
            },
            non_admin_missing="not_found",
            allow_catalog_view=(
                _get_user_mcp_management_mode() == "view_all"
                and not _is_restricted_virtual_key_request(caller)
                and resolved is not None
                and resolved.table.approval_status in (None, MCPApprovalStatus.active, "approved")
                and global_mcp_server_manager.get_mcp_server_by_id(resolved.table.server_id) is not None
            ),
        )

    def _shown_to(
        redacted: LiteLLM_MCPServerTable, caller: UserAPIKeyAuth, *, by_role: bool, today: bool
    ) -> LiteLLM_MCPServerTable:
        """What a GET answers a caller who is not a proxy admin. ``today``: they see the server without roles."""
        if not today:
            return server_shown(redacted, held(caller))
        todays: Final = _sanitize_mcp_server_for_non_admin(redacted)
        return server_shown(redacted, held(caller), today=todays) if by_role else todays

    async def _info_read(server: LiteLLM_MCPServerTable, caller: UserAPIKeyAuth) -> Mapping[str, object]:
        """The ``mcp_info`` a GET of this saved server answers this caller with."""
        # GET loads the servers this worker has not seen yet; a save has to judge the same view.
        async with global_mcp_server_manager.catalog.operation():
            by_role: Final = _seen_by_role(server, caller)
            try:
                await _authorize_view(
                    ResolvedMCPServer(table=server, runtime=None, source="db"), caller, server.server_id
                )
            except HTTPException:
                if not by_role:
                    return {}
                return _shown_to(_redact_mcp_credentials(server), caller, by_role=by_role, today=False).mcp_info or {}
            return _shown_to(_redact_mcp_credentials(server), caller, by_role=by_role, today=True).mcp_info or {}

    async def _server_seen_by_role(
        server: LiteLLM_MCPServerTable, caller: UserAPIKeyAuth, include_reachability: bool
    ) -> LiteLLM_MCPServerTable:
        """A server only a role shows. Its upstream is called only for someone who may run health checks."""
        granted: Final = held(caller)
        health: Final = (
            await _health_now(server.server_id, include_reachability)
            if Permission.MCP_SERVER_HEALTH_RUN in granted
            else {"status": "unknown", "last_health_check": None, "health_check_error": None}
        )
        redacted: Final = _redact_mcp_credentials(server.model_copy(update=health))
        return _shown_to(redacted, caller, by_role=True, today=False)

    @role_route(Permission.MCP_LOGS_READ)
    @management_endpoint_wrapper
    async def fetch_mcp_tool_calls(
        filters: Annotated[ToolCallFilters, Query()],
        user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    ) -> ToolCallPage:
        if _is_restricted_virtual_key_request(user_api_key_dict):
            raise HTTPException(status_code=403, detail={"error": "Restricted keys cannot read MCP tool calls."})
        if not (user_api_key_has_admin_view(user_api_key_dict) or may(user_api_key_dict, Permission.MCP_LOGS_READ)):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={"error": "You do not have permission to view MCP tool calls."},
            )
        prisma_client: Final = get_prisma_client_or_throw("Database not connected. Connect a database to your proxy")
        from litellm.proxy.utils import query_raw_within_statement_timeout

        asked: Final = filters.server
        named: Final = (
            global_mcp_server_manager.get_mcp_server_by_id(asked)
            or global_mcp_server_manager.get_mcp_server_by_name(asked)
            if asked
            else None
        )
        return await read_tool_calls(
            filters,
            partial(query_raw_within_statement_timeout, prisma_client, what="Reading tool calls"),
            ServerSpellings(named.server_id, named.name, named.server_name) if named else ServerSpellings(),
            tuple(
                chain.from_iterable(
                    (server.url, server.spec_path) for server in global_mcp_server_manager.get_registry().values()
                )
            ),
        )

    router.add_api_route(
        "/logs",
        fetch_mcp_tool_calls,
        methods=["GET"],
        description="Everyone's MCP tool calls, newest first, without arguments or results",
        dependencies=[Depends(user_api_key_auth)],
        route_class_override=RolesGatedRoute,
    )

    @role_route(Permission.MCP_SERVER_READ)
    @catalog_operation(lambda: global_mcp_server_manager)
    @management_endpoint_wrapper
    async def fetch_mcp_server_tools(
        request: Request,
        server_id: str,
        user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
        include_disabled_tools: Annotated[
            bool, Query(description="Also return the tools the server's allowlist turns off.")
        ] = False,
    ) -> ServerToolsResponse:
        if _is_restricted_virtual_key_request(user_api_key_dict):
            raise HTTPException(status_code=403, detail={"error": "Restricted keys cannot list management tools."})
        is_view_only: Final = user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY
        if not (is_view_only or may(user_api_key_dict, Permission.MCP_SERVER_READ)):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={"error": "You do not have permission to view this MCP server's tools."},
            )
        from litellm.proxy.auth.ip_address_utils import IPAddressUtils

        # As on the detail route, the address check is for servers from the config file, not ones saved in the database.
        client_ip: Final = (
            None if server_id in global_mcp_server_manager.registry else IPAddressUtils.get_mcp_client_ip(request)
        )
        server: Final = global_mcp_server_manager.get_mcp_server_by_id(server_id, client_ip=client_ip)
        if server is None or _hides_builtin_artifacts(server.server_id, user_api_key_dict):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail={"error": f"MCP server '{server_id}' not found."}
            )
        from litellm.proxy.mcp_server.rest_endpoints import list_server_tools_for_management

        return ServerToolsResponse(
            tools=await list_server_tools_for_management(server, request, user_api_key_dict, include_disabled_tools)
        )

    router.add_api_route(
        "/server/{server_id}/tools",
        fetch_mcp_server_tools,
        methods=["GET"],
        description="The tools a registered server serves, for callers who manage MCP rather than call it",
        dependencies=[Depends(user_api_key_auth)],
        route_class_override=RolesGatedRoute,
    )

    @router.get(
        "/server/{server_id}",
        description="Returns the mcp server info",
        dependencies=[Depends(user_api_key_auth)],
        response_model=LiteLLM_MCPServerTable,
    )
    @role_route(Permission.MCP_SERVER_READ)
    @catalog_operation(lambda: global_mcp_server_manager)
    async def fetch_mcp_server(
        request: Request,
        server_id: str,
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
        include_reachability: Annotated[
            bool,
            Query(description="Allow the 'reachable' status for responding servers whose authentication is unchecked."),
        ] = False,
    ):
        """
        Get the info on the mcp server specified by the `server_id`
        Parameters:
        - server_id: str - Required. The unique identifier of the mcp server to get info on.
        ```
        curl --location 'http://localhost:4000/v1/mcp/server/server_id' \
        --header 'Authorization: Bearer your_api_key_here'
        ```
        """
        prisma_client: Final = get_prisma_client_or_throw("Database not connected. Connect a database to your proxy")

        from litellm.proxy.auth.ip_address_utils import IPAddressUtils

        client_ip: Final = IPAddressUtils.get_mcp_client_ip(request)
        is_restricted_virtual_key: Final = _is_restricted_virtual_key_request(user_api_key_dict)
        found: Final = await resolve_mcp_server(
            server_id,
            manager=global_mcp_server_manager,
            db_lookup=lambda sid: get_mcp_server(prisma_client, sid),
            id_client_ip=client_ip,
            name_client_ip=client_ip,
            match_name=True,
        )
        resolved: Final = (
            None if found is not None and _hides_builtin_artifacts(found.table.server_id, user_api_key_dict) else found
        )
        seen_by_role: Final = resolved is not None and _seen_by_role(resolved.table, user_api_key_dict)
        try:
            authorized: Final = await _authorize_view(resolved, user_api_key_dict, server_id)
        except HTTPException:
            if not seen_by_role or resolved is None:
                raise
            return await _server_seen_by_role(resolved.table, user_api_key_dict, include_reachability)
        mcp_server: Final = authorized.table
        from_db: Final = authorized.source == "db"

        # At this point caller is authorized to view the server.
        if from_db:
            await global_mcp_server_manager.add_server(mcp_server)

        # Perform health check on the server using server manager
        checked: Final = mcp_server.model_copy(update=await _health_now(server_id, include_reachability))

        redacted: Final = _redact_mcp_credentials(checked)
        if is_restricted_virtual_key:
            return _sanitize_mcp_server_for_virtual_key(redacted)
        # only a full PROXY_ADMIN sees credential-bearing fields; everyone else
        # goes through the non-admin sanitizer
        answer: Final = (
            redacted
            if _user_is_full_admin(user_api_key_dict)
            else _shown_to(redacted, user_api_key_dict, by_role=seen_by_role, today=True)
        )
        (shown,) = await show_accounts(
            prisma_client, user_api_key_dict, (answer,), global_mcp_server_manager.config_mcp_servers
        )
        return shown

    @router.post(
        "/server",
        description="Allows creation of mcp servers",
        dependencies=[Depends(user_api_key_auth)],
        response_model=LiteLLM_MCPServerTable,
        status_code=status.HTTP_201_CREATED,
    )
    @management_endpoint_wrapper
    @role_route(Permission.MCP_SERVER_CREATE)
    async def add_mcp_server(
        payload: AdminNewMCPServerRequest,
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
        litellm_changed_by: str | None = Header(
            None,
            description="The litellm-changed-by header enables tracking of actions performed by authorized users on behalf of other users, providing an audit trail for accountability",
        ),
    ):
        """
        Allow users to add a new external mcp server.
        """
        prisma_client: Final = get_prisma_client_or_throw("Database not connected. Connect a database to your proxy")

        # Validate and normalize payload fields
        validate_and_normalize_mcp_server_payload(payload)
        stamp_omitted_oauth2_flow(payload)

        if not may(user_api_key_dict, Permission.MCP_SERVER_CREATE):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={
                    "error": "User does not have permission to create mcp servers. You can only create mcp servers if you are a PROXY_ADMIN."
                },
            )
        await check_role_adds(prisma_client, (payload,), user_api_key_dict)
        accounts: Final = AccountsWrite.asked(payload, user_api_key_dict)

        # Block reserved special server IDs
        if (
            SpecialMCPServerName.all_team_servers == payload.server_id
            or SpecialMCPServerName.all_proxy_servers == payload.server_id
        ):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"error": f"MCP Server with id {payload.server_id} is special and cannot be used."},
            )

        if payload.server_id is not None:
            resolved: Final = await resolve_mcp_server(
                payload.server_id,
                manager=global_mcp_server_manager,
                db_lookup=lambda sid: get_mcp_server(prisma_client, sid),
            )
            if resolved is not None:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={"error": f"MCP Server with id {payload.server_id} already exists. Cannot create another."},
                )

        # Admin-created servers are always active — clear any submission lifecycle
        # fields the caller may have provided to prevent fake entries appearing in
        # the submissions queue.
        payload.approval_status = MCPApprovalStatus.active
        payload.submitted_by = None
        payload.submitted_at = None
        payload.mcp_info = (  # rebind-ok: stamp before save
            stamp_admin_oauth_url_trust(payload.mcp_info, payload=payload)
            if user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN
            else strip_admin_oauth_url_trust(payload.mcp_info)
        )

        # The database write is the commit point: if it fails nothing was
        # persisted and the request is a genuine failure.
        try:
            new_mcp_server: Final = await create_mcp_server_if_identifier_free(
                prisma_client,
                payload,
                touched_by=role_author(user_api_key_dict) or user_api_key_dict.user_id or LITELLM_PROXY_ADMIN_NAME,
                audit=audit_mcp_server("created", user_api_key_dict, litellm_changed_by, accounts),
                accounts=accounts,
            )
        except AccountsRefused:
            raise
        except Exception as e:
            verbose_proxy_logger.exception("Error creating mcp server: %s", e)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={"error": f"Error creating mcp server: {e}"},
            )
        if isinstance(new_mcp_server, McpServerWriteFailure):
            raise_mcp_write_failure(new_mcp_server)

        warn_if_id_jag_server_outruns_sso(new_mcp_server.server_id, new_mcp_server.auth_type)

        # Registry refresh is best-effort: the row is already committed, so a
        # failure here (e.g. an unrelated malformed row in the table) must not
        # surface as a 500 and orphan the created server, which would push the
        # caller to retry and create duplicates.
        try:
            await global_mcp_server_manager.add_server(new_mcp_server)
            await global_mcp_server_manager.reload_servers_from_database()
        except Exception as e:
            verbose_proxy_logger.exception(
                "MCP server %s created but in-memory registry refresh failed: %s", new_mcp_server.server_id, e
            )

        created: Final = _answer_after_write(new_mcp_server, user_api_key_dict)
        if accounts is None:
            return created
        (shown,) = await show_accounts(
            prisma_client, user_api_key_dict, (created,), global_mcp_server_manager.config_mcp_servers
        )
        return shown

    @router.post(
        "/server/import",
        description="Bulk-import MCP connectors from Anthropic mcpServers or mcp_servers JSON",
        dependencies=(Depends(user_api_key_auth),),
        response_model=MCPConnectorImportResponse,
        status_code=status.HTTP_200_OK,
    )
    @management_endpoint_wrapper
    @role_route(Permission.MCP_SERVER_CREATE)
    async def import_mcp_servers(
        payload: MCPConnectorImportRequest,
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),  # noqa: B008  # FastAPI dependency injection
    ):
        """
        Bulk-import MCP connectors. Accepts the Claude Desktop / Claude Code
        ``mcpServers`` mapping or the Anthropic Messages API ``mcp_servers``
        array, creates each entry as a LiteLLM MCP server, and returns
        per-entry results so partial imports are visible to the caller.
        """
        prisma_client: Final = get_prisma_client_or_throw("Database not connected. Connect a database to your proxy")

        if not may(user_api_key_dict, Permission.MCP_SERVER_CREATE):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={
                    "error": "User does not have permission to import mcp servers. You can only import mcp servers if you are a PROXY_ADMIN."
                },
            )

        entries: Final = (
            payload.mcp_servers.values() if isinstance(payload.mcp_servers, Mapping) else payload.mcp_servers
        )
        refuse_accounts(next((e.auth_profiles for e in entries if e.auth_profiles is not None), None))

        return await _import_connectors(
            prisma_client,
            convert_connector_entries(payload),
            _mcp_server_names(await get_all_mcp_servers(prisma_client)),
            user_api_key_dict,
        )

    def _mcp_server_names(servers: Iterable[LiteLLM_MCPServerTable | MCPServer]) -> frozenset[str]:
        return frozenset(name.lower() for server in servers for name in (server.alias, server.server_name) if name)

    async def _import_connectors(
        prisma_client: "PrismaClient",
        conversions: Sequence[ConvertedConnector | ConnectorConversionError | MCPConnectorImportSkipped],
        existing_names: Set[str],
        user_api_key_dict: UserAPIKeyAuth,
    ) -> MCPConnectorImportResponse:
        """Save each converted entry on its own, so one result never changes another."""

        def _classify(
            index: int, conversion: ConvertedConnector | ConnectorConversionError | MCPConnectorImportSkipped
        ) -> ConvertedConnector | ConnectorConversionError | MCPConnectorImportSkipped:
            if not isinstance(conversion, ConvertedConnector):
                return conversion
            alias: Final = conversion.request.alias or ""
            if alias.lower() in existing_names:
                return MCPConnectorImportSkipped(
                    name=conversion.name, reason=f"An MCP server named '{alias}' already exists."
                )
            earlier_aliases: Final = frozenset(
                (earlier.request.alias or "").lower()
                for earlier in conversions[:index]
                if isinstance(earlier, ConvertedConnector)
            )
            if alias.lower() in earlier_aliases:
                return MCPConnectorImportSkipped(
                    name=conversion.name, reason=f"Duplicate connector name '{alias}' in the import payload."
                )
            return conversion

        async def _create(
            conversion: ConvertedConnector,
        ) -> MCPConnectorImportResult | MCPConnectorImportFailure | MCPConnectorImportSkipped:
            try:
                validate_and_normalize_mcp_server_payload(conversion.request)
            except HTTPException as e:
                error_text: Final = (
                    str(e.detail.get("error", e.detail)) if isinstance(e.detail, dict) else str(e.detail)
                )
                return MCPConnectorImportFailure(name=conversion.name, error=error_text)
            try:
                created: Final = await create_mcp_server_if_identifier_free(
                    prisma_client,
                    conversion.request,
                    touched_by=role_author(user_api_key_dict) or user_api_key_dict.user_id or LITELLM_PROXY_ADMIN_NAME,
                    audit=audit_mcp_server("created", user_api_key_dict),
                )
            except Exception as e:  # noqa: BLE001  # any create failure must become a per-entry error, not a 500
                verbose_proxy_logger.exception("Error importing mcp server %s: %s", conversion.name, e)
                return MCPConnectorImportFailure(name=conversion.name, error=str(e))
            if isinstance(created, McpInvalidIdentityBinding):
                return MCPConnectorImportFailure(name=conversion.name, error=created.detail)
            if isinstance(created, McpIdentifierConflict):
                return MCPConnectorImportSkipped(name=conversion.name, reason=mcp_identifier_conflict_message(created))
            try:
                await global_mcp_server_manager.add_server(created)
            except Exception as e:  # noqa: BLE001  # the row is committed; the reload after the loop retries registration
                verbose_proxy_logger.exception(
                    "Imported mcp server %s committed but in-memory registration failed: %s", conversion.name, e
                )
            return MCPConnectorImportResult(
                name=conversion.name, server_id=created.server_id, alias=created.alias or ""
            )

        classified: Final = tuple(_classify(index, conversion) for index, conversion in enumerate(conversions))
        creating: Final = (entry.request for entry in classified if isinstance(entry, ConvertedConnector))
        await check_role_adds(prisma_client, creating, user_api_key_dict)
        outcomes: Final = tuple(
            [await _create(entry) if isinstance(entry, ConvertedConnector) else entry for entry in classified]
        )

        imported: Final = tuple(entry for entry in outcomes if isinstance(entry, MCPConnectorImportResult))
        if imported:
            try:
                await global_mcp_server_manager.reload_servers_from_database()
            except Exception as e:  # noqa: BLE001  # rows are committed; a refresh failure must not surface as a 500
                verbose_proxy_logger.exception("MCP connector import committed but registry refresh failed: %s", e)

        return MCPConnectorImportResponse(
            imported=imported,
            skipped=tuple(entry for entry in outcomes if isinstance(entry, MCPConnectorImportSkipped)),
            errors=tuple(
                MCPConnectorImportFailure(name=entry.name, error=entry.error)
                if isinstance(entry, ConnectorConversionError)
                else entry
                for entry in outcomes
                if isinstance(entry, (ConnectorConversionError, MCPConnectorImportFailure))
            ),
        )

    @router.post(
        "/server/install",
        description="Add servers from the MCP catalog by name",
        dependencies=(Depends(user_api_key_auth),),
        response_model=MCPConnectorImportResponse,
        status_code=status.HTTP_200_OK,
    )
    @management_endpoint_wrapper
    async def install_mcp_servers(
        payload: MCPCatalogInstallRequest,
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),  # noqa: B008  # FastAPI dependency injection
    ) -> MCPConnectorImportResponse:
        """
        Add hosted servers from the MCP catalog. Takes catalog names, never URLs,
        and returns one result per name. A server that already exists is skipped
        unchanged. Only admins, and keys or teams that may use every MCP server, can
        use the new ones unless ``access_groups`` or ``allow_all_keys`` says otherwise.
        """
        if LitellmUserRoles.PROXY_ADMIN != user_api_key_dict.user_role:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={"error": "Only a PROXY_ADMIN can add MCP servers from the catalog."},
            )
        prisma_client: Final = get_prisma_client_or_throw("Database not connected. Connect a database to your proxy")

        stored: Final = await get_all_mcp_servers(prisma_client)
        configured: Final = tuple(global_mcp_server_manager.config_mcp_servers.values())
        live: Final = tuple(
            server for server in stored if server.approval_status in (None, "approved", MCPApprovalStatus.active)
        )
        return await _import_connectors(
            prisma_client,
            convert_catalog_entries(
                payload,
                load_mcp_catalog()["servers"],
                {
                    mcp_url_key(server.url): server.alias or server.server_name or server.server_id
                    for server in (*live, *configured)
                },
                _mcp_server_names(stored) - _mcp_server_names((*live, *configured)),
            ),
            _mcp_server_names((*stored, *configured)),
            user_api_key_dict,
        )

    @router.post(
        "/server/oauth/session",
        openapi_extra=route_category(RouteCategory.AUTH),
        description="Temporarily cache an MCP server in memory without writing to the database",
        dependencies=[Depends(user_api_key_auth)],
        status_code=status.HTTP_200_OK,
    )
    @management_endpoint_wrapper
    async def add_session_mcp_server(
        payload: NewMCPServerRequest,
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
        litellm_changed_by: str | None = Header(
            None,
            description="The litellm-changed-by header enables tracking of actions performed by authorized users on behalf of other users, providing an audit trail for accountability",
        ),
    ):
        """
        Cache MCP server info in memory for a short duration (~5 minutes).

        This endpoint does not write to the database. If the same server_id is provided
        again while the cache entry is active, it will refresh the cached data + TTL.
        """

        # Validate and normalize payload fields (alias/server name rules)
        validate_and_normalize_mcp_server_payload(payload)
        stamp_omitted_oauth2_flow(payload)

        # Restrict to proxy admins similar to the persistent create endpoint
        if LitellmUserRoles.PROXY_ADMIN != user_api_key_dict.user_role:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={
                    "error": "User does not have permission to create temporary mcp servers. You can only create temporary mcp servers if you are a PROXY_ADMIN."
                },
            )

        refuse_accounts(payload.auth_profiles)

        created_by: Final = user_api_key_dict.user_id or LITELLM_PROXY_ADMIN_NAME
        payload_with_credentials: Final = inherit_credentials_from_existing_server(payload)
        temp_record: Final = _build_temporary_mcp_server_record(
            payload_with_credentials,
            created_by,
            await _resolve_session_server_id(payload_with_credentials),
        )

        try:
            temporary_server: Final = await global_mcp_server_manager.build_mcp_server_from_table(
                temp_record,
                credentials_are_encrypted=False,
            )
            _cache_temporary_mcp_server(
                temporary_server,
                ttl_seconds=TEMPORARY_MCP_SERVER_TTL_SECONDS,
            )
            await _persist_draft_mcp_server(
                payload_with_credentials,
                temp_record.server_id,
                created_by,
            )
            await _cache_temporary_mcp_server_in_redis(
                temporary_server,
                ttl_seconds=TEMPORARY_MCP_SERVER_TTL_SECONDS,
            )
        except Exception as e:
            verbose_proxy_logger.exception("Error caching temporary mcp server: %s", e)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={"error": f"Error caching temporary mcp server: {e}"},
            )

        return _redact_mcp_credentials(temp_record)

    _PATH_PARAM_VALUE: Final = TypeAdapter(object)

    @public_catalog_operation
    async def _mcp_oauth_user_api_key_auth(request: Request) -> UserAPIKeyAuth:
        """
        Auth dependency for MCP OAuth browser-navigation endpoints (/authorize, /token).

        Tries the Authorization header first. Falls back to decoding the UI
        'token' session cookie (set by SSO login) to extract the API key, which
        allows browser-based OAuth redirects to work without an explicit
        Authorization header.
        """
        import jwt as _jwt

        from litellm.proxy.auth.auth_utils import enforce_request_key_ip_allowlist
        from litellm.proxy.proxy_server import master_key

        auth_header: Final = request.headers.get("Authorization", "")
        api_key = auth_header  # _get_bearer_token will strip "Bearer " prefix

        if not api_key:
            token_cookie: Final = request.cookies.get("token")
            if token_cookie and master_key:
                try:
                    decoded: Final = _jwt.decode(
                        token_cookie,
                        master_key,
                        algorithms=["HS256"],
                        # UI session cookies may omit exp; don't require it.
                        options={"verify_exp": False, "verify_aud": False},
                    )
                    session_claims: Final = _session_cookie_claims(decoded)
                    if session_claims.get("login_method") in ("sso", "username_password"):
                        cookie_key: Final = session_claims.get("key", "")
                        if cookie_key:
                            api_key = f"Bearer {cookie_key}"
                except _jwt.InvalidTokenError:
                    pass

        # For delegate_auth_to_upstream servers the entire PKCE handshake
        # (both /authorize browser redirect and /token authorization_code
        # exchange) must work without a LiteLLM session.  /authorize is opened
        # in a VS Code webview that may have no cookie; /token is a programmatic
        # POST from VS Code. PKCE security (code_verifier) guarantees the
        # authorization_code exchange cannot be replayed, so anonymous access
        # is safe for that grant only.
        #
        # Importantly, NOT safe for refresh_token grants: ``mcp_token`` will
        # forward the request to the upstream issuer with LiteLLM's stored
        # ``client_secret`` attached, so any caller holding a refresh token
        # issued to this client could mint fresh upstream access tokens through
        # us. Require normal LiteLLM auth for those.
        if not api_key:
            from litellm.proxy.auth.auth_utils import (  # noqa: PLC0415
                get_request_route,
            )
            from litellm.proxy.mcp_server.mcp_server_manager import (  # noqa: PLC0415
                global_mcp_server_manager,
            )

            raw_server_id: Final = _PATH_PARAM_VALUE.validate_python(request.path_params.get("server_id", ""))
            server_id: Final = raw_server_id if isinstance(raw_server_id, str) else ""
            if server_id:
                _s = await global_mcp_server_manager.catalog.resolve(server_id)
                if (
                    _s
                    and getattr(_s, "auth_type", None) == MCPAuth.oauth2
                    and getattr(_s, "delegate_auth_to_upstream", False) is True
                    # M2M servers fetch tokens with stored credentials; never
                    # expose their /authorize or /token endpoints anonymously.
                    and not _s.has_client_credentials
                ):
                    # For /token, require PKCE authorization_code; refresh_token
                    # grants must NOT bypass auth (see comment above).
                    path_lower: Final = get_request_route(request).rstrip("/").lower()
                    if path_lower.endswith("/token"):
                        body_data: Final = await read_request_body(request=request)
                        grant_type: Final = (body_data or {}).get("grant_type", "")
                        if grant_type != "authorization_code":
                            # Fall through to normal LiteLLM auth (will 401 if
                            # no key supplied).
                            pass
                        else:
                            return MCPUnsignedCaller()
                    else:
                        # /authorize and other PKCE-flow GETs are safe to
                        # bypass: PKCE binds the upstream issuer's ``code``
                        # to the original ``code_challenge`` so no anonymous
                        # token can be minted via the redirect alone.
                        return MCPUnsignedCaller()

        request_data = await read_request_body(  # rebind-ok: pre-existing rebinding on a rename-only line
            request=request
        )
        request_data = populate_request_with_path_params(request_data=request_data, request=request)

        authenticated: Final = await user_api_key_auth_builder(
            request=request,
            api_key=api_key,
            azure_api_key_header="",
            anthropic_api_key_header=None,
            google_ai_studio_api_key_header=None,
            azure_apim_header=None,
            request_data=request_data,
        )
        enforce_request_key_ip_allowlist(authenticated.allowed_ips, request)
        return authenticated

    async def _get_cached_temporary_mcp_server_or_404(
        server_id: str,
        user_api_key_dict: UserAPIKeyAuth,
        request: Request | None = None,
    ) -> MCPServer:
        from litellm.proxy.auth.ip_address_utils import IPAddressUtils

        client_ip: Final = IPAddressUtils.get_mcp_client_ip(request) if request is not None else None
        catalog: Final[TargetCatalog] = MCPServerTargetCatalog(
            manager=global_mcp_server_manager,
            temp_lookup=get_cached_temporary_mcp_server,
            id_client_ip=None,
            name_client_ip=client_ip,
            match_name=True,
        )
        authorized: Final = await catalog.resolve(
            server_id,
            user_api_key_dict,
            is_admin_view=user_api_key_has_admin_view(user_api_key_dict),
            not_found_detail={"error": f"MCP server {server_id} not found"},
            forbidden_detail={"error": f"Access denied to MCP server {server_id}"},
            non_admin_missing="not_found",
        )
        assert authorized.runtime is not None
        return authorized.runtime

    @asynccontextmanager
    async def _oauth_server_operation(
        server_id: str,
        user_api_key_dict: UserAPIKeyAuth,
        request: Request | None = None,
    ) -> AsyncGenerator[MCPServer]:
        if await get_cached_temporary_mcp_server(server_id) is not None:
            yield await _get_cached_temporary_mcp_server_or_404(server_id, user_api_key_dict, request)
            return
        async with global_mcp_server_manager.catalog.operation():
            yield await _get_cached_temporary_mcp_server_or_404(server_id, user_api_key_dict, request)

    async def _authorize_client(
        request: Request,
        mcp_server: MCPServer,
        client_id: str | None,
        redirect_uri: str,
        code_challenge: str | None,
        code_challenge_method: str | None,
    ) -> tuple[str, EphemeralDcrClient | None]:
        raise_if_not_oauth2(mcp_server)
        stored_or_supplied_client_id: Final = mcp_server.client_id or client_id or ""
        ephemeral_dcr_client: Final = (
            await resolve_ephemeral_dcr_client(
                request=request,
                mcp_server=mcp_server,
                code_challenge=code_challenge,
                code_challenge_method=code_challenge_method,
                redirect_uri=redirect_uri,
            )
            if not stored_or_supplied_client_id
            else None
        )
        resolved_client_id: Final = stored_or_supplied_client_id or (
            ephemeral_dcr_client.client_id if ephemeral_dcr_client else ""
        )
        if not resolved_client_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error": "missing_client_id",
                    "message": (
                        "No client_id available for this MCP server. "
                        "Either configure the server with a client_id or supply one in the request."
                    ),
                },
            )
        return resolved_client_id, ephemeral_dcr_client

    @router.get(
        "/server/oauth/{server_id}/authorize",
        openapi_extra=route_category(RouteCategory.AUTH),
        include_in_schema=False,
        dependencies=[Depends(_mcp_oauth_user_api_key_auth)],
    )
    async def mcp_authorize(
        request: Request,
        server_id: str,
        user_api_key_dict: UserAPIKeyAuth = Depends(_mcp_oauth_user_api_key_auth),
        client_id: str | None = None,
        redirect_uri: str = Query(...),
        state: str = "",
        code_challenge: str | None = None,
        code_challenge_method: str | None = None,
        response_type: str | None = None,
        scope: str | None = None,
    ):
        async with _oauth_server_operation(server_id, user_api_key_dict, request=request) as mcp_server:
            resolved_client_id, ephemeral_dcr_client = await _authorize_client(
                request, mcp_server, client_id, redirect_uri, code_challenge, code_challenge_method
            )
            return await authorize_with_server(
                request=request,
                mcp_server=mcp_server,
                client_id=resolved_client_id,
                redirect_uri=redirect_uri,
                state=state,
                code_challenge=code_challenge,
                code_challenge_method=code_challenge_method,
                response_type=response_type,
                scope=scope,
                ephemeral_dcr_client=ephemeral_dcr_client,
            )

    @router.post(
        "/server/oauth/{server_id}/authorize",
        openapi_extra=route_category(RouteCategory.AUTH),
        description=(
            "Start the calling user's OAuth sign-in for an MCP server and return the identity provider's "
            "authorization URL, for an app that holds the user's gateway credential and opens that URL in "
            "the user's browser itself. The browser needs no gateway session or cookie. The app must check "
            "that the state it gets back on its redirect URI belongs to the browser session that started the sign-in."
        ),
        dependencies=[Depends(user_api_key_auth)],
        response_model=MCPOAuthAuthorizationURL,
    )
    async def mcp_authorization_url(
        request: Request,
        server_id: str,
        payload: MCPOAuthAuthorizationURLRequest,
        user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    ) -> MCPOAuthAuthorizationURL:
        if not user_api_key_dict.user_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={"error": "A key that belongs to a user is required to start that user's OAuth sign-in"},
            )
        async with _oauth_server_operation(server_id, user_api_key_dict, request=request) as mcp_server:
            resolved_client_id, ephemeral_dcr_client = await _authorize_client(
                request, mcp_server, payload.client_id, payload.redirect_uri, payload.code_challenge, "S256"
            )
            started: Final = await upstream_authorization_url(
                request=request,
                mcp_server=mcp_server,
                client_id=resolved_client_id,
                redirect_uri=payload.redirect_uri,
                state=payload.state,
                code_challenge=payload.code_challenge,
                caller=user_api_key_dict,
                scope=payload.scope,
                ephemeral_dcr_client=ephemeral_dcr_client,
            )
            return MCPOAuthAuthorizationURL(authorization_url=started.url, callback_url=started.callback_url)

    @router.post(
        "/server/oauth/{server_id}/token",
        openapi_extra=route_category(RouteCategory.AUTH),
        include_in_schema=False,
        dependencies=[Depends(_mcp_oauth_user_api_key_auth)],
    )
    async def mcp_token(
        request: Request,
        server_id: str,
        user_api_key_dict: UserAPIKeyAuth = Depends(_mcp_oauth_user_api_key_auth),
        grant_type: str = Form(...),
        code: str | None = Form(None),
        redirect_uri: str | None = Form(None),
        client_id: str | None = Form(None),
        client_secret: str | None = Form(None),
        code_verifier: str | None = Form(None),
        refresh_token: str | None = Form(None),
        scope: str | None = Form(None),
    ):
        async with _oauth_server_operation(server_id, user_api_key_dict, request=request) as mcp_server:
            raise_if_not_oauth2(mcp_server)
            # Sealed passthrough codes exist only for the authorization_code grant. A refresh_token
            # grant must never open one: the minted client is unrecoverable after the single flow by
            # contract, so an expired browser-held token re-runs authorize instead.
            sealed_code: Final = (
                redeem_passthrough_authorization_code(code=code, mcp_server=mcp_server, code_verifier=code_verifier)
                if grant_type == "authorization_code"
                else None
            )
            resolved_code: Final = sealed_code.upstream_code if sealed_code else code
            # A sealed flow ran the gateway /callback as its upstream redirect (bridge short-circuit
            # or plain flow alike), so the exchange must present that binding, not the browser page.
            resolved_redirect_uri: Final = f"{get_request_base_url(request)}/callback" if sealed_code else redirect_uri
            caller_client_id: Final = sealed_code.client_id if sealed_code else client_id
            caller_client_secret: Final = sealed_code.client_secret if sealed_code else client_secret
            resolved_client_id: Final = (
                caller_client_id if sealed_code else (mcp_server.client_id or caller_client_id or "")
            )
            if not resolved_client_id:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={
                        "error": "missing_client_id",
                        "message": (
                            "No client_id available for this MCP server. "
                            "Either configure the server with a client_id or supply one in the request."
                        ),
                    },
                )
            return await exchange_token_with_server(
                request=request,
                mcp_server=mcp_server,
                grant_type=grant_type,
                code=resolved_code,
                redirect_uri=resolved_redirect_uri,
                client_id=resolved_client_id,
                client_secret=caller_client_secret,
                code_verifier=code_verifier,
                refresh_token=refresh_token,
                scope=scope,
                client_token_endpoint_auth_method=sealed_code.token_endpoint_auth_method if sealed_code else None,
                sealed_client=sealed_code is not None,
            )

    @router.post(
        "/server/oauth/{server_id}/register",
        openapi_extra=route_category(RouteCategory.AUTH),
        include_in_schema=False,
        dependencies=[Depends(user_api_key_auth)],
    )
    async def mcp_register(
        request: Request,
        server_id: str,
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    ):
        async with _oauth_server_operation(server_id, user_api_key_dict, request=request) as mcp_server:
            request_data: Final = await read_request_body(request=request)
            data: Final[Mapping[str, object]] = {**request_data}
            client_redirect_uris: Final = client_supplied_redirect_uris(data.get("redirect_uris"))
            client_application_type: Final = client_supplied_application_type(data.get("application_type"))

            return await register_client_with_server(
                request=request,
                mcp_server=mcp_server,
                client_name=data.get("client_name", ""),
                grant_types=data.get("grant_types", []),
                response_types=data.get("response_types", []),
                token_endpoint_auth_method=data.get("token_endpoint_auth_method", ""),
                fallback_client_id=server_id,
                replace_stale_client=_user_is_full_admin(user_api_key_dict),
                client_redirect_uris=client_redirect_uris,
                client_application_type=client_application_type,
            )

    def _identifiers_only_this_server_answers_to(server: LiteLLM_MCPServerTable) -> tuple[str, ...]:
        """Access groups may list a server by id, alias or name, and a name shared with another server stays."""
        manager: Final = global_mcp_server_manager
        others: Final = manager.with_artifacts_fallback(
            manager.with_lens_fallback(
                manager.config_mcp_servers
                | {key: other for key, other in manager.registry.items() if key != server.server_id}
            )
        )
        claimed: Final = frozenset(
            chain.from_iterable(
                (other.server_id, other.alias, other.server_name, other.name) for other in others.values()
            )
        )
        candidates: Final = (server.server_id, server.alias, server.server_name)
        return tuple(dict.fromkeys(name for name in candidates if name and name not in claimed))

    @router.delete(
        "/server/{server_id}",
        description="Allows deleting mcp serves in the db",
        dependencies=[Depends(user_api_key_auth)],
        response_class=JSONResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    @management_endpoint_wrapper
    @role_route(Permission.MCP_SERVER_DELETE)
    async def remove_mcp_server(
        server_id: str,
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
        litellm_changed_by: str | None = Header(
            None,
            description="The litellm-changed-by header enables tracking of actions performed by authorized users on behalf of other users, providing an audit trail for accountability",
        ),
    ):
        """
        Delete MCP Server from db and associated MCP related server entities.

        Parameters:
        - server_id: str - Required. The unique identifier of the mcp server to delete.
        ```
        curl -X "DELETE" --location 'http://localhost:4000/v1/mcp/server/server_id' \
        --header 'Authorization: Bearer your_api_key_here'
        ```
        """
        prisma_client: Final = get_prisma_client_or_throw(
            "Database not connected. Connect a database to your proxy - https://docs.litellm.ai/docs/simple_proxy#managing-auth---virtual-keys"
        )

        # Authz - restrict only admins to delete mcp servers
        if not may(user_api_key_dict, Permission.MCP_SERVER_DELETE):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={
                    "error": "Call not allowed to delete MCP server. User is not a proxy admin. route={}".format(
                        "DELETE /v1/mcp/server"
                    )
                },
            )

        from litellm.proxy.mcp_server.artifact_tools import ARTIFACTS_MCP_ID

        if server_id == ARTIFACTS_MCP_ID:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error": "The built-in artifacts MCP server cannot be deleted. Set general_settings.artifacts_enabled to false to disable it."
                },
            )

        touched_access_group_ids: tuple[str, ...] = ()  # rebind-ok: set on the delete transaction, read after commit

        async def drop_access_group_grants(tx: RawExecutor, deleted: LiteLLM_MCPServerTable) -> None:
            nonlocal touched_access_group_ids
            check_role_deletes(deleted, user_api_key_dict)  # pyright: ignore[reportArgumentType]  # the Prisma row
            touched_access_group_ids = await drop_mcp_server_from_access_groups(  # rebind-ok: see declaration
                tx, _identifiers_only_this_server_answers_to(deleted)
            )

        by_role: Final = user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN
        mcp_server_record_deleted: Final = await delete_mcp_server(
            prisma_client,
            server_id,
            drop_grants=drop_access_group_grants,  # pyright: ignore[reportArgumentType]  # untyped Prisma client behind the pin
            audit=audit_mcp_server("deleted", user_api_key_dict, litellm_changed_by),
            lock_first=by_role,
            judge_locked=partial(check_role_deletes_accounts, server_id, user_api_key_dict) if by_role else None,
        )
        await invalidate_access_group_caches(touched_access_group_ids)

        if mcp_server_record_deleted is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"error": f"MCP Server not found, passed server_id={server_id}"},
            )
        global_mcp_server_manager.remove_server(mcp_server_record_deleted)

        # Ensure registry is up to date by reloading from database
        await global_mcp_server_manager.reload_servers_from_database()

        # TODO: Delete from virtual keys

        # TODO: Delete from teams

        # Update from global mcp store

        return Response(status_code=status.HTTP_202_ACCEPTED)

    @router.post(
        "/server/{server_id}/user-credential",
        openapi_extra=route_category(RouteCategory.USER_CREDENTIALS),
        description="Store or update the calling user's API key for a BYOK MCP server",
        dependencies=[Depends(user_api_key_auth)],
        response_model=MCPUserCredentialResponse,
    )
    @management_endpoint_wrapper
    async def store_mcp_user_credential(
        server_id: str,
        payload: MCPUserCredentialRequest,
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    ):
        """Store a BYOK credential for the calling user."""
        prisma_client: Final = get_prisma_client_or_throw("Database not connected. Connect a database to your proxy")
        mcp_server: Final = await _authorize_and_fetch_mcp_server(prisma_client, user_api_key_dict, server_id)
        if not getattr(mcp_server, "is_byok", False):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"error": "This MCP server does not support BYOK credentials"},
            )
        user_id: Final = user_api_key_dict.user_id or ""
        if not user_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"error": "User ID not found in token"},
            )
        if payload.save:
            await store_user_credential(prisma_client, user_id, server_id, payload.credential)
            from litellm.proxy.mcp_server.server import (
                _invalidate_byok_cred_cache,
            )

            await _invalidate_byok_cred_cache(user_id, server_id)
            return MCPUserCredentialResponse(server_id=server_id, has_credential=True)
        # save=False: credential not persisted
        return MCPUserCredentialResponse(server_id=server_id, has_credential=False)

    @router.delete(
        "/server/{server_id}/user-credential",
        openapi_extra=route_category(RouteCategory.USER_CREDENTIALS),
        description=(
            "Delete the calling user's stored API key for a BYOK MCP server. "
            "A proxy admin may pass user_id to revoke another user's stored key."
        ),
        dependencies=[Depends(user_api_key_auth)],
        response_model=MCPUserCredentialResponse,
    )
    @management_endpoint_wrapper
    async def delete_mcp_user_credential(
        server_id: str,
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
        user_id: Annotated[str | None, Query(min_length=1)] = None,
    ):
        """Remove the target user's BYOK credential (the caller unless an admin names another user)."""
        prisma_client: Final = get_prisma_client_or_throw("Database not connected. Connect a database to your proxy")
        target_user_id: Final = _resolve_credential_target_user_id(user_api_key_dict, user_id)
        try:
            await delete_user_credential(prisma_client, target_user_id, server_id)
        except RecordNotFoundError:
            pass  # Already deleted or didn't exist
        from litellm.proxy.mcp_server.server import (
            _invalidate_byok_cred_cache,
        )

        await _invalidate_byok_cred_cache(target_user_id, server_id)
        return MCPUserCredentialResponse(server_id=server_id, has_credential=False)

    # ── OAuth2 user-credential endpoints ──────────────────────────────────────

    @router.post(
        "/server/{server_id}/oauth-user-credential",
        openapi_extra=route_category(RouteCategory.AUTH),
        description="Store the calling user's OAuth2 token for an OpenAPI MCP server",
        dependencies=[Depends(user_api_key_auth)],
        response_model=MCPOAuthUserCredentialStatus,
    )
    @management_endpoint_wrapper
    async def store_mcp_oauth_user_credential(
        server_id: str,
        payload: MCPOAuthUserCredentialRequest,
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    ):
        """Persist the OAuth2 access token obtained by the calling user."""
        prisma_client: Final = get_prisma_client_or_throw("Database not connected. Connect a database to your proxy")
        server: Final = await _authorize_and_fetch_mcp_server(
            prisma_client, user_api_key_dict, server_id, use_writer=True
        )
        binding: Final = server.oauth_identity_binding
        if binding is not None and binding.mode == "enforce":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={
                    "error": "oauth_identity_binding_enforced",
                    "error_description": (
                        "Direct credential storage is disabled for this server: its OAuth identity "
                        "binding is enforced and this endpoint cannot validate the token's principal. "
                        "Complete the OAuth flow through the gateway instead."
                    ),
                    "server_id": server_id,
                    "credential_stored": False,
                },
            )
        user_id: Final = user_api_key_dict.user_id or ""
        if not user_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"error": "User ID not found in token"},
            )
        await store_user_oauth_credential(
            prisma_client,
            user_id,
            server_id,
            payload.access_token,
            refresh_token=payload.refresh_token,
            expires_in=payload.expires_in,
            scopes=payload.scopes,
        )
        from litellm.proxy.mcp_server.mcp_server_manager import (  # noqa: PLC0415
            global_mcp_server_manager,
        )

        await global_mcp_server_manager.invalidate_user_oauth_token_cache(user_id, server_id)
        # Read back the persisted record so the response reflects the stored
        # expires_at rather than recomputing it here (which could diverge by
        # milliseconds or if the storage logic ever adds a grace period).
        stored: Final = await get_user_oauth_credential(prisma_client, user_id, server_id)
        expires_at: Final[str | None] = stored.get("expires_at") if stored else None
        return MCPOAuthUserCredentialStatus(
            server_id=server_id,
            has_credential=True,
            expires_at=expires_at,
            is_expired=False,
        )

    @router.delete(
        "/server/{server_id}/oauth-user-credential",
        openapi_extra=route_category(RouteCategory.AUTH),
        description=(
            "Revoke the calling user's stored OAuth2 token for an MCP server. "
            "A proxy admin may pass user_id to revoke another user's stored token."
        ),
        dependencies=[Depends(user_api_key_auth)],
        response_model=MCPOAuthUserCredentialStatus,
    )
    @management_endpoint_wrapper
    async def delete_mcp_oauth_user_credential(
        server_id: str,
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
        user_id: Annotated[str | None, Query(min_length=1)] = None,
    ):
        """Revoke the target user's OAuth2 credential (the caller unless an admin names another user)."""
        prisma_client: Final = get_prisma_client_or_throw("Database not connected. Connect a database to your proxy")
        target_user_id: Final = _resolve_credential_target_user_id(user_api_key_dict, user_id)
        # Only delete if the stored credential is actually an OAuth2 token.
        # This prevents accidentally deleting a BYOK credential if one exists
        # for the same (user_id, server_id) pair.
        cred_to_delete: Final = await get_user_oauth_credential(
            prisma_client, target_user_id, server_id, use_writer=True, include_invalidated=True
        )
        if cred_to_delete is not None:
            delete_result: Final = await delete_user_oauth_credential_if_grant_matches(
                prisma_client,
                target_user_id,
                server_id,
                grant_generation=cred_to_delete.get("grant_id") or cred_to_delete.get("connected_at"),
            )
            if delete_result == "changed":
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail={"error": "oauth_credential_changed"},
                )
            from litellm.proxy.mcp_server.mcp_server_manager import (  # noqa: PLC0415
                global_mcp_server_manager,
            )

            await global_mcp_server_manager.invalidate_user_oauth_token_cache(target_user_id, server_id)
        return MCPOAuthUserCredentialStatus(
            server_id=server_id,
            has_credential=False,
            is_expired=False,
        )

    @router.get(
        "/server/{server_id}/oauth-user-credential/status",
        openapi_extra={**route_category(RouteCategory.AUTH), "x-litellm-admin-mcp": True},
        description="Check whether the calling user has a stored OAuth2 credential for this MCP server",
        dependencies=[Depends(user_api_key_auth)],
        response_model=MCPOAuthUserCredentialStatus,
    )
    @management_endpoint_wrapper
    @public_catalog_operation
    async def get_mcp_oauth_user_credential_status(
        server_id: str,
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    ):
        """Return credential status (has_credential, expiry) without exposing the token."""
        prisma_client: Final = get_prisma_client_or_throw("Database not connected. Connect a database to your proxy")
        user_id: Final = user_api_key_dict.user_id or ""
        if not user_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"error": "User ID not found in token"},
            )
        cred: Final = await get_user_oauth_credential(prisma_client, user_id, server_id)
        server: Final = global_mcp_server_manager.get_registry().get(server_id)
        if cred is None or (server is not None and not await credential_satisfies_binding(user_id, server, cred)):
            return MCPOAuthUserCredentialStatus(server_id=server_id, has_credential=False, is_expired=False)
        expires_at: Final[str | None] = cred.get("expires_at")
        is_expired = False
        if expires_at:
            try:
                exp: Final = datetime.fromisoformat(expires_at)
                is_expired = exp < datetime.now(timezone.utc)
            except Exception:
                pass
        return MCPOAuthUserCredentialStatus(
            server_id=server_id,
            has_credential=True,
            expires_at=expires_at,
            is_expired=is_expired,
            connected_at=cred.get("connected_at"),
        )

    @router.get(
        "/user-credentials",
        openapi_extra={**route_category(RouteCategory.USER_CREDENTIALS), "x-litellm-admin-mcp": True},
        description="List all OAuth2 MCP credentials stored for the calling user",
        dependencies=[Depends(user_api_key_auth)],
        response_model=list[MCPUserCredentialListItem],
    )
    @management_endpoint_wrapper
    async def list_mcp_user_credentials(
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    ):
        """Return all servers the calling user has connected via OAuth2."""
        prisma_client: Final = get_prisma_client_or_throw("Database not connected. Connect a database to your proxy")
        user_id: Final = user_api_key_dict.user_id or ""
        if not user_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"error": "User ID not found in token"},
            )
        oauth_creds: Final = tuple(
            cred
            for cred in await list_user_oauth_credentials(prisma_client, user_id)
            if not _hides_builtin_artifacts(cred.get("server_id", ""), user_api_key_dict)
        )
        if not oauth_creds:
            return []
        # Fetch server metadata for display names — single batch query instead of N+1.
        server_ids: Final = [c["server_id"] for c in oauth_creds if "server_id" in c]
        servers: Final = {srv.server_id: srv for srv in await get_mcp_servers(prisma_client, server_ids)}
        allowed_server_ids: Final = (
            None
            if user_api_key_has_admin_view(user_api_key_dict)
            else frozenset[str]().union(
                *[
                    await global_mcp_server_manager.get_allowed_mcp_servers(context)
                    for context in await build_effective_auth_contexts(user_api_key_dict)
                ]
            )
        )

        async def lookup_metadata(server_id: str) -> LiteLLM_MCPServerTable | None:
            return servers.get(server_id)

        async def visible_metadata(server_id: str) -> LiteLLM_MCPServerTable | None:
            resolved: Final = await resolve_mcp_server(
                server_id,
                manager=global_mcp_server_manager,
                db_lookup=lookup_metadata,
            )
            visible: Final = resolved is not None and (
                allowed_server_ids is None or resolved.table.server_id in allowed_server_ids
            )
            return resolved.table if resolved is not None and visible else None

        items: Final[list[MCPUserCredentialListItem]] = []
        for cred in oauth_creds:
            if "server_id" not in cred:
                continue
            sid = cred["server_id"]
            srv = await visible_metadata(sid)
            expires_at: str | None = cred.get("expires_at")
            items.append(
                MCPUserCredentialListItem(
                    server_id=sid,
                    server_name=srv.server_name if srv is not None else None,
                    alias=srv.alias if srv is not None else None,
                    credential_type="oauth2",
                    has_credential=True,
                    expires_at=expires_at,  # always pass the raw timestamp; client computes expiry state
                    connected_at=cred.get("connected_at"),
                )
            )
        return items

    @router.get(
        "/server/{server_id}/user-credentials",
        description="List every user's stored BYOK or OAuth2 credential for an MCP server (admin only, no secrets)",
        dependencies=(Depends(user_api_key_auth),),
        response_model=list[MCPServerUserCredentialListItem],
    )
    @management_endpoint_wrapper
    async def list_mcp_server_user_credentials(
        server_id: str,
        user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    ) -> tuple[MCPServerUserCredentialListItem, ...]:
        if user_api_key_dict.user_role not in (
            LitellmUserRoles.PROXY_ADMIN,
            LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
        ):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={
                    "error": "Admin access required to view MCP server user credentials.",
                },
            )
        prisma_client: Final = get_prisma_client_or_throw("Database not connected. Connect a database to your proxy")
        return await list_server_user_credentials(prisma_client, server_id)

    # ── Per-user MCP env var endpoints ────────────────────────────────────────

    @catalog_operation(lambda: global_mcp_server_manager)
    async def _authorize_and_fetch_mcp_server(
        prisma_client: "PrismaClient",
        user_api_key_dict: UserAPIKeyAuth,
        server_id: str,
        *,
        use_writer: bool = False,
    ) -> LiteLLM_MCPServerTable:
        """Resolve the MCP server a caller may manage their own per-user state for.

        Looks the server up in the DB, then the in-memory registry, so a
        config-defined server (which never gets a DB row) resolves too. Admins
        may reach any server and get a 404 for an unknown id. A non-admin may
        only reach a server in their allowed set and otherwise gets 403 (never
        404, so server ids can't be enumerated), using the same allowed-server
        resolution the MCP gateway enforces on tool calls.
        """
        catalog: Final[TargetCatalog] = MCPServerTargetCatalog(
            manager=global_mcp_server_manager,
            db_lookup=lambda sid: get_mcp_server(prisma_client, sid, use_writer=use_writer),
        )
        forbidden_detail: Final = {
            "error": (
                f"User does not have permission to access mcp server with id {server_id}. "
                "You can only manage mcp servers that you have access to."
            )
        }
        authorized: Final = await catalog.resolve(
            server_id,
            user_api_key_dict,
            is_admin_view=user_api_key_has_admin_view(user_api_key_dict),
            not_found_detail={"error": f"MCP Server {server_id} not found"},
            forbidden_detail=forbidden_detail,
            non_admin_missing="forbidden",
        )
        if _hides_builtin_artifacts(authorized.table.server_id, user_api_key_dict):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=forbidden_detail)
        return authorized.table

    def _compute_user_env_var_status(
        *,
        server: LiteLLM_MCPServerTable,
        stored_values: dict[str, str],
    ) -> MCPUserEnvVarsStatus:
        """Build a status object for one server given the user's stored values.

        Stored credentials are write-only: the response reports only whether
        each value ``is_set`` and never echoes the decrypted secret back, so a
        leaked token can't be used to exfiltrate the raw upstream credential.
        """
        global_values, user_specs = parse_admin_env_vars(getattr(server, "env_vars", None))
        # An empty-valued global is not a usable fallback, so it must not mark a
        # referenced per-user var as covered, matching the empty-global filter in
        # _resolve_static_headers_with_env_vars. Otherwise this endpoint reports no
        # credential needed for a var every tool call still 412s on.
        global_values = {name: value for name, value in global_values.items() if value}

        # A var only blocks when it's referenced by static_headers and has no
        # admin global fallback, mirroring _resolve_static_headers_with_env_vars
        # (globals win the merge) so the status endpoint never asks the user for
        # credentials a tool call wouldn't actually require.
        static_headers = getattr(server, "static_headers", None) or {}
        if isinstance(static_headers, str):
            try:
                static_headers = json.loads(static_headers) or {}
            except (ValueError, TypeError):
                static_headers = {}
        referenced: Final = collect_env_var_references(strings=static_headers.values())
        user_var_names: Final = {spec["name"] for spec in user_specs}
        blocking: Final = {name for name in (referenced & user_var_names) if name not in global_values}

        required: Final[list[MCPUserEnvVarSpec]] = []
        missing_count = 0
        for spec in user_specs:
            name: str = spec["name"]
            if name not in blocking:
                continue
            value = stored_values.get(name)
            is_set = bool(value)
            if not is_set:
                missing_count += 1
            required.append(
                MCPUserEnvVarSpec.model_validate(
                    {
                        "name": name,
                        "description": spec.get("description"),
                        "is_set": is_set,
                    }
                )
            )

        return MCPUserEnvVarsStatus(
            server_id=server.server_id,
            server_name=getattr(server, "server_name", None),
            alias=getattr(server, "alias", None),
            required=required,
            missing_count=missing_count,
            setup_url=build_env_var_setup_url(server.server_id) if required else None,
        )

    @router.get(
        "/server/{server_id}/user-env-vars",
        openapi_extra=route_category(RouteCategory.USER_CREDENTIALS),
        description="Return the calling user's per-user MCP env var status for this server.",
        dependencies=[Depends(user_api_key_auth)],
        response_model=MCPUserEnvVarsStatus,
    )
    @management_endpoint_wrapper
    async def get_mcp_user_env_vars(
        server_id: str,
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    ) -> MCPUserEnvVarsStatus:
        prisma_client: Final = get_prisma_client_or_throw("Database not connected. Connect a database to your proxy")
        user_id: Final = user_api_key_dict.user_id or ""
        if not user_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"error": "User ID not found in token"},
            )
        server: Final = await _authorize_and_fetch_mcp_server(prisma_client, user_api_key_dict, server_id)
        stored: Final = await get_user_env_vars(prisma_client, user_id, server_id)
        return _compute_user_env_var_status(server=server, stored_values=stored)

    @router.post(
        "/server/{server_id}/user-env-vars",
        openapi_extra=route_category(RouteCategory.USER_CREDENTIALS),
        description=(
            "Store the calling user's per-user MCP env var values for this "
            "server. Submitted values are merged over any previously stored "
            "values, so you only send the fields you want to set or change; a "
            "variable omitted (or sent empty) keeps its stored value. Use "
            "DELETE to clear all stored values."
        ),
        dependencies=[Depends(user_api_key_auth)],
        response_model=MCPUserEnvVarsStatus,
    )
    @management_endpoint_wrapper
    async def store_mcp_user_env_vars(
        server_id: str,
        payload: MCPUserEnvVarsRequest,
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    ) -> MCPUserEnvVarsStatus:
        prisma_client: Final = get_prisma_client_or_throw("Database not connected. Connect a database to your proxy")
        user_id: Final = user_api_key_dict.user_id or ""
        if not user_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"error": "User ID not found in token"},
            )
        server: Final = await _authorize_and_fetch_mcp_server(prisma_client, user_api_key_dict, server_id)
        # Only known per-user var names declared by the admin are accepted —
        # never persist arbitrary keys the user invents. Submitted values are
        # merged over the existing set so a user updating one credential does
        # not have to re-enter the others (which are write-only and never shown
        # back); an omitted/empty field keeps its stored value.
        _, user_specs = parse_admin_env_vars(getattr(server, "env_vars", None))
        allowed_names: Final = {spec["name"] for spec in user_specs}
        updates: Final = {k: v for k, v in payload.values.items() if k in allowed_names and v != ""}
        merged: Final = await merge_user_env_vars(prisma_client, user_id, server_id, updates, allowed_names)
        from litellm.proxy.mcp_server.mcp_server_manager import (
            invalidate_user_env_vars_cache,
        )

        invalidate_user_env_vars_cache(user_id, server_id)
        return _compute_user_env_var_status(server=server, stored_values=merged)

    @router.delete(
        "/server/{server_id}/user-env-vars",
        openapi_extra=route_category(RouteCategory.USER_CREDENTIALS),
        description="Clear the calling user's per-user MCP env var values for this server.",
        dependencies=[Depends(user_api_key_auth)],
        response_model=MCPUserEnvVarsStatus,
    )
    @management_endpoint_wrapper
    async def clear_mcp_user_env_vars(
        server_id: str,
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    ) -> MCPUserEnvVarsStatus:
        prisma_client: Final = get_prisma_client_or_throw("Database not connected. Connect a database to your proxy")
        user_id: Final = user_api_key_dict.user_id or ""
        if not user_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"error": "User ID not found in token"},
            )
        server: Final = await _authorize_and_fetch_mcp_server(prisma_client, user_api_key_dict, server_id)
        await delete_user_env_vars(prisma_client, user_id, server_id)
        from litellm.proxy.mcp_server.mcp_server_manager import (
            invalidate_user_env_vars_cache,
        )

        invalidate_user_env_vars_cache(user_id, server_id)
        return _compute_user_env_var_status(server=server, stored_values={})

    @router.get(
        "/user-env-vars/status",
        openapi_extra=route_category(RouteCategory.USER_CREDENTIALS),
        description="Per-user MCP env var status across every server the user can access. "
        "Used by the dashboard to highlight servers with missing per-user vars.",
        dependencies=[Depends(user_api_key_auth)],
        response_model=list[MCPUserEnvVarsStatus],
    )
    @management_endpoint_wrapper
    async def list_mcp_user_env_var_status(
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    ) -> list[MCPUserEnvVarsStatus]:
        prisma_client: Final = get_prisma_client_or_throw("Database not connected. Connect a database to your proxy")
        user_id: Final = user_api_key_dict.user_id or ""
        if not user_id:
            return []
        accessible: Final = await _resolve_accessible_mcp_servers(user_api_key_dict)
        if not accessible:
            return []
        server_ids: Final = [s.server_id for s in accessible]
        stored_bulk: Final = await get_user_env_vars_bulk(prisma_client, user_id, server_ids)
        statuses: Final[list[MCPUserEnvVarsStatus]] = []
        for server in accessible:
            stored = stored_bulk.get(server.server_id, {})
            status_obj = _compute_user_env_var_status(server=server, stored_values=stored)
            if status_obj.required:
                statuses.append(status_obj)
        return statuses

    def _validate_mcp_protocol_update(
        payload: UpdateMCPServerRequest,
        fields_set: set[str],
        stored: LiteLLM_MCPServerTable | None,
        read_failed: bool,
    ) -> None:
        if not {"transport", "mcp_info"}.intersection(fields_set):
            return
        if read_failed:
            raise HTTPException(
                status_code=503, detail="Cannot validate MCP configuration while stored state is unavailable"
            )
        if stored is None:
            return
        effective_transport: Final = payload.transport if "transport" in fields_set else stored.transport
        effective_info: Final = payload.mcp_info if "mcp_info" in fields_set else stored.mcp_info
        try:
            validate_mcp_protocol_transport(
                TypeAdapter[MCPUpstreamProtocol](MCPUpstreamProtocol).validate_python(
                    (effective_info or {}).get("protocol_version", "auto")
                ),
                effective_transport,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _drop_echoed_issuer(payload: UpdateMCPServerRequest) -> str | None:
        """The edit form, and any client that reads a server and writes it back, sends the discovered issuer. A caller
        that asks to have what it sends kept means it.

        Returns that issuer, which the server's client was registered with. A server moving to another address keeps it,
        since the new address may advertise none."""
        registered: Final = global_mcp_server_manager.get_registry().get(payload.server_id)
        if registered is None or payload.preserve_explicit_oauth_settings:
            return None
        if not echoes_discovered_issuer(registered, payload.issuer):
            return None
        moved: Final = payload.url is not None and mcp_url_key(payload.url) != mcp_url_key(registered.url)
        if not moved:
            payload.model_fields_set.discard("issuer")
        return payload.issuer

    def _with_catalog_auth_method(payload: UpdateMCPServerRequest) -> UpdateMCPServerRequest:
        registered: Final = global_mcp_server_manager.get_registry().get(payload.server_id)
        if registered is None or not payload.credentials:
            return payload
        # The entry only speaks for its own address, authorization server and sign-in kind
        moved: Final = payload.url is not None and mcp_url_key(payload.url) != mcp_url_key(registered.url)
        issuer: Final = payload.issuer if "issuer" in payload.model_fields_set else None
        own_server: Final = issuer or payload.authorization_url or payload.token_url or payload.registration_url
        switched: Final = (payload.auth_type or registered.auth_type) != registered.auth_type
        if moved or own_server:
            return payload
        if switched or payload.oauth2_flow == "client_credentials" or payload.delegate_auth_to_upstream:
            return payload
        method: Final = auth_method_for_new_client(registered, payload.credentials)
        if method is None:
            return payload
        return payload.model_copy(update={"credentials": {**payload.credentials, "token_endpoint_auth_method": method}})

    @router.put(
        "/server",
        description="Allows deleting mcp serves in the db",
        dependencies=[Depends(user_api_key_auth)],
        response_model=LiteLLM_MCPServerTable,
        status_code=status.HTTP_202_ACCEPTED,
    )
    @management_endpoint_wrapper
    @role_route(
        Permission.MCP_SERVER_LIMITS_UPDATE,
        Permission.MCP_SERVER_METADATA_UPDATE,
        Permission.MCP_SERVER_CONNECTION_UPDATE,
    )
    async def edit_mcp_server(
        payload: UpdateMCPServerRequest,
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
        litellm_changed_by: str | None = Header(
            None,
            description="The litellm-changed-by header enables tracking of actions performed by authorized users on behalf of other users, providing an audit trail for accountability",
        ),
    ):
        """
        Updates the MCP Server in the db.

        Partial update: a field left out of the payload keeps its stored value, and a field sent as null is cleared.

        Parameters:
        - payload: UpdateMCPServerRequest - Required. The updated mcp server data.
        ```
        curl -X "PUT" --location 'http://localhost:4000/v1/mcp/server' \
        --header 'Authorization: Bearer your_api_key_here'
        ```
        """
        prisma_client: Final = get_prisma_client_or_throw(
            "Database not connected. Connect a database to your proxy - https://docs.litellm.ai/docs/simple_proxy#managing-auth---virtual-keys"
        )

        sent_fields: Final = frozenset(payload.fields_set())  # a role is judged on these, as sent
        discovered_issuer: Final = _drop_echoed_issuer(payload)
        payload_fields_set: Final = set(payload.fields_set())

        # Validate and normalize payload fields
        validate_and_normalize_mcp_server_payload(payload)

        # Authz - restrict only admins to delete mcp servers
        by_role: Final = await prepare_role_edit(
            prisma_client,
            payload,
            sent_fields,
            user_api_key_dict,
            lambda server: _info_read(server, user_api_key_dict),
        )
        if by_role is None and LitellmUserRoles.PROXY_ADMIN != user_api_key_dict.user_role:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={
                    "error": "Call not allowed to update MCP server. User is not a proxy admin. route={}".format(
                        "PUT /v1/mcp/server"
                    )
                },
            )
        if by_role is not None and not by_role.writes:
            return _answer_after_write(by_role.stored, user_api_key_dict)
        save: Final = payload if by_role is None else by_role.payload
        payload = _with_catalog_auth_method(save)  # rebind-ok: the rest of the save sees it

        from litellm.proxy.mcp_server.artifact_tools import ARTIFACTS_MCP_ID

        if payload.server_id == ARTIFACTS_MCP_ID:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error": "The built-in artifacts MCP server cannot be edited. Set general_settings.artifacts_enabled to false to disable it."
                },
            )

        # Snapshot stored configuration for protocol validation and mint-relevant changes below.
        # Protocol or transport edits require this read; other edits may continue on read failure
        # while skipping the best-effort stale-token purge.
        try:
            old_server_record = by_role.stored if by_role else await get_mcp_server(prisma_client, payload.server_id)
            old_server_record_read_failed = False
        except Exception as exc:  # noqa: BLE001 - advisory read; invalidation is best-effort end-to-end
            verbose_logger.warning(
                "MCP server %s: could not snapshot the pre-update record; skipping the stale-token check: %s",
                payload.server_id,
                exc,
            )
            old_server_record = None
            old_server_record_read_failed = True

        _validate_mcp_protocol_update(payload, payload_fields_set, old_server_record, old_server_record_read_failed)

        if payload.per_server_oauth_discovery and (old_server_record is not None or old_server_record_read_failed):
            relay_eligible: Final = old_server_record is not None and is_per_server_oauth_discovery_eligible(
                payload.auth_type if "auth_type" in payload_fields_set else old_server_record.auth_type,
                payload.oauth2_flow if "oauth2_flow" in payload_fields_set else old_server_record.oauth2_flow,
                (
                    payload.delegate_auth_to_upstream
                    if "delegate_auth_to_upstream" in payload_fields_set
                    else old_server_record.delegate_auth_to_upstream
                ),
            )
            if not relay_eligible:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={
                        "error": (
                            "per_server_oauth_discovery is only supported for auth_type oauth2 with oauth2_flow "
                            "authorization_code and without delegate_auth_to_upstream."
                        )
                    },
                )

        if (
            payload.dcr_bridge
            and payload.auth_type is None
            and (old_server_record is not None or old_server_record_read_failed)
        ):
            stored_auth_type: Final = old_server_record.auth_type if old_server_record else None
            stored_auth_type_name: Final = getattr(stored_auth_type, "value", stored_auth_type)
            if stored_auth_type not in (MCPAuth.true_passthrough, MCPAuth.oauth_delegate):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={
                        "error": (
                            "dcr_bridge is only supported for auth_type true_passthrough or "
                            f"oauth_delegate (stored auth_type: {stored_auth_type_name!r}). Include "
                            "the server's auth_type in the update payload or configure one of the "
                            "client-forwarded token modes first."
                        )
                    },
                )

        cred_url_keys_updated: Final = (
            "credentials" in payload_fields_set
            and isinstance(payload.credentials, Mapping)
            and bool({"token_exchange_endpoint", "id_jag_resource_token_endpoint"} & payload.credentials.keys())
        )
        url_fields_updated: Final = cred_url_keys_updated or any(
            f in payload_fields_set for f in ADMIN_CONFIGURED_OAUTH_URL_FIELDS
        )

        accounts: Final = AccountsWrite.asked(payload, user_api_key_dict)

        # try to update the mcp server
        mcp_server_record_updated: Final = await update_mcp_server(
            prisma_client,
            payload,
            touched_by=role_author(user_api_key_dict) or user_api_key_dict.user_id or LITELLM_PROXY_ADMIN_NAME,
            fields_set=payload_fields_set,
            stamp_oauth_urls=by_role is None and (url_fields_updated or "mcp_info" in payload_fields_set),
            expected_updated_at=by_role.stored.updated_at if by_role else None,
            check=by_role.check if by_role else None,
            audit=audit_mcp_server("updated", user_api_key_dict, litellm_changed_by, accounts),
            accounts=accounts,
            discovered_issuer=discovered_issuer,
        )

        if isinstance(mcp_server_record_updated, McpServerWriteFailure):
            raise_mcp_write_failure(mcp_server_record_updated)

        if mcp_server_record_updated is None and by_role is not None:
            raise changed_meanwhile()
        if mcp_server_record_updated is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"error": f"MCP Server not found, passed server_id={payload.server_id}"},
            )
        warn_if_id_jag_server_outruns_sso(mcp_server_record_updated.server_id, mcp_server_record_updated.auth_type)
        await global_mcp_server_manager.update_server(mcp_server_record_updated)

        # Ensure registry is up to date by reloading from database
        await global_mcp_server_manager.reload_servers_from_database()

        # If a field that determines which upstream OAuth token gets minted changed (url/audience, OAuth
        # mode/grant, authorization-server endpoints, or the OAuth client + scopes), every stored per-user
        # token was minted for the old configuration and is stale. Purge them (DB + cache) so the next
        # tool call re-authorizes instead of forwarding a token for a resource/AS/client that no longer
        # matches. Best-effort: a purge failure must not fail the update, whose primary job already
        # succeeded.
        if old_server_record is not None and mcp_oauth_token_identity(old_server_record) != mcp_oauth_token_identity(
            mcp_server_record_updated
        ):
            try:
                purged: Final = await purge_user_oauth_credentials_for_server(prisma_client, payload.server_id)
                if purged:
                    verbose_logger.info(
                        "MCP server %s: purged %d stale per-user OAuth token(s) after a mint-relevant config change",
                        payload.server_id,
                        purged,
                    )
            except Exception as exc:  # noqa: BLE001 - purge is best-effort; the server update already succeeded
                verbose_logger.warning(
                    "MCP server %s: failed to purge stale per-user OAuth tokens after config change: %s",
                    payload.server_id,
                    exc,
                )

        (shown,) = await show_accounts(
            prisma_client,
            user_api_key_dict,
            (_answer_after_write(mcp_server_record_updated, user_api_key_dict),),
            global_mcp_server_manager.config_mcp_servers,
        )
        return shown

    def _answer_after_write(record: LiteLLM_MCPServerTable, caller: UserAPIKeyAuth) -> LiteLLM_MCPServerTable:
        redacted: Final = _redact_mcp_credentials(record)
        return redacted if caller.user_role == LitellmUserRoles.PROXY_ADMIN else server_shown(redacted, held(caller))

    @router.post(
        "/make_public",
        description="Allows making MCP servers public for AI Hub",
        dependencies=[Depends(user_api_key_auth)],
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def make_mcp_servers_public(
        request: MakeMCPServersPublicRequest,
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    ):
        """
        Make MCP servers public for AI Hub
        """
        try:
            # Update the public model groups
            import litellm
            from litellm.proxy.mcp_server.mcp_server_manager import (
                global_mcp_server_manager,
            )
            from litellm.proxy.proxy_server import proxy_config

            # Load existing config
            config: Final = await proxy_config.get_config()
            # Check if user has admin permissions
            if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
                raise HTTPException(
                    status_code=403,
                    detail={
                        "error": f"Only proxy admins can update public mcp servers. Your role={user_api_key_dict.user_role}"
                    },
                )

            for server_id in request.mcp_server_ids:
                server = global_mcp_server_manager.get_mcp_server_by_id(server_id=server_id)
                if server is None:
                    raise HTTPException(
                        status_code=404,
                        detail=f"MCP Server with ID {server_id} not found",
                    )

            # Update config with new settings
            if "litellm_settings" not in config or config["litellm_settings"] is None:
                config["litellm_settings"] = {}

            config["litellm_settings"]["public_mcp_servers"] = request.mcp_server_ids

            # Save the updated config
            await proxy_config.save_config(new_config=config)
            litellm.public_mcp_servers = request.mcp_server_ids

            verbose_proxy_logger.debug(
                "Updated public mcp servers to: %s by user: %s", litellm.public_mcp_servers, user_api_key_dict.user_id
            )

            return {
                "message": "Successfully updated public mcp servers",
                "public_mcp_servers": litellm.public_mcp_servers,
                "updated_by": user_api_key_dict.user_id,
            }
        except HTTPException:
            raise
        except Exception as e:
            verbose_proxy_logger.exception("Error making agent public: %s", e)
            raise HTTPException(status_code=500, detail=str(e))

    # --- MCP Discovery ---

    def _server_deployment_mode(server: Mapping[str, object]) -> str:
        mode: Final = server.get("deployment_mode")
        if isinstance(mode, str) and mode:
            return mode
        if server.get("transport") == "stdio":
            return "self_hosted"
        url: Final = server.get("url")
        if isinstance(url, str) and urlparse(url).hostname in {"localhost", "127.0.0.1", "::1"}:
            return "self_hosted"
        return "remote"

    @router.get(
        "/discover",
        description="Returns a curated list of well-known MCP servers for discovery UI",
        dependencies=[Depends(user_api_key_auth)],
    )
    async def discover_mcp_servers(
        user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
        request: Request,
        query: str | None = Query(None, description="Search filter for server names and descriptions"),
        category: str | None = Query(None, description="Filter by category"),
        deployment_mode: Literal["remote", "self_hosted"] | None = Query(
            None,
            description="Filter by deployment mode ('remote' or 'self_hosted')",
        ),
    ):
        """
        Returns a curated list of well-known MCP servers that can be added to the proxy.

        Used by the UI to show a discovery grid when adding new MCP servers.
        """
        in_mode: Final = tuple(
            server
            for server in load_mcp_catalog()["servers"]
            if deployment_mode is None or _server_deployment_mode(server) == deployment_mode
        )
        search: Final = (query or "").casefold()

        def matches(server: CatalogPreset) -> bool:
            if category and server["category"] != category:
                return False
            return any(search in value.casefold() for value in (server["name"], server["title"], server["description"]))

        found: Final = [server for server in in_mode if matches(server)]
        return {
            "servers": [{**server, "one_click": one_click_refusal(server) is None} for server in found],
            "categories": sorted({server["category"] for server in in_mode}),
            **(
                {
                    "oauth_callback_url": f"{get_request_base_url(request)}/callback",
                    "proxy_base_url_configured": configured_proxy_base_url() is not None,
                }
                if user_api_key_has_admin_view(user_api_key_dict)
                else {}
            ),
        }

    # --- OpenAPI Registry ---

    _OPENAPI_REGISTRY_PATH: Final = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "openapi_registry.json",
    )

    _OPENAPI_REGISTRY_ADAPTER: Final = TypeAdapter(dict[str, object])

    @functools.lru_cache(maxsize=1)
    def _load_openapi_registry() -> dict[str, object]:
        with open(_OPENAPI_REGISTRY_PATH, "r") as f:
            data: Final = _OPENAPI_REGISTRY_ADAPTER.validate_python(json.load(f))
        return data

    @router.get(
        "/openapi-registry",
        description="Returns well-known OpenAPI APIs with OAuth 2.0 metadata for the OpenAPI MCP picker",
    )
    async def get_openapi_registry(
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    ):
        # Admin Viewer follows the read-parity rule.
        if not user_api_key_has_admin_view(user_api_key_dict):
            raise HTTPException(
                status_code=403,
                detail={
                    "error": f"Only proxy admins can access the OpenAPI registry. Your role={user_api_key_dict.user_role}"
                },
            )
        try:
            return _load_openapi_registry()
        except Exception as e:
            verbose_proxy_logger.warning("Failed to load OpenAPI registry from %s: %s", _OPENAPI_REGISTRY_PATH, e)
            return {"apis": []}

    # ---------------------------------------------------------------------------
    # MCP Toolset endpoints
    # ---------------------------------------------------------------------------

    from litellm.proxy.mcp_server.toolset_db import (
        create_mcp_toolset,
        delete_mcp_toolset,
        get_mcp_toolset,
        list_mcp_toolsets,
        update_mcp_toolset,
    )
    from litellm.types.mcp_server.mcp_toolset import (
        MCPToolset,
        NewMCPToolsetRequest,
        UpdateMCPToolsetRequest,
    )

    def _written_toolset_response(
        stored: MCPToolset, sent: NewMCPToolsetRequest | UpdateMCPToolsetRequest, caller: UserAPIKeyAuth
    ) -> MCPToolset | Mapping[str, object]:
        """A role may change toolsets without reading them, and then gets back only what it sent."""
        if user_api_key_has_admin_view(caller) or may(caller, Permission.MCP_TOOLSET_READ):
            return stored
        return {**sent.model_dump(exclude_unset=True), "toolset_id": stored.toolset_id}

    @router.post(
        "/toolset",
        description="Create a new MCP toolset (admin only)",
        status_code=status.HTTP_201_CREATED,
    )
    @management_endpoint_wrapper
    @role_route(Permission.MCP_TOOLSET_CREATE)
    async def add_mcp_toolset(
        payload: NewMCPToolsetRequest,
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
        litellm_changed_by: str | None = Header(None),
    ):
        """Create a named toolset — a curated selection of {server_id, tool_name} pairs."""
        prisma_client: Final = get_prisma_client_or_throw("Database not connected. Connect a database to your proxy")
        if not may(user_api_key_dict, Permission.MCP_TOOLSET_CREATE):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={"error": "Only proxy admins can create MCP toolsets."},
            )
        await check_role_toolset(prisma_client, user_api_key_dict, name=payload.toolset_name, tools=payload.tools)
        touched_by: Final = (
            get_audit_log_changed_by(
                litellm_changed_by=litellm_changed_by,
                user_api_key_dict=user_api_key_dict,
                litellm_proxy_admin_name=role_author(user_api_key_dict) or LITELLM_PROXY_ADMIN_NAME,
            )
            or LITELLM_PROXY_ADMIN_NAME
        )
        try:
            result: Final = await create_mcp_toolset(prisma_client, payload, touched_by)
        except UniqueViolationError:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={"error": f"A toolset named '{payload.toolset_name}' already exists."},
            )
        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )

        global_mcp_server_manager.invalidate_toolset_cache()
        audit_mcp_toolset_change("created", user_api_key_dict, after=result, changed_by=litellm_changed_by)
        return result

    @router.get(
        "/toolset",
        description="List MCP toolsets accessible to the calling key",
    )
    @management_endpoint_wrapper
    @role_route(Permission.MCP_TOOLSET_READ)
    async def fetch_mcp_toolsets(
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    ):
        """Return toolsets the calling key is allowed to access."""
        prisma_client: Final = get_prisma_client_or_throw("Database not connected. Connect a database to your proxy")
        if Permission.MCP_TOOLSET_READ in held(user_api_key_dict):
            return await list_mcp_toolsets(prisma_client)
        if user_api_key_has_admin_view(user_api_key_dict):
            op: Final = user_api_key_dict.object_permission
            if op is None or not op.mcp_toolsets:
                return await list_mcp_toolsets(prisma_client)
            return await list_mcp_toolsets(prisma_client, toolset_ids=op.mcp_toolsets)
        granted: Final = await granted_toolset_ids(user_api_key_dict)
        if not granted:
            return []
        return await list_mcp_toolsets(prisma_client, toolset_ids=sorted(granted))

    @router.get(
        "/toolset/{toolset_id}",
        description="Get a specific MCP toolset by ID",
    )
    @management_endpoint_wrapper
    @role_route(Permission.MCP_TOOLSET_READ)
    async def fetch_mcp_toolset(
        toolset_id: str,
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    ):
        prisma_client: Final = get_prisma_client_or_throw("Database not connected. Connect a database to your proxy")
        if (
            not user_api_key_has_admin_view(user_api_key_dict)
            and Permission.MCP_TOOLSET_READ not in held(user_api_key_dict)
            and toolset_id not in await granted_toolset_ids(user_api_key_dict)
        ):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={"error": "API key does not have access to this toolset."},
            )
        toolset: Final = await get_mcp_toolset(prisma_client, toolset_id)
        if toolset is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"error": f"Toolset '{toolset_id}' not found."},
            )
        return toolset

    @router.put(
        "/toolset",
        description="Update an existing MCP toolset (admin only)",
    )
    @management_endpoint_wrapper
    @role_route(Permission.MCP_TOOLSET_UPDATE)
    async def edit_mcp_toolset(
        payload: UpdateMCPToolsetRequest,
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
        litellm_changed_by: str | None = Header(None),
    ):
        """Partial update: a field left out keeps its stored value, and a field sent as null is cleared, except
        ``toolset_name`` and ``tools``, which a toolset always has; empty the tool selection with an explicit []."""
        prisma_client: Final = get_prisma_client_or_throw("Database not connected. Connect a database to your proxy")
        if not may(user_api_key_dict, Permission.MCP_TOOLSET_UPDATE):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={"error": "Only proxy admins can update MCP toolsets."},
            )
        check_stored: Final = await check_role_toolset(
            prisma_client,
            user_api_key_dict,
            name=payload.toolset_name,
            tools=payload.tools,
            toolset_id=payload.toolset_id,
        )
        touched_by: Final = (
            get_audit_log_changed_by(
                litellm_changed_by=litellm_changed_by,
                user_api_key_dict=user_api_key_dict,
                litellm_proxy_admin_name=role_author(user_api_key_dict) or LITELLM_PROXY_ADMIN_NAME,
            )
            or LITELLM_PROXY_ADMIN_NAME
        )
        replaced: MCPToolset | None = None  # rebind-ok: captured under the toolset write lock

        def remember_before(stored: MCPToolset) -> None:
            nonlocal replaced
            replaced = stored  # rebind-ok: see declaration

        try:
            result: Final = await update_mcp_toolset(
                prisma_client,
                payload,
                touched_by,
                snapshot_before=remember_before if is_audit_logging_enabled() else None,
                check_before=check_stored,
            )
        except UniqueViolationError:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={
                    "error": (
                        f"A toolset named '{payload.toolset_name}' already exists."
                        if payload.toolset_name
                        else "A toolset with that name already exists."
                    )
                },
            )
        if result is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"error": f"Toolset '{payload.toolset_id}' not found."},
            )
        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )

        global_mcp_server_manager.invalidate_toolset_cache(getattr(payload, "toolset_id", None))
        audit_mcp_toolset_change(
            "updated", user_api_key_dict, before=replaced, after=result, changed_by=litellm_changed_by
        )
        return _written_toolset_response(result, payload, user_api_key_dict)

    @router.delete(
        "/toolset/{toolset_id}",
        description="Delete an MCP toolset (admin only)",
        status_code=status.HTTP_202_ACCEPTED,
    )
    @management_endpoint_wrapper
    @role_route(Permission.MCP_TOOLSET_DELETE)
    async def remove_mcp_toolset(
        toolset_id: str,
        user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
        litellm_changed_by: str | None = Header(None),
    ):
        prisma_client: Final = get_prisma_client_or_throw("Database not connected. Connect a database to your proxy")
        if not may(user_api_key_dict, Permission.MCP_TOOLSET_DELETE):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={"error": "Only proxy admins can delete MCP toolsets."},
            )
        deleted: Final = await delete_mcp_toolset(prisma_client, toolset_id)
        if deleted is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"error": f"Toolset '{toolset_id}' not found."},
            )
        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )

        global_mcp_server_manager.invalidate_toolset_cache(toolset_id)
        audit_mcp_toolset_change("deleted", user_api_key_dict, before=deleted, changed_by=litellm_changed_by)
        return Response(status_code=status.HTTP_202_ACCEPTED)
