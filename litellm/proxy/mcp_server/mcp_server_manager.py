"""
MCP Client Manager

This class is responsible for managing MCP clients with support for both SSE and HTTP streamable transports.

This is a Proxy
"""

import asyncio
import copy
import datetime
import hashlib
import itertools
import json
import math
import os
import re
import time
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Container,
    Generator,
    Iterable,
    Mapping,
    MutableMapping,
    Sequence,
)
from contextlib import AbstractAsyncContextManager, ExitStack, asynccontextmanager, contextmanager, nullcontext
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from itertools import chain, groupby
from types import EllipsisType, MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol, TypeAlias, TypedDict, TypeVar, cast
from urllib.parse import ParseResult, urlparse

import anyio
import httpx
import httpx2
from fastapi import HTTPException
from httpx import HTTPStatusError
from mcp import ReadResourceResult, Resource
from mcp.shared.auth import OAuthMetadata
from mcp.types import CallToolRequestParams as MCPCallToolRequestParams
from mcp.types import (
    CallToolResult,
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
    ListToolsResult,
    PaginatedRequestParams,
    Prompt,
    ResourceTemplate,
)
from mcp.types import Tool as MCPTool
from pydantic import AnyUrl, BaseModel, ConfigDict, Field, JsonValue, SecretStr, StrictStr, TypeAdapter, ValidationError
from typing_extensions import ReadOnly, Self, assert_never

import litellm
from litellm._internal_context import with_service_target
from litellm._logging import verbose_logger
from litellm.constants import (
    MCP_CLIENT_TIMEOUT,
    MCP_HEALTH_CHECK_TIMEOUT,
    MCP_METADATA_TIMEOUT,
    MCP_TOOL_LISTING_TIMEOUT,
    MCP_UPSTREAM_SESSION_SHUTDOWN_TIMEOUT_SECONDS,
)
from litellm.exceptions import BlockedPiiEntityError, GuardrailRaisedException
from litellm.integrations.custom_guardrail import MCP_SERVER_GUARDRAILS_KEY
from litellm.litellm_core_utils.core_helpers import as_object_list, decoded_json_object
from litellm.litellm_core_utils.url_utils import SSRFError, async_get_configured_url, async_safe_get, validate_url
from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
from litellm.mcp_client.client import (
    SESSION_CLEANUP_TIMEOUT_MESSAGE,
    MCPClient,
    PersistentMCPSession,
    UpstreamSessionClosedError,
    strip_auth_scheme,
    to_basic_credentials,
)
from litellm.proxy._types import (
    LiteLLM_MCPServerTable,
    MCPAuthType,
    MCPEnvVar,
    MCPTransport,
    MCPTransportType,
    SpecialMCPServerNames,
    UserAPIKeyAuth,
    is_per_server_oauth_discovery_eligible,
)
from litellm.proxy.agent_endpoints.auth.managed_authorization import managed_agent_policy
from litellm.proxy.auth.ip_address_utils import IPAddressUtils
from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_value_helper
from litellm.proxy.common_utils.user_api_key_cache import get_management_object_ttl
from litellm.proxy.guardrails.latency_added import CallBeside
from litellm.proxy.management_endpoints.sso.id_jag_assertion_capture import (
    id_jag_assertion_capture_gap_at_startup,
)
from litellm.proxy.mcp_server.artifact_tools import (
    ARTIFACT_TOOL_NAMES,
    ARTIFACTS_MCP_ID,
    BuiltinArtifactsServer,
    builtin_artifact_tools_for_caller,
    configured_artifacts_server,
    dispatch_artifact_tool,
)
from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import (  # noqa: F401  # legacy module exports
    MCPRequestHandler,
    MCPServerAccess,
    _is_mcp_admitted_user_subject,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    is_mcp_admitted_user_subject,
    mcp_grant_user_id,
)
from litellm.proxy.mcp_server.auth_profile_selection import resolve_usable_server, takes_profiles, verify_profile_token
from litellm.proxy.mcp_server.auth_profiles import InvalidAuthProfiles, parse_auth_profiles, profile_credentials_error
from litellm.proxy.mcp_server.catalog import (
    _configuration_identity,
    _DiscoveryCache,
    _DiscoveryKey,
    prepare_tool_listing_headers,
)
from litellm.proxy.mcp_server.contracts import OperationContext
from litellm.proxy.mcp_server.elicitation_handler import (
    MCP_ELICITATION_AVAILABLE,
)
from litellm.proxy.mcp_server.exceptions import (
    MCPServerListError,
    MCPUpstreamAuthError,
)
from litellm.proxy.mcp_server.faults.list_outcomes import (
    ServerListFault,
    classify_list_exception,
    per_user_oauth_recovery_error,
    raise_classified_list_failure,
    retry_upstream_rate_limit,
    upstream_auth_challenge,
    upstream_insufficient_scope,
)
from litellm.proxy.mcp_server.interactions import bind_target
from litellm.proxy.mcp_server.legacy_callbacks import (
    get_client_meta_for_upstream,
    get_scope_response,
    has_active_mcp_request_context,
)
from litellm.proxy.mcp_server.lens import BuiltinLensServer, configured_lens_server
from litellm.proxy.mcp_server.listed_tools import ListedToolsCache
from litellm.proxy.mcp_server.mcp_debug import describe_upstream_http_failure, record_auth_resolution
from litellm.proxy.mcp_server.memory_tools import (
    MEMORY_ID,
    MEMORY_NAMES,
    BuiltinMemoryServer,
    configured_memory_server,
    dispatch_memory_tool,
    memory_tools_for_caller,
)
from litellm.proxy.mcp_server.oauth2_token_cache import (
    MCPPerUserTokenCache,
    mcp_per_user_token_cache,
)
from litellm.proxy.mcp_server.oauth_utils import (  # noqa: F401  # legacy module exports
    _redact_mcp_resource_url,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    admin_trusted_oauth_urls_from_info,
    canonicalize_url_identity,
    get_byok_www_authenticate,
    needs_cimd_discovery,
    redact_mcp_resource_url,
    strip_admin_oauth_url_trust,
    validate_discovered_oauth_endpoint,
)
from litellm.proxy.mcp_server.outbound_credentials import (
    Error,
    Ok,
    UpstreamCredentialProvider,
)
from litellm.proxy.mcp_server.outbound_credentials.adapter import (
    raise_public,
    raise_token_exchange_challenge,
    to_server_spec,
    to_subject,
)
from litellm.proxy.mcp_server.outbound_credentials.oauth_token_store import (
    ReactiveOAuthTokenStore,
)
from litellm.proxy.mcp_server.outbound_credentials.per_user_oauth_store import (
    LazyPerUserOAuthTokenStore,
)
from litellm.proxy.mcp_server.outbound_credentials.token_exchange_provider import (
    build_token_exchanger,
)
from litellm.proxy.mcp_server.outbound_credentials.types import (
    DEFAULT_CREDENTIAL_HEADER,
    ApiKeyConfig,
    AuthResolution,
    CredError,
    IdJagConfig,
    PassthroughConfig,
    TokenExchangeConfig,
)
from litellm.proxy.mcp_server.result_conversion import (
    WireCompat,
    complete_call_tool_result,
    handler_outcome,
    is_url_elicitation_required,
    to_gateway_tool,
)
from litellm.proxy.mcp_server.sampling_handler import (
    MCP_SAMPLING_AVAILABLE,
)
from litellm.proxy.mcp_server.stdio_gate import (
    MCP_STDIO_DISABLED_MESSAGE,
    is_mcp_stdio_blocked,
    warn_if_mcp_stdio_blocked,
)
from litellm.proxy.mcp_server.stored_auth_profiles import try_read_stored_auth_profiles, with_stored_auth_profiles
from litellm.proxy.mcp_server.tool_catalog_guard import (
    BlockedTool,
    CatalogAlert,
    apply_description_overrides,
    guardrails_skipped_on_openapi_tools,
    pin_tool_catalog,
    scan_tool_descriptions,
    unresolved_guardrails_reason,
)
from litellm.proxy.mcp_server.tool_catalog_guard import (
    record_mcp_guardrail_evaluations as _record_mcp_guardrail_evaluations,
)
from litellm.proxy.mcp_server.upstream import (
    STDIO_ENV_TEMPLATE_PATTERN,
    check_forwarded_token,
    format_byok_openapi_auth_header,
    passthrough_token_from_mcp_auth_header,
    prepare_upstream_client,
    resolve_upstream_auth,
    take_forwarded_authorization,
    to_server_spec_fail_closed,
    warn_if_claims_unenforced,
)
from litellm.proxy.mcp_server.utils import (
    MCP_SERVERS_TARGET,
    MCP_TOOL_PREFIX_SEPARATOR,
    TOOL_DISPLAY_NAME_PATTERN,
    MCPMissingUserEnvVarsError,
    add_server_prefix_to_name,
    build_env_var_setup_url,
    collect_env_var_references,
    compute_short_server_prefix,
    get_server_prefix,
    interpolate_headers,
    is_short_mcp_tool_prefix_enabled,
    is_tool_allowed_for_server,
    iter_known_server_prefixes,
    iter_known_tool_name_spellings,
    logging_safe_mcp_headers,
    lookup_mcp_server_auth_in_headers,
    match_known_server_prefix,
    match_known_tool_name,
    merge_mcp_headers,
    normalize_server_name,
    openapi_tool_name,
    parse_admin_env_vars,
    server_answers_to,
    strip_known_server_prefix,
    validate_mcp_server_name,
)
from litellm.proxy.middleware.per_request_root_path_middleware import (
    get_request_root_path,
)
from litellm.proxy.utils import PrismaClient, ProxyLogging
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.integrations.slack_alerting import AlertType
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.llms.custom_http import httpxSpecialProvider
from litellm.types.mcp import (
    DEFAULT_SUBJECT_TOKEN_TYPE,
    MCPAuth,
    MCPTokenEndpointAuthMethod,
    MCPUpstreamProtocol,
    without_header,
)
from litellm.types.mcp_server.auth_profile import MCPAuthProfile
from litellm.types.mcp_server.mcp_server_manager import (
    MAX_TOOLS_LIST_CACHE_TTL_SECONDS,
    BuiltinToolServer,
    MCPInfo,
    MCPOAuthMetadata,
    MCPServer,
    MCPServerEventsConfig,
    parse_pinned_tools,
    resolve_configured_oauth2_flow,
)
from litellm.types.mcp_server.mcp_toolset import MCPToolset, MCPToolsetConfig, MCPToolsetTool
from litellm.types.proxy.auth.user_api_key_auth import MCPUnsignedCaller
from litellm.types.utils import CallTypes

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.proxy.hooks.parallel_request_limiter_v3 import RequestRateLimiterStash
    from litellm.proxy.mcp_server.contracts import CatalogListRequest, CatalogListResult

try:
    from mcp.shared.tool_name_validation import (
        SEP_986_URL,
        validate_tool_name,  # pyright: ignore[reportAssignmentType]
    )
except ImportError:
    SEP_986_URL = "https://github.com/modelcontextprotocol/protocol/blob/main/proposals/0001-tool-name-validation.md"

    class _ToolNameValidationResult(LiteLLMBaseModel):
        is_valid: bool = True
        warnings: list = Field(default=[])

    def validate_tool_name(name: str) -> _ToolNameValidationResult:
        return _ToolNameValidationResult()


# Probe includes characters on both sides of the separator to mimic real prefixed tool names.
_separator_probe_tool_name: Final = f"litellm{MCP_TOOL_PREFIX_SEPARATOR}probe"
_separator_probe: Final = validate_tool_name(_separator_probe_tool_name)
if not _separator_probe.is_valid:
    verbose_logger.warning(
        "MCP tool prefix separator '%s' violates SEP-986. See %s",
        MCP_TOOL_PREFIX_SEPARATOR,
        SEP_986_URL,
    )

_AZURE_ENTRA_HOSTS: Final = {
    "login.microsoftonline.com",  # Global
    "login.microsoftonline.us",  # US Government
    "login.chinacloudapi.cn",  # China
}

# Short-lived in-memory cache for per-user MCP env var values, mirroring the
# BYOK credential cache. Keyed by (user_id, server_id); value is
# (values_dict, monotonic_timestamp). Keeps the tool-call and tool-listing
# paths off the DB on every request within the TTL window.
_user_env_vars_cache: Final[dict[tuple[str, str], tuple[dict[str, str], float]]] = {}
_USER_ENV_VARS_CACHE_TTL: Final = 60  # seconds
_USER_ENV_VARS_CACHE_MAX_SIZE: Final = 4096  # cap to prevent unbounded growth

_INITIALIZE_INSTRUCTIONS_PROBE_COOLDOWN_SECONDS: Final = 60.0
_TOOL_DEFINITION_REFRESH_TIMEOUT_SECONDS: Final = 5.0
_INITIALIZE_LISTING_FAULTS_OF_THE_UPSTREAM: Final = frozenset({"timeout", "unreachable", "upstream_error"})
_UNTYPED_VALUE: Final = TypeAdapter(object)
_GUARDRAIL_NAMES: Final[TypeAdapter[tuple[str, ...] | None]] = TypeAdapter(tuple[str, ...] | None)
_TOOLSET_PERMISSIONS: Final[TypeAdapter[dict[str, list[str]] | None]] = TypeAdapter(dict[str, list[str]] | None)


def _www_authenticate_header(headers: Mapping[str, str]) -> str | None:
    return headers.get("WWW-Authenticate") or headers.get("www-authenticate")


@dataclass(frozen=True, slots=True)
class ListedToolsCaller:
    """Request inputs that select which upstream catalog a caller was shown by tools/list."""

    user_api_key_auth: UserAPIKeyAuth | None = None
    mcp_auth_header: str | dict[str, str] | None = None
    raw_headers: Mapping[str, str] | None = None
    oauth2_headers: Mapping[str, str] | None = None


# Auth types whose upstream OAuth endpoints (protected-resource + authorization-server metadata) the
# gateway discovers from the upstream itself: interactive oauth2 and the two client-forwarded modes.
# OBO/M2M endpoint discovery is decided separately via _obo_needs_endpoint_discovery. Shared by the
# config-YAML and DB server loaders so the two paths cannot drift on which modes trigger discovery.
UPSTREAM_OAUTH_DISCOVERY_AUTH_TYPES: Final[tuple[MCPAuth, ...]] = (
    MCPAuth.oauth2,
    MCPAuth.true_passthrough,
    MCPAuth.oauth_delegate,
)

_UPSTREAM_OAUTH_DISCOVERY_AUTH_TYPES: Final = UPSTREAM_OAUTH_DISCOVERY_AUTH_TYPES


_MCP_OAUTH_DISCOVERY_ON_STARTUP_ENV: Final = "LITELLM_MCP_OAUTH_DISCOVERY_ON_STARTUP"
_TRUE_ENV_VALUES: Final = frozenset(("1", "true", "yes", "on"))
_OAUTH_DISCOVERY_RETRY_DELAYS_SECONDS: Final = (0.05, 0.15)
_OAUTH_DISCOVERY_RETRY_BASE_SECONDS: Final = 30.0
_OAUTH_DISCOVERY_RETRY_MAX_SECONDS: Final = 900.0
_OAUTH_TEMPORARY_DISCOVERY_TTL_SECONDS: Final = 300.0


def _oauth_discovery_now() -> float:
    return time.monotonic()


def _oauth_discovery_retry_delay(consecutive_failures: int) -> float:
    backoff_multiplier: Final[int] = 1 << max(consecutive_failures - 1, 0)
    return min(
        _OAUTH_DISCOVERY_RETRY_BASE_SECONDS * backoff_multiplier,
        _OAUTH_DISCOVERY_RETRY_MAX_SECONDS,
    )


def _mcp_oauth_discovery_on_startup_enabled() -> bool:
    """Return whether remote MCP OAuth metadata is discovered during registration.

    Discovery is deferred until the first admitted request unless explicitly
    enabled with ``1``, ``true``, ``yes``, or ``on``.
    """
    value: Final = os.getenv(_MCP_OAUTH_DISCOVERY_ON_STARTUP_ENV)
    return value is not None and value.strip().lower() in _TRUE_ENV_VALUES


def _requires_oauth_discovery(
    server_url: str | None,
    use_issuer_anchor: bool,
    server: MCPServer,
) -> bool:
    return _has_oauth_discovery_source(server_url, use_issuer_anchor) and oauth_endpoints_unresolved(server)


_StringList: TypeAlias = list[str]
_StringMap: TypeAlias = dict[str, str]
_ToolParamMap: TypeAlias = dict[str, list[str]]
_EnvVarList: TypeAlias = list[dict[str, object]]
_InMemoryCacheDict: TypeAlias = dict[str, object]
_ToolArguments: TypeAlias = dict[str, object]
_UpstreamSessionKey: TypeAlias = tuple[
    str,
    str,
    str,
    tuple[MCPTransport, MCPUpstreamProtocol, float, bool, bool, bool, bool],
]


@dataclass(frozen=True, slots=True)
class ResourceListingFailed:
    server_name: str
    error: Exception


@dataclass(frozen=True, slots=True)
class _OAuthDiscoveryResolved:
    server: MCPServer


@dataclass(frozen=True, slots=True)
class _OAuthDiscoveryFailed:
    server_id: str
    timed_out: bool


@dataclass(frozen=True, slots=True)
class _OAuthDiscoveryStale:
    server_id: str


_OAuthDiscoveryOutcome: TypeAlias = _OAuthDiscoveryResolved | _OAuthDiscoveryFailed | _OAuthDiscoveryStale


@dataclass(frozen=True, slots=True)
class _OAuthDiscoverySlot:
    server_id: str
    generation: int
    task: asyncio.Task[_OAuthDiscoveryOutcome] | None = None
    consecutive_failures: int = 0
    retry_not_before: float = 0.0


class MCPServerConfig(TypedDict, total=False):
    """Shape of a single ``mcp_servers`` entry in config.yaml, as consumed by
    :meth:`MCPServerManager.load_servers_from_config`. Every key is optional: YAML supplies
    whatever the admin wrote, and each read applies its own default."""

    server_id: ReadOnly[str]
    auth_profiles: ReadOnly[Sequence[Mapping[str, JsonValue]]]
    protocol_version: ReadOnly[MCPUpstreamProtocol]
    alias: str
    description: str
    mcp_info: MCPInfo
    url: str
    spec_path: str
    transport: MCPTransportType
    auth_type: MCPAuthType
    authentication_token: str
    auth_value: str
    instructions: str
    command: str
    args: _StringList
    env: _StringMap
    client_id: str
    client_secret: str
    oauth2_flow: str
    issuer: str
    authorization_url: str
    token_url: str
    registration_url: str
    token_endpoint_auth_method: MCPTokenEndpointAuthMethod
    scopes: str | Sequence[str]
    dcr_bridge: object
    upstream_resource_metadata_url: ReadOnly[str]
    use_litellm_resource_url: ReadOnly[bool]
    resource_metadata_cache_ttl_seconds: ReadOnly[int]
    accepted_audiences: ReadOnly[_StringList]
    accepted_scopes: ReadOnly[_StringList]
    required_scopes: ReadOnly[_StringList]
    scopes_jwt_field: ReadOnly[object]
    per_server_oauth_discovery: ReadOnly[object]
    extra_headers: _StringList
    allowed_tools: _StringList
    disallowed_tools: _StringList
    tool_name_to_display_name: ReadOnly[_StringMap]
    tool_name_to_description: ReadOnly[_StringMap]
    allowed_params: _ToolParamMap
    guardrails: ReadOnly[_StringList]
    access_groups: _StringList
    static_headers: _StringMap
    env_vars: _EnvVarList
    allow_all_keys: bool
    available_on_public_internet: bool
    delegate_auth_to_upstream: bool
    oauth_passthrough: bool
    forward_client_meta: ReadOnly[object]
    allow_sampling: bool
    allow_elicitation: bool
    aws_access_key_id: str
    aws_secret_access_key: str
    aws_session_token: str
    aws_region_name: str
    aws_service_name: str
    aws_role_name: str
    aws_session_name: str
    token_exchange_endpoint: str
    token_exchange_profile: str
    audience: str
    subject_token_type: str
    upstream_resource: str
    upstream_token_header: ReadOnly[str]
    id_jag_resource_token_endpoint: str
    id_jag_resource: str
    id_jag_subject_source: ReadOnly[str]
    id_jag_resource_client_id: ReadOnly[str]
    id_jag_resource_client_secret: ReadOnly[str]
    client_private_key: str
    client_private_key_id: str
    client_assertion_signing_alg: str
    timeout: float
    max_concurrent_requests: int
    rpm: ReadOnly[int | None]


def _mapping_value(source: Mapping[str, object], key: str, default: object) -> object:
    return source.get(key, default)


def _blank_to_none(value: str | None) -> str | None:
    """Collapse an absent, empty, or whitespace-only string to ``None``.

    OAuth endpoint fields are consumed by truthiness-based merges (``row or discovered``) and by the
    corroboration gate. A whitespace-only value is truthy to ``or`` but is not a usable endpoint, so
    without this the merge would keep the blank value for redirects while the gate treats it as
    unpinned and backfills the other fields, yielding a broken half-discovered config. Normalizing
    the pinned fields once, at each build entry point, gives every downstream consumer a single
    notion of "blank" so those code paths cannot disagree.
    """
    if not isinstance(value, str):
        return None
    return value.strip() or None


def _config_forward_client_meta(server_config: MCPServerConfig, server_ref: str) -> bool:
    match server_config.get("forward_client_meta", False):
        case bool() as enabled:
            return enabled
        case other:
            raise ValueError(
                f"Invalid config for MCP server '{server_ref}': forward_client_meta must be a boolean (got {other!r})."
            )


def _config_per_server_oauth_discovery(
    server_config: MCPServerConfig,
    server_ref: str,
    auth_type: MCPAuthType | None,
    oauth2_flow: object,
) -> bool:
    match server_config.get("per_server_oauth_discovery", False):
        case bool() as enabled:
            pass
        case other:
            raise ValueError(
                f"Invalid config for MCP server '{server_ref}': per_server_oauth_discovery must be a boolean "
                f"(got {other!r})."
            )
    relay_eligible: Final = is_per_server_oauth_discovery_eligible(
        auth_type, oauth2_flow, server_config.get("delegate_auth_to_upstream", False)
    )
    if enabled and not relay_eligible:
        raise ValueError(
            f"Invalid config for MCP server '{server_ref}': per_server_oauth_discovery is only supported for "
            "auth_type oauth2 with oauth2_flow authorization_code and without delegate_auth_to_upstream."
        )
    return enabled


def _config_scopes_jwt_field(server_config: MCPServerConfig, server_ref: str) -> str | None:
    match server_config.get("scopes_jwt_field"):
        case None | str() as field:
            return field
        case other:
            raise ValueError(
                f"Invalid config for MCP server '{server_ref}': scopes_jwt_field must be a string (got {other!r})."
            )


_CONFIG_CLAIM_LIST: Final[TypeAdapter[Sequence[str]]] = TypeAdapter(list[StrictStr] | tuple[StrictStr, ...])


def _config_claim_list(
    server_config: MCPServerConfig,
    field: Literal["accepted_audiences", "accepted_scopes", "required_scopes"],
    server_ref: str,
) -> tuple[str, ...]:
    raw: Final = server_config.get(field)
    value: Final = () if raw is None else raw
    try:
        return tuple(_CONFIG_CLAIM_LIST.validate_python(value, strict=True))
    except ValidationError as e:
        raise ValueError(
            f"Invalid config for MCP server '{server_ref}': {field} must be a list of strings (got {value!r})."
        ) from e


def _config_token_claims(
    server_config: MCPServerConfig, server_ref: str
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], str | None]:
    accepted_audiences: Final = _config_claim_list(server_config, "accepted_audiences", server_ref)
    accepted_scopes: Final = _config_claim_list(server_config, "accepted_scopes", server_ref)
    required_scopes: Final = _config_claim_list(server_config, "required_scopes", server_ref)
    from litellm.types.mcp_server.mcp_server_manager import validate_oauth_scope_token

    for scope_field, scope_values in (("accepted_scopes", accepted_scopes), ("required_scopes", required_scopes)):
        for scope in scope_values:
            try:
                validate_oauth_scope_token(scope)
            except ValueError as e:
                raise ValueError(f"Invalid config for MCP server '{server_ref}': {scope_field}: {e}") from e
    scopes_jwt_field: Final = _config_scopes_jwt_field(server_config, server_ref)
    if (accepted_scopes or required_scopes) and not accepted_audiences:
        raise ValueError(
            f"Invalid config for MCP server '{server_ref}': "
            "accepted_scopes and required_scopes require at least one accepted_audiences entry."
        )
    return accepted_audiences, accepted_scopes, required_scopes, scopes_jwt_field


def _pinned_config_server_id(raw_server_id: object, server_name: str) -> str | None:
    """Return the ``server_id`` an admin pinned for this config.yaml server, or ``None`` when absent.

    Without a pin the id is derived by hashing ``server_name|url|transport|auth_type|alias``, so
    editing any of those fields mints a new id and every ``object_permission.mcp_servers`` grant
    holding the old one silently stops matching. A pinned id is used verbatim and survives those
    edits. Blank and non-string values are rejected rather than silently falling back to the hash,
    because a config that pins an id and still churns is the failure this field exists to prevent.

    Under ``LITELLM_USE_SHORT_MCP_TOOL_PREFIX`` the tool prefix is derived from the server_id, so
    pinning an id other than the one already in use renames every tool that server exposes.
    """
    if raw_server_id is None:
        return None
    if not isinstance(raw_server_id, str) or not raw_server_id.strip():
        raise ValueError(
            f"Invalid config for MCP server '{server_name}': server_id must be a non-empty string "
            f"(got {raw_server_id!r})."
        )
    return raw_server_id.strip()


def _first_mapped_alias(server_name: str, mcp_aliases: Mapping[str, str] | None) -> str | None:
    """The ``mcp_aliases`` name ``load_servers_from_config`` will assign to this server, if any.

    Mirrors that loop, which takes the first mapping pointing at the server and stops. A later
    mapping for the same server is never applied, so it stays free for another entry to pin.
    """
    if mcp_aliases is None:
        return None
    return next(
        (alias_name for alias_name, target_server_name in mcp_aliases.items() if target_server_name == server_name),
        None,
    )


def _assigned_alias(
    server_name: str, server_config: MCPServerConfig, mcp_aliases: Mapping[str, str] | None
) -> str | None:
    """The alias ``load_servers_from_config`` will give this entry: its own, else the first mapping.

    ``is None``, not falsiness: the loader only consults the mapping when the key is absent, so an
    entry that sets ``alias: ""`` gets no mapped alias and reserves nothing.
    """
    alias: Final = server_config.get("alias")
    return _first_mapped_alias(server_name, mcp_aliases) if alias is None else alias


_CONFIG_TOOL_TEXT_MAP: Final = TypeAdapter(Mapping[str, str])


def _config_tool_text_map(server_name: str, field: str, value: object) -> _StringMap | None:
    if value is None:
        return None
    try:
        return dict(_CONFIG_TOOL_TEXT_MAP.validate_python(value))
    except ValidationError:
        verbose_logger.warning("MCP server %s: ignoring %s, it must map tool names to text", server_name, field)
        return None


def _config_tool_display_names(server_name: str, value: object) -> _StringMap | None:
    display_names: Final = _config_tool_text_map(server_name, "tool_name_to_display_name", value)
    if display_names is None:
        return None
    accepted: Final = {
        tool_name: display_name
        for tool_name, display_name in display_names.items()
        if TOOL_DISPLAY_NAME_PATTERN.match(display_name)
    }
    for tool_name in display_names.keys() - accepted.keys():
        verbose_logger.warning(
            "MCP server %s: ignoring display name %r for tool %r, it must match %s",
            server_name,
            display_names[tool_name],
            tool_name,
            TOOL_DISPLAY_NAME_PATTERN.pattern,
        )
    return accepted


def _validate_config_server_names(mcp_servers_config: Mapping[str, MCPServerConfig]) -> None:
    """Reject bad server names before ``_config_identifier_owners`` reads any entry's body.

    The identifier index walks every entry up front, so without this pass a malformed entry under
    a bad name would surface as an ``AttributeError`` from the index instead of the name error.
    """
    for server_name in mcp_servers_config:
        validate_mcp_server_name(server_name)


def _config_auth_profiles(name: str, config: MCPServerConfig) -> tuple[MCPAuthProfile, ...]:
    profiles: Final = parse_auth_profiles(name, config.get("auth_profiles"))
    if isinstance(profiles, InvalidAuthProfiles):
        raise _invalid_profile_config(name, profiles.message)
    if not profiles:
        return ()
    if _pinned_config_server_id(config.get("server_id"), name) is None:
        raise _invalid_profile_config(name, "auth_profiles requires a pinned server_id")
    if not takes_profiles(
        config.get("transport", MCPTransport.http),
        spec_path=config.get("spec_path"),
        is_byok=_mapping_value(config, "is_byok", False),
        auth_type=config.get("auth_type"),
    ):
        raise _invalid_profile_config(
            name, "auth_profiles requires an HTTP or SSE server that is not BYOK, OpenAPI or true_passthrough"
        )
    error: Final = profile_credentials_error(name, profiles)
    if error is not None:
        raise _invalid_profile_config(name, error.message)
    return profiles


def _invalid_profile_config(name: str, reason: str) -> ValueError:
    return ValueError(f"Invalid config for MCP server '{name}': {reason}")


def _config_identifier_owners(
    mcp_servers_config: Mapping[str, MCPServerConfig],
    mcp_aliases: Mapping[str, str] | None,
) -> Mapping[str, frozenset[str]]:
    """Map every server_name and alias in the config to the entries that own it.

    ``expand_permission_list`` resolves a grant against the registry keys before it falls back to
    matching alias and server_name, so an id equal to another entry's name or alias captures that
    entry's grants. Derived ids are hashes and never collide with a name, so this only matters once
    an id is pinned.

    An alias is either set on the entry or mapped to it from ``litellm_settings.mcp_aliases``. Only
    a name the loader below will really assign is reserved: the mapping is ignored for an entry that
    sets its own ``alias``, and only the first mapping wins for one that does not, so reserving every
    mapping would fail startup on a pin that was never going to collide.

    One identifier can have several owners when an entry's alias equals another entry's name. All of
    them are kept: a grant naming that identifier resolves to every match while no id is pinned, and
    a pin equal to it would narrow the grant to the pinning entry alone, even when that entry is one
    of the owners.
    """
    claims: Final = tuple(
        (identifier, server_name)
        for server_name, server_config in mcp_servers_config.items()
        for identifier in (server_name, _assigned_alias(server_name, server_config, mcp_aliases))
        if identifier
    )
    return MappingProxyType(
        {identifier: frozenset(owner for claimed, owner in claims if claimed == identifier) for identifier, _ in claims}
    )


def config_ids_capturing_db_identifiers(
    config_server_ids: Container[str],
    db_servers: Iterable[MCPServer],
) -> frozenset[str]:
    """Config server ids that are a database-backed server's name, server_name or alias.

    ``expand_permission_list`` matches a grant against the registry keys before it matches names, so
    such an id answers every grant written for the database server, and the database server itself
    stops being reachable by name. The config load cannot catch this because the database registry
    is not loaded yet, so it is reported from the reload that does have both halves.

    An identifier equal to the database server's own id is skipped: ``get_registry`` is
    ``config_mcp_servers | registry``, so there the database server wins the id outright and the
    shadow warning above is the accurate one. Reporting both would contradict. The skip is per
    identifier rather than per server, so a row that shadows one config id and captures another
    still reports the capture.
    """
    return frozenset(
        identifier
        for server in db_servers
        for identifier in (server.name, server.server_name, server.alias)
        if identifier and identifier != server.server_id and identifier in config_server_ids
    )


def _reject_config_server_id_collision(
    assigned_server_ids: Mapping[str, str],
    server_id: str,
    server_name: str,
    pinned: bool,
    db_backed_server_ids: Mapping[str, object],
    identifier_owners: Mapping[str, frozenset[str]],
) -> None:
    """Raise when ``server_id`` is already taken, either by an earlier config entry or by the database.

    Two config entries sharing an id would silently overwrite each other in ``config_mcp_servers``,
    and an id already held by a database-backed server is hidden by it, because ``get_registry`` is
    ``config_mcp_servers | registry`` and the right operand wins. A pinned id that is another
    entry's server_name or alias captures that entry's permission grants the same way. Derived ids
    cannot collide (the unique config key is part of the hash input), so all three only happen once
    an id is pinned.

    Pinning an identifier this entry itself owns is allowed, because a grant naming it already
    resolved here, but only when no other entry owns it too. An entry whose alias is this entry's
    server_name shares the identifier, and pinning it would take that entry's grants.
    """
    claimed_by = assigned_server_ids.get(server_id)
    if claimed_by is not None:
        raise ValueError(
            f"Invalid config for MCP server '{server_name}': server_id '{server_id}' is already "
            f"used by MCP server '{claimed_by}'. Each mcp_servers entry needs its own id."
        )
    if pinned and server_id in db_backed_server_ids:
        raise ValueError(
            f"Invalid config for MCP server '{server_name}': server_id '{server_id}' belongs to a "
            "database-backed MCP server. The database entry takes precedence over config.yaml, so "
            "this server would never be reachable."
        )
    other_owners: Final = identifier_owners.get(server_id, frozenset()) - frozenset((server_name,))
    if pinned and other_owners:
        owner_names: Final = "', '".join(sorted(other_owners))
        raise ValueError(
            f"Invalid config for MCP server '{server_name}': server_id '{server_id}' is the "
            f"server_name or alias of MCP server '{owner_names}'. Permission entries naming "
            f"'{server_id}' would resolve to '{server_name}' alone and no longer reach '{owner_names}'."
        )


_CONFIG_TOOLSETS: Final = TypeAdapter(Mapping[str, MCPToolsetConfig])
# Postgres text columns cannot store U+0000, so no database-backed MCP server can hold this as its server_id,
# server_name or alias, and load_toolsets_from_config refuses a config.yaml server that holds it.
UNMATCHED_TOOLSET_SERVER_ID: Final = "\x00not-a-config-mcp-server"


def _config_toolset_entries(tools: Mapping[str, tuple[str, ...]]) -> Iterable[tuple[str, str]]:
    return chain.from_iterable(((server_key, tool) for tool in tool_names) for server_key, tool_names in tools.items())


def _config_toolset(name: str, entry: MCPToolsetConfig, config_server_ids: Mapping[str, str]) -> MCPToolset:
    return MCPToolset(
        toolset_id=entry.toolset_id or hashlib.sha256(name.encode("utf-8")).hexdigest()[:32],
        toolset_name=name,
        description=entry.description,
        tools=[
            MCPToolsetTool(server_id=config_server_ids.get(server_key, UNMATCHED_TOOLSET_SERVER_ID), tool_name=tool)
            for server_key, tool in _config_toolset_entries(entry.tools)
        ],
        is_config=True,
    )


def _reject_server_holding_unmatched_id(servers: Iterable[MCPServer]) -> None:
    holder: Final = next(
        (
            server.name
            for server in servers
            if UNMATCHED_TOOLSET_SERVER_ID in (server.server_id, server.server_name, server.alias, server.name)
        ),
        None,
    )
    if holder is not None:
        raise ValueError(
            f"Invalid config for MCP server '{holder}': its server_id, server_name or alias is reserved for "
            "mcp_toolsets entries that name no config.yaml server."
        )


def _reject_config_toolset_collisions(toolsets: Sequence[MCPToolset]) -> None:
    ids: Final = tuple(toolset.toolset_id for toolset in toolsets)
    names: Final = frozenset(toolset.toolset_name for toolset in toolsets)
    shared: Final = sorted(frozenset(toolset_id for toolset_id in ids if ids.count(toolset_id) > 1))
    if shared:
        raise ValueError(
            f"Invalid config for mcp_toolsets: toolset_id '{shared[0]}' is used by more than one toolset. "
            "Each mcp_toolsets entry needs its own id."
        )
    capturing: Final = sorted(
        toolset.toolset_name
        for toolset in toolsets
        if toolset.toolset_id != toolset.toolset_name and toolset.toolset_id in names
    )
    if capturing:
        raise ValueError(
            f"Invalid config for MCP toolset '{capturing[0]}': its toolset_id is the name of another mcp_toolsets "
            "entry, so a grant naming it would be ambiguous."
        )


def _warn_config_toolset(
    name: str, entry: MCPToolsetConfig, config_servers: Mapping[str, MCPServer], server_names: frozenset[str]
) -> None:
    unknown: Final = sorted(server_key for server_key in entry.tools if server_key not in config_servers)
    if unknown:
        verbose_logger.warning(
            "MCP toolset '%s' in config.yaml names %s, which are not config.yaml mcp_servers keys. "
            "Their tools grant nothing.",
            name,
            ", ".join(unknown),
        )
    excluded: Final = sorted(
        f"{server_key}/{tool}"
        for server_key, tool in _config_toolset_entries(entry.tools)
        if server_key in config_servers and not is_tool_allowed_for_server(tool, config_servers[server_key])
    )
    if excluded:
        verbose_logger.warning(
            "MCP toolset '%s' in config.yaml lists %s, which the server's allowed_tools or disallowed_tools "
            "exclude. They are never listed and calls to them are refused.",
            name,
            ", ".join(excluded),
        )
    if not any(entry.tools.values()):
        verbose_logger.warning(
            "MCP toolset '%s' in config.yaml grants no tools. A team, organization, user or customer holding it "
            "is denied all MCP access.",
            name,
        )
    if name in server_names:
        verbose_logger.warning(
            "MCP toolset '%s' in config.yaml has the name of a config.yaml MCP server, so /%s/mcp reaches the "
            "server and the toolset is served only at /toolset/%s/mcp.",
            name,
            name,
            name,
        )


@dataclass(frozen=True, slots=True)
class _ConfigToolsetConflicts:
    held_ids: frozenset[str] = frozenset()
    ids_naming_database: frozenset[str] = frozenset()
    shared_names: frozenset[str] = frozenset()


def _warn_changed_config_toolset_conflicts(previous: _ConfigToolsetConflicts, current: _ConfigToolsetConflicts) -> None:
    if current.held_ids and current.held_ids != previous.held_ids:
        verbose_logger.warning(
            "config.yaml MCP toolset_id(s) %s are also database toolsets. The database entry takes precedence, "
            "so the config.yaml toolset is unreachable while the database toolset exists. Give the config entry a "
            "different toolset_id.",
            ", ".join(sorted(current.held_ids)),
        )
    if current.ids_naming_database and current.ids_naming_database != previous.ids_naming_database:
        verbose_logger.warning(
            "config.yaml MCP toolset_id(s) %s are the name of a database MCP toolset. Grants naming them resolve "
            "to the config.yaml toolset, not the database one. Give the config entry a different toolset_id.",
            ", ".join(sorted(current.ids_naming_database)),
        )
    if current.shared_names and current.shared_names != previous.shared_names:
        verbose_logger.warning(
            "MCP toolset name(s) %s are used by config.yaml and by a database toolset. The config.yaml toolset "
            "answers the name, and the database toolset is reachable only through grants of its toolset_id. "
            "Rename the database toolset.",
            ", ".join(sorted(current.shared_names)),
        )


def _uses_issuer_anchor(manual_issuer: str | None, is_discovery_auth_type: bool) -> bool:
    """Whether the endpoints are authoritatively anchored to an admin-pinned issuer (RFC 8414 §3.3).

    This is the trust/provenance property, distinct from whether the ``issuer`` field is merely
    populated: a trust-on-first-use discovered issuer sets ``issuer`` for token identity but is NOT
    anchored, so its endpoints stay resource-rooted. Anchoring holds only when the issuer was pinned
    (present on the row/config) on a discovery auth type. Every consumer of "is this anchored" reads
    this one definition, so the answer cannot diverge across build paths.
    """
    return _blank_to_none(manual_issuer) is not None and is_discovery_auth_type


def _has_oauth_discovery_source(server_url: str | None, use_issuer_anchor: bool) -> bool:
    """Whether the server has any source OAuth discovery can fetch metadata from.

    Resource-rooted discovery (RFC 9728) is fetched from the server ``url``, so spec-only
    (OpenAPI) and stdio servers, which have none, could never discover: their OAuth endpoints
    stayed unset unless entered manually and ``/authorize`` served its 400 with no hint of why.
    An admin-pinned issuer is a trust anchor in its own right (RFC 8414 section 3.3) whose
    metadata fetch does not touch the resource at all, so an anchored server can discover with
    no ``url``. Called by both build paths (config and DB) so the two cannot disagree on when
    discovery is reachable.
    """
    return bool(server_url) or use_issuer_anchor


def _endpoints_yield_to_issuer(
    issuer: str | None,
    is_discovery_auth_type: bool,
    authorization_url: str | None,
    token_url: str | None,
    registration_url: str | None,
    server_ref: str,
) -> tuple[str | None, str | None, str | None]:
    """The single rule that makes an admin-configured ``issuer`` the sole authoritative endpoint
    source (RFC 8414 §3.3): when it is set for a discovery auth type, the stored/manual
    ``authorization_url``/``token_url``/``registration_url`` do not apply. They neither anchor nor
    short-circuit discovery, never override the issuer document in the merge, and never substitute for
    it when the issuer fetch fails (fail-closed). Returns the endpoint values that remain in force,
    i.e. all ``None`` when issuer-anchored, else the inputs unchanged. Called at every resolution site
    so the invariant holds in one place instead of being re-derived per merge.
    """
    if issuer is None or not is_discovery_auth_type:
        return authorization_url, token_url, registration_url
    discarded: Final = sorted(
        label
        for label, value in (
            ("authorization_url", authorization_url),
            ("token_url", token_url),
            ("registration_url", registration_url),
        )
        if value
    )
    if discarded:
        verbose_logger.warning(
            "MCP server %s has a pinned Issuer, so its stored %s %s not used: an anchored issuer is the "
            "sole endpoint source (RFC 8414 section 3.3) and a failed issuer fetch fails closed rather "
            "than falling back to them. To use manually configured endpoints instead, clear the Issuer "
            "field and re-enter the endpoint urls (clearing the Issuer also clears endpoints that may "
            "have been resolved under it), or clear the Issuer alone to re-discover from the server url.",
            server_ref,
            ", ".join(discarded),
            "is" if len(discarded) == 1 else "are",
        )
    return None, None, None


def _normalized_authorize_endpoint(url: str) -> str:
    """Compare authorize endpoints / issuers on scheme, host, and path only, through the shared URL
    canonicalizer: the default port is elided and the host is lowercased so
    ``https://IDP.example.com:443/authorize/`` and ``https://idp.example.com/authorize`` are the same
    identity, while query, fragment and a trailing slash are dropped."""
    return canonicalize_url_identity(url)


async def _without_refused_endpoints(metadata: MCPOAuthMetadata | None) -> MCPOAuthMetadata | None:
    if metadata is None:
        return None
    refused: Final[dict[str, None]] = {}  # mutable-ok: collects the fields to blank
    for field, url in (("token_url", metadata.token_url), ("registration_url", metadata.registration_url)):
        if not url:
            continue
        try:
            await validate_discovered_oauth_endpoint(url)
        except SSRFError as exc:
            verbose_logger.warning("MCP OAuth discovery: discarding the discovered %s: %s", field, exc)
            refused[field] = None
    return metadata.model_copy(update=refused) if refused else metadata


def _issuer_matches(claimed_issuer: object, configured_issuer: str) -> bool:
    """RFC 8414 §3.3 issuer equality between the metadata document's self-attested ``issuer`` and the
    admin-configured issuer. A non-string or empty claimed issuer never matches, so a
    document that omits ``issuer`` fails closed under issuer-anchored discovery.
    """
    if not isinstance(claimed_issuer, str) or not claimed_issuer:
        return False
    return claimed_issuer == configured_issuer


def _flow_endpoints_missing(
    auth_type: MCPAuthType | None,
    oauth2_flow: str | None,
    authorization_url: str | None,
    token_url: str | None,
    token_exchange_endpoint: str | None = None,
) -> bool:
    """Whether a built server is missing an endpoint its flow needs to run at all.

    Used by the reload fast-path exemption: discovery runs at build time only, and the fast path
    reuses an unchanged row's registry entry verbatim, so a server whose discovery came back empty
    (transient upstream failure, rate limiting) would stay broken until some unrelated config write
    bumps ``updated_at``, serving its 400 the whole time. Rebuilding just these entries retries
    discovery on the normal reload cadence. It costs no extra fetch for servers that resolved, and
    none for those with no discovery source, since the build skips discovery for both.
    """
    if auth_type == MCPAuth.oauth2_token_exchange:
        # A configured exchange endpoint replaces discovery entirely; only a server that must
        # discover its token endpoint and still has none is unresolved.
        return token_exchange_endpoint is None and token_url is None
    if auth_type not in UPSTREAM_OAUTH_DISCOVERY_AUTH_TYPES:
        return False
    if oauth2_flow == "client_credentials":
        return token_url is None
    return authorization_url is None or token_url is None


def oauth_endpoints_unresolved(server: MCPServer, *, include_client_metadata: bool = True) -> bool:
    """Whether endpoint or eligible client metadata discovery is still pending.

    The flow comes from ``effective_oauth2_flow``, the one column-first, shape-fallback judge every
    flow decision uses, not from the raw column: a legacy row the startup backfill deliberately left
    unstamped (the ambiguous M2M shape) serves M2M at request time, and reading the bare column here
    would classify it as interactive-missing-endpoints and re-run discovery on every reload.
    """
    if include_client_metadata and needs_cimd_discovery(server):
        return True
    if (
        server.auth_type == MCPAuth.oauth2_token_exchange
        and server.token_exchange_profile == "entra_obo"
        and not server.scopes
    ):
        # entra_obo fails closed at exchange time without a scope (token_exchanger.py), and scopes
        # can come from resource discovery, so a server that resolved its endpoints but no scopes is
        # still unresolved for its flow.
        return True
    if server.needs_registration_discovery:
        # A DCR bridge with no admin-configured client can only register callers through the
        # upstream's registration endpoint, so a build that resolved the authorize and token
        # endpoints but not registration_endpoint (partial metadata) is still unresolved for its
        # flow and must keep retrying; without this it silently degrades to the short-circuit arm
        # until an unrelated config write. Scopes are deliberately NOT part of completeness: they
        # are a request hint the authorization server bounds at consent (RFC 6749 section 3.3),
        # and a server without them is fully functional.
        return True
    return _flow_endpoints_missing(
        server.auth_type,
        MCPServerManager.effective_oauth2_flow(server),
        server.effective_authorization_url,
        server.effective_token_url,
        server.token_exchange_endpoint,
    )


def _endpoints_corroborate_authorization_url(
    source_authorization_url: str | None,
    trusted_authorization_url: str | None,
) -> bool:
    """Whether a source's ``token_url``/``registration_url`` may be paired with a trusted authorize
    endpoint. This is the single trust rule for adopting OAuth endpoints from any non-manual source.

    Discovery is rooted at the MCP resource (RFC 9728), so a compromised upstream can advertise an
    attacker-run authorization server. When ``authorization_url`` is admin-pinned, pairing it with a
    ``token_url`` from a different source is the RFC 9700 authorization-server mix-up: the user signs
    in at the trusted authorize endpoint while the gateway redeems the code, with the stored client
    secret and PKCE verifier, at the attacker's token endpoint. Endpoints are trustworthy together
    only when they share an authorization server, so a source's endpoints are adopted only when the
    same source advertised an ``authorization_endpoint`` matching the pinned value. With no pinned
    value (``trusted_authorization_url is None``) there is nothing to protect: the authorize endpoint
    comes from the same source as the token endpoint, so they corroborate each other by construction.
    """
    if not (trusted_authorization_url and trusted_authorization_url.strip()):
        return True
    try:
        return bool(source_authorization_url) and _normalized_authorize_endpoint(
            source_authorization_url
        ) == _normalized_authorize_endpoint(trusted_authorization_url)
    except ValueError:
        return False


def _discovery_time_share(deadline: float, remaining: int) -> float:
    """Share the remaining seconds among untried issuers or URLs, rolling unused time forward."""
    return max(0.0, deadline - anyio.current_time()) / remaining


def carry_forward_resolved_oauth_endpoints(new_server: MCPServer, previous_server: MCPServer | None) -> None:
    """Keep the last known good OAuth endpoints when a rebuild's re-discovery comes back empty.

    A rebuild wholesale-replaces the registry entry, so without this a transient upstream outage
    during re-discovery downgrades a working server (``authorization_url`` set) to a broken one
    (``None``, /authorize 400s) with no configuration change. Mirrors the ``short_prefix``
    carry-forward. Skipped when the server's ``url`` or ``auth_type`` changed, since the previous
    endpoints may then belong to a different upstream. Discovery results live only on the in-memory
    registry entry; the gateway never writes them to the row, whose OAuth columns carry admin intent
    alone, so this carry is the sole last-known-good mechanism and restores exactly the values the
    previous build already ran with.

    Carry-forward is a non-manual endpoint source, so the same trust rule as discovery applies: the
    previous ``token_url``/``registration_url``/``scopes`` are carried only when the previous
    ``authorization_url`` corroborates the authorize endpoint this build will use, i.e. when the
    incoming build has no pinned authorize endpoint (``None`` -> we adopt the previous one too, a
    consistent group) or pins the same one. An admin re-pointing ``authorization_url`` to a different
    server must not keep serving the old server's token endpoint or granted scopes.

    When the server is issuer-anchored (``issuer_is_anchored`` -- a pinned issuer on a discovery auth
    type), the endpoints come solely from the §3.3-validated issuer document, so carry-forward is
    skipped entirely for its endpoints: a failed issuer fetch leaves them ``None`` and must stay
    ``None`` (fail-closed), never resurrected from the previous registry entry. A merely discovered
    (trust-on-first-use) issuer is NOT anchored -- ``issuer`` is set for token identity but the
    endpoints are resource-rooted, so they still carry forward as last-known-good, gated by the
    corroboration check below like any other resource-rooted server. Scopes stay resource-driven and
    can carry either way.
    """
    if previous_server is None:
        return
    if previous_server.url != new_server.url or previous_server.auth_type != new_server.auth_type:
        return
    if new_server.issuer_is_anchored:
        # Endpoints come solely from the §3.3-validated issuer document; a failed fetch stays
        # fail-closed and must not be resurrected from the previous entry. Only the resource-driven
        # scopes carry as last-known-good.
        if not new_server.scopes and previous_server.scopes:
            new_server.scopes = previous_server.scopes
        return
    may_carry: Final = _endpoints_corroborate_authorization_url(
        previous_server.authorization_url, new_server.authorization_url
    )
    if may_carry and new_server.client_id_metadata_document_supported is None:
        new_server.client_id_metadata_document_supported = previous_server.client_id_metadata_document_supported
    if may_carry and new_server.issuer is None:
        new_server.issuer = previous_server.issuer
        new_server.authorization_response_iss_parameter_supported = (  # rebind-ok: publish on the existing rebuild object
            previous_server.authorization_response_iss_parameter_supported
        )
    if may_carry and new_server.issuer == previous_server.issuer and new_server.authorization_server_metadata is None:
        new_server.authorization_server_metadata = (  # rebind-ok: publish capability on the existing rebuild object
            previous_server.authorization_server_metadata
        )
    if new_server.authorization_url is None and previous_server.authorization_url:
        new_server.authorization_url = previous_server.authorization_url
    if may_carry and new_server.token_url is None and previous_server.token_url:
        new_server.token_url = previous_server.token_url
    if may_carry and new_server.registration_url is None and previous_server.registration_url:
        new_server.registration_url = previous_server.registration_url
    if may_carry and not new_server.scopes and previous_server.scopes:
        new_server.scopes = previous_server.scopes


def _restrict_discovery_to_corroborated_authorization_server(
    metadata: MCPOAuthMetadata | None,
    manual_authorization_url: str | None,
    server_identifier: str,
    is_dcr_bridge: bool,
) -> MCPOAuthMetadata | None:
    """Reject discovered token/registration endpoints a manually pinned authorize endpoint cannot
    vouch for (the RFC 9700 authorization-server mix-up).

    Discovery is rooted at the MCP resource, so a compromised upstream can advertise an attacker
    ``token_endpoint``: with ``authorization_url`` admin-pinned but ``token_url`` blank, the merge
    would pair the trusted authorize endpoint with that attacker token endpoint, and the gateway would
    post the authorization code and client secret there. So the discovered ``token_url`` and
    ``registration_url`` are kept only if the document corroborates the pin (its
    ``authorization_endpoint`` matches). ``scopes`` are deliberately NOT gated here: per the MCP
    authorization spec Scope Selection Strategy and RFC 9700 §2.3, the scopes a client requests are
    resource-driven (the WWW-Authenticate challenge or the RFC 9728 protected-resource
    ``scopes_supported``), and scope inflation by a compromised resource is bounded by the
    authorization server and user consent (RFC 6749 §3.3), not by the client second-guessing the
    request. With no pin there is no trust anchor to protect, so discovery is returned as-is.
    """
    if metadata is None or not (manual_authorization_url and manual_authorization_url.strip()):
        return metadata
    if _endpoints_corroborate_authorization_url(metadata.authorization_url, manual_authorization_url):
        return metadata
    if (
        not metadata.token_url
        and not metadata.registration_url
        and not metadata.client_id_metadata_document_supported
        and metadata.authorization_server_metadata is None
    ):
        return metadata
    bridge_note: Final = (
        " The discovered registration_url is rejected with it, so this dcr_bridge server stays on the"
        " short-circuit registration arm."
        if is_dcr_bridge and metadata.registration_url
        else ""
    )
    verbose_logger.warning(
        "MCP OAuth discovery for server %s advertised authorization_endpoint %s, which does not match the "
        "manually configured authorization_url %s; rejecting the discovered token_url/registration_url so "
        "authorization codes and client credentials only follow the configured authorization server. "
        "Configure Token URL manually if the mismatch is intentional.%s",
        server_identifier,
        _normalized_authorize_endpoint(metadata.authorization_url) if metadata.authorization_url else "<absent>",
        _normalized_authorize_endpoint(manual_authorization_url),
        bridge_note,
    )
    return metadata.model_copy(
        update={
            "token_url": None,
            "registration_url": None,
            "client_id_metadata_document_supported": False,
            "authorization_server_metadata": None,
        }
    )


def _redacted_origin_list(urls: Sequence[str]) -> str:
    return ", ".join(redact_mcp_resource_url(url) or "<unparseable url>" for url in urls)


def _sanitized_error_text(exc: Exception) -> str:
    return re.sub(r"https?://\S+", "<url>", str(exc))[:200]


async def _mcp_server_reachability(
    server: MCPServer, *, timeout: float
) -> tuple[Literal["reachable", "unhealthy", "unknown"], str | None]:
    if server.transport not in (MCPTransport.http, MCPTransport.sse) or not server.url:
        return "unknown", "Server reachability requires an HTTP or SSE URL"
    try:
        url: Final = httpx.URL(server.url)
    except (httpx.InvalidURL, ValueError):
        return "unknown", "Server reachability requires an HTTP URL without embedded credentials"
    if url.scheme not in ("http", "https") or not url.host or url.userinfo:
        return "unknown", "Server reachability requires an HTTP URL without embedded credentials"

    async def probe() -> None:
        handler: Final = get_async_httpx_client(llm_provider="mcp_reachability")
        async with handler.client.stream(
            "GET",
            url,
            headers={"Accept": "text/event-stream, application/json"},
            auth=None,
            follow_redirects=False,
            timeout=timeout,
        ):
            pass

    try:
        await asyncio.wait_for(probe(), timeout=timeout)
    except (asyncio.TimeoutError, httpx.TimeoutException):
        return "unhealthy", f"Reachability check timed out after {timeout} seconds"
    except asyncio.CancelledError:
        return "unknown", "Reachability check was cancelled"
    except Exception as exc:
        return "unhealthy", f"Reachability check failed ({type(exc).__name__})"
    return "reachable", None


async def _openapi_spec_health(
    spec_path: str, *, timeout: float
) -> tuple[Literal["healthy", "unhealthy", "unknown"], str | None]:
    """Check specification availability, not upstream operations or user credentials."""
    from litellm.llms.custom_httpx.http_handler import HTTPResponseLimitError
    from litellm.proxy.mcp_server.openapi_to_mcp_generator import load_openapi_spec_async

    if not spec_path.startswith(("http://", "https://")):
        return "unknown", "OpenAPI servers have no protocol-level health probe"
    try:
        await asyncio.wait_for(load_openapi_spec_async(spec_path, max_bytes=10 * 1024 * 1024), timeout=timeout)
    except asyncio.TimeoutError:
        return "unhealthy", f"OpenAPI specification check timed out after {timeout} seconds"
    except HTTPStatusError as exc:
        return "unhealthy", f"OpenAPI specification request failed (HTTP {exc.response.status_code})"
    except HTTPResponseLimitError as exc:
        return "unknown", f"OpenAPI specification probe refused: {exc}"
    except (httpx.RequestError, ValueError, OSError) as exc:
        return "unhealthy", f"OpenAPI specification could not be loaded ({type(exc).__name__})"
    return "healthy", None


class _OpenAPIHealthProbe:
    def __init__(self, spec_path: str, clock: Callable[[], float] = time.monotonic) -> None:
        self.spec_path = spec_path
        self.clock = clock
        self.lock = asyncio.Lock()
        self.checked_at = float("-inf")
        self.result: tuple[Literal["healthy", "unhealthy", "unknown"], str | None, datetime.datetime] | None = None

    async def check(self) -> tuple[Literal["healthy", "unhealthy", "unknown"], str | None, datetime.datetime]:
        async with self.lock:
            if self.result is not None and self.clock() - self.checked_at < 30.0:
                return self.result
            try:
                status, error = await _openapi_spec_health(self.spec_path, timeout=MCP_HEALTH_CHECK_TIMEOUT)
            except asyncio.CancelledError:
                return (
                    "unknown",
                    "OpenAPI specification check was cancelled",
                    datetime.datetime.now(datetime.timezone.utc),
                )
            self.result = (status, error, datetime.datetime.now(datetime.timezone.utc))
            self.checked_at = self.clock()
            return self.result


def _discovery_failure_leaves_needs_unresolved(
    *,
    needs_authorization_url: bool,
    needs_token_url: bool,
    manual_authorization_url: str | None,
    manual_token_url: str | None,
) -> bool:
    return (needs_authorization_url and not manual_authorization_url) or (needs_token_url and not manual_token_url)


def _warn_oauth_endpoints_unresolved(
    *,
    server_ref: str,
    server_url: str | None,
    discovery_attempted: bool,
    discovery_deferred: bool = False,
    issuer_anchored: bool,
    metadata: MCPOAuthMetadata | None,
    needs_authorization_url: bool,
    needs_token_url: bool,
    manual_authorization_url: str | None,
    manual_token_url: str | None,
) -> None:
    """Log one actionable warning when a server that depends on OAuth endpoint discovery finishes a
    build without the endpoints that its flows need (LIT-4658).

    This is the operator-facing signal for a misconfigured server url: discovery failures themselves
    are logged where they happen (``_descovery_metadata``), and this names WHICH server is affected,
    which endpoints stayed unresolved after manual configuration was considered, and the remedies.
    Scopes never trigger the warning on their own: scope-less metadata is normal for many servers and
    warning on it every rebuild would be noise. Callers own the per-flow policy of which endpoints
    are needed (client_credentials never needs authorization_url; OBO needs only token_url); the
    issuer-anchored arm is excluded here because it has its own RFC 8414 §3.3 warning.
    """
    if discovery_deferred or issuer_anchored:
        return
    unresolved: Final = tuple(
        field
        for field, needed, value in (
            (
                "authorization_url",
                needs_authorization_url,
                manual_authorization_url or (metadata.authorization_url if metadata else None),
            ),
            (
                "token_url",
                needs_token_url,
                manual_token_url or (metadata.token_url if metadata else None),
            ),
        )
        if needed and not value
    )
    if not unresolved:
        return
    if discovery_attempted:
        verbose_logger.warning(
            "MCP server %s: OAuth endpoint discovery left %s unresolved (server url origin: %s). OAuth flows "
            "that need them will fail with 'not configured' errors until they resolve. Check the preceding "
            "'MCP OAuth' log lines for why discovery failed, verify the configured server url, or set the "
            "unresolved endpoint urls manually, or set issuer to discover them from the identity provider "
            "(RFC 8414)",
            server_ref,
            ", ".join(unresolved),
            redact_mcp_resource_url(server_url) or "<no url>",
        )
        return
    verbose_logger.warning(
        "MCP server %s uses OAuth but has no discovery source (no server url or pinned issuer), and %s not "
        "set manually. Set the missing endpoint urls on the server, or set issuer to discover them from the "
        "identity provider (RFC 8414)",
        server_ref,
        " and ".join(unresolved) + (" is" if len(unresolved) == 1 else " are"),
    )


def invalidate_user_env_vars_cache(user_id: str, server_id: str) -> None:
    """Drop a cached entry after the user stores or clears their env var values
    so the next request reads the fresh value instead of a stale one."""
    _user_env_vars_cache.pop((user_id, server_id), None)


def _write_user_env_vars_cache(user_id: str, server_id: str, values: dict[str, str]) -> None:
    cache_key: Final = (user_id, server_id)
    # Re-insert at the tail so eviction drops the oldest-written entry, not a
    # freshly refreshed one, and only sheds a single entry instead of wiping the
    # whole cache (which would stampede the DB).
    _user_env_vars_cache.pop(cache_key, None)
    if len(_user_env_vars_cache) >= _USER_ENV_VARS_CACHE_MAX_SIZE:
        _user_env_vars_cache.pop(next(iter(_user_env_vars_cache)), None)
    _user_env_vars_cache[cache_key] = (values, time.monotonic())


def should_strip_caller_authorization(
    mcp_server: MCPServer,
    raw_headers: dict[str, str] | None,
    user_api_key_auth: UserAPIKeyAuth | None,
) -> bool:
    """Decide whether the caller's ``Authorization`` header must NOT be
    forwarded upstream when populating ``extra_headers`` for an MCP server.

    Centralized so ``_call_regular_mcp_tool`` (this module) and
    ``_prepare_mcp_server_headers`` (``server.py``) cannot drift apart on
    this security-sensitive decision.

    Strip rules:
    - **M2M (client_credentials) servers**: never forward the caller's
      ``Authorization`` — the proxy fetches its own upstream token.
    - **Migrated per-user OAuth (authorization_code) servers**: never forward
      the caller's ``Authorization`` — the v2 resolver injects the stored
      per-user token, so a caller-supplied bearer cannot override another
      user's stored credential. Delegate / pass-through keep forwarding it.
    - **OAuth pass-through servers**: strip when the ``Authorization``
      header is actually the LiteLLM API key — either because admission
      validated it (``user_api_key_auth.api_key`` is set) and the caller
      did NOT also supply ``x-litellm-api-key`` to disambiguate, or
      because the legacy ``user_api_key_auth is None`` call sites did
      not supply an explicit admission header.  In the anonymous /
      pass-through cold-start case (RFC 9728) the bearer in
      ``Authorization`` is the upstream OAuth token and must be
      forwarded, so we keep it.
    - **Legacy delegate servers**: forward when MCP admission marked the
      caller's ``Authorization`` as the upstream token
      (``mcp_forwards_caller_authorization``); otherwise follow the
      delegated OAuth rule below.
    - **Delegated OAuth servers**: the caller's separate ``Authorization`` is
      forwarded only when a distinct ``x-litellm-api-key`` carried
      admission. Without that header the ``Authorization`` *was* the
      admission credential — a virtual key, an IdP JWT, or an SSO / OIDC /
      session token whose ``api_key`` is ``None`` — and must never reach
      the upstream, so it is stripped regardless of the ``api_key`` value.
    - **true_passthrough**: strip when ``Authorization`` is the credential
      admission validated.
    - **Every other mode**: forward. The caller's ``Authorization`` only reaches
      the upstream because the admin listed it in ``extra_headers``.
    """
    if (
        user_api_key_auth is not None
        and user_api_key_auth.mcp_forwards_caller_authorization
        and is_legacy_upstream_delegate(mcp_server)
    ):
        return False
    if _authorization_is_admission_jwt(raw_headers, user_api_key_auth):
        return True
    if mcp_server.auth_type == MCPAuth.oauth2_token_exchange:
        # OBO: the inbound Authorization is the subject token. It is exchanged at the IdP and only the
        # exchanged token is sent upstream, so the raw caller bearer must never be forwarded.
        return True
    if mcp_server.has_client_credentials:
        return True
    if mcp_server.auth_type == MCPAuth.oauth2 and to_server_spec(mcp_server) is not None:
        # Migrated per-user OAuth (authorization_code): the v2 resolver injects the
        # stored token, so a caller-forwarded Authorization must not be forwarded
        # upstream — it would override another user's stored credential. Delegate and
        # pass-through return None from to_server_spec and keep forwarding the bearer.
        return True
    is_delegated_oauth: Final = mcp_server.is_oauth_delegate or (
        mcp_server.auth_type == MCPAuth.oauth2 and mcp_server.delegate_auth_to_upstream
    )
    if not (mcp_server.is_oauth_passthrough or is_delegated_oauth):
        if not mcp_server.is_client_forwarded_token:
            return False
        from litellm.proxy.auth.user_api_key_auth import is_no_auth_dev_mode
        from litellm.proxy.proxy_server import (
            general_settings,  # pyright: ignore[reportUnknownVariableType]  # legacy global is declared as a bare dict
            master_key,
        )

        proxy_general_settings: Final = _GENERAL_SETTINGS_ADAPTER.validate_python(general_settings)
        admission_ran: Final = not is_no_auth_dev_mode(master_key, proxy_general_settings) or (
            user_api_key_auth is not None and user_api_key_auth.authenticated_by_custom_auth
        )
        return admission_ran and (
            _authorization_is_litellm_admission_credential_with_settings(
                raw_headers, user_api_key_auth, proxy_general_settings
            )
        )

    has_explicit_litellm_admission_header: Final = _has_explicit_litellm_admission_header(raw_headers)
    if is_delegated_oauth:
        return not has_explicit_litellm_admission_header or _authorization_is_litellm_admission_credential(
            raw_headers, user_api_key_auth
        )
    return _authorization_is_litellm_admission_credential(raw_headers, user_api_key_auth) or (
        user_api_key_auth is None and not has_explicit_litellm_admission_header
    )


_should_strip_caller_authorization: Final = should_strip_caller_authorization


LITELLM_VIRTUAL_KEY_PREFIX: Final = "sk-"


def _raw_header_value(raw_headers: Mapping[str, str] | None, name: str) -> str | None:
    return next((v for k, v in (raw_headers or {}).items() if isinstance(k, str) and k.lower() == name), None)


def _has_explicit_litellm_admission_header(raw_headers: Mapping[str, str] | None) -> bool:
    """Admission only consumes a non-empty ``x-litellm-api-key``; an empty one falls back to ``Authorization``."""
    return bool(_raw_header_value(raw_headers, "x-litellm-api-key"))


_GENERAL_SETTINGS_ADAPTER: Final = TypeAdapter(Mapping[str, object])


def _authorization_is_litellm_admission_credential(
    raw_headers: Mapping[str, str] | None,
    user_api_key_auth: UserAPIKeyAuth | None,
) -> bool:
    from litellm.proxy.proxy_server import (
        general_settings,  # pyright: ignore[reportUnknownVariableType]  # legacy global is declared as a bare dict
    )

    proxy_general_settings: Final = _GENERAL_SETTINGS_ADAPTER.validate_python(general_settings)
    return _authorization_is_litellm_admission_credential_with_settings(
        raw_headers, user_api_key_auth, proxy_general_settings
    )


def _authorization_is_litellm_admission_credential_with_settings(
    raw_headers: Mapping[str, str] | None,
    user_api_key_auth: UserAPIKeyAuth | None,
    proxy_general_settings: Mapping[str, object],
) -> bool:
    """True when ``Authorization`` carries the LiteLLM key admission validated.

    That is the case when no usable admission header was sent, or when the client repeated the same key in both headers.
    """
    custom_header_name: Final[object | None] = proxy_general_settings.get("litellm_key_header_name")
    custom_admission_header: Final = (
        _raw_header_value(raw_headers, custom_header_name.lower())
        if isinstance(custom_header_name, str) and custom_header_name
        else None
    )
    admission_header: Final = custom_admission_header or _raw_header_value(raw_headers, "x-litellm-api-key")
    authorization: Final = _raw_header_value(raw_headers, "authorization")
    if admission_header and authorization:
        return strip_auth_scheme(authorization, "Bearer") == strip_auth_scheme(admission_header, "Bearer")
    return bool(
        user_api_key_auth
        and (user_api_key_auth.api_key or user_api_key_auth.mcp_authorization_is_admission_credential)
        and not admission_header
    )


def without_admission_authorization(
    raw_headers: Mapping[str, str], user_api_key_auth: UserAPIKeyAuth | None
) -> Mapping[str, str]:
    """Drop ``Authorization`` when it is the dashboard login an inference request was admitted with, so
    neither guardrails nor a server listing it in ``extra_headers`` receive it."""
    if (
        user_api_key_auth is not None
        and user_api_key_auth.mcp_authorization_is_admission_credential
        and _authorization_is_litellm_admission_credential(raw_headers, user_api_key_auth)
    ):
        return {name: value for name, value in raw_headers.items() if name.lower() != "authorization"}
    return raw_headers


def _authorization_is_admission_jwt(
    raw_headers: Mapping[str, str] | None, user_api_key_auth: UserAPIKeyAuth | None
) -> bool:
    return bool(
        user_api_key_auth
        and user_api_key_auth.jwt_claims
        and _authorization_is_litellm_admission_credential(raw_headers, user_api_key_auth)
    )


def _server_auth_header_for(
    server: MCPServer,
    mcp_server_auth_headers: Mapping[str, str | dict[str, str]] | None,
    mcp_auth_header: str | dict[str, str] | None,
) -> str | dict[str, str] | None:
    """Server-specific ``x-mcp-<alias>-authorization`` header, else the deprecated global one."""
    server_specific: Final = (
        lookup_mcp_server_auth_in_headers(
            mcp_server_auth_headers,
            alias=server.alias,
            server_name=server.server_name,
            access_groups=server.access_groups,
        )
        if mcp_server_auth_headers
        else None
    )
    return mcp_auth_header if server_specific is None else server_specific


def _v1_default_key_header(auth_type: MCPAuthType) -> str | None:
    match auth_type:
        case (
            MCPAuth.bearer_token
            | MCPAuth.basic
            | MCPAuth.authorization
            | MCPAuth.oauth2
            | MCPAuth.token
            | MCPAuth.oauth2_token_exchange
        ):
            return "Authorization"
        case MCPAuth.api_key:
            return "X-API-Key"
        case (
            None
            | MCPAuth.none
            | MCPAuth.aws_sigv4
            | MCPAuth.oauth2_id_jag
            | MCPAuth.true_passthrough
            | MCPAuth.oauth_delegate
        ):
            return None
    assert_never(auth_type)  # pragma: no cover


def _v1_key_occupies_authorization(server: MCPServer) -> bool:
    if server.is_byok or not server.authentication_token:
        return False
    default_header: Final = _v1_default_key_header(server.auth_type)
    if default_header is None:
        return False
    return (server.upstream_token_header or default_header).lower() == "authorization"


def _server_key_occupies_authorization(server: MCPServer) -> bool:
    spec: Final = to_server_spec(server)
    if spec is None:
        return _v1_key_occupies_authorization(server)
    return isinstance(spec.config, ApiKeyConfig) and spec.config.header_name.lower() == "authorization"


def _unavailable_tool(name: str, server: MCPServer, definitions: tuple[MCPTool, ...] = ()) -> BlockedTool:
    return BlockedTool(
        name=name,
        reason=f"Tool {name} is unavailable after MCP guardrail checks for server {server.name}.",
        definitions=definitions,
    )


def listed_tools_caller_for(
    server: MCPServer,
    user_api_key_auth: UserAPIKeyAuth | None,
    mcp_auth_header: str | dict[str, str] | None,
    mcp_server_auth_headers: Mapping[str, str | dict[str, str]] | None,
    raw_headers: Mapping[str, str] | None,
    oauth2_headers: Mapping[str, str] | None,
) -> ListedToolsCaller:
    """The caller a tools/call must look its listed entry up under: the same inputs tools/list keyed by."""
    return ListedToolsCaller(
        user_api_key_auth=user_api_key_auth,
        mcp_auth_header=_server_auth_header_for(server, mcp_server_auth_headers, mcp_auth_header),
        raw_headers=raw_headers,
        oauth2_headers=oauth2_headers,
    )


def _admission_identity(
    auth: UserAPIKeyAuth, raw_headers: Mapping[str, str] | None
) -> tuple[str | None, str | None, str | None, str | None, str | None]:
    """The admission identity the served catalog is shaped for: the hashed key, user, team and
    organization, plus the admission credential (``x-litellm-api-key``, else ``Authorization``) of a
    caller admitted with neither a key nor a user."""
    keyless: Final = auth.api_key is None and auth.user_id is None
    credential: Final = (
        _raw_header_value(raw_headers, "x-litellm-api-key") or _raw_header_value(raw_headers, "authorization")
        if keyless
        else None
    )
    return auth.api_key, auth.user_id, auth.team_id, auth.org_id, credential


_format_byok_openapi_auth_header: Final = format_byok_openapi_auth_header


def _openapi_forwarded_extra_headers(
    mcp_server: MCPServer,
    raw_headers: dict[str, str] | None,
    user_api_key_auth: UserAPIKeyAuth | None,
) -> dict[str, str] | None:
    if not mcp_server.extra_headers or not raw_headers:
        return None
    normalized_raw: Final = {str(k).lower(): v for k, v in raw_headers.items() if isinstance(k, str)}
    skip_caller_authorization: Final = should_strip_caller_authorization(
        mcp_server=mcp_server,
        raw_headers=raw_headers,
        user_api_key_auth=user_api_key_auth,
    )
    forwarded: Final[dict[str, str]] = {}
    for header_name in mcp_server.extra_headers:
        if not isinstance(header_name, str):
            continue
        if skip_caller_authorization and header_name.lower() == "authorization":
            continue
        value = normalized_raw.get(header_name.lower())
        if value is not None:
            forwarded[header_name] = value
    return forwarded or None


def resolve_openapi_tool_auth(
    mcp_server: MCPServer,
    mcp_auth_header: str | None,
    mcp_server_auth_headers: Mapping[str, str | dict[str, str]] | None,  # mutable-ok: sink shape
    raw_headers: dict[str, str] | None,  # mutable-ok: sink takes a concrete dict
    user_api_key_auth: UserAPIKeyAuth | None,
) -> tuple[str | None, dict[str, str] | None, str | dict[str, str] | None]:  # mutable-ok: sink shapes
    """The caller's upstream credential for one ``spec_path`` server, for both OpenAPI dispatch arms.

    A per-server ``x-mcp-{alias}-authorization`` wins over the deprecated global / BYOK
    ``mcp_auth_header``, the same precedence ``_call_regular_mcp_tool`` applies, so the OpenAPI and
    managed paths cannot disagree about which credential is authoritative. The two kinds are not
    interchangeable: a per-server value is already a complete header value and is forwarded verbatim,
    while a BYOK credential is a raw secret that takes the server's auth-type prefix. Formatting the
    former would ship ``Bearer Bearer <token>``.

    Returns the ``Authorization`` value to inject, the extra headers to forward, and the credential to
    hand ``resolve_openapi_upstream_auth``, whose passthrough arm reads it via
    ``passthrough_token_from_mcp_auth_header``. The per-server Authorization travels only in the
    credential, never also in the forwarded headers, because the resolver pops Authorization out of
    those and would otherwise have two sources to reconcile.
    """
    if mcp_server.uses_auth_profile:
        return None, None, None
    forwarded: Final = _openapi_forwarded_extra_headers(mcp_server, raw_headers, user_api_key_auth)
    per_server: Final = (
        lookup_mcp_server_auth_in_headers(
            mcp_server_auth_headers,
            alias=mcp_server.alias,
            server_name=mcp_server.server_name,
            access_groups=mcp_server.access_groups,
        )
        if mcp_server_auth_headers
        else None
    )

    if isinstance(per_server, dict):
        authorization: Final = next((v for k, v in per_server.items() if k.lower() == "authorization"), None)
        merged: Final = merge_mcp_headers(
            extra_headers=forwarded, static_headers=without_header(per_server, DEFAULT_CREDENTIAL_HEADER)
        )
        if authorization is None:
            byok: Final = format_byok_openapi_auth_header(mcp_server, mcp_auth_header) if mcp_auth_header else None
            return byok, merged, mcp_auth_header
        return authorization, merged, per_server
    if isinstance(per_server, str) and per_server:
        return per_server, forwarded, per_server
    if mcp_auth_header:
        return format_byok_openapi_auth_header(mcp_server, mcp_auth_header), forwarded, mcp_auth_header
    return None, forwarded, None


_resolve_openapi_tool_auth: Final = resolve_openapi_tool_auth


async def _resolve_byok_mcp_auth_header(
    mcp_server: MCPServer,
    user_api_key_auth: UserAPIKeyAuth | None,
    mcp_auth_header: str | None,
) -> str | None:
    """Resolve BYOK credential for tool calls that bypass ``execute_mcp_tool``."""
    if not mcp_server.is_byok:
        return mcp_auth_header

    from litellm.proxy.mcp_server.operations import (
        _check_byok_credential,
        _get_byok_credential,
    )

    if not mcp_auth_header:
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
        return byok_cred

    await _check_byok_credential(mcp_server, user_api_key_auth)
    return mcp_auth_header


def _catalog_auth_header(
    mcp_auth_header: str | dict[str, str] | None,
    catalog_auth_header: str | dict[str, str] | None | EllipsisType,
) -> str | dict[str, str] | None:
    """The header the client supplied, which keys the caller's catalog slot on both tools/list and
    tools/call. A caller that already swapped a stored BYOK credential into ``mcp_auth_header`` passes
    the client's value explicitly, since the stored credential must never be read to find the slot."""
    return mcp_auth_header if catalog_auth_header is ... else catalog_auth_header


def client_forwarded_authorization_headers(
    mcp_server: MCPServer,
    oauth2_headers: dict[str, str] | None,
    raw_headers: dict[str, str] | None,
    user_api_key_auth: UserAPIKeyAuth | None,
) -> dict[str, str] | None:
    """Egress headers for the client-forwarded-token modes (``true_passthrough`` / ``oauth_delegate``).

    Forwards the caller's ``Authorization`` to the upstream, stripped when
    ``_should_strip_caller_authorization`` says it was consumed as the LiteLLM admission key. Shared by
    ``_call_regular_mcp_tool`` and ``server.py``'s ``_prepare_mcp_server_headers`` so the two egress
    paths cannot drift, mirroring the ``_should_strip_caller_authorization`` split.
    """
    extra_headers: Final = oauth2_headers.copy() if oauth2_headers else None
    if extra_headers and should_strip_caller_authorization(
        mcp_server=mcp_server,
        raw_headers=raw_headers,
        user_api_key_auth=user_api_key_auth,
    ):
        return without_header(extra_headers, DEFAULT_CREDENTIAL_HEADER)
    return extra_headers


_client_forwarded_authorization_headers: Final = client_forwarded_authorization_headers


async def _materialize_auth_headers(auth: httpx2.Auth | None) -> dict[str, str] | None:
    """Extract the header a resolved ``httpx2.Auth`` would set, as a plain dict, or None.

    OpenAPI tool closures egress through ``AsyncHTTPHandler`` methods that accept headers but no
    ``auth``, so a resolved credential must be materialized into a header value. Driving one step
    of the auth's own flow (against a throwaway request that is never sent) keeps this generic
    across every auth shape without per-class branching; ``header_name`` is the resolver-arm
    convention for "this auth sets a header" (``NoOpAuth`` has none and yields nothing to apply).
    The materialized value is point-in-time: flow behaviors past the first request, like the M2M
    one-shot 401 refetch, do not apply on this arm.
    """
    if auth is None:
        return None
    header_name: Final = getattr(auth, "header_name", None)
    if not isinstance(header_name, str) or not header_name:
        return None
    probe: Final = httpx2.Request("GET", "http://localhost/")
    flow: Final = auth.async_auth_flow(probe)
    try:
        first_request: Final = await flow.__anext__()
    except StopAsyncIteration:
        return None
    finally:
        await flow.aclose()
    header_value: Final = first_request.headers.get(header_name)
    return {header_name: header_value} if header_value else None


def is_legacy_upstream_delegate(server: MCPServer) -> bool:
    """True for an interactive ``auth_type=oauth2`` server with ``delegate_auth_to_upstream=true``, whose
    caller ``Authorization`` is the upstream token. The flow is resolved, not read from the column, so an
    unstamped M2M-shaped row stays excluded: its stored client credentials drive egress, and admitting it
    anonymously would let any caller act as LiteLLM's service account."""
    return (
        server.auth_type == MCPAuth.oauth2
        and server.delegate_auth_to_upstream is True
        and MCPServerManager.effective_oauth2_flow(server) != "client_credentials"
    )


def has_upstream_auth_boundary(server: MCPServer | None) -> bool:
    """True when an upstream server can check the caller itself: any non-stdio server, or every
    server once general_settings.mcp_stdio_true_passthrough_key_sign_in is false."""
    from litellm.proxy.proxy_server import (
        general_settings,  # pyright: ignore[reportUnknownVariableType]  # proxy global has untyped settings
    )

    return (server is not None and server.transport != MCPTransport.stdio) or (
        general_settings.get("mcp_stdio_true_passthrough_key_sign_in", True) is False  # pyright: ignore[reportUnknownMemberType]  # untyped settings
    )


def _consumes_caller_authorization(server: MCPServer) -> bool:
    """True when this server's egress forwards the caller's request-wide ``Authorization`` upstream:
    the client-forwarded token modes, legacy OAuth pass-through, and legacy upstream-delegated
    interactive oauth2. An unstamped oauth2 row (flow column not yet backfilled) reads as a consumer,
    which errs toward suppression — the fail-safe direction."""
    if server.is_true_passthrough or server.is_oauth_delegate or server.is_oauth_passthrough:
        return True
    return (
        server.auth_type == MCPAuth.oauth2
        and getattr(server, "delegate_auth_to_upstream", False) is True
        and not server.has_client_credentials
    )


_REGISTRY_DUMP_SECRET_FIELDS: Final = frozenset(
    {
        "auth_profiles",
        "authentication_token",
        "client_secret",
        "client_private_key",
        "id_jag_resource_client_secret",
        "aws_secret_access_key",
        "aws_session_token",
    }
)


def _redacted_registry_dump(servers: dict[str, MCPServer]) -> dict[str, dict[str, str]]:
    """A JSON-safe view of the server registry with credential fields masked, for debug logging.

    The registry holds long-lived secrets as plain strings (the static token, OAuth client secret,
    the ID-JAG signing key, AWS keys); dumping them verbatim hands the gateway's client identity to
    anyone who can read debug logs.
    """
    dumps: dict[str, dict[str, object]] = {server_id: server.model_dump() for server_id, server in servers.items()}
    return {
        server_id: {
            field: ("**REDACTED**" if field in _REGISTRY_DUMP_SECRET_FIELDS and value is not None else str(value))
            for field, value in dump.items()
        }
        for server_id, dump in dumps.items()
    }


def caller_authorization_fans_out(
    server: MCPServer,
    scope_servers: Sequence[MCPServer] | None,
) -> bool:
    """True when forwarding the caller's request-wide ``Authorization`` to ``server`` inside a
    listing fan-out would replay one credential against multiple upstreams: another server in the
    scope also consumes it (RFC 9700 cross-resource replay). ``scope_servers`` is None for
    explicitly-addressed operations (tool call, get_prompt, single-server routes), where the client
    named the one target and the gateway is not choosing recipients. An aggregate read_resource passes
    its scope because the gateway picks the owner from listings."""
    if scope_servers is None:
        return False
    return any(
        other is not None and other.server_id != server.server_id and _consumes_caller_authorization(other)
        for other in scope_servers
    )


_caller_authorization_fans_out: Final = caller_authorization_fans_out


def _extract_upstream_auth_failure(
    exc: BaseException,
) -> tuple[int, str | None] | None:
    """The upstream 401/403 and its ``WWW-Authenticate`` header from the exception tree, or ``None``.

    Delegates to the shared traversal in ``faults`` so every consumer (tool listing,
    tool calls, the connect-time probe) selects the same response with the same deliberate order:
    explicit ``raise ... from`` causes first, ExceptionGroup members in raise order, the incidental
    ``__context__`` chain last. A response raised while handling the real failure can therefore never
    shadow the causal one."""
    return upstream_auth_challenge(exc)


_TOKEN_RECHECK_SECONDS: Final = 5.0
_TOKEN_RECHECK_RESERVE_SECONDS: Final = 1.0


async def _upstream_still_lists_tools(client: MCPClient, seconds_left: float) -> bool:
    """Whether the upstream answers a fresh listing with the token it just refused on one tool call.

    A server that refuses a single tool with 401 has not rejected the token, so signing in again cannot help.
    ``seconds_left`` is what remains of the tool call's own timeout: the recheck stops early enough that the
    401 still goes out, and is skipped when no time is left for it."""
    budget: Final = min(_TOKEN_RECHECK_SECONDS, seconds_left - _TOKEN_RECHECK_RESERVE_SECONDS)
    if budget <= 0:
        return False
    try:
        with anyio.fail_after(budget):
            await client.list_tools_page(PaginatedRequestParams())
    except Exception:  # noqa: BLE001  # a recheck that fails for any reason keeps the sign-in challenge
        return False
    return True


def _upstream_failure_suffix(exc: BaseException) -> str:
    detail: Final = describe_upstream_http_failure(exc)
    return f"\n  upstream exchange: {detail}" if detail else ""


def _challenge_rejected_forwarded_read(server: MCPServer, error: BaseException) -> None:
    """Ask the client to sign in again when the upstream answered a read with 401 to its own token."""
    if not server.is_client_forwarded_token or server.spec_path:
        return
    response: Final = get_scope_response()
    failure: Final = _extract_upstream_auth_failure(error)
    if response is not None and failure is not None and failure[0] == 401:
        response.deny(MCPUpstreamAuthError(401, None, server.name, client_reauth=True))


async def _note_scope_refusal(
    server: MCPServer, user_api_key_auth: UserAPIKeyAuth | None, error: BaseException
) -> None:
    """Note a provider's scope refusal on the caller's grant, so her next connect goes back to the provider."""
    from litellm.proxy.mcp_server.db import record_oauth_scope_refusal  # noqa: PLC0415  # circular import
    from litellm.proxy.proxy_server import prisma_client  # noqa: PLC0415  # circular import

    managed_per_user: Final = server.is_gateway_managed_oauth2 and server.needs_user_oauth_token
    refused_scope: Final = upstream_insufficient_scope(error) if managed_per_user else None
    user_id: Final = user_api_key_auth.user_id if user_api_key_auth is not None else None
    if refused_scope is None or not user_id or prisma_client is None:
        return
    try:
        await record_oauth_scope_refusal(prisma_client, user_id, server.server_id, refused_scope)
    except Exception as exc:  # noqa: BLE001  # the challenge still goes out when the note cannot be written
        verbose_logger.warning("Failed to note an MCP scope refusal (%s)", type(exc).__name__)


def _obo_retry_applies(server: MCPServer, subject_token: str | None) -> bool:
    """Whether an upstream 401/403 should invalidate the minted credential and retry once.

    ``oauth2_token_exchange`` can only mint from an inbound subject token, so with no token there is
    nothing to re-mint and the plain single call is correct. ``oauth2_id_jag`` also sources its
    subject from the identity assertion stored for the user at SSO login, so it qualifies whether or
    not the caller presented a token of its own; gating it on the inbound token would leave a
    store-sourced bearer un-invalidated and replayed until its TTL.
    """
    if server.auth_type == MCPAuth.oauth2_id_jag:
        return True
    return server.auth_type == MCPAuth.oauth2_token_exchange and bool(subject_token)


def warn_on_server_name_fields(
    *,
    server_id: str,
    alias: str | None,
    server_name: str | None,
):
    def _warn(field_name: str, value: str | None) -> None:
        if not value:
            return
        result: Final = validate_tool_name(value)
        if result.is_valid:
            return

        warning_text: Final = "; ".join(result.warnings) if result.warnings else "Validation failed"
        verbose_logger.warning(
            "MCP server '%s' has invalid %s '%s': %s",
            server_id,
            field_name,
            value,
            warning_text,
        )

    _warn("alias", alias)
    _warn("server_name", server_name)


def warn_on_shared_identifier_prefixes(servers: Iterable[MCPServer]) -> None:
    """Warn once per identifier that several servers share.

    ``get_server_prefix`` resolves alias first, so two servers sharing a
    lowercased ``alias or server_name`` publish the same tool prefix and calls
    routed by that prefix are ambiguous. A write-time uniqueness check keeps
    new collisions out; this surfaces the ones already stored.
    """
    pairs: Final = tuple(
        ((server.alias or server.server_name or "").lower(), server.server_id)
        for server in servers
        if server.alias or server.server_name
    )
    groups: Final = MappingProxyType(
        {
            identifier: tuple(sorted(server_id for key, server_id in pairs if key == identifier))
            for identifier in frozenset(key for key, _server_id in pairs)
        }
    )
    for identifier, server_ids in groups.items():
        if len(server_ids) > 1:
            verbose_logger.warning(
                "MCP servers %s share the identifier '%s'; tool routing for that prefix is ambiguous. "
                "Rename or delete all but one.",
                sorted(server_ids),
                identifier,
            )


def _warn_overlapping_tool_policies(server: MCPServer) -> None:
    overlapping_tools: Final = tuple(
        entry
        for entry in server.allowed_tools or ()
        if any(
            match_known_tool_name(name, server, server.disallowed_tools or ()) is not None
            for name in (entry, strip_known_server_prefix(entry, server))
        )
    )
    if overlapping_tools:
        verbose_logger.warning(
            "MCP server %s has entries in both allowed_tools and disallowed_tools: %s. "
            "disallowed_tools takes precedence; matching tools will be blocked.",
            server.name,
            ", ".join(overlapping_tools),
        )


def _warn_unknown_server_guardrails(server: MCPServer) -> None:
    reason: Final = unresolved_guardrails_reason(server)
    if reason is not None:
        verbose_logger.warning(
            "%s. Its tools are refused until each one is loaded with an MCP mode. "
            "Guardrails added through the UI load after this check.",
            reason,
        )
        return
    skipped: Final = guardrails_skipped_on_openapi_tools(server)
    if skipped:
        verbose_logger.warning(
            "MCP server %s lists %s, which run only during_mcp_call. On /mcp and REST its OpenAPI tools have no "
            "during-call phase, so those calls skip these checks.",
            server.name,
            ", ".join(skipped),
        )


def _warn_legacy_delegate_auth_if_applicable(server: MCPServer, *, source: str) -> None:
    """Point legacy delegated OAuth configurations at the client-forwarded replacements."""
    if not is_legacy_upstream_delegate(server):
        return
    label: Final = get_server_prefix(server)
    verbose_logger.warning(
        "MCP server %r (id=%s, source=%s) uses deprecated auth_type=oauth2 with "
        "delegate_auth_to_upstream=true. It still works: a caller without a LiteLLM credential is "
        "admitted anonymously and its upstream token is forwarded. Migrate to auth_type=true_passthrough "
        "or auth_type=oauth_delegate.",
        label,
        server.server_id,
        source,
    )


def _warn_config_id_jag_server_outruns_sso(server: MCPServer) -> None:
    if server.auth_type != MCPAuth.oauth2_id_jag:
        return
    gap: Final = id_jag_assertion_capture_gap_at_startup()
    if gap is None:
        return
    verbose_logger.warning(
        "MCP server %r (id=%s, source=config) is declared with auth_type=oauth2_id_jag, but %s.",
        get_server_prefix(server),
        server.server_id,
        gap,
    )


def _stored_events_config(value: object) -> MCPServerEventsConfig | None:
    if isinstance(value, MCPServerEventsConfig):
        return value
    if not isinstance(value, (str, Mapping)) or not value:
        return None
    try:
        return (
            MCPServerEventsConfig.model_validate_json(value)
            if isinstance(value, str)
            else MCPServerEventsConfig.model_validate(value)
        )
    except ValidationError:
        verbose_logger.warning("Ignoring an unreadable MCP server events configuration")
        return None


def _deserialize_json_dict(data: str | _StringMap | None) -> dict[str, str] | None:
    """
    Deserialize optional JSON mappings stored in the database.

    Accepts values kept as JSON strings or materialized dictionaries and
    returns None when the input is empty or cannot be decoded.
    """
    if not data:
        return None

    if isinstance(data, str):
        try:
            return json.loads(data)
        except (json.JSONDecodeError, TypeError):
            # If it's not valid JSON, return as-is (shouldn't happen but safety)
            return None
    else:
        # Already a dictionary
        return data


def _deserialize_json_list(data: object) -> _EnvVarList | None:
    """Deserialize a JSON array stored in the DB (``env_vars`` and friends).

    Returns ``None`` for empty / null / unparseable input. Accepts strings
    (raw JSON), already-materialized lists of dicts, and lists of Pydantic
    models (Prisma may hydrate a JSON column such as ``env_vars`` into
    ``MCPEnvVar`` objects); model entries are normalized to plain dicts so
    downstream consumers expecting ``List[Dict[str, Any]]`` validate.
    """
    if data is None or data == "" or data == []:
        return None
    if isinstance(data, str):
        try:
            parsed: Final = _UNTYPED_VALUE.validate_python(json.loads(data))
        except (json.JSONDecodeError, TypeError):
            return None
        data = parsed
    if not isinstance(data, list):
        return None
    return [item.model_dump(mode="json") if hasattr(item, "model_dump") else item for item in data]


def _config_description_as_text(raw_description: object) -> str | None:
    """Return a config file ``description`` as text.

    YAML parses unquoted values like ``2024``, ``true`` or a date as
    non-string types, which ``MCPServer`` rejects. A ``!!binary`` value
    arrives as bytes and is decoded, since ``str()`` would give ``b'...'``.
    """
    if raw_description is None:
        return None
    if isinstance(raw_description, bytes):
        return raw_description.decode("utf-8", errors="replace")
    return str(raw_description)


def _normalize_mcp_server_cost_info(mcp_info: MCPInfo) -> None:
    """Coerce ``mcp_server_cost_info`` numeric fields to ``float`` at ingest.

    YAML 1.1 parses scientific notation without a decimal point (e.g.
    ``7e-05``) as a string, and ``MCPServerCostInfo`` is a TypedDict with no
    runtime validation, so string-typed costs flow through to the UI and
    crash its ``.toFixed`` formatting. Values that cannot be coerced are
    dropped with a warning instead of failing the server load.
    """
    cost_info: Final = mcp_info.get("mcp_server_cost_info")
    if not isinstance(cost_info, dict):
        return

    server_name: Final = mcp_info.get("server_name")
    normalized: Final = dict(cost_info)

    default_cost: Final = normalized.get("default_cost_per_query")
    if default_cost is not None:
        try:
            normalized["default_cost_per_query"] = float(default_cost)
        except (TypeError, ValueError):
            verbose_logger.warning(
                "MCP server '%s' has non-numeric default_cost_per_query %r; ignoring it",
                server_name,
                default_cost,
            )
            del normalized["default_cost_per_query"]

    tool_costs: Final = normalized.get("tool_name_to_cost_per_query")
    if isinstance(tool_costs, dict):
        normalized_tool_costs: Final = {}
        for tool_name, cost in tool_costs.items():
            try:
                normalized_tool_costs[tool_name] = float(cost)
            except (TypeError, ValueError):
                verbose_logger.warning(
                    "MCP server '%s' has non-numeric cost %r for tool '%s'; ignoring it",
                    server_name,
                    cost,
                    tool_name,
                )
        normalized["tool_name_to_cost_per_query"] = normalized_tool_costs

    mcp_info["mcp_server_cost_info"] = normalized


def _create_sampling_callback(
    user_api_key_auth: UserAPIKeyAuth | None = None,
    raw_headers: Mapping[str, str] | None = None,
    client_ip: str | None = None,
    operation_context: OperationContext | None = None,
    slot_lender: "RequestRateLimiterStash | None" = None,
):
    if not MCP_SAMPLING_AVAILABLE:
        return None
    from litellm.proxy.mcp_server.legacy_callbacks import create_sampling_callback

    return create_sampling_callback(user_api_key_auth, raw_headers, client_ip, operation_context, slot_lender)


def _create_elicitation_callback(timeout: float | None = None):
    if not MCP_ELICITATION_AVAILABLE:
        return None
    from litellm.proxy.mcp_server.legacy_callbacks import create_elicitation_callback

    return create_elicitation_callback(timeout=timeout)


def _mcp_discovery_cache_ttl() -> float:
    raw: Final = os.environ.get("LITELLM_MCP_DISCOVERY_CACHE_TTL", "60")
    try:
        ttl: Final = float(raw)
    except ValueError:
        verbose_logger.warning("Invalid LITELLM_MCP_DISCOVERY_CACHE_TTL; using 60 seconds")
        return 60.0
    if not math.isfinite(ttl) or ttl < 0:
        verbose_logger.warning("Invalid LITELLM_MCP_DISCOVERY_CACHE_TTL; using 60 seconds")
        return 60.0
    return ttl


_TOOL_LIST_ENTRY_LIMIT_KB: Final = 1024


class _UpstreamToolListing(BaseModel):
    model_config = ConfigDict(frozen=True)

    page: ListToolsResult
    ttl_ms: int
    upstream_instructions: str | None

    @classmethod
    def fetched_by(cls, client: MCPClient, page: ListToolsResult) -> Self:
        declared: Final[object] = getattr(client, "_last_initialize_instructions", None)
        return cls(page=page, ttl_ms=page.ttl_ms, upstream_instructions=declared if isinstance(declared, str) else None)

    def is_whole(self) -> bool:
        return not self.page.next_cursor

    def page_to_serve(self) -> ListToolsResult:
        if self.ttl_ms == self.page.ttl_ms:
            return self.page
        return self.page.model_copy(update={"ttl_ms": self.ttl_ms})


def _tool_page_cursor(params: PaginatedRequestParams | None) -> tuple[str | None] | None:
    return None if params is None else (params.cursor,)


def _mcp_tools_list_cache_ttl() -> int | None:
    raw: Final = os.environ.get("LITELLM_MCP_TOOLS_LIST_CACHE_TTL")
    if raw is None:
        return None
    try:
        ttl: Final = int(raw)
    except ValueError:
        verbose_logger.warning("Invalid LITELLM_MCP_TOOLS_LIST_CACHE_TTL; ignoring it")
        return None
    if not 0 <= ttl <= MAX_TOOLS_LIST_CACHE_TTL_SECONDS:
        verbose_logger.warning("Invalid LITELLM_MCP_TOOLS_LIST_CACHE_TTL; ignoring it")
        return None
    return ttl


def _listing_task_was_cancelled(error: asyncio.CancelledError) -> bool:
    """The MCP client raises its own CancelledError(SESSION_CLEANUP_TIMEOUT_MESSAGE) when a session's
    teardown outlives its budget while the listing task keeps running. That one is the server's fault,
    anything else is a real cancellation."""
    return error.args != (SESSION_CLEANUP_TIMEOUT_MESSAGE,)


class _InternalNetworkSettings(Protocol):
    def get(self, key: Literal["mcp_internal_ip_ranges"], /) -> list[str] | None: ...


_Gathered = TypeVar("_Gathered")


async def _gather_before_relaying_url_elicitation(tasks: Sequence[asyncio.Task[_Gathered]]) -> Sequence[_Gathered]:
    try:
        return await asyncio.gather(*tasks)
    except Exception as error:
        if not is_url_elicitation_required(error):
            raise
        settled: Final = await asyncio.gather(*tasks, return_exceptions=True)
        rejection: Final = next(
            (outcome for outcome in settled if isinstance(outcome, BaseException) and outcome is not error), None
        )
        if rejection is None:
            raise
        raise rejection from None


class MCPServerManager:
    _STDIO_ENV_TEMPLATE_PATTERN = STDIO_ENV_TEMPLATE_PATTERN

    @staticmethod
    def _explicit_oauth2_flow(
        oauth2_flow: str | None,
    ) -> Literal["client_credentials", "authorization_code"] | None:
        """DB rows persist their flow (write-time stamps plus the startup backfill) and
        config servers must declare it (validated at load), so both builds read the
        value verbatim: unknown or null resolves to None, which
        ``needs_user_oauth_token`` already treats as interactive. Field-shape inference
        survives only in the request-time security helpers (``effective_oauth2_flow`` /
        ``resolve_oauth2_flow_for_request``).
        """
        if oauth2_flow in ("client_credentials", "authorization_code"):
            return cast(Literal["client_credentials", "authorization_code"], oauth2_flow)
        return None

    @staticmethod
    def effective_oauth2_flow(server: "MCPServer") -> Literal["client_credentials", "authorization_code"] | None:
        """The oauth2_flow a security decision must use for ``server`` this request.

        Column-first, shape-fallback: a stamped row returns its explicit value; an
        unstamped (null) row whose fields carry the M2M shape resolves to
        ``client_credentials`` so it is treated as M2M and fails closed. Every
        security-sensitive reader (anonymous-delegate allowlist and gate, egress flow
        resolution) goes through this one helper rather than reading the bare
        ``has_client_credentials`` column, which is unreliable for null rows.
        """
        return resolve_configured_oauth2_flow(
            auth_type=server.auth_type,
            oauth2_flow=server.oauth2_flow,
            token_url=server.token_url,
            authorization_url=server.authorization_url,
            client_id=server.client_id,
            client_secret=server.client_secret,
        )

    @staticmethod
    def resolve_oauth2_flow_for_request(server: "MCPServer") -> "MCPServer":
        """Return ``server`` with its effective oauth2_flow applied, for egress paths.

        A stamped row is returned unchanged (its effective flow equals the stored value).
        An unstamped M2M-shape row is returned as a per-request copy carrying
        ``oauth2_flow=client_credentials`` so downstream ``has_client_credentials`` /
        ``needs_user_oauth_token`` compute correctly and the stored client credentials are
        used instead of forwarding the caller's Authorization. Use this at every point that
        resolves an allowed server id into an ``MCPServer`` for a tool call or listing.
        """
        effective: Final = MCPServerManager.effective_oauth2_flow(server)
        if effective is None or effective == server.oauth2_flow:
            return server
        verbose_logger.warning(
            "MCP server %s has no persisted oauth2_flow but matches the %s shape; using the "
            "inferred flow for this request. The startup backfill leaves this ambiguous M2M "
            "shape unstamped on purpose, so it will NOT self-heal: set oauth2_flow explicitly "
            "in the dashboard or via PUT /v1/mcp/server (client_credentials for M2M, or "
            "authorization_code after an interactive sign-in).",
            server.server_id,
            effective,
        )
        return server.model_copy(update={"oauth2_flow": effective})

    @staticmethod
    def _obo_needs_endpoint_discovery(
        auth_type: MCPAuthType | None,
        token_exchange_endpoint: str | None,
        token_url: str | None,
    ) -> bool:
        """An ``oauth2_token_exchange`` server with no configured token endpoint can have it
        discovered (RFC 9728 -> RFC 8414) the same way the ``oauth2`` flow already does; an explicitly
        configured ``token_exchange_endpoint``/``token_url`` wins and skips the discovery round-trip.
        """
        return auth_type == MCPAuth.oauth2_token_exchange and not (token_exchange_endpoint or token_url)

    def __init__(
        self,
        cred_provider: UpstreamCredentialProvider | None = None,
        per_user_oauth_token_store: ReactiveOAuthTokenStore | None = None,
        per_user_token_cache: MCPPerUserTokenCache | None = None,
        discovery_clock: Callable[[], float] = time.monotonic,
        upstream_transport: httpx2.AsyncBaseTransport | None = None,
    ):
        self._per_user_oauth_token_store = per_user_oauth_token_store or LazyPerUserOAuthTokenStore(
            self.get_mcp_server_by_id
        )
        self._per_user_token_cache = per_user_token_cache or mcp_per_user_token_cache
        self._cred_provider = cred_provider or UpstreamCredentialProvider(
            oauth_token_store=self._per_user_oauth_token_store,
            token_exchanger=build_token_exchanger(),
        )
        self._upstream_transport: httpx2.AsyncBaseTransport | None = upstream_transport
        discovery_ttl: Final = _mcp_discovery_cache_ttl()
        self._prompt_discovery_cache = _DiscoveryCache[ListPromptsResult](
            discovery_ttl, discovery_clock, TypeAdapter(ListPromptsResult)
        )
        self._resource_discovery_cache = _DiscoveryCache[ListResourcesResult](
            discovery_ttl, discovery_clock, TypeAdapter(ListResourcesResult)
        )
        self._template_discovery_cache = _DiscoveryCache[ListResourceTemplatesResult](
            discovery_ttl, discovery_clock, TypeAdapter(ListResourceTemplatesResult)
        )
        self._tool_discovery_cache = _DiscoveryCache[_UpstreamToolListing](
            discovery_ttl,
            discovery_clock,
            TypeAdapter(_UpstreamToolListing),
            max_entry_kb=_TOOL_LIST_ENTRY_LIMIT_KB,
            storable=_UpstreamToolListing.is_whole,
        )
        self._list_caching_enabled = discovery_ttl > 0
        self._tools_list_cache_ttl = _mcp_tools_list_cache_ttl()
        from litellm.proxy.mcp_server.catalog import CatalogSnapshots

        self.catalog = CatalogSnapshots(self)
        self.registry: dict[str, MCPServer] = {}
        self._upstream_sessions: dict[_UpstreamSessionKey, PersistentMCPSession] = {}  # mutable-ok: session registry
        self._retiring_upstream_sessions: list[tuple[str, PersistentMCPSession]] = []  # mutable-ok: session registry
        self._live_gateway_sessions: frozenset[str] = frozenset()
        self._openapi_health_probes: Callable[[str], _OpenAPIHealthProbe] = lru_cache(maxsize=128)(_OpenAPIHealthProbe)
        self.config_mcp_servers: dict[str, MCPServer] = {}
        self.config_mcp_toolsets: Mapping[str, MCPToolset] = MappingProxyType({})
        self._loaded_config_mcp_toolsets: Mapping[str, MCPToolset] = MappingProxyType({})
        self._config_toolset_conflicts: _ConfigToolsetConflicts = _ConfigToolsetConflicts()
        self._config_toolsets_read_failing: bool = False
        self._lens_fallback: BuiltinLensServer | None = None
        """
        eg.
        [
            "server-1": {
                "name": "zapier_mcp_server",
                "url": "https://actions.zapier.com/mcp/<your-api-key>/sse"
                "transport": "sse",
                "auth_type": "api_key"
            },
            "uuid-2": {
                "name": "google_drive_mcp_server",
                "url": "https://actions.zapier.com/mcp/<your-api-key>/sse"
            }
        ]
        """

        # Per-server outbound tool-call concurrency limiters, lazily created from
        # each server's max_concurrent_requests. Keyed by server_id so the cap
        # survives the registry atomic-swap on config reload; a missing key means
        # the server has no configured limit. The limit is cached alongside the
        # semaphore so an edited limit rebuilds it instead of keeping the old cap
        # until restart.
        self._server_call_semaphores: dict[str, tuple[int, asyncio.Semaphore]] = {}
        self.published_tool_routes: dict[str, str] = {}
        """
        {
            "gmail_send_email": "zapier_mcp_server",
        }
        """
        self._listed_tools: Final = ListedToolsCache(discovery_clock)
        self._known_tool_prefixes_of: tuple[Mapping[str, MCPServer], frozenset[str]] | None = None
        self._upstream_initialize_instructions_by_server_id: dict[str, str] = {}
        # Per-server monotonic timestamp of last upstream prefetch attempt (success,
        # empty result, or failure). Used to throttle re-probes for servers that do
        # not return instructions, and to apply a short cooldown after failures.
        self._upstream_initialize_instructions_probed_at: dict[str, float] = {}
        # Kept across catalog reloads, which run more often than the cooldown lasts.
        self._initialize_listing_unanswered_at: Final[dict[str, float]] = {}  # mutable-ok: last time per server
        self._abandoned_initialize_listings: Final[set[asyncio.Future[None]]] = set()  # mutable-ok: keeps tasks alive
        # Last set of config server ids found shadowed by database rows. reload_servers_from_database
        # runs on the config-reload timer, so this keeps a standing misconfiguration from re-logging
        # the same warning every interval; a change in the set logs again.
        self._catalog_alert_signatures: Mapping[tuple[str, AlertType], str] = MappingProxyType({})
        self._oauth_discovery_on_startup = _mcp_oauth_discovery_on_startup_enabled()
        self._oauth_discovery_generation_counter = 0
        self._oauth_discovery_slots: tuple[_OAuthDiscoverySlot, ...] = ()

    def oauth_discovery_slot(self, server_id: str) -> _OAuthDiscoverySlot | None:
        return next((slot for slot in self._oauth_discovery_slots if slot.server_id == server_id), None)

    def _remove_oauth_discovery_slot(self, server_id: str) -> None:
        self._oauth_discovery_slots = tuple(slot for slot in self._oauth_discovery_slots if slot.server_id != server_id)

    def _store_oauth_discovery_slot(self, slot: _OAuthDiscoverySlot) -> None:
        self._oauth_discovery_slots = (
            *(existing for existing in self._oauth_discovery_slots if existing.server_id != slot.server_id),
            slot,
        )

    def _set_oauth_discovery_deferred(self, server_id: str, discovery_deferred: bool) -> None:
        previous: Final = self.oauth_discovery_slot(server_id)
        self._remove_oauth_discovery_slot(server_id)
        if previous is not None and previous.task is not None and not previous.task.done():
            previous.task.cancel()
        if discovery_deferred:
            self._oauth_discovery_generation_counter += 1
            self._store_oauth_discovery_slot(
                _OAuthDiscoverySlot(
                    server_id=server_id,
                    generation=self._oauth_discovery_generation_counter,
                )
            )

    def invalidate_oauth_discovery_state(self, server_id: str) -> None:
        previous: Final = self.oauth_discovery_slot(server_id)
        self._remove_oauth_discovery_slot(server_id)
        if previous is not None and previous.task is not None and not previous.task.done():
            previous.task.cancel()

    def _registered_server(self, server: MCPServer) -> MCPServer:
        return self.registry.get(server.server_id) or self.config_mcp_servers.get(server.server_id) or server

    async def _delegate_endpoint_allowed(self, url: str | None, origin: str) -> bool:
        try:
            if not url or self._is_same_authority_metadata_url(url, origin):
                return True
            validated, _ = await asyncio.to_thread(validate_url, url)
        except ValueError:
            return False
        return validated == url

    async def _delegate_resource_metadata(self, server: MCPServer) -> Mapping[str, object]:
        from litellm.proxy.mcp_server import discoverable_endpoints  # noqa: PLC0415  # circular import

        fetch: Final = discoverable_endpoints.fetch_upstream_oauth_protected_resource(server)
        if not server.issuer_is_anchored:
            return await asyncio.wait_for(fetch, timeout=MCP_METADATA_TIMEOUT) or {}
        with anyio.move_on_after(MCP_METADATA_TIMEOUT / 2):
            return await fetch or {}
        return {}

    async def _discover_delegate_endpoints(self, server: MCPServer) -> MCPOAuthMetadata | None:
        doc: Final = await self._delegate_resource_metadata(server)
        deadline: Final = anyio.current_time() + MCP_METADATA_TIMEOUT
        anchor: Final = server.issuer if server.issuer_is_anchored else None
        advertised: Final = as_object_list(doc.get("authorization_servers")) or ()
        issuers: Final = (anchor,) if anchor else tuple(url for url in advertised if isinstance(url, str))
        scopes: Final = self._extract_scopes(doc.get("scopes_supported"))
        origin: Final = anchor or server.url or ""
        for index, issuer in enumerate(issuers):
            budget = _discovery_time_share(deadline, len(issuers) - index) if not anchor else None
            with anyio.move_on_after(budget) as attempt:
                url_deadline = attempt.deadline if len(issuers) > 1 else math.inf
                selected = await self._select_delegate_issuer(server, issuer, origin, anchor, url_deadline)
                if selected is not None:
                    return selected.model_copy(update={"scopes": scopes}) if anchor or scopes else selected
        return None

    async def _select_delegate_issuer(
        self, server: MCPServer, issuer: str, origin: str, anchor: str | None, deadline: float
    ) -> MCPOAuthMetadata | None:
        async for oauth in self._iter_authorization_server_metadata(
            issuer, origin, require_issuer=anchor, match_if_present=anchor is None, deadline=deadline
        ):
            if not _endpoints_corroborate_authorization_url(oauth.authorization_url, server.authorization_url):
                continue
            merged = self._merge_discovered_oauth_metadata(server, oauth)
            if oauth_endpoints_unresolved(merged):
                continue
            if not await self._delegate_endpoint_allowed(merged.authorization_url, origin):
                continue
            if not await self._delegate_endpoint_allowed(merged.token_url, origin):
                continue
            allowed = await self._delegate_endpoint_allowed(merged.registration_url, origin)
            if not allowed and (server.registration_url or not server.client_id):
                continue
            return oauth if allowed else oauth.model_copy(update={"registration_url": None})
        return None

    async def _discover_oauth_metadata_for_server(self, server: MCPServer) -> MCPOAuthMetadata | None:
        manual_issuer: Final = _blank_to_none(server.issuer)
        manual_authorization_url: Final = _blank_to_none(server.authorization_url)
        manual_token_url: Final = _blank_to_none(server.token_url)
        is_discovery_auth_type: Final = server.auth_type in UPSTREAM_OAUTH_DISCOVERY_AUTH_TYPES
        use_issuer_anchor: Final = server.issuer_is_anchored
        obo_needs_discovery: Final = self._obo_needs_endpoint_discovery(
            server.auth_type,
            server.token_exchange_endpoint,
            manual_token_url,
        )
        needs_authorization_url: Final = is_discovery_auth_type and server.oauth2_flow != "client_credentials"
        needs_token_url: Final = is_discovery_auth_type or obo_needs_discovery
        warn_on_empty_discovery: Final = _discovery_failure_leaves_needs_unresolved(
            needs_authorization_url=needs_authorization_url,
            needs_token_url=needs_token_url,
            manual_authorization_url=manual_authorization_url,
            manual_token_url=manual_token_url,
        )
        metadata: Final = await _without_refused_endpoints(
            await (
                self._discover_delegate_endpoints(server)
                if server.upstream_resource_metadata_url
                else self._fetch_issuer_anchored_oauth_metadata(manual_issuer, server.url)
                if use_issuer_anchor and manual_issuer is not None
                else self._descovery_metadata(
                    server_url=server.url or "",
                    allow_origin_fallback=is_discovery_auth_type,
                    warn_when_no_metadata=warn_on_empty_discovery,
                )
            ),
        )
        if use_issuer_anchor:
            return metadata
        gated_metadata: Final = (
            _restrict_discovery_to_corroborated_authorization_server(
                metadata,
                manual_authorization_url,
                server.server_id,
                server.is_dcr_bridge,
            )
            if is_discovery_auth_type
            else metadata
        )
        _warn_oauth_endpoints_unresolved(
            server_ref=server.alias or server.server_name or server.server_id,
            server_url=server.url,
            discovery_attempted=True,
            issuer_anchored=False,
            metadata=gated_metadata,
            needs_authorization_url=needs_authorization_url,
            needs_token_url=needs_token_url,
            manual_authorization_url=manual_authorization_url,
            manual_token_url=manual_token_url,
        )
        return gated_metadata

    @staticmethod
    def _merge_discovered_oauth_metadata(server: MCPServer, metadata: MCPOAuthMetadata | None) -> MCPServer:
        if metadata is None:
            return server
        discovered_issuer: Final = metadata.discovered_issuer if not metadata.from_origin_fallback else None
        return server.model_copy(
            update={
                "scopes": server.scopes or metadata.scopes,
                "authorization_server_metadata": metadata.authorization_server_metadata,
                "issuer": server.issuer or discovered_issuer,
                "client_id_metadata_document_supported": metadata.client_id_metadata_document_supported,
                "authorization_response_iss_parameter_supported": (
                    metadata.authorization_response_iss_parameter_supported
                    if discovered_issuer is not None
                    else server.authorization_response_iss_parameter_supported
                ),
                "authorization_url": server.authorization_url or metadata.authorization_url,
                "token_url": server.token_url or metadata.token_url,
                "registration_url": server.registration_url or metadata.registration_url,
                "registration_checked": True,
            }
        )

    def _oauth_discovery_slot_is_current(self, server_id: str, generation: int) -> bool:
        slot: Final = self.oauth_discovery_slot(server_id)
        return slot is not None and slot.generation == generation

    def _expire_temporary_oauth_discovery(self, server_id: str, generation: int) -> None:
        if self._oauth_discovery_slot_is_current(server_id, generation):
            self._remove_oauth_discovery_slot(server_id)

    def _publish_resolved_oauth_server(
        self,
        server: MCPServer,
        generation: int,
    ) -> MCPServer | None:
        if not self._oauth_discovery_slot_is_current(server.server_id, generation):
            return None
        if server.server_id in self.registry:
            self.registry[server.server_id] = server
        elif server.server_id in self.config_mcp_servers:
            self.config_mcp_servers[server.server_id] = server
        else:
            asyncio.get_running_loop().call_later(
                _OAUTH_TEMPORARY_DISCOVERY_TTL_SECONDS,
                self._expire_temporary_oauth_discovery,
                server.server_id,
                generation,
            )
            return server
        self._remove_oauth_discovery_slot(server.server_id)
        return server

    async def _attempt_oauth_metadata_once(
        self,
        server: MCPServer,
        generation: int,
    ) -> _OAuthDiscoveryOutcome | None:
        if not self._oauth_discovery_slot_is_current(server.server_id, generation):
            return _OAuthDiscoveryStale(server_id=server.server_id)
        current: Final = self._registered_server(server)
        if not oauth_endpoints_unresolved(current):
            published: Final = self._publish_resolved_oauth_server(current, generation)
            return (
                _OAuthDiscoveryResolved(server=published)
                if published is not None
                else _OAuthDiscoveryStale(server_id=server.server_id)
            )
        metadata: Final = await self._discover_oauth_metadata_for_server(current)
        if not self._oauth_discovery_slot_is_current(server.server_id, generation):
            return _OAuthDiscoveryStale(server_id=server.server_id)
        candidate: Final = self._merge_discovered_oauth_metadata(self._registered_server(server), metadata)
        if oauth_endpoints_unresolved(candidate):
            return None
        published_candidate: Final = self._publish_resolved_oauth_server(candidate, generation)
        return (
            _OAuthDiscoveryResolved(server=published_candidate)
            if published_candidate is not None
            else _OAuthDiscoveryStale(server_id=server.server_id)
        )

    async def _attempt_oauth_metadata_resolution(
        self,
        server: MCPServer,
        generation: int,
        retry_delays: tuple[float, ...] = _OAUTH_DISCOVERY_RETRY_DELAYS_SECONDS,
    ) -> _OAuthDiscoveryOutcome:
        outcome: Final = await self._attempt_oauth_metadata_once(server, generation)
        if outcome is not None:
            return outcome
        if not retry_delays:
            return _OAuthDiscoveryFailed(server_id=server.server_id, timed_out=False)
        await asyncio.sleep(retry_delays[0])
        return await self._attempt_oauth_metadata_resolution(server, generation, retry_delays[1:])

    async def _run_oauth_metadata_resolution(
        self,
        server: MCPServer,
        generation: int,
    ) -> _OAuthDiscoveryOutcome:
        # Unpinned discovery needs the resource document before it can try any issuer.
        needs_resource: Final = server.upstream_resource_metadata_url and not server.issuer_is_anchored
        timeout: Final = 2 * MCP_METADATA_TIMEOUT if needs_resource else MCP_METADATA_TIMEOUT
        try:
            outcome: Final = await asyncio.wait_for(
                self._attempt_oauth_metadata_resolution(server, generation),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            verbose_logger.warning(
                "Deferred MCP OAuth discovery timed out (overall limit %ss) for server %s",
                timeout,
                server.server_id,
            )
            failure: Final = _OAuthDiscoveryFailed(server_id=server.server_id, timed_out=True)
            self._record_oauth_discovery_failure(server.server_id, generation)
            return failure
        if isinstance(outcome, _OAuthDiscoveryFailed):
            self._record_oauth_discovery_failure(server.server_id, generation)
        return outcome

    def _record_oauth_discovery_failure(self, server_id: str, generation: int) -> None:
        slot: Final = self.oauth_discovery_slot(server_id)
        if slot is None or slot.generation != generation:
            return
        consecutive_failures: Final = slot.consecutive_failures + 1
        self._store_oauth_discovery_slot(
            replace(
                slot,
                consecutive_failures=consecutive_failures,
                retry_not_before=_oauth_discovery_now() + _oauth_discovery_retry_delay(consecutive_failures),
            )
        )

    def _get_or_start_oauth_discovery_task(
        self,
        server: MCPServer,
    ) -> tuple[asyncio.Task[_OAuthDiscoveryOutcome], int] | None:
        slot: Final = self.oauth_discovery_slot(server.server_id)
        if slot is None:
            return None
        if slot.task is not None:
            if not slot.task.done() or _oauth_discovery_now() < slot.retry_not_before:
                return slot.task, slot.generation
            if (
                not slot.task.cancelled()
                and slot.task.exception() is None
                and isinstance(slot.task.result(), _OAuthDiscoveryResolved)
            ):
                return slot.task, slot.generation
        task: Final = asyncio.create_task(
            self._run_oauth_metadata_resolution(self._registered_server(server), slot.generation)
        )
        self._store_oauth_discovery_slot(replace(slot, task=task))
        return task, slot.generation

    def prime_oauth_metadata_discovery(self, server: MCPServer) -> None:
        """Start best-effort OAuth metadata discovery for ``server``.

        The call returns immediately and never delays registration. It is a no-op
        when the server has no deferred discovery slot.

        Args:
            server: The registered MCP server to warm metadata for.
        """
        if server.upstream_resource_metadata_url is None:
            self._get_or_start_oauth_discovery_task(server)

    def prime_oauth_metadata_discovery_for_servers(self, servers: Sequence[MCPServer]) -> None:
        for server in servers:
            self.prime_oauth_metadata_discovery(server)

    def reconcile_oauth_discovery_slots_for_servers(self, servers: Sequence[MCPServer]) -> None:
        """Align retry slots after an atomic registry replacement."""
        for server in servers:
            should_defer = _requires_oauth_discovery(server.url, server.issuer_is_anchored, server)
            has_slot = self.oauth_discovery_slot(server.server_id) is not None
            if should_defer != has_slot:
                self._set_oauth_discovery_deferred(server.server_id, should_defer)

    async def ensure_oauth_metadata_discovered(
        self,
        server: MCPServer,
        *,
        needed_endpoint: Callable[[MCPServer], str | None] | None = None,
        _retry_stale: bool = True,
    ) -> MCPServer:
        if server.uses_auth_profile or (server.upstream_resource_metadata_url and needed_endpoint is None):
            self.catalog.assert_current(server)
            return server
        return await self.catalog.resolve_oauth_metadata(
            server,
            lambda selected: self._ensure_oauth_metadata_discovered(
                selected, needed_endpoint=needed_endpoint, _retry_stale=_retry_stale
            ),
        )

    async def _ensure_oauth_metadata_discovered(
        self,
        server: MCPServer,
        *,
        needed_endpoint: Callable[[MCPServer], str | None] | None = None,
        _retry_stale: bool = True,
    ) -> MCPServer:
        """Join the bounded discovery task and return the resolved server.

        Concurrent callers share one task per server. A failed attempt remains
        retryable after a per-server cooldown.

        Args:
            server: The MCP server whose OAuth metadata must be resolved.
            needed_endpoint: A caller-specific endpoint that may remain usable when
                optional capability discovery fails.

        Returns:
            The resolved server; a configured caller endpoint remains usable on
            optional capability-discovery failure. The registered server when no discovery is
            pending, or when discovery failed for a client-forwarded-token
            server, whose session consumes no discovered endpoint.

        Raises:
            HTTPException: Status 503 when discovery times out or returns
                incomplete metadata for a server whose OAuth flow the gateway
                runs itself.
        """
        self.catalog.assert_current(server)
        acquisition: Final = self._get_or_start_oauth_discovery_task(server)
        if acquisition is None:
            return self._registered_server(server)
        task, generation = acquisition
        try:
            outcome: Final = await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.cancelled() and not self._oauth_discovery_slot_is_current(server.server_id, generation):
                return await self._rejoin_oauth_metadata_discovery(
                    server, needed_endpoint=needed_endpoint, retry_stale=_retry_stale
                )
            raise
        match outcome:
            case _OAuthDiscoveryResolved(resolved_server):
                self.catalog.assert_current(resolved_server)
                return resolved_server
            case _OAuthDiscoveryStale():
                return await self._rejoin_oauth_metadata_discovery(
                    server, needed_endpoint=needed_endpoint, retry_stale=_retry_stale
                )
            case _OAuthDiscoveryFailed(timed_out=timed_out):
                current: Final = self._registered_server(server)
                self.catalog.assert_current(current)
                if (
                    current.is_client_forwarded_token
                    or not oauth_endpoints_unresolved(current, include_client_metadata=False)
                    or (needed_endpoint is not None and needed_endpoint(current) is not None)
                ):
                    return current
                server_ref: Final = current.alias or current.server_name or current.name or current.server_id
                reason: Final = "timed out" if timed_out else "returned incomplete metadata"
                raise HTTPException(
                    status_code=503,
                    detail=f"OAuth metadata discovery {reason} for MCP server {server_ref!r}",
                )

        return assert_never(outcome)

    async def _rejoin_oauth_metadata_discovery(
        self, server: MCPServer, *, needed_endpoint: Callable[[MCPServer], str | None] | None = None, retry_stale: bool
    ) -> MCPServer:
        if retry_stale:
            return await self.ensure_oauth_metadata_discovered(
                server, needed_endpoint=needed_endpoint, _retry_stale=False
            )
        current: Final = self._registered_server(server)
        if (
            not oauth_endpoints_unresolved(current, include_client_metadata=False)
            or current.is_client_forwarded_token
            or (needed_endpoint is not None and needed_endpoint(current))
        ):
            return current
        raise HTTPException(status_code=503, detail="OAuth metadata discovery changed repeatedly; retry shortly")

    def _remember_upstream_initialize_instructions(self, server: MCPServer, client: MCPClient) -> None:
        raw: Final[str | None] = getattr(client, "_last_initialize_instructions", None)
        if raw and str(raw).strip() and not server.uses_auth_profile:
            self._upstream_initialize_instructions_by_server_id[server.server_id] = str(raw).strip()

    def _initialize_probe_needs_caller_credentials(self, server: MCPServer) -> bool:
        return (
            server.requires_per_user_auth
            or self._references_per_user_env_var(server)
            or bool(
                server.auth_type
                and server.auth_type != MCPAuth.none
                and server.auth_type != MCPAuth.aws_sigv4
                and not server.authentication_token
            )
        )

    async def _list_tools_as_initialize_caller(
        self, server: MCPServer, caller: OperationContext, scope_servers: Sequence[MCPServer]
    ) -> None:
        auth_header, headers, catalog_auth_header = await prepare_tool_listing_headers(
            server, caller, scope_servers, None
        )
        user_api_key_auth, _, _, _, oauth2_headers, raw_headers, client_ip = caller.legacy_auth()
        await self.get_tools_page(
            server,
            mcp_auth_header=dict(auth_header) if isinstance(auth_header, Mapping) else auth_header,
            extra_headers=dict(headers) if headers is not None else None,
            raw_headers=raw_headers,
            user_api_key_auth=user_api_key_auth,
            oauth2_headers=oauth2_headers,
            client_ip=client_ip,
            catalog_auth_header=(
                dict(catalog_auth_header) if isinstance(catalog_auth_header, Mapping) else catalog_auth_header
            ),
        )

    async def ensure_upstream_initialize_instructions_cached(
        self,
        server: MCPServer,
        *,
        caller: OperationContext | None = None,
        scope_servers: Sequence[MCPServer] = (),
    ) -> None:
        """
        Open one upstream session and cache InitializeResult.instructions if missing.

        A server that only the caller's credentials can reach is listed as `caller`, the way
        tools/list does, so its instructions reach the first gateway initialize. Without a
        `caller` it is skipped, matching health_check_server's skip rules.

        No-op when:
          - YAML/DB instructions are set on the server record,
          - server is OpenAPI (spec_path),
          - non-empty upstream instructions are already cached,
          - a prior probe attempt for this server is within
            MCP_HEALTH_CHECK_TIMEOUT seconds (the probe is a health-check-shaped
            op and already uses this knob for its inner call timeout; reusing it
            as the cooldown avoids reconnecting on every gateway initialize when
            upstream returns empty or fails),
          - a listing as an earlier caller timed out or found no instructions
            within the longer caller cooldown, so a hung upstream does not hold
            every initialize. A listing the upstream answers with a 4xx starts
            no cooldown, since it says nothing about the next caller.
        """
        if server.spec_path:
            return
        if server.instructions and server.instructions.strip():
            return
        if self._upstream_initialize_instructions_by_server_id.get(server.server_id):
            return
        if self._initialize_probe_needs_caller_credentials(server):
            if caller is not None:
                await self._cache_initialize_instructions_listing_as(server, caller, scope_servers)
            return

        last_probed_at: Final = self._upstream_initialize_instructions_probed_at.get(server.server_id)
        if last_probed_at is not None and (time.monotonic() - last_probed_at) < MCP_HEALTH_CHECK_TIMEOUT:
            return

        # Record the attempt up-front so that a failure / empty response does not
        # cause every subsequent initialize request to re-open the upstream session.
        self._upstream_initialize_instructions_probed_at[server.server_id] = time.monotonic()

        try:
            resolved_static_headers: Final = await self._resolve_static_headers_with_env_vars(
                server=server,
                user_api_key_auth=None,
                raise_on_missing=False,
            )
            extra_headers: dict[str, str] | None = dict(resolved_static_headers) if resolved_static_headers else None
            client: Final = await self.create_mcp_client(
                server=server,
                mcp_auth_header=None,
                extra_headers=extra_headers,
                stdio_env=None,
            )

            async def _noop(_session: object) -> str:
                return "ok"

            await asyncio.wait_for(client.run_with_session(_noop), timeout=MCP_HEALTH_CHECK_TIMEOUT)
            self._remember_upstream_initialize_instructions(server, client)
        except Exception as e:
            verbose_logger.debug(
                "Upstream initialize instructions prefetch failed for %s: %s",
                server.name,
                e,
            )

    async def _cache_initialize_instructions_listing_as(
        self, server: MCPServer, caller: OperationContext, scope_servers: Sequence[MCPServer]
    ) -> None:
        last_unanswered_at: Final = self._initialize_listing_unanswered_at.get(server.server_id)
        if (
            last_unanswered_at is not None
            and (time.monotonic() - last_unanswered_at) < _INITIALIZE_INSTRUCTIONS_PROBE_COOLDOWN_SECONDS
        ):
            return
        listing: Final = asyncio.ensure_future(self._list_tools_as_initialize_caller(server, caller, scope_servers))
        try:
            finished, _ = await asyncio.wait({listing}, timeout=MCP_HEALTH_CHECK_TIMEOUT)
        except asyncio.CancelledError:
            self._abandon_initialize_listing(listing)
            raise
        if not finished:
            self._initialize_listing_unanswered_at[server.server_id] = time.monotonic()
            self._abandon_initialize_listing(listing)
            return
        try:
            listing.result()
        except Exception as e:
            fault: Final = classify_list_exception(e)
            # A 4xx can be the upstream refusing one caller, so it never quiets the server for everyone.
            answered_for_every_caller: Final = fault.status_code is None or fault.status_code >= 500
            if fault.tag in _INITIALIZE_LISTING_FAULTS_OF_THE_UPSTREAM and answered_for_every_caller:
                self._initialize_listing_unanswered_at[server.server_id] = time.monotonic()
            raise
        if not self._upstream_initialize_instructions_by_server_id.get(server.server_id):
            self._initialize_listing_unanswered_at[server.server_id] = time.monotonic()

    def _abandon_initialize_listing(self, listing: asyncio.Future[None]) -> None:
        """Cancel without awaiting: closing the upstream session can wait on the upstream again."""
        self._abandoned_initialize_listings.add(listing)
        listing.add_done_callback(self._forget_abandoned_initialize_listing)
        listing.cancel()

    def _forget_abandoned_initialize_listing(self, listing: asyncio.Future[None]) -> None:
        self._abandoned_initialize_listings.discard(listing)
        if not listing.cancelled():
            listing.exception()

    _ensure_upstream_initialize_instructions_cached = ensure_upstream_initialize_instructions_cached

    def _known_server_tool_prefixes(self) -> frozenset[str]:
        """Every tool name prefix a registered server answers to, built once per registry snapshot so a
        listing fan-out does not rebuild it for each server."""
        registry: Final = self.get_registry()
        cached: Final = self._known_tool_prefixes_of
        if cached is not None and cached[0] is registry:
            return cached[1]
        prefixes: Final = frozenset(
            map(
                normalize_server_name,
                itertools.chain.from_iterable(map(iter_known_server_prefixes, registry.values())),
            )
        )
        self._known_tool_prefixes_of = (registry, prefixes)
        return prefixes

    def get_registry(self) -> Mapping[str, MCPServer]:
        """
        Get the registered MCP Servers from the registry and union with the config MCP Servers
        """
        return self.catalog.registry()

    @contextmanager
    def lens_server(self) -> Generator[None, None, None]:
        previous: Final = self._lens_fallback
        self._lens_fallback = configured_lens_server()
        self.catalog.invalidate_snapshot()
        try:
            yield
        finally:
            self._lens_fallback = previous
            self.catalog.invalidate_snapshot()

    def live_registry(self) -> Mapping[str, MCPServer]:
        servers: Final = self.with_artifacts_fallback(self.with_lens_fallback(self.config_mcp_servers | self.registry))
        return self._with_native_server(servers, configured_memory_server())

    def with_artifacts_fallback(self, servers: Mapping[str, MCPServer]) -> Mapping[str, MCPServer]:
        return self._with_native_server(servers, configured_artifacts_server())

    def _with_native_server(
        self, servers: Mapping[str, MCPServer], native: MCPServer | None
    ) -> Mapping[str, MCPServer]:
        if native is None or native.server_id in servers or native.name in servers:
            return servers
        if any(
            server.name in (native.name, native.server_id)
            or server_answers_to(server, native.name)
            or server_answers_to(server, native.server_id)
            for server in servers.values()
        ):
            return servers
        prefix_taken: Final = native.short_prefix and any(
            server.short_prefix == native.short_prefix for server in servers.values()
        )
        prefix: Final = (
            self._unique_short_prefix(native, servers)
            if prefix_taken or not native.short_prefix
            else native.short_prefix
        )
        candidate: Final = (
            native.model_copy(update={"short_prefix": prefix}) if prefix != native.short_prefix else native
        )
        return {**servers, candidate.server_id: candidate}

    def with_lens_fallback(self, servers: Mapping[str, MCPServer]) -> Mapping[str, MCPServer]:
        lens: Final = self._lens_fallback
        if lens is None or lens.server_id in servers or lens.name in servers:
            return servers
        if any(
            server.name in (lens.name, lens.server_id)
            or server_answers_to(server, lens.name)
            or server_answers_to(server, lens.server_id)
            for server in servers.values()
        ):
            return servers
        prefix_taken: Final = lens.short_prefix and any(
            server.short_prefix == lens.short_prefix for server in servers.values()
        )
        prefix: Final = (
            self._unique_short_prefix(lens, servers) if prefix_taken or not lens.short_prefix else lens.short_prefix
        )
        candidate: Final = lens.model_copy(update={"short_prefix": prefix}) if prefix != lens.short_prefix else lens
        self._lens_fallback = candidate
        return {**servers, candidate.server_id: candidate}

    @property
    def tool_name_to_mcp_server_name_mapping(
        self,
    ) -> MutableMapping[str, str]:
        return self.catalog.routing()

    @tool_name_to_mcp_server_name_mapping.setter
    def tool_name_to_mcp_server_name_mapping(self, mapping: dict[str, str]) -> None:
        self.published_tool_routes = mapping

    def is_config_declared_server(self, server_id: str) -> bool:
        """True when server_id was declared in config.yaml (present in the in-memory config map).
        Config servers are rowless and persistent, so their DCR client belongs in the server-scoped
        store; a rowless server that is NOT config-declared is a throwaway temp/session server whose
        client must not be persisted. This never overrides the row-existence check: a server that has
        a LiteLLM_MCPServerTable row is always resolved to that row first."""
        return server_id in self.config_mcp_servers

    def _validate_delegate_discovery(self, config: MCPServerConfig, name: str) -> None:
        url: Final = _mapping_value(config, "upstream_resource_metadata_url", None)
        rewrite: Final = _mapping_value(config, "use_litellm_resource_url", False)
        ttl: Final = _mapping_value(config, "resource_metadata_cache_ttl_seconds", None)
        if url is None and rewrite is False and ttl is None:
            return
        error: Final = f"Invalid config for MCP server '{name}': "
        if config.get("auth_type") != MCPAuth.oauth_delegate or config.get("dcr_bridge"):
            raise ValueError(error + "custom resource metadata requires oauth_delegate without dcr_bridge.")
        if type(rewrite) is not bool:
            raise ValueError(error + "use_litellm_resource_url must be a boolean.")
        if ttl is not None and (type(ttl) is not int or not 1 <= ttl <= 86400):
            raise ValueError(error + "resource_metadata_cache_ttl_seconds must be an integer from 1 to 86400.")
        if url is not None:
            if not isinstance(url, str) or not self._is_same_authority_metadata_url(url, config.get("url", "")):
                raise ValueError(error + "upstream_resource_metadata_url must share the MCP server's origin.")
            if urlparse(url).username is not None or "#" in url:
                raise ValueError(error + "upstream_resource_metadata_url cannot include credentials or a fragment.")

    async def load_servers_from_config(
        self,
        mcp_servers_config: dict[str, MCPServerConfig],
        mcp_aliases: dict[str, str] | None = None,
    ) -> None:
        """
        Load the MCP Servers from the config

        Args:
            mcp_servers_config: Dictionary of MCP server configurations
            mcp_aliases: Optional dictionary mapping aliases to server names from litellm_settings
        """
        _validate_config_server_names(mcp_servers_config)
        profiles: Final = {
            name: _config_auth_profiles(name, config)
            for name, config in mcp_servers_config.items()
            if config.get("auth_profiles") is not None
        }
        verbose_logger.debug("Loading MCP Servers from config-----")
        self._upstream_initialize_instructions_by_server_id.clear()
        self._upstream_initialize_instructions_probed_at.clear()

        # Track which aliases have been used to ensure only first occurrence is used
        used_aliases: Final = set[str]()
        # server_id -> the config server_name that claimed it, so a pinned id cannot silently
        # overwrite another server's entry in self.config_mcp_servers.
        assigned_server_ids: MutableMapping[str, str] = {}  # mutable-ok: per-load collision index
        identifier_owners: Final = _config_identifier_owners(mcp_servers_config, mcp_aliases)

        for server_name, raw_server_config in mcp_servers_config.items():
            server_config: MCPServerConfig = raw_server_config
            _mcp_info: MCPInfo = server_config.get("mcp_info", None) or {}
            # Preserve all custom fields from config while setting defaults for core fields
            mcp_info: MCPInfo = _mcp_info.copy()
            # Set default values for core fields if not present
            if "server_name" not in mcp_info:
                mcp_info["server_name"] = server_name
            config_description: str | None = _config_description_as_text(server_config.get("description"))
            if "description" not in mcp_info and config_description:
                mcp_info["description"] = config_description
            _normalize_mcp_server_cost_info(mcp_info)

            # Use alias for name if present, else server_name
            alias = server_config.get("alias", None)

            # Apply mcp_aliases mapping if provided
            if mcp_aliases and alias is None:
                # Check if this server_name has an alias in mcp_aliases
                for alias_name, target_server_name in mcp_aliases.items():
                    if target_server_name == server_name and alias_name not in used_aliases:
                        alias = alias_name
                        used_aliases.add(alias_name)
                        verbose_logger.debug("Mapped alias '%s' to server '%s'", alias_name, server_name)
                        break

            # Create a temporary server object to use with get_server_prefix utility
            temp_server = type(
                "TempServer",
                (),
                {"alias": alias, "server_name": server_name, "server_id": None},
            )()
            name_for_prefix = get_server_prefix(temp_server)

            server_url = server_config.get("url", None) or ""
            # An explicitly pinned server_id wins; otherwise derive one from the parameters.
            pinned_server_id = _pinned_config_server_id(server_config.get("server_id"), server_name)
            server_id = pinned_server_id or self._generate_stable_server_id(
                server_name=server_name,
                url=server_url,
                transport=server_config.get("transport", MCPTransport.http),
                auth_type=server_config.get("auth_type", None),
                alias=alias,
            )
            _reject_config_server_id_collision(
                assigned_server_ids,
                server_id,
                server_name,
                pinned=pinned_server_id is not None,
                db_backed_server_ids=self.registry,
                identifier_owners=identifier_owners,
            )
            assigned_server_ids[server_id] = server_name

            warn_on_server_name_fields(
                server_id=server_id,
                alias=alias,
                server_name=server_name,
            )
            warn_if_mcp_stdio_blocked(server_name, server_config.get("transport"))

            self._validate_delegate_discovery(server_config, server_name)
            auth_type = server_config.get("auth_type", None)
            manual_issuer = _blank_to_none(server_config.get("issuer"))
            manual_authorization_url = _blank_to_none(server_config.get("authorization_url"))
            manual_token_url = _blank_to_none(server_config.get("token_url"))
            manual_registration_url = _blank_to_none(server_config.get("registration_url"))
            is_discovery_auth_type = auth_type in UPSTREAM_OAUTH_DISCOVERY_AUTH_TYPES
            explicit_metadata = server_config.get("upstream_resource_metadata_url") is not None
            obo_needs_discovery = self._obo_needs_endpoint_discovery(
                auth_type,
                server_config.get("token_exchange_endpoint"),
                manual_token_url,
            )
            use_issuer_anchor = _uses_issuer_anchor(manual_issuer, is_discovery_auth_type or obo_needs_discovery)
            configured_authorization_url = manual_authorization_url
            configured_token_url = manual_token_url
            configured_registration_url = manual_registration_url
            manual_authorization_url, manual_token_url, manual_registration_url = _endpoints_yield_to_issuer(
                manual_issuer,
                is_discovery_auth_type,
                manual_authorization_url,
                manual_token_url,
                manual_registration_url,
                server_name or server_id,
            )
            should_discover = _has_oauth_discovery_source(server_url, use_issuer_anchor) and (
                is_discovery_auth_type or obo_needs_discovery
            )
            config_oauth2_flow = server_config.get("oauth2_flow", None)
            needs_authorization_url = is_discovery_auth_type and config_oauth2_flow != "client_credentials"
            needs_token_url = is_discovery_auth_type or obo_needs_discovery
            warn_on_empty_discovery = _discovery_failure_leaves_needs_unresolved(
                needs_authorization_url=needs_authorization_url,
                needs_token_url=needs_token_url,
                manual_authorization_url=manual_authorization_url,
                manual_token_url=manual_token_url,
            )
            discovery_deferred = should_discover and (explicit_metadata or not self._oauth_discovery_on_startup)
            if not should_discover or discovery_deferred:
                mcp_oauth_metadata = None
            elif use_issuer_anchor and manual_issuer is not None:
                mcp_oauth_metadata = await self._fetch_issuer_anchored_oauth_metadata(manual_issuer, server_url)
            else:
                mcp_oauth_metadata = await self._descovery_metadata(
                    server_url=server_url,
                    allow_origin_fallback=is_discovery_auth_type,
                    warn_when_no_metadata=warn_on_empty_discovery,
                )
            mcp_oauth_metadata = await _without_refused_endpoints(mcp_oauth_metadata)

            if use_issuer_anchor:
                configured_authorization_url = None if explicit_metadata else configured_authorization_url
                configured_token_url = None if explicit_metadata else configured_token_url
                configured_registration_url = None if explicit_metadata else configured_registration_url
                gated_oauth_metadata = mcp_oauth_metadata
            elif is_discovery_auth_type:
                gated_oauth_metadata = _restrict_discovery_to_corroborated_authorization_server(
                    mcp_oauth_metadata,
                    manual_authorization_url,
                    server_name or server_id,
                    bool(server_config.get("dcr_bridge")),
                )
            else:
                gated_oauth_metadata = mcp_oauth_metadata

            # Filter blank scopes (e.g. YAML ``scopes: [""]``) the same way the DB-build path does, so
            # an all-blank list normalizes to None rather than a ``("",)`` tuple that skips the
            # entra_obo fail-closed scope precondition and POSTs an empty scope to the IdP.
            configured_scopes = self._extract_scopes(server_config.get("scopes"))
            resolved_scopes = configured_scopes or (gated_oauth_metadata.scopes if gated_oauth_metadata else None)
            resolved_authorization_url = manual_authorization_url or (
                gated_oauth_metadata.authorization_url if gated_oauth_metadata else None
            )
            resolved_token_url = manual_token_url or (gated_oauth_metadata.token_url if gated_oauth_metadata else None)
            resolved_registration_url = manual_registration_url or (
                gated_oauth_metadata.registration_url if gated_oauth_metadata else None
            )
            discovered_issuer = (
                gated_oauth_metadata.discovered_issuer
                if gated_oauth_metadata and not gated_oauth_metadata.from_origin_fallback
                else None
            )
            effective_issuer = manual_issuer or discovered_issuer

            if auth_type == MCPAuth.oauth2 and config_oauth2_flow not in (
                "client_credentials",
                "authorization_code",
            ):
                raise ValueError(
                    f"Invalid config for MCP server '{server_name or server_id}': auth_type oauth2 "
                    f"requires an explicit oauth2_flow (got {config_oauth2_flow!r}). Set "
                    "oauth2_flow: client_credentials for machine-to-machine servers (the proxy mints "
                    "a shared token at token_url using client_id/client_secret, no user interaction) "
                    "or oauth2_flow: authorization_code for interactive servers (per-user tokens via "
                    "browser sign-in, including delegate_auth_to_upstream)."
                )

            config_dcr_bridge = server_config.get("dcr_bridge", None)
            config_per_server_oauth_discovery = _config_per_server_oauth_discovery(
                server_config, server_name or server_id, auth_type, config_oauth2_flow
            )
            if config_dcr_bridge is not None and not isinstance(config_dcr_bridge, bool):
                raise ValueError(
                    f"Invalid config for MCP server '{server_name or server_id}': dcr_bridge "
                    f"must be a boolean (got {config_dcr_bridge!r})."
                )
            if config_dcr_bridge and auth_type not in (
                MCPAuth.true_passthrough,
                MCPAuth.oauth_delegate,
            ):
                raise ValueError(
                    f"Invalid config for MCP server '{server_name or server_id}': dcr_bridge is only "
                    f"supported for auth_type true_passthrough or oauth_delegate (got {auth_type!r}). "
                    "The DCR bridge serves gateway-hosted OAuth discovery for the client-forwarded "
                    "token modes; interactive oauth2 servers already run the gateway "
                    "authorization-code flow."
                )

            _warn_oauth_endpoints_unresolved(
                server_ref=server_name or server_id,
                server_url=server_url,
                discovery_attempted=should_discover,
                discovery_deferred=discovery_deferred,
                issuer_anchored=use_issuer_anchor,
                metadata=gated_oauth_metadata,
                needs_authorization_url=needs_authorization_url,
                needs_token_url=needs_token_url,
                manual_authorization_url=manual_authorization_url,
                manual_token_url=manual_token_url,
            )

            (
                config_accepted_audiences,
                config_accepted_scopes,
                config_required_scopes,
                config_scopes_jwt_field,
            ) = _config_token_claims(server_config, server_name or server_id)
            new_server = MCPServer(
                server_id=server_id,
                name=name_for_prefix,
                protocol_version=TypeAdapter(MCPUpstreamProtocol).validate_python(
                    _mapping_value(
                        server_config, "protocol_version", _mapping_value(mcp_info, "protocol_version", "auto")
                    )
                ),
                alias=alias,
                server_name=server_name,
                spec_path=server_config.get("spec_path", None),
                url=server_url,
                command=server_config.get("command", None) or "",
                args=server_config.get("args", None) or [],
                env=server_config.get("env", None) or {},
                # oauth specific fields
                client_id=server_config.get("client_id", None),
                client_secret=server_config.get("client_secret", None),
                oauth2_flow=self._explicit_oauth2_flow(config_oauth2_flow),
                scopes=resolved_scopes,
                configured_scopes=tuple(configured_scopes) if configured_scopes else None,
                issuer=effective_issuer,
                authorization_server_metadata=(
                    gated_oauth_metadata.authorization_server_metadata if gated_oauth_metadata else None
                ),
                client_id_metadata_document_supported=(
                    gated_oauth_metadata.client_id_metadata_document_supported if gated_oauth_metadata else None
                ),
                authorization_response_iss_parameter_supported=(
                    gated_oauth_metadata.authorization_response_iss_parameter_supported
                    if gated_oauth_metadata
                    else False
                ),
                issuer_is_anchored=use_issuer_anchor,
                authorization_url=resolved_authorization_url,
                token_url=resolved_token_url,
                registration_url=resolved_registration_url,
                configured_authorization_url=configured_authorization_url,
                configured_token_url=configured_token_url,
                configured_registration_url=configured_registration_url,
                oauth_endpoints_from_config=True,
                token_endpoint_auth_method=server_config.get("token_endpoint_auth_method", None),
                # TODO: utility fn the default values
                transport=server_config.get("transport", MCPTransport.http),
                auth_type=auth_type,
                authentication_token=server_config.get("authentication_token", server_config.get("auth_value", None)),
                mcp_info=mcp_info,
                description=config_description,
                extra_headers=server_config.get("extra_headers", None),
                allowed_tools=server_config.get("allowed_tools", None),
                disallowed_tools=server_config.get("disallowed_tools", None),
                tool_name_to_display_name=_config_tool_display_names(
                    server_name, server_config.get("tool_name_to_display_name", None)
                ),
                tool_name_to_description=_config_tool_text_map(
                    server_name, "tool_name_to_description", server_config.get("tool_name_to_description", None)
                ),
                allowed_params=server_config.get("allowed_params", None),
                pinned_tools=server_config.get("pinned_tools", None),
                guardrails=_GUARDRAIL_NAMES.validate_python(server_config.get("guardrails")),
                access_groups=server_config.get("access_groups", None),
                static_headers=server_config.get("static_headers", None),
                env_vars=server_config.get("env_vars", None),
                allow_all_keys=bool(server_config.get("allow_all_keys", False)),
                available_on_public_internet=bool(server_config.get("available_on_public_internet", True)),
                delegate_auth_to_upstream=bool(server_config.get("delegate_auth_to_upstream", False)),
                oauth_passthrough=bool(server_config.get("oauth_passthrough", False)),
                forward_client_meta=_config_forward_client_meta(server_config, server_name or server_id),
                dcr_bridge=config_dcr_bridge,
                upstream_resource_metadata_url=server_config.get("upstream_resource_metadata_url"),
                use_litellm_resource_url=server_config.get("use_litellm_resource_url", False),
                resource_metadata_cache_ttl_seconds=server_config.get("resource_metadata_cache_ttl_seconds"),
                accepted_audiences=config_accepted_audiences,
                accepted_scopes=config_accepted_scopes,
                required_scopes=config_required_scopes,
                scopes_jwt_field=config_scopes_jwt_field,
                per_server_oauth_discovery=config_per_server_oauth_discovery,
                # AWS SigV4 fields
                aws_access_key_id=server_config.get("aws_access_key_id", None),
                aws_secret_access_key=server_config.get("aws_secret_access_key", None),
                aws_session_token=server_config.get("aws_session_token", None),
                aws_region_name=server_config.get("aws_region_name", None),
                aws_service_name=server_config.get("aws_service_name", None),
                aws_role_name=server_config.get("aws_role_name", None),
                aws_session_name=server_config.get("aws_session_name", None),
                instructions=server_config.get("instructions", None),
                # Token Exchange (OBO) fields
                token_exchange_endpoint=server_config.get("token_exchange_endpoint", None),
                audience=server_config.get("audience", None),
                subject_token_type=server_config.get(
                    "subject_token_type",
                    DEFAULT_SUBJECT_TOKEN_TYPE,
                ),
                upstream_resource=server_config.get("upstream_resource"),
                upstream_token_header=server_config.get("upstream_token_header", None),
                # ID-JAG fields
                id_jag_resource_token_endpoint=server_config.get("id_jag_resource_token_endpoint", None),
                id_jag_resource=server_config.get("id_jag_resource", None),
                id_jag_subject_source=server_config.get("id_jag_subject_source", None),
                id_jag_resource_client_id=server_config.get("id_jag_resource_client_id", None),
                id_jag_resource_client_secret=server_config.get("id_jag_resource_client_secret", None),
                client_private_key=server_config.get("client_private_key", None),
                client_private_key_id=server_config.get("client_private_key_id", None),
                client_assertion_signing_alg=server_config.get("client_assertion_signing_alg", "RS256"),
                token_exchange_profile=server_config.get("token_exchange_profile", "rfc8693"),
                allow_sampling=bool(server_config.get("allow_sampling", False)),
                allow_elicitation=bool(server_config.get("allow_elicitation", False)),
                events=_stored_events_config(server_config.get("events", None)),
                timeout=server_config.get("timeout", None),
                max_concurrent_requests=server_config.get("max_concurrent_requests", None),
                rpm=server_config.get("rpm", None),
                token_validation=server_config.get("token_validation", None),
                oauth_identity_binding=server_config.get("oauth_identity_binding", None),
                auth_profiles=profiles.get(server_name) or None,
            )
            self.assign_unique_short_prefix(new_server)
            _warn_overlapping_tool_policies(new_server)
            _warn_unknown_server_guardrails(new_server)
            _warn_legacy_delegate_auth_if_applicable(new_server, source="config")
            warn_if_claims_unenforced(new_server)
            _warn_config_id_jag_server_outruns_sso(new_server)
            self.invalidate_server_definition_caches(server_id)
            self.config_mcp_servers[server_id] = new_server
            self._set_oauth_discovery_deferred(
                server_id,
                _requires_oauth_discovery(server_url, use_issuer_anchor, new_server),
            )

            # Check if this is an OpenAPI-based server
            spec_path = server_config.get("spec_path", None)
            if spec_path:
                verbose_logger.info("Loading OpenAPI spec from %s for server %s", spec_path, server_name)
                await self._register_openapi_tools(
                    spec_path=spec_path,
                    server=new_server,
                    base_url=server_config.get("url", ""),
                )

        verbose_logger.debug(
            "Loaded MCP Servers: %s", json.dumps(_redacted_registry_dump(self.config_mcp_servers), indent=4)
        )

        await self.hydrate_config_servers_dcr_clients()

        self.prime_oauth_metadata_discovery_for_servers(tuple(self.config_mcp_servers.values()))

        self.initialize_tool_name_to_mcp_server_name_mapping()

    def load_toolsets_from_config(self, mcp_toolsets_config: object) -> None:
        entries: Final = _CONFIG_TOOLSETS.validate_python(mcp_toolsets_config)
        _reject_server_holding_unmatched_id(self.config_mcp_servers.values())
        config_servers: Final = MappingProxyType(
            {server.server_name: server for server in self.config_mcp_servers.values() if server.server_name}
        )
        server_ids: Final = MappingProxyType({key: server.server_id for key, server in config_servers.items()})
        toolsets: Final = tuple(_config_toolset(name, entry, server_ids) for name, entry in entries.items())
        _reject_config_toolset_collisions(toolsets)
        server_names: Final = frozenset(
            identifier
            for identifier in chain.from_iterable(
                (server.server_name, server.alias) for server in config_servers.values()
            )
            if identifier
        )
        for name, entry in entries.items():
            _warn_config_toolset(name, entry, config_servers, server_names)
        self._loaded_config_mcp_toolsets = MappingProxyType({toolset.toolset_id: toolset for toolset in toolsets})
        self.config_mcp_toolsets = self._loaded_config_mcp_toolsets

    @property
    def loaded_config_toolset_names(self) -> frozenset[str]:
        return frozenset(toolset.toolset_name for toolset in self._loaded_config_mcp_toolsets.values())

    @property
    def loaded_config_toolset_ids(self) -> frozenset[str]:
        return frozenset(self._loaded_config_mcp_toolsets)

    async def reconcile_config_toolsets_with_database(self, prisma_client: PrismaClient) -> None:
        from litellm.proxy.mcp_server.toolset_db import list_mcp_toolsets

        try:
            database_toolsets: Final = await list_mcp_toolsets(prisma_client, raise_on_fault=True)
        except Exception as e:  # noqa: BLE001  # a failed read is retried by config_mcp_toolsets_check_job
            if not self._config_toolsets_read_failing:
                verbose_logger.warning(
                    "Could not check the config.yaml MCP toolset_id(s) against the database toolsets (%r). "
                    "They are checked again until a read succeeds.",
                    e,
                )
            self._config_toolsets_read_failing = True
            return
        self._config_toolsets_read_failing = False
        database_ids: Final = frozenset(toolset.toolset_id for toolset in database_toolsets)
        database_names: Final = frozenset(toolset.toolset_name for toolset in database_toolsets)
        served: Final = MappingProxyType(
            {
                toolset_id: toolset
                for toolset_id, toolset in self._loaded_config_mcp_toolsets.items()
                if toolset_id not in database_ids
            }
        )
        conflicts: Final = _ConfigToolsetConflicts(
            held_ids=database_ids.intersection(self._loaded_config_mcp_toolsets),
            ids_naming_database=database_names.intersection(served),
            shared_names=database_names.intersection(toolset.toolset_name for toolset in served.values()),
        )
        self.config_mcp_toolsets = served
        _warn_changed_config_toolset_conflicts(self._config_toolset_conflicts, conflicts)
        self._config_toolset_conflicts = conflicts

    async def hydrate_config_servers_dcr_clients(self, servers: Sequence[MCPServer] | None = None) -> bool:
        """Overlay each config-declared server's persisted DCR client (from the server-scoped
        store) onto its in-memory object so token refresh authenticates after a restart. A
        best-effort no-op when the DB is unreachable at config-load time."""
        from litellm.proxy.mcp_server.discoverable_endpoints import (  # noqa: PLC0415  # circular import
            hydrate_config_dcr_clients,
        )

        return await hydrate_config_dcr_clients(
            servers if servers is not None else tuple(self.config_mcp_servers.values())
        )

    async def _register_openapi_tools(self, spec_path: str, server: MCPServer, base_url: str):
        """
        Register tools from an OpenAPI specification for a given server.

        This creates "virtual" MCP tools from OpenAPI endpoints that are:
        1. Registered in the global tool registry with server prefix
        2. Mapped to the server for routing
        3. Executed via the local tool handler

        Args:
            spec_path: Path to the OpenAPI specification file
            server: The MCPServer instance to register tools for
            base_url: Base URL for API calls
        """
        from litellm.proxy.mcp_server.openapi_to_mcp_generator import (
            build_input_schema,
            create_tool_function,
            load_openapi_spec_async,
            resolve_operation_params,
        )
        from litellm.proxy.mcp_server.openapi_to_mcp_generator import (
            get_base_url as get_openapi_base_url,
        )
        from litellm.proxy.mcp_server.tool_registry import (
            global_mcp_tool_registry,
        )

        try:
            # Load OpenAPI spec (async to avoid "called from within a running event loop")
            spec: Final = await load_openapi_spec_async(spec_path)

            # Use base_url from config if provided, otherwise extract from spec
            explicit_base_url: Final = base_url
            if not base_url:
                base_url = get_openapi_base_url(spec, spec_path)
            configured_urls: Final = (
                tuple(url for url in (spec_path, explicit_base_url) if url)
                if spec_path.startswith(("http://", "https://"))
                else (base_url,)
            )
            verbose_logger.info("Registering OpenAPI tools for server %s with base URL: %s", server.name, base_url)

            # Get server prefix for tool naming
            server_prefix: Final = get_server_prefix(server)

            # Build headers from server configuration
            headers: dict[str, str] = {}

            # Add authentication headers if configured
            if server.authentication_token:
                from litellm.types.mcp import MCPAuth

                if server.auth_type == MCPAuth.bearer_token:
                    headers["Authorization"] = f"Bearer {strip_auth_scheme(server.authentication_token, 'Bearer')}"
                elif server.auth_type == MCPAuth.api_key:
                    headers["Authorization"] = f"ApiKey {strip_auth_scheme(server.authentication_token, 'ApiKey')}"
                elif server.auth_type == MCPAuth.basic:
                    headers["Authorization"] = f"Basic {to_basic_credentials(server.authentication_token)}"
                elif server.auth_type == MCPAuth.token:
                    headers["Authorization"] = f"token {strip_auth_scheme(server.authentication_token, 'token')}"

            # Add any static headers from server config.
            #
            # Note: `extra_headers` on MCPServer is a List[str] of header names to forward
            # from each client MCP request; values are applied at call time via
            # `_request_extra_headers` in server.py (not baked in here).
            # `static_headers` is a dict of concrete headers to always send.
            headers = (
                merge_mcp_headers(
                    extra_headers=headers,
                    static_headers=server.static_headers,
                )
                or {}
            )

            verbose_logger.debug(
                "Using headers for OpenAPI tools (excluding sensitive values): %s", list(headers.keys())
            )

            # Extract and register tools from OpenAPI paths
            paths: Final = spec.get("paths", {})
            components: Final = spec.get("components", {})
            registered_count = 0

            verbose_logger.debug("Processing %s paths from OpenAPI spec", len(paths))

            for path, path_item in paths.items():
                for method in ("get", "post", "put", "delete", "patch"):
                    if method not in path_item:
                        continue

                    operation = path_item[method]

                    # Resolve $ref params and merge path-level params into the operation.
                    resolved_operation = resolve_operation_params(operation, path_item, components)

                    # Generate tool name (without prefix initially)
                    operation_id = operation.get("operationId", f"{method}_{path.replace('/', '_')}")
                    base_tool_name = openapi_tool_name(operation_id)

                    # Add server prefix to tool name
                    prefixed_tool_name = add_server_prefix_to_name(base_tool_name, server_prefix)

                    # Get description
                    description = operation.get(
                        "summary",
                        operation.get("description", f"{method.upper()} {path}"),
                    )

                    # Build input schema using imported function
                    input_schema = build_input_schema(resolved_operation)

                    # Create tool function with headers using imported function
                    tool_func = create_tool_function(
                        path,
                        method,
                        resolved_operation,
                        base_url,
                        headers=headers,
                        configured_urls=configured_urls,
                        server_label=server.name or server.server_name or server.alias or server.server_id,
                        relays_upstream_auth=server.is_client_forwarded_token,
                        auth_type=server.auth_type,
                        upstream_token_header=server.upstream_token_header,
                    )
                    tool_func.__name__ = prefixed_tool_name
                    tool_func.__doc__ = description

                    # Register tool with prefixed name in global registry
                    global_mcp_tool_registry.register_tool(
                        name=prefixed_tool_name,
                        description=description,
                        input_schema=input_schema,
                        handler=tool_func,
                        server_id=server.server_id,
                    )

                    # Update tool name to server name mapping (for both prefixed and base names)
                    self.tool_name_to_mcp_server_name_mapping[base_tool_name] = server_prefix
                    self.tool_name_to_mcp_server_name_mapping[prefixed_tool_name] = server_prefix

                    registered_count += 1
                    verbose_logger.debug("Registered OpenAPI tool: %s for server %s", prefixed_tool_name, server.name)

            verbose_logger.info("Successfully registered %s OpenAPI tools for server %s", registered_count, server.name)

        except Exception as e:
            verbose_logger.error("Failed to register OpenAPI tools for server %s: %s", server.name, e)
            raise e

    def _cleanup_server_tool_routing_artifacts(self, server: MCPServer) -> None:
        """Drop OpenAPI global tools and name-mapping rows owned by ``server``.

        When a server leaves ``self.registry`` (eviction, ``remove_server``, etc.),
        OpenAPI tools remain in ``global_mcp_tool_registry`` and
        ``tool_name_to_mcp_server_name_mapping`` unless removed here. Stale
        mappings make ``_get_mcp_server_from_tool_name`` resolve to a prefix that
        no longer exists in the live registry.
        """
        self.invalidate_server_definition_caches(server.server_id)
        self.remove_server_tool_routing(server)

    def remove_server_tool_routing(self, server: MCPServer) -> None:
        from litellm.proxy.mcp_server.tool_registry import global_mcp_tool_registry

        prefix_root: Final = normalize_server_name(get_server_prefix(server))
        if server.spec_path and prefix_root:
            openapi_key_prefix: Final = prefix_root + MCP_TOOL_PREFIX_SEPARATOR
            global_mcp_tool_registry.unregister_tools_with_prefix(openapi_key_prefix)

        owned_normalized: Final = self.owned_mapping_values(server)

        stale_mapping_keys: Final = tuple(
            tool_name
            for tool_name, mapped_server in self.tool_name_to_mcp_server_name_mapping.items()
            if normalize_server_name(str(mapped_server)) in owned_normalized
        )

        for key in stale_mapping_keys:
            del self.tool_name_to_mcp_server_name_mapping[key]

    def owned_mapping_values(self, server: MCPServer) -> frozenset[str]:
        return frozenset(
            normalize_server_name(value) for value in (*iter_known_server_prefixes(server), server.name) if value
        )

    def server_exposes_tool(self, server: MCPServer, tool_name: str) -> bool:
        if isinstance(server, BuiltinToolServer):
            names: Final = MEMORY_NAMES if isinstance(server, BuiltinMemoryServer) else ARTIFACT_TOOL_NAMES
            return any(match_known_tool_name(bare, server, (tool_name,)) is not None for bare in names)
        owned: Final = self.owned_mapping_values(server)
        mapped_owners: Final = (
            self.tool_name_to_mcp_server_name_mapping.get(spelling)
            for spelling in iter_known_tool_name_spellings(tool_name, server)
        )
        return any(owner is not None and normalize_server_name(owner) in owned for owner in mapped_owners)

    def _known_prefix_to_server(self) -> Mapping[str, MCPServer]:
        """Every prefix form a tool name may carry, keyed to its server; a form two servers share
        stays with the one registered first."""
        return {
            normalize_server_name(known_prefix): server
            for server in reversed(tuple(self.get_registry().values()))
            for known_prefix in iter_known_server_prefixes(server)
        }

    def server_owning_tool_name_prefix(self, tool_name: str) -> MCPServer | None:
        prefix_to_server: Final = self._known_prefix_to_server()
        return self._prefix_owner(tool_name, prefix_to_server, max(map(len, prefix_to_server), default=0))

    @staticmethod
    def _prefix_owner(
        tool_name: str, prefix_to_server: Mapping[str, MCPServer], longest_prefix: int
    ) -> MCPServer | None:
        if not MCP_TOOL_PREFIX_SEPARATOR:
            matched: Final = match_known_server_prefix(tool_name, prefix_to_server.keys())
            return None if matched is None else prefix_to_server.get(matched[0])
        boundary = tool_name.rfind(  # rebind-ok: scan prefix boundaries from right to left
            MCP_TOOL_PREFIX_SEPARATOR, 0, longest_prefix + len(MCP_TOOL_PREFIX_SEPARATOR)
        )
        while boundary > 0:
            if (owner := prefix_to_server.get(tool_name[:boundary])) is not None:
                return owner
            boundary = tool_name.rfind(MCP_TOOL_PREFIX_SEPARATOR, 0, boundary + len(MCP_TOOL_PREFIX_SEPARATOR) - 1)
        return None

    def remove_server(self, mcp_server: LiteLLM_MCPServerTable):
        """
        Remove a server from the registry
        """
        evicted: MCPServer | None = self.registry.pop(mcp_server.server_id, None)
        if evicted is None and mcp_server.server_name:
            evicted = self.registry.pop(mcp_server.server_name, None)
        if evicted is not None:
            verbose_logger.debug("Removed MCP Server: %s", mcp_server.server_id or mcp_server.server_name)
            self._cleanup_server_tool_routing_artifacts(evicted)
            self.invalidate_oauth_discovery_state(evicted.server_id)
        else:
            verbose_logger.warning("Server ID %s not found in registry", mcp_server.server_id)

    def _resolve_env_vars_list(
        self,
        mcp_server: LiteLLM_MCPServerTable,
        *,
        env_vars_are_encrypted: bool,
    ) -> _EnvVarList | None:
        env_vars_list: Final = _deserialize_json_list(getattr(mcp_server, "env_vars", None))
        if env_vars_are_encrypted:
            from litellm.proxy.mcp_server.db import (  # noqa: PLC0415
                decrypt_global_env_var_values,
            )

            decrypt_global_env_var_values(env_vars_list)
        return env_vars_list

    async def _resolve_table_oauth_metadata(
        self,
        *,
        mcp_server: LiteLLM_MCPServerTable,
        auth_type: MCPAuthType,
        server_url: str | None,
        manual_issuer: str | None,
        manual_authorization_url: str | None,
        manual_token_url: str | None,
        is_discovery_auth_type: bool,
        use_issuer_anchor: bool,
        scopes: list[str] | None,
        token_exchange_endpoint: str | None,
    ) -> tuple[MCPOAuthMetadata | None, bool]:
        obo_needs_discovery = self._obo_needs_endpoint_discovery(auth_type, token_exchange_endpoint, manual_token_url)
        needs_authorization_url: Final = (
            is_discovery_auth_type and getattr(mcp_server, "oauth2_flow", None) != "client_credentials"
        )
        needs_token_url: Final = is_discovery_auth_type or obo_needs_discovery
        warn_on_empty_discovery: Final = _discovery_failure_leaves_needs_unresolved(
            needs_authorization_url=needs_authorization_url,
            needs_token_url=needs_token_url,
            manual_authorization_url=manual_authorization_url,
            manual_token_url=manual_token_url,
        )
        has_all_upstream_oauth_fields: Final = bool(manual_authorization_url and manual_token_url and scopes)
        needs_discovery: Final = _has_oauth_discovery_source(server_url, use_issuer_anchor) and (
            (is_discovery_auth_type and not has_all_upstream_oauth_fields) or obo_needs_discovery
        )
        discovery_deferred: Final = needs_discovery and not self._oauth_discovery_on_startup
        if not needs_discovery or discovery_deferred:
            mcp_oauth_metadata: MCPOAuthMetadata | None = None
        elif use_issuer_anchor and manual_issuer is not None:
            mcp_oauth_metadata = await self._fetch_issuer_anchored_oauth_metadata(manual_issuer, server_url)
        else:
            mcp_oauth_metadata = await self._descovery_metadata(
                server_url=server_url,
                allow_origin_fallback=is_discovery_auth_type,
                warn_when_no_metadata=warn_on_empty_discovery,
            )
        if use_issuer_anchor:
            return mcp_oauth_metadata, discovery_deferred
        gated_metadata: Final = (
            _restrict_discovery_to_corroborated_authorization_server(
                mcp_oauth_metadata,
                manual_authorization_url,
                mcp_server.server_id,
                bool(getattr(mcp_server, "dcr_bridge", None)),
            )
            if is_discovery_auth_type
            else mcp_oauth_metadata
        )
        _warn_oauth_endpoints_unresolved(
            server_ref=mcp_server.alias or mcp_server.server_name or mcp_server.server_id,
            server_url=server_url,
            discovery_attempted=needs_discovery,
            discovery_deferred=discovery_deferred,
            issuer_anchored=False,
            metadata=gated_metadata,
            needs_authorization_url=needs_authorization_url,
            needs_token_url=needs_token_url,
            manual_authorization_url=manual_authorization_url,
            manual_token_url=manual_token_url,
        )
        return gated_metadata, discovery_deferred

    async def build_mcp_server_from_table(
        self,
        mcp_server: LiteLLM_MCPServerTable,
        *,
        credentials_are_encrypted: bool = True,
        env_vars_are_encrypted: bool | None = None,
        register_oauth_discovery: bool = True,
        for_registry: bool = False,
    ) -> MCPServer:
        _mcp_info: Final[MCPInfo] = mcp_server.mcp_info or {}
        env_dict: Final = _deserialize_json_dict(getattr(mcp_server, "env", None))
        static_headers_dict: Final = _deserialize_json_dict(getattr(mcp_server, "static_headers", None))
        env_vars_list: Final = self._resolve_env_vars_list(
            mcp_server,
            env_vars_are_encrypted=(
                credentials_are_encrypted if env_vars_are_encrypted is None else env_vars_are_encrypted
            ),
        )
        credentials_dict: Final = _deserialize_json_dict(getattr(mcp_server, "credentials", None))

        encrypted_auth_value: str | None = None
        encrypted_client_id: str | None = None
        encrypted_client_secret: str | None = None
        if credentials_dict:
            encrypted_auth_value = credentials_dict.get("auth_value")
            encrypted_client_id = credentials_dict.get("client_id")
            encrypted_client_secret = credentials_dict.get("client_secret")

        auth_value: str | None = None
        if encrypted_auth_value:
            if credentials_are_encrypted:
                auth_value = decrypt_value_helper(
                    value=encrypted_auth_value,
                    key="auth_value",
                    exception_type="debug",
                    return_original_value=True,
                )
            else:
                auth_value = encrypted_auth_value

        client_id_value: str | None = None
        if encrypted_client_id:
            if credentials_are_encrypted:
                client_id_value = decrypt_value_helper(
                    value=encrypted_client_id,
                    key="client_id",
                    exception_type="debug",
                    return_original_value=True,
                )
            else:
                client_id_value = encrypted_client_id

        client_secret_value: str | None = None
        if encrypted_client_secret:
            if credentials_are_encrypted:
                client_secret_value = decrypt_value_helper(
                    value=encrypted_client_secret,
                    key="client_secret",
                    exception_type="debug",
                    return_original_value=True,
                )
            else:
                client_secret_value = encrypted_client_secret

        # AWS SigV4 credential fields
        aws_creds: Final = self._extract_aws_credentials(credentials_dict, credentials_are_encrypted)

        scopes: list[str] | None = None
        if credentials_dict:
            scopes_value: Final = credentials_dict.get("scopes")
            if scopes_value is not None:
                scopes = self._extract_scopes(scopes_value)

        stored_scopes: Final[object] = credentials_dict.get("scopes") if credentials_dict else None
        scopes_as_objects: Final = (
            cast(Sequence[object], stored_scopes)  # cast-ok: list shape validated below
            if isinstance(stored_scopes, list)
            else ()
        )
        configured_scopes: Final = (
            tuple(scope for scope in scopes_as_objects if isinstance(scope, str))
            if scopes_as_objects and all(isinstance(scope, str) and scope for scope in scopes_as_objects)
            else None
        )

        name_for_prefix: Final = mcp_server.alias or mcp_server.server_name or mcp_server.server_id

        mcp_info: Final[MCPInfo] = _mcp_info.copy()
        if "server_name" not in mcp_info:
            mcp_info["server_name"] = mcp_server.server_name or mcp_server.server_id
        if "description" not in mcp_info and mcp_server.description:
            mcp_info["description"] = mcp_server.description
        _normalize_mcp_server_cost_info(mcp_info)

        auth_type: Final = cast(MCPAuthType, mcp_server.auth_type)
        server_url: Final = mcp_server.url
        manual_issuer: Final = _blank_to_none(mcp_server.issuer)
        manual_authorization_url = _blank_to_none(mcp_server.authorization_url)
        manual_token_url = _blank_to_none(mcp_server.token_url)
        manual_registration_url = _blank_to_none(mcp_server.registration_url)
        is_discovery_auth_type: Final = auth_type in UPSTREAM_OAUTH_DISCOVERY_AUTH_TYPES
        token_exchange_endpoint: Final = mcp_server.token_exchange_endpoint or (
            credentials_dict.get("token_exchange_endpoint") if credentials_dict else None
        )
        use_issuer_anchor: Final = _uses_issuer_anchor(
            manual_issuer,
            is_discovery_auth_type
            or self._obo_needs_endpoint_discovery(auth_type, token_exchange_endpoint, manual_token_url),
        )
        configured_authorization_url: Final = manual_authorization_url
        configured_token_url: Final = manual_token_url
        configured_registration_url: Final = manual_registration_url
        manual_authorization_url, manual_token_url, manual_registration_url = _endpoints_yield_to_issuer(
            manual_issuer,
            is_discovery_auth_type,
            manual_authorization_url,
            manual_token_url,
            manual_registration_url,
            mcp_server.alias or mcp_server.server_name or mcp_server.server_id,
        )
        is_admin_admitted: Final = (
            for_registry
            and mcp_server.approval_status == "active"
            and mcp_server.submitted_by is None
            and mcp_server.submitted_at is None
        )
        raw_admin_oauth_urls: Final = admin_trusted_oauth_urls_from_info(_mcp_info) if is_admin_admitted else {}
        current_oauth_url_values: Final = {
            "token_url": configured_token_url,
            "registration_url": configured_registration_url,
            "token_exchange_endpoint": token_exchange_endpoint
            or _blank_to_none(credentials_dict.get("token_exchange_endpoint") if credentials_dict else None),
            "id_jag_resource_token_endpoint": _blank_to_none(
                credentials_dict.get("id_jag_resource_token_endpoint") if credentials_dict else None
            ),
        }
        admin_trusted_oauth_urls: Final = {
            field: val for field, val in raw_admin_oauth_urls.items() if current_oauth_url_values.get(field) == val
        }
        discovered_oauth_metadata, _ = await self._resolve_table_oauth_metadata(
            mcp_server=mcp_server,
            auth_type=auth_type,
            server_url=server_url,
            manual_issuer=manual_issuer,
            manual_authorization_url=manual_authorization_url,
            manual_token_url=manual_token_url,
            is_discovery_auth_type=is_discovery_auth_type,
            use_issuer_anchor=use_issuer_anchor,
            scopes=scopes,
            token_exchange_endpoint=token_exchange_endpoint,
        )
        gated_oauth_metadata: Final = await _without_refused_endpoints(discovered_oauth_metadata)

        resolved_scopes: Final = scopes or (gated_oauth_metadata.scopes if gated_oauth_metadata else None)
        discovered_issuer: Final = (
            gated_oauth_metadata.discovered_issuer
            if gated_oauth_metadata and not gated_oauth_metadata.from_origin_fallback
            else None
        )
        effective_issuer: Final = manual_issuer or discovered_issuer

        new_server: Final = MCPServer(
            server_id=mcp_server.server_id,
            name=name_for_prefix,
            protocol_version=TypeAdapter(MCPUpstreamProtocol).validate_python(
                _mcp_info.get("protocol_version", "auto")
            ),
            alias=getattr(mcp_server, "alias", None),
            server_name=getattr(mcp_server, "server_name", None),
            url=mcp_server.url,
            admin_trusted_oauth_urls=admin_trusted_oauth_urls,
            spec_path=getattr(mcp_server, "spec_path", None),
            transport=cast(MCPTransportType, mcp_server.transport),
            auth_type=auth_type,
            authentication_token=auth_value,
            mcp_info=strip_admin_oauth_url_trust(mcp_info),
            description=mcp_server.description,
            extra_headers=getattr(mcp_server, "extra_headers", None),
            static_headers=static_headers_dict,
            env_vars=env_vars_list,
            dcr_issuer=credentials_dict.get("dcr_issuer") if credentials_dict else None,
            dcr_server_url=credentials_dict.get("dcr_server_url") if credentials_dict else None,
            client_id=client_id_value or getattr(mcp_server, "client_id", None),
            client_secret=client_secret_value or getattr(mcp_server, "client_secret", None),
            oauth2_flow=self._explicit_oauth2_flow(getattr(mcp_server, "oauth2_flow", None)),
            scopes=resolved_scopes,
            configured_scopes=configured_scopes,
            issuer=effective_issuer,
            authorization_server_metadata=(
                gated_oauth_metadata.authorization_server_metadata if gated_oauth_metadata else None
            ),
            client_id_metadata_document_supported=(
                gated_oauth_metadata.client_id_metadata_document_supported if gated_oauth_metadata else None
            ),
            authorization_response_iss_parameter_supported=(
                gated_oauth_metadata.authorization_response_iss_parameter_supported if gated_oauth_metadata else False
            ),
            issuer_is_anchored=use_issuer_anchor,
            authorization_url=manual_authorization_url or getattr(gated_oauth_metadata, "authorization_url", None),
            token_url=manual_token_url or getattr(gated_oauth_metadata, "token_url", None),
            registration_url=manual_registration_url or getattr(gated_oauth_metadata, "registration_url", None),
            configured_authorization_url=configured_authorization_url,
            configured_token_url=configured_token_url,
            configured_registration_url=configured_registration_url,
            token_endpoint_auth_method=(
                credentials_dict.get("token_endpoint_auth_method") if credentials_dict else None
            ),
            command=getattr(mcp_server, "command", None),
            args=getattr(mcp_server, "args", None) or [],
            env=env_dict,
            access_groups=getattr(mcp_server, "mcp_access_groups", None),
            allowed_tools=getattr(mcp_server, "allowed_tools", None),
            disallowed_tools=getattr(mcp_server, "disallowed_tools", None),
            allow_all_keys=mcp_server.allow_all_keys,
            available_on_public_internet=bool(getattr(mcp_server, "available_on_public_internet", True)),
            delegate_auth_to_upstream=bool(getattr(mcp_server, "delegate_auth_to_upstream", False)),
            oauth_passthrough=bool(getattr(mcp_server, "oauth_passthrough", False)),
            dcr_bridge=getattr(mcp_server, "dcr_bridge", None),
            per_server_oauth_discovery=bool(getattr(mcp_server, "per_server_oauth_discovery", False)),
            oauth_identity_binding=mcp_server.oauth_identity_binding,
            forward_client_meta=bool(getattr(mcp_server, "forward_client_meta", False)),
            created_at=getattr(mcp_server, "created_at", None),
            updated_at=getattr(mcp_server, "updated_at", None),
            tool_name_to_display_name=_deserialize_json_dict(getattr(mcp_server, "tool_name_to_display_name", None)),
            tool_name_to_description=_deserialize_json_dict(getattr(mcp_server, "tool_name_to_description", None)),
            pinned_tools=parse_pinned_tools(getattr(mcp_server, "pinned_tools", None)),
            is_byok=bool(getattr(mcp_server, "is_byok", False)),
            byok_description=getattr(mcp_server, "byok_description", None) or [],
            byok_api_key_help_url=getattr(mcp_server, "byok_api_key_help_url", None),
            source_url=getattr(mcp_server, "source_url", None),
            # AWS SigV4 fields
            aws_access_key_id=aws_creds.get("aws_access_key_id"),
            aws_secret_access_key=aws_creds.get("aws_secret_access_key"),
            aws_session_token=aws_creds.get("aws_session_token"),
            aws_region_name=aws_creds.get("aws_region_name"),
            aws_service_name=aws_creds.get("aws_service_name"),
            aws_role_name=aws_creds.get("aws_role_name"),
            aws_session_name=aws_creds.get("aws_session_name"),
            instructions=mcp_server.instructions,
            # Token exchange (OBO) fields: dedicated columns, with the credentials blob as a
            # back-compat fallback for servers persisted before the columns existed.
            token_exchange_endpoint=mcp_server.token_exchange_endpoint
            or (credentials_dict.get("token_exchange_endpoint") if credentials_dict else None),
            audience=mcp_server.audience or (credentials_dict.get("audience") if credentials_dict else None),
            subject_token_type=mcp_server.subject_token_type
            or (credentials_dict.get("subject_token_type") if credentials_dict else None)
            or DEFAULT_SUBJECT_TOKEN_TYPE,
            upstream_resource=(credentials_dict.get("upstream_resource") if credentials_dict else None),
            upstream_token_header=(credentials_dict.get("upstream_token_header") if credentials_dict else None),
            # ID-JAG fields — read from credentials JSON blob
            id_jag_resource_token_endpoint=(
                credentials_dict.get("id_jag_resource_token_endpoint") if credentials_dict else None
            ),
            id_jag_resource=(credentials_dict.get("id_jag_resource") if credentials_dict else None),
            id_jag_subject_source=(credentials_dict.get("id_jag_subject_source") if credentials_dict else None),
            id_jag_resource_client_id=(credentials_dict.get("id_jag_resource_client_id") if credentials_dict else None),
            id_jag_resource_client_secret=self._decrypt_credential_field(
                credentials_dict.get("id_jag_resource_client_secret") if credentials_dict else None,
                "id_jag_resource_client_secret",
                credentials_are_encrypted,
            ),
            client_private_key=self._decrypt_credential_field(
                credentials_dict.get("client_private_key") if credentials_dict else None,
                "client_private_key",
                credentials_are_encrypted,
            ),
            client_private_key_id=(credentials_dict.get("client_private_key_id") if credentials_dict else None),
            client_assertion_signing_alg=(
                credentials_dict.get("client_assertion_signing_alg") if credentials_dict else None
            )
            or "RS256",
            token_exchange_profile=mcp_server.token_exchange_profile
            or (credentials_dict.get("token_exchange_profile") if credentials_dict else None)
            or "rfc8693",
            timeout=getattr(mcp_server, "timeout", None),
            max_concurrent_requests=getattr(mcp_server, "max_concurrent_requests", None),
            rpm=mcp_server.rpm,
            events=_stored_events_config(getattr(mcp_server, "events", None)),
        )
        _warn_legacy_delegate_auth_if_applicable(new_server, source="database")
        warn_if_claims_unenforced(new_server)
        if register_oauth_discovery:
            self._set_oauth_discovery_deferred(
                new_server.server_id,
                _requires_oauth_discovery(server_url, use_issuer_anchor, new_server),
            )
        return new_server

    async def maybe_register_openapi_tools(self, server: MCPServer, *, initialize_mapping: bool = True):
        """Register OpenAPI tools if the server has a spec_path configured."""
        if server.spec_path:
            verbose_logger.info("Loading OpenAPI spec from %s for server %s", server.spec_path, server.name)
            await self._register_openapi_tools(
                spec_path=server.spec_path,
                server=server,
                base_url=server.url or "",
            )
            if initialize_mapping:
                self.initialize_tool_name_to_mcp_server_name_mapping()

    async def _with_stored_accounts(self, server: MCPServer) -> MCPServer:
        from litellm.proxy.proxy_server import prisma_client  # noqa: PLC0415  # lazy: proxy_server imports this module

        stored: Final = await try_read_stored_auth_profiles(prisma_client, {server.server_id: server.updated_at})
        return with_stored_auth_profiles(server, stored, self.registry.get(server.server_id))

    async def add_server(self, mcp_server: LiteLLM_MCPServerTable):
        # The runtime registry is the allowlist for tool calls and health
        # probes (which spawn the underlying transport, including stdio
        # subprocesses). Match the eligibility set used by the bulk DB
        # filter in reload_servers_from_database() — NULL is legacy and
        # "approved" is a legacy alias for "active".
        if mcp_server.approval_status not in (None, "active", "approved"):
            return
        try:
            if mcp_server.server_id not in self.registry:
                # Callers hand us a record returned by the db.py read/write
                # helpers, which already decrypt global env var values (the
                # `credentials` field is the only one still encrypted here).
                # Re-decrypting plaintext would zero the values, so build with
                # env_vars_are_encrypted=False.
                self.warn_if_newly_blocked_stdio(mcp_server, None)
                new_server: Final = await self._with_stored_accounts(
                    await self.build_mcp_server_from_table(mcp_server, env_vars_are_encrypted=False, for_registry=True)
                )
                self.assign_unique_short_prefix(new_server)
                self.invalidate_server_definition_caches(mcp_server.server_id)
                self.registry[mcp_server.server_id] = new_server
                await self.maybe_register_openapi_tools(new_server)
                if new_server.spec_path:
                    self._drop_listed_tools(mcp_server.server_id)
                self.prime_oauth_metadata_discovery(new_server)
                verbose_logger.debug("Added MCP Server: %s", new_server.name)

        except Exception as e:
            verbose_logger.debug("Failed to add MCP server: %s", e)
            raise e

    async def update_server(self, mcp_server: LiteLLM_MCPServerTable):
        # If a previously-active server has been moved out of the active
        # state, evict any stale registry entry so subsequent tool calls and
        # health probes can't reach it.
        if mcp_server.approval_status not in (None, "active", "approved"):
            evicted = self.registry.pop(mcp_server.server_id, None)
            if evicted is None and mcp_server.server_name:
                evicted = self.registry.pop(mcp_server.server_name, None)
            if evicted is not None:
                self._cleanup_server_tool_routing_artifacts(evicted)
                self.invalidate_oauth_discovery_state(evicted.server_id)
            return
        try:
            if mcp_server.server_id in self.registry:
                # See add_server: db.py helpers already decrypted env var
                # values, so don't decrypt them a second time here.
                new_server: Final = await self._with_stored_accounts(
                    await self.build_mcp_server_from_table(mcp_server, env_vars_are_encrypted=False, for_registry=True)
                )
                # Carry the previously-resolved short prefix across so the
                # tool names stay stable for clients holding cached lists.
                existing_prefix: Final = self.registry[mcp_server.server_id].short_prefix
                if existing_prefix and not new_server.short_prefix:
                    new_server.short_prefix = existing_prefix
                carry_forward_resolved_oauth_endpoints(
                    new_server=new_server,
                    previous_server=self.registry[mcp_server.server_id],
                )
                self.assign_unique_short_prefix(new_server)
                self.invalidate_server_definition_caches(mcp_server.server_id)
                self.registry[mcp_server.server_id] = new_server
                await self.maybe_register_openapi_tools(new_server)
                if new_server.spec_path:
                    self._drop_listed_tools(mcp_server.server_id)
                self.prime_oauth_metadata_discovery(new_server)
                verbose_logger.debug("Updated MCP Server: %s", new_server.name)

        except Exception as e:
            verbose_logger.debug("Failed to udpate MCP server: %s", e)
            raise e

    def get_all_mcp_server_ids(self) -> set[str]:
        """
        Get all MCP server IDs
        """
        all_servers: Final = list(self.get_registry().values())
        return {server.server_id for server in all_servers}

    def get_allow_all_keys_server_ids(self) -> list[str]:
        """Return server IDs that bypass per-key restrictions."""
        return [server.server_id for server in self.get_registry().values() if server.allow_all_keys is True]

    @staticmethod
    def get_byom_submitted_servers_cache_key(user_id: str) -> str:
        return f"byom_submitted_servers:{user_id}"

    @with_service_target(MCP_SERVERS_TARGET)
    async def invalidate_byom_submitted_servers_cache(self, user_id: str | None) -> None:
        if not user_id:
            return
        try:
            from litellm.proxy.proxy_server import mcp_state_cache

            await mcp_state_cache.async_delete_cache(key=self.get_byom_submitted_servers_cache_key(user_id))
        except Exception as e:  # noqa: BLE001
            verbose_logger.warning("Failed to invalidate BYOM submitted MCP server cache: %s", e)

    @with_service_target(MCP_SERVERS_TARGET)
    async def _get_active_submitted_mcp_server_ids_for_user(
        self, user_api_key_auth: UserAPIKeyAuth | None
    ) -> list[str]:
        submitter_user_id: Final = mcp_grant_user_id(user_api_key_auth) if user_api_key_auth else None
        if not submitter_user_id:
            return []

        try:
            from litellm.proxy.mcp_server.db import (  # noqa: PLC0415
                get_active_submitted_mcp_server_ids_for_user,
            )
            from litellm.proxy.proxy_server import mcp_state_cache, prisma_client
        except Exception as e:  # noqa: BLE001
            verbose_logger.warning("Failed to load BYOM submitted MCP server cache dependencies: %s", e)
            return []

        byom_cache_key: Final = self.get_byom_submitted_servers_cache_key(submitter_user_id)
        submitted_server_ids: list[str] | None = None
        try:
            cached_submitted_server_ids: Final = _UNTYPED_VALUE.validate_python(
                await mcp_state_cache.async_get_cache(key=byom_cache_key)
            )
            if cached_submitted_server_ids is not None:
                submitted_server_ids = cast(list[str], cached_submitted_server_ids)
        except Exception as e:  # noqa: BLE001
            verbose_logger.warning("Failed to read BYOM submitted MCP server cache: %s", e)

        if submitted_server_ids is None:
            if prisma_client is None:
                submitted_server_ids = []
            else:
                try:
                    submitted_server_ids = await get_active_submitted_mcp_server_ids_for_user(
                        prisma_client, submitter_user_id
                    )
                except Exception as e:  # noqa: BLE001
                    verbose_logger.warning("Failed to read BYOM submitted MCP servers from database: %s", e)
                    submitted_server_ids = []
            try:
                await mcp_state_cache.async_set_cache(
                    key=byom_cache_key,
                    value=submitted_server_ids,
                    ttl=60,
                )
            except Exception as e:  # noqa: BLE001
                verbose_logger.warning("Failed to write BYOM submitted MCP server cache: %s", e)

        return [server_id for server_id in submitted_server_ids if self.get_mcp_server_by_id(server_id) is not None]

    async def operator_open_server_ids(
        self,
        user_api_key_auth: UserAPIKeyAuth | None = None,
        *,
        allow_all_server_ids: list[str] | None = None,
        submitted_server_ids: list[str] | None = None,
    ) -> frozenset[str]:
        """Servers reachable through OPEN channels rather than a grant: operator-opened
        ``allow_all_keys`` servers, plus the caller's own active BYOM submissions when the caller
        carries no explicit ``mcp_servers`` scope.

        The single owner of that question for BOTH axes. The server union in
        ``get_allowed_mcp_servers`` adds these ids, and the admitted subject's tool resolution asks
        the same question to treat an open-channel server as default-open for tools — exactly how a
        virtual key experiences it. Encoding the channel membership twice is how a server ends up
        listable but uninvokable.

        Empty inside a toolset scope: toolset_mcp_route / dynamic_mcp_route set
        the caller's server-only ``mcp_toolset_id`` before calling the handler, pinning the request to the toolset's
        own servers (checking op.mcp_toolsets==[] instead would false-positive on DB-default rows
        where Postgres initialises the column to ARRAY[]::TEXT[]).

        ``allow_all_server_ids`` / ``submitted_server_ids`` are injectable so the server union,
        which precomputes both for its fallback path, does not compute them twice."""
        if user_api_key_auth is not None and (
            user_api_key_auth.mcp_toolset_id is not None or user_api_key_auth.mcp_explicit_grants_only
        ):
            return frozenset()
        open_ids: Final = frozenset(
            allow_all_server_ids if allow_all_server_ids is not None else self.get_allow_all_keys_server_ids()
        )
        key_object_permission: Final = user_api_key_auth.object_permission if user_api_key_auth else None
        # "Explicitly scoped, so do not widen with BYOM" is a rule about a CREDENTIAL that carries
        # its own mcp_servers list. It does not describe a keyless admitted subject: its
        # object_permission is the user's own row, whose mcp_servers column is [] by DB default, so
        # applying this rule would hide almost every admitted user's OWN submitted servers. Their
        # submissions are theirs by authorship, and their scope comes from the per-source union.
        has_explicit_object_permission: Final = (
            not is_mcp_admitted_user_subject(user_api_key_auth)
            and key_object_permission is not None
            and (key_object_permission.mcp_servers is not None)
        )
        if has_explicit_object_permission:
            return open_ids
        submitted_ids: Final = (
            submitted_server_ids
            if submitted_server_ids is not None
            else await self._get_active_submitted_mcp_server_ids_for_user(user_api_key_auth)
        )
        return open_ids | frozenset(submitted_ids)

    @staticmethod
    def _admitted_session_resource_scope(user_api_key_auth: UserAPIKeyAuth | None) -> frozenset[str] | None:
        """The servers an admitted session subject's bearer was scoped to at authorize
        time (RFC 8707 resource), or None for every other principal shape and for unscoped
        sessions. Read at every return path of :meth:`get_allowed_mcp_servers`, including
        the exception fallback, and applied AFTER every union (grants, operator-open,
        submitted) because the scope is a ceiling over the whole reachable set; a resolver
        fault therefore never widens a scoped bearer to the allow-all set."""
        if user_api_key_auth is None or not is_mcp_admitted_user_subject(user_api_key_auth):
            return None
        resource_server_ids: Final = user_api_key_auth.mcp_session_resource_server_ids
        return None if resource_server_ids is None else frozenset(resource_server_ids)

    @staticmethod
    def _is_visible_to(user_api_key_auth: UserAPIKeyAuth | None, server: MCPServer | None) -> bool:
        skipped_sign_in: Final = user_api_key_auth is None or isinstance(user_api_key_auth, MCPUnsignedCaller)
        return not skipped_sign_in or has_upstream_auth_boundary(server)

    def _filter_native_tools_for_caller(
        self,
        server_ids: Sequence[str],
        user_api_key_auth: UserAPIKeyAuth | None,
    ) -> tuple[str, ...]:
        if user_api_key_auth is not None and not user_api_key_auth.user_id:
            return tuple(
                server_id
                for server_id in server_ids
                if server_id not in (ARTIFACTS_MCP_ID, MEMORY_ID)
                or (server_id == MEMORY_ID and managed_agent_policy(user_api_key_auth) is not None)
                or not isinstance(self.get_mcp_server_by_id(server_id), BuiltinToolServer)
            )
        return tuple(server_ids)

    async def get_allowed_mcp_servers(
        self,
        user_api_key_auth: UserAPIKeyAuth | None = None,
        *,
        access: MCPServerAccess | None = None,
        general_settings: Mapping[str, object] | None = None,
    ) -> list[str]:
        """
        Get the allowed MCP Servers for the user.

        Priority:
        1. If object_permission.mcp_servers is explicitly set, use it (even for admins)
        2. If admin, not bound to a real team, and no object_permission, return all servers
        3. Otherwise, use standard permission checks
        """
        allowed: Final = await self._get_allowed_mcp_servers_unfiltered(
            user_api_key_auth,
            access=access,
            general_settings=general_settings,
        )
        return list(self._filter_native_tools_for_caller(allowed, user_api_key_auth))

    async def _get_allowed_mcp_servers_unfiltered(
        self,
        user_api_key_auth: UserAPIKeyAuth | None = None,
        *,
        access: MCPServerAccess | None = None,
        general_settings: Mapping[str, object] | None = None,
    ) -> Sequence[str]:
        if managed_agent_policy(user_api_key_auth) is not None:
            managed: Final = await MCPRequestHandler.get_allowed_mcp_servers(user_api_key_auth)
            return managed if access is None else [server for server in managed if server in access.server_ids]

        from litellm.proxy.proxy_server import general_settings as proxy_general_settings

        resolved_general_settings: Final = proxy_general_settings if general_settings is None else general_settings
        explicit_grants_only: Final = bool(user_api_key_auth and user_api_key_auth.mcp_explicit_grants_only)
        allow_all_server_ids: Final = self.get_allow_all_keys_server_ids()
        registry: Final = self.get_registry()

        # A keyless admitted subject is resolved per grant source, and channel decisions that are
        # absolute for a scoped KEY credential are not absolute for it: its own opt-out silences its
        # own source (handled per source in the resolver), never its teams' grants. Its admin role
        # rides the HUMAN, not the credential: an admin's session resolves the same registry their
        # dashboard shows (connect-page parity), bounded like an admin key by explicit
        # object_permission scope, the entitlement ceiling, and the session resource scope below.
        is_admitted_subject: Final = is_mcp_admitted_user_subject(user_api_key_auth)

        # The key explicitly opted out of every MCP server. Return zero before
        # layering on allow_all_keys or submitted servers so the opt-out is absolute.
        key_object_permission: Final = user_api_key_auth.object_permission if user_api_key_auth else None
        if (
            not is_admitted_subject
            and key_object_permission is not None
            and (SpecialMCPServerNames.no_mcp_servers.value in (key_object_permission.mcp_servers or []))
        ):
            return []

        # Check if object_permission.mcp_servers is explicitly set (not None, empty list is valid)
        has_explicit_object_permission: Final = key_object_permission is not None and (
            key_object_permission.mcp_servers is not None
        )
        if has_explicit_object_permission:
            verbose_logger.debug("Object permission mcp_servers explicitly set: %s", key_object_permission.mcp_servers)

        # BYOM creator visibility never widens a key that was explicitly scoped:
        # only keys without their own mcp_servers list get submitted servers unioned in.
        submitted_server_ids: Final = (
            []
            if has_explicit_object_permission or explicit_grants_only
            else await self._get_active_submitted_mcp_server_ids_for_user(user_api_key_auth)
        )

        try:
            # Admin view with no explicit object permission and no entitlement ceiling resolves the
            # whole registry, for keys AND admitted session subjects alike (one predicate owns the
            # question). Seeded into the union rather than returned early so the session resource
            # scope below still bounds a per-server envelope held by an admin.
            admin_unscoped: Final = await MCPRequestHandler.admin_view_unscoped(user_api_key_auth)
            resolved_access: Final = (
                MCPServerAccess(server_ids=())
                if admin_unscoped
                else access or await MCPRequestHandler.get_mcp_server_access(user_api_key_auth)
            )
            resolved_server_ids: Final = (
                set(self.get_registry().keys()) if admin_unscoped else set(resolved_access.server_ids)
            )
            combined_servers: Final = set(resolved_server_ids)
            verbose_logger.debug("Allowed MCP Servers for user api key auth: %s", combined_servers)
            combined_servers.update(
                await self.operator_open_server_ids(
                    user_api_key_auth,
                    allow_all_server_ids=allow_all_server_ids,
                    submitted_server_ids=submitted_server_ids,
                )
            )

            is_anonymous: Final = not (
                user_api_key_auth
                and (
                    getattr(user_api_key_auth, "user_id", None)
                    or getattr(user_api_key_auth, "user_role", None)
                    or getattr(user_api_key_auth, "api_key", None)
                )
            )
            if is_anonymous:
                anonymous_server_ids: Final = [
                    server.server_id
                    for server in self.get_registry().values()
                    if server.auth_type == MCPAuth.true_passthrough or is_legacy_upstream_delegate(server)
                ]
                combined_servers.update(anonymous_server_ids)

            restrict_allow_all: Final = (
                resolved_general_settings.get("mcp_allow_all_keys_respects_mcp_scope", False)
                and user_api_key_auth is not None
                and user_api_key_auth.via_virtual_key
                and resolved_access.scope != "unscoped"
            )
            if restrict_allow_all:
                combined_servers.difference_update(
                    set(allow_all_server_ids)
                    - resolved_server_ids
                    - (set(submitted_server_ids) if resolved_access.scope != "unresolved" else set())
                )
            if len(combined_servers) == 0:
                verbose_logger.debug("No allowed MCP Servers found for user api key auth.")
            scope = MCPServerManager._admitted_session_resource_scope(user_api_key_auth)
            return [
                server_id
                for server_id in combined_servers
                if (scope is None or server_id in scope)
                and self._is_visible_to(user_api_key_auth, registry.get(server_id))
            ]
        except Exception:  # noqa: BLE001
            verbose_logger.exception(
                "Failed to get allowed MCP servers; team-level object_permission "
                "grants may be dropped. Falling back to global and submitted servers."
            )
            scope = MCPServerManager._admitted_session_resource_scope(user_api_key_auth)
            return [
                server_id
                for server_id in dict.fromkeys(allow_all_server_ids + submitted_server_ids)
                if not explicit_grants_only
                and (scope is None or server_id in scope)
                and self._is_visible_to(user_api_key_auth, registry.get(server_id))
            ]

    @with_service_target(MCP_SERVERS_TARGET)
    async def resolve_toolset_tool_permissions(
        self,
        toolset_ids: list[str],
        *,
        requires_fresh_policy: bool = False,
    ) -> dict[str, list[str]]:
        """
        Resolve a list of toolset IDs into a mcp_tool_permissions dict.

        Returns: {server_id: [tool_name, ...]} — the union of all tools across
        the given toolsets.  Results are cached via ``mcp_state_cache`` (a
        Redis-backed ``DualCache`` in production) so that cache entries are
        shared across workers and cold-cache DB hits are minimised.

        ``requires_fresh_policy`` bypasses the cache and reads the writer so a
        revocation is honoured on the very next request; a read fault then
        propagates instead of resolving to no grants.

        A row names a tool on the server identified by ``server_id``, so the
        stored name is the tool's own name and is used as written.  It is never
        reduced by the server's wire prefix: that prefix is added on the way out
        and is not part of any tool's identity, so treating a leading segment as
        one silently renames the tool when a native name happens to begin with
        it (``greyhound_internal_events`` on a server prefixed ``greyhound``).
        """
        config_toolsets: Final = tuple(
            self.config_mcp_toolsets[toolset_id] for toolset_id in toolset_ids if toolset_id in self.config_mcp_toolsets
        )
        # A failed read for database toolsets alone is cached as {} for the TTL. A row that also holds config
        # toolsets would take that {} as "no database grants" and serve the config grants alone.
        database_permissions: Final = await self._resolve_database_toolset_tool_permissions(
            [toolset_id for toolset_id in toolset_ids if toolset_id not in self.config_mcp_toolsets],
            requires_fresh_policy=requires_fresh_policy,
            mixes_config_toolsets=bool(config_toolsets),
        )
        if database_permissions is None:
            return {}
        granted: Final = tuple(
            chain(
                chain.from_iterable(
                    ((server_id, tool) for tool in tools) for server_id, tools in database_permissions.items()
                ),
                chain.from_iterable(
                    ((tool["server_id"], tool["tool_name"]) for tool in toolset.tools) for toolset in config_toolsets
                ),
            )
        )
        return {
            server_id: list(dict.fromkeys(tool for granted_id, tool in granted if granted_id == server_id))
            for server_id in dict.fromkeys(server_id for server_id, _ in granted)
        }

    async def _resolve_database_toolset_tool_permissions(
        self, toolset_ids: Sequence[str], *, requires_fresh_policy: bool, mixes_config_toolsets: bool
    ) -> Mapping[str, Sequence[str]] | None:
        from litellm.proxy.mcp_server.toolset_db import list_mcp_toolsets
        from litellm.proxy.proxy_server import mcp_state_cache, prisma_client, user_api_key_cache
        from litellm.repositories.strict_cache_refill import strict_cache_refill

        if not toolset_ids:
            return {}
        if prisma_client is None:
            return None

        strict_refill: Final = requires_fresh_policy or strict_cache_refill()
        cache_key: Final = "toolset_perms:" + ",".join(sorted(toolset_ids))
        cached: Final = (
            None
            if strict_refill
            else _TOOLSET_PERMISSIONS.validate_python(await mcp_state_cache.async_get_cache(key=cache_key))
        )
        if cached is not None and (cached or not mixes_config_toolsets):
            return cached

        try:
            toolsets: Final = await list_mcp_toolsets(
                prisma_client, toolset_ids=toolset_ids, use_writer=strict_refill, raise_on_fault=mixes_config_toolsets
            )
            tool_permissions: Final[dict[str, list[str]]] = {}
            for toolset in toolsets:
                for tool in toolset.tools:
                    allowed_names = tool_permissions.setdefault(tool["server_id"], [])
                    if tool["tool_name"] not in allowed_names:
                        allowed_names.append(tool["tool_name"])
            await mcp_state_cache.async_set_cache(
                key=cache_key,
                value=tool_permissions,
                ttl=get_management_object_ttl(user_api_key_cache),
            )
            return tool_permissions
        except Exception as e:
            if strict_refill:
                raise
            verbose_logger.warning("Failed to resolve toolset permissions: %s", e)
            return None

    def invalidate_toolset_cache(self, toolset_id: str | None = None) -> None:
        """Evict cached toolset permission entries.

        Called after create/update/delete of a toolset so stale data is not served.
        The in-memory layer of ``mcp_state_cache`` is cleared immediately;
        Redis entries expire naturally after the configured TTL.
        Pass toolset_id to evict only entries containing that ID, or None to clear all.
        """
        # Clear the in-memory layer of the shared DualCache for affected keys.
        # We can't enumerate Redis keys by pattern, so Redis entries expire via TTL.
        try:
            from litellm.proxy.proxy_server import mcp_state_cache

            in_mem: Final = mcp_state_cache.in_memory_cache
            cache_dict: Final[_InMemoryCacheDict] = getattr(in_mem, "cache_dict", {})
            if toolset_id is None:
                keys_to_remove = [k for k in cache_dict if k.startswith("toolset_")]
            else:
                # Evict permission-cache entries that reference this toolset ID.
                # Also evict ALL name-cache entries (toolset_name:*): we can't map
                # toolset_id → toolset_name without a DB call, and the name may have
                # changed in an update anyway.
                keys_to_remove = [
                    k
                    for k in cache_dict
                    if (k.startswith("toolset_perms:") and toolset_id in k) or k.startswith("toolset_name:")
                ]
            for k in keys_to_remove:
                in_mem.delete_cache(k)
        except Exception as e:
            verbose_logger.warning("invalidate_toolset_cache: failed to evict in-memory entries: %s", e)

    @with_service_target(MCP_SERVERS_TARGET)
    async def get_toolset_by_name_cached(
        self,
        prisma_client: PrismaClient,
        toolset_name: str,
    ) -> "MCPToolset | None":
        """Return a toolset by name, cached in ``mcp_state_cache`` (Redis-backed
        ``DualCache`` in production) to avoid a DB hit on every routed request.

        Serialisation note: the cache value is stored as a plain JSON-safe dict via
        ``model_dump(mode="json")`` so that Redis round-trips correctly in multi-worker
        deployments.  On a cache hit we reconstruct the ``MCPToolset`` Pydantic object
        so callers can always use attribute access (e.g. ``toolset.toolset_id``).
        """
        config_toolset: Final = next(
            (toolset for toolset in self.config_mcp_toolsets.values() if toolset.toolset_name == toolset_name), None
        )
        if config_toolset is not None:
            return config_toolset
        from litellm.proxy.proxy_server import mcp_state_cache, user_api_key_cache

        cache_key: Final = f"toolset_name:{toolset_name}"
        cached: Final = _UNTYPED_VALUE.validate_python(await mcp_state_cache.async_get_cache(key=cache_key))
        if cached is not None:
            # Sentinel value used to cache "not found" so we don't re-query for
            # names that don't exist.
            if cached == "__not_found__":
                return None
            if isinstance(cached, MCPToolset):
                return cached
            return MCPToolset.model_validate(cached)

        from litellm.proxy.mcp_server.toolset_db import (
            get_mcp_toolset_by_name,
        )

        toolset: Final = await get_mcp_toolset_by_name(prisma_client, toolset_name)
        await mcp_state_cache.async_set_cache(
            key=cache_key,
            value=(toolset.model_dump(mode="json") if toolset is not None else "__not_found__"),
            ttl=get_management_object_ttl(user_api_key_cache),
        )
        return toolset

    def filter_server_ids_by_ip(self, server_ids: list[str], client_ip: str | None) -> list[str]:
        """
        Filter server IDs by client IP — external callers only see public servers.

        Returns server_ids unchanged when client_ip is None (no filtering).
        """
        filtered, _ = self.filter_server_ids_by_ip_with_info(server_ids, client_ip)
        return filtered

    def filter_server_ids_by_ip_with_info(self, server_ids: list[str], client_ip: str | None) -> tuple[list[str], int]:
        """
        Filter server IDs by client IP — external callers only see public servers.

        Returns (filtered_ids, ip_blocked_count) where ip_blocked_count is the number
        of servers that were blocked because the client IP is not allowed to access them.
        Returns server_ids unchanged (with 0 blocked) when client_ip is None.
        """
        if client_ip is None:
            return server_ids, 0
        allowed: Final = list[str]()
        blocked = 0
        for sid in server_ids:
            s = self.get_mcp_server_by_id(sid)
            if s is not None and self.is_server_accessible_from_ip(s, client_ip):
                allowed.append(sid)
            elif s is not None:
                blocked += 1
        return allowed, blocked

    async def get_tools_for_server(self, server_id: str) -> list[MCPTool]:
        """
        Get the tools for a given server
        """
        try:
            server: Final = self.get_mcp_server_by_id(server_id)
            if server is None:
                verbose_logger.warning("MCP Server %s not found", server_id)
                return []
            return list(await self.get_tools_from_server(server))
        except Exception as e:
            verbose_logger.warning("Failed to get tools from server %s: %s", server_id, e)
            return []

    async def list_tools(
        self,
        user_api_key_auth: UserAPIKeyAuth | None = None,
        mcp_auth_header: str | None = None,
        mcp_server_auth_headers: dict[str, str | dict[str, str]] | None = None,
    ) -> list[MCPTool]:
        """
        List all tools available across all MCP Servers.

        Args:
            user_api_key_auth: User authentication
            mcp_auth_header: MCP auth header (deprecated)
            mcp_server_auth_headers: Optional dict of server-specific auth headers {server_alias: auth_value}
            mcp_protocol_version: Optional MCP protocol version from request header

        Returns:
            List[MCPTool]: Combined list of tools from all servers
        """
        allowed_mcp_servers: Final = await self.get_allowed_mcp_servers(user_api_key_auth)

        verbose_logger.debug("SERVER MANAGER LISTING TOOLS")

        async def _fetch_server_tools(server_id: str) -> list[MCPTool]:
            """Fetch tools from a single server with error handling."""
            server: Final = self.get_mcp_server_by_id(server_id)
            if server is None:
                verbose_logger.warning("MCP Server %r not found", server_id)
                return []

            server_auth_header: Final = _server_auth_header_for(server, mcp_server_auth_headers, mcp_auth_header)

            try:
                tools: Final = list(
                    await self.get_tools_from_server(
                        server=server,
                        mcp_auth_header=server_auth_header,
                        user_api_key_auth=user_api_key_auth,
                        record_listing=True,
                    )
                )
                return tools
            except Exception as e:
                verbose_logger.warning(
                    "Failed to list tools from server %s: %s. Continuing with other servers.", server.name, e
                )
                return []

        # Fetch tools from all servers in parallel
        tasks: Final = [_fetch_server_tools(server_id) for server_id in allowed_mcp_servers]
        results: Final = await asyncio.gather(*tasks)

        # Flatten results into single list
        list_tools_result: Final[list[MCPTool]] = [tool for tools in results for tool in tools]

        verbose_logger.info("Successfully fetched %s tools total from all servers", len(list_tools_result))
        return list_tools_result

    #########################################################
    # Methods that call the upstream MCP servers
    #########################################################
    @staticmethod
    def _extract_bearer_token(
        oauth2_headers: Mapping[str, str] | None,
        raw_headers: Mapping[str, str] | None,
    ) -> str | None:
        """Extract the bare Bearer token from oauth2_headers or raw_headers.

        Returns the token string without the ``Bearer `` prefix, or ``None``
        if no Authorization header is found.
        """
        auth_value: str | None = None
        if oauth2_headers and "Authorization" in oauth2_headers:
            auth_value = oauth2_headers["Authorization"]
        elif raw_headers:
            # raw_headers may have lowercase keys depending on the ASGI server
            normalized: Final = {k.lower(): v for k, v in raw_headers.items()}
            auth_value = normalized.get("authorization")
        if auth_value:
            return strip_auth_scheme(auth_value, "Bearer")
        return None

    @staticmethod
    def extract_subject_token(
        oauth2_headers: Mapping[str, str] | None,
        raw_headers: Mapping[str, str] | None,
        user_api_key_auth: UserAPIKeyAuth | None,
    ) -> str | None:
        """The caller's upstream identity token, or ``None`` when the bearer is a LiteLLM key.

        Validated JWT claims survive virtual-key mapping, so JWT admission still supplies a subject.
        Virtual keys are rejected even when the auth context carries JWT claims.
        """
        if _authorization_is_litellm_admission_credential(raw_headers, user_api_key_auth) and not (
            user_api_key_auth and user_api_key_auth.jwt_claims
        ):
            return None
        bearer: Final = MCPServerManager._extract_bearer_token(oauth2_headers, raw_headers)
        if bearer is not None and bearer.startswith(LITELLM_VIRTUAL_KEY_PREFIX):
            return None
        return bearer

    _extract_subject_token = extract_subject_token

    def _tool_subject_token(
        self,
        server: MCPServer,
        oauth2_headers: Mapping[str, str] | None,
        raw_headers: Mapping[str, str] | None,
        user_api_key_auth: UserAPIKeyAuth | None,
    ) -> str | None:
        if server.auth_type not in (MCPAuth.oauth2_token_exchange, MCPAuth.oauth2_id_jag):
            return None
        return self.extract_subject_token(oauth2_headers, raw_headers, user_api_key_auth)

    def _obo_subject_token(
        self,
        server: MCPServer,
        raw_headers: Mapping[str, str] | None,
        user_api_key_auth: UserAPIKeyAuth | None,
    ) -> str | None:
        """The caller's bearer as the token_exchange (OBO) subject token, for that mode only.

        Prompts/resources discovery and reads on a token_exchange server must exchange the caller's
        token like the tools paths do, not connect with no credential. Other modes never read the
        inbound bearer, so return None to avoid forwarding it.
        """
        if server.auth_type != MCPAuth.oauth2_token_exchange:
            return None
        return self.extract_subject_token(None, raw_headers, user_api_key_auth)

    def build_stdio_env(
        self,
        server: MCPServer,
        raw_headers: Mapping[str, str] | None = None,
    ) -> dict[str, str] | None:
        """Resolve stdio env values, supporting header-driven placeholders."""

        if server.transport != MCPTransport.stdio or not server.env:
            return None

        resolved_env: Final[dict[str, str]] = {}
        normalized_headers: Final = {k.lower(): v for k, v in (raw_headers or {}).items()}

        for env_key, env_value in server.env.items():
            stripped_value = env_value.strip()
            match = self._STDIO_ENV_TEMPLATE_PATTERN.match(stripped_value)
            if match:
                header_name = match.group(1)
                header_value = normalized_headers.get(header_name.lower())
                if header_value is None:
                    continue
                resolved_env[env_key] = header_value
            else:
                resolved_env[env_key] = env_value

        return resolved_env

    _build_stdio_env = build_stdio_env

    def _references_per_user_env_var(self, server: MCPServer) -> bool:
        """True when ``server.static_headers`` reference a per-user ``${NAME}`` env var.

        Such placeholders can only be filled from a calling user's stored values,
        so a userless probe (health check / instructions prefetch) would forward
        the literal ``${NAME}`` upstream and get rejected. Callers skip the probe
        and report ``unknown`` instead of a misleading ``unhealthy``.
        """
        static_headers: Final = server.static_headers
        env_vars: Final[_EnvVarList | None] = getattr(server, "env_vars", None)
        if not static_headers or not env_vars:
            return False
        _global_values, user_specs = parse_admin_env_vars(env_vars)
        user_var_names: Final = {spec["name"] for spec in user_specs}
        if not user_var_names:
            return False
        referenced: Final = collect_env_var_references(strings=static_headers.values())
        return bool(referenced & user_var_names)

    async def _resolve_static_headers_with_env_vars(
        self,
        server: MCPServer,
        user_api_key_auth: UserAPIKeyAuth | None,
        *,
        raise_on_missing: bool = True,
    ) -> dict[str, str] | None:
        """Return server.static_headers with ``${NAME}`` interpolated.

        Globals come from ``server.env_vars`` entries with ``scope=="global"``.
        Per-user values come from the ``LiteLLM_MCPUserEnvVars`` row for the
        calling user.

        When ``raise_on_missing`` is ``True`` (the tool-*call* path), raises
        ``MCPMissingUserEnvVarsError`` if ``static_headers`` reference a per-user
        variable the calling user has not yet supplied — converted into a
        user-facing 412 by the REST layer.

        When ``raise_on_missing`` is ``False`` (the tool-*list* path), missing
        per-user vars are non-blocking: we interpolate whatever is available and
        leave unfilled ``${NAME}`` references untouched, so the server's tools
        still appear in the listing. The user only hits the friendly error when
        they actually invoke a tool that needs the missing value.
        """
        static_headers: Final = server.static_headers
        env_vars: Final = getattr(server, "env_vars", None)
        if not static_headers and not env_vars:
            return static_headers

        global_values, user_specs = parse_admin_env_vars(env_vars)
        # An empty-valued global is treated as unset: it must not mask a per-user
        # var the user still has to supply, nor override a value the user did
        # supply. The unresolved ${NAME} is then left untouched, like any other
        # undefined reference.
        global_values = {name: value for name, value in global_values.items() if value}
        user_var_names: Final = {spec["name"] for spec in user_specs}

        # If no env vars are configured, return static_headers as-is.
        if not global_values and not user_specs:
            return static_headers

        # Figure out which user-scoped vars are actually referenced. A var that
        # also carries a global value is always covered by that global (globals
        # win in the merge below), so it can never be genuinely "missing" even if
        # the user hasn't filled it in -- only vars without a global fallback do.
        referenced: Final = collect_env_var_references(strings=(static_headers or {}).values())
        referenced_user_vars: Final = referenced & user_var_names
        required_user_vars: Final = {name for name in referenced_user_vars if name not in global_values}

        user_values: dict[str, str] = {}
        if required_user_vars:
            try:
                user_values = await self._load_user_env_vars(server, user_api_key_auth)
            except Exception as exc:
                # On the tool-call path a DB failure must surface as a real
                # server error, not a misleading "set up your credentials" 412.
                # On the listing path we stay best-effort and leave the
                # unfilled ${NAME} references untouched so tools still appear.
                if raise_on_missing:
                    raise
                verbose_logger.warning(
                    "MCPServerManager: best-effort user env var load failed for server=%s: %s",
                    server.server_id,
                    exc,
                )

            if raise_on_missing:
                missing = sorted(name for name in required_user_vars if not user_values.get(name))
                if missing:
                    # A cached negative must never produce a 412: cache
                    # invalidation is process-local, so a user who just stored
                    # values on another worker would otherwise be told their
                    # credentials are missing until the entry expires. Confirm
                    # against the DB before raising.
                    user_values = await self._load_user_env_vars(server, user_api_key_auth, force_refresh=True)
                    missing = sorted(name for name in required_user_vars if not user_values.get(name))
                if missing:
                    raise MCPMissingUserEnvVarsError(
                        server_id=server.server_id,
                        server_name=server.server_name or server.name,
                        missing=missing,
                        setup_url=build_env_var_setup_url(server.server_id),
                    )

        # Only honor stored user values for currently user-scoped vars, and let
        # admin globals win, so a stale row from when a var was user-scoped can
        # never override the global value the admin set after switching it.
        scoped_user_values: Final = {name: value for name, value in user_values.items() if name in user_var_names}
        merged_vars: Final[dict[str, str]] = {**scoped_user_values, **global_values}
        if not static_headers:
            return static_headers
        return interpolate_headers(static_headers, merged_vars)

    async def _load_user_env_vars(
        self,
        server: MCPServer,
        user_api_key_auth: UserAPIKeyAuth | None,
        *,
        force_refresh: bool = False,
    ) -> dict[str, str]:
        """Look up the calling user's env var values for ``server``.

        Returns an empty dict when no user is available. Results are cached in a
        short-lived in-memory map keyed by (user_id, server_id) so the tool-call
        and tool-listing paths avoid a DB round-trip per request within the TTL
        window; the cache is invalidated when the user stores or clears values.
        Pass ``force_refresh`` to bypass the cache read and re-fetch from the DB
        (used before raising a "missing credentials" error so a process-local
        stale entry cannot mask values stored on another worker). A missing DB
        connection and any other DB error propagate so the caller can decide
        between failing the request (tool-call path) and staying best-effort
        (listing path); they must never be mistaken for "user has no values",
        which would send the user a misleading "set up your credentials" 412.
        """
        if user_api_key_auth is None:
            return {}
        user_id: Final[str | None] = getattr(user_api_key_auth, "user_id", None)
        if not user_id:
            return {}

        cache_key: Final = (user_id, server.server_id)
        if not force_refresh:
            cached: Final = _user_env_vars_cache.get(cache_key)
            if cached is not None:
                values, ts = cached
                if time.monotonic() - ts < _USER_ENV_VARS_CACHE_TTL:
                    return values

        from litellm.proxy.proxy_server import prisma_client  # noqa: PLC0415

        if prisma_client is None:
            raise RuntimeError(
                "MCP per-user env vars require a database connection, but none "
                "is configured. Connect a database to your proxy to use per-user "
                "MCP env vars."
            )
        from litellm.proxy.mcp_server.db import (  # noqa: PLC0415
            get_user_env_vars,
        )

        values = await get_user_env_vars(prisma_client, user_id, server.server_id)
        _write_user_env_vars_cache(user_id, server.server_id, values)
        return values

    async def profile_token_failure(self, server: MCPServer, caller: UserAPIKeyAuth | None) -> str | None:
        """The ``CredError`` tag that stops the profile's token being minted, or None when it mints."""
        spec: Final = to_server_spec(server)
        if spec is None:
            return "misconfigured"
        match await self._cred_provider.resolve_credentials(to_subject(caller, None), spec):
            case Ok():
                return None
            case Error(error):
                return error.tag

    async def preflight_token_exchange(
        self,
        server: MCPServer,
        oauth2_headers: dict[str, str] | None,
        user_api_key_auth: UserAPIKeyAuth | None,
        raw_headers: Mapping[str, str] | None = None,
    ) -> None:
        """Mint an exchange-backed server's upstream credential at the transport edge.

        Single-server routes call this before the MCP session opens, where an HTTP status and
        ``WWW-Authenticate`` still reach the client. A rejected subject raises the RFC 9728
        challenge and any other ``CredError`` maps onto its public HTTP status, so an exchange
        failure surfaces as a failure instead of the session continuing into an empty tool list.
        A successful exchange is cached by the exchanger, so the session's list/call reuses it.

        Each mode pre-flights only where it would resolve the subject the session goes on to use,
        which is what keeps the pre-flight from reaching a verdict the session would contradict.
        ``oauth2_token_exchange`` mints from the caller's inbound bearer, so without one there is
        nothing to exchange and the missing-subject case stays the preemptive challenge's job.
        ``oauth2_id_jag`` falls back to the identity assertion captured at SSO login when no caller
        identity bearer is supplied. Pre-flight that stored assertion so its missing-assertion 412
        and store-outage 503 reach the client. A caller-supplied identity bearer is resolved by the
        session's list/call path; a LiteLLM key in ``Authorization`` is not an identity bearer.
        Only OBO has a discovery challenge to raise; ID-JAG's failures are plain statuses whose body
        already names what the user has to do, so they map through ``raise_public`` as at egress.
        """
        subject_token: Final = self.extract_subject_token(oauth2_headers, raw_headers, user_api_key_auth)
        match server.auth_type:
            case MCPAuth.oauth2_token_exchange:
                if not self._extract_bearer_token(oauth2_headers, raw_headers):
                    return
            case MCPAuth.oauth2_id_jag:
                if subject_token is not None:
                    return
            case _:
                return
        resolved_server: Final = await self.ensure_oauth_metadata_discovered(server)
        spec: Final = to_server_spec_fail_closed(resolved_server)
        if spec is None or not isinstance(spec.config, (TokenExchangeConfig, IdJagConfig)):
            return
        if subject_token is None and isinstance(spec.config, TokenExchangeConfig):
            raise_token_exchange_challenge(resolved_server, root_path=get_request_root_path())
        match await self._cred_provider.resolve_credentials(to_subject(user_api_key_auth, subject_token), spec):
            case Ok(_):
                return
            case Error(err):
                if err.tag == "unauthorized" and isinstance(spec.config, TokenExchangeConfig):
                    raise_token_exchange_challenge(
                        resolved_server,
                        root_path=get_request_root_path(),
                        claims=err.unauthorized.claims,
                    )
                raise_public(err)

    async def create_mcp_client(
        self,
        server: MCPServer,
        mcp_auth_header: str | dict[str, str] | None = None,
        extra_headers: dict[str, str] | None = None,
        stdio_env: dict[str, str] | None = None,
        subject_token: str | None = None,
        user_api_key_auth: UserAPIKeyAuth | None = None,
        cred_provider: UpstreamCredentialProvider | None = None,
        raw_headers: Mapping[str, str] | None = None,
        client_ip: str | None = None,
        protocol_version_override: MCPUpstreamProtocol | None = None,
        for_tool_listing: bool = False,
        slot_lender: "RequestRateLimiterStash | None" = None,
    ) -> MCPClient:
        self.catalog.assert_current(server)
        record_auth_resolution(server.server_id, AuthResolution.unresolved)
        resolved_server: Final = await self.ensure_oauth_metadata_discovered(server)
        return await prepare_upstream_client(
            resolved_server,
            provider=cred_provider or self._cred_provider,
            root_path=get_request_root_path(),
            mcp_auth_header=mcp_auth_header,
            extra_headers=extra_headers,
            stdio_env=stdio_env,
            subject_token=subject_token,
            user_api_key_auth=user_api_key_auth,
            protocol_version=(
                protocol_version_override if protocol_version_override is not None else resolved_server.protocol_version
            ),
            sampling_callback=(
                _create_sampling_callback(
                    operation_context=OperationContext(
                        _caller=user_api_key_auth,
                        raw_headers=raw_headers,
                        client_ip=client_ip,
                    ),
                    slot_lender=slot_lender,
                )
                if resolved_server.allow_sampling
                else None
            ),
            elicitation_callback=(
                _create_elicitation_callback(timeout=resolved_server.timeout)
                if resolved_server.allow_elicitation
                else None
            ),
            upstream_transport=self._upstream_transport,
            for_tool_listing=for_tool_listing,
        )

    _create_mcp_client = create_mcp_client

    async def get_tools_from_server(
        self,
        server: MCPServer,
        mcp_auth_header: str | dict[str, str] | None = None,
        extra_headers: dict[str, str] | None = None,
        add_prefix: bool = True,
        raw_headers: dict[str, str] | None = None,
        user_api_key_auth: UserAPIKeyAuth | None = None,
        oauth2_headers: dict[str, str] | None = None,
        client_ip: str | None = None,
        proxy_logging_obj: ProxyLogging | None = None,
        *,
        catalog_auth_header: str | dict[str, str] | None | EllipsisType = ...,
        record_listing: bool = False,
        use_tool_list_cache: bool = True,
        register_tool_names: bool = True,
    ) -> list[MCPTool]:
        result: Final = await self.get_tools_page(
            server=server,
            mcp_auth_header=mcp_auth_header,
            extra_headers=extra_headers,
            add_prefix=add_prefix,
            raw_headers=raw_headers,
            user_api_key_auth=user_api_key_auth,
            oauth2_headers=oauth2_headers,
            client_ip=client_ip,
            proxy_logging_obj=proxy_logging_obj,
            catalog_auth_header=catalog_auth_header,
            record_listing=record_listing,
            use_tool_list_cache=use_tool_list_cache,
            register_tool_names=register_tool_names,
        )
        return result.tools

    _get_tools_from_server = get_tools_from_server

    async def _local_tools_page(
        self,
        server: MCPServer,
        user_api_key_auth: UserAPIKeyAuth | None,
        params: PaginatedRequestParams | None,
        add_prefix: bool,
        register_tool_names: bool,
    ) -> ListToolsResult | None:
        if isinstance(server, BuiltinToolServer):
            if params is not None and params.cursor is not None:
                raise RuntimeError("Upstream catalog is unavailable")
            if isinstance(server, BuiltinMemoryServer):
                memory_tools: Final = await memory_tools_for_caller(user_api_key_auth, server)
                return ListToolsResult(
                    tools=self._create_prefixed_tools(
                        memory_tools, server, add_prefix, register_bare_names=False, register=register_tool_names
                    )
                )
            tools: Final = await builtin_artifact_tools_for_caller(user_api_key_auth)
            if register_tool_names:
                self._register_tool_spellings(tools, server, register_bare_names=False)
            return ListToolsResult(tools=list(tools))
        if self._skip_blocked_stdio_listing(server, "tool"):
            if params is not None and params.cursor is not None:
                raise RuntimeError("Upstream catalog is unavailable")
            return ListToolsResult(tools=[])
        return None

    async def get_tools_page(
        self,
        server: MCPServer,
        mcp_auth_header: str | dict[str, str] | None = None,
        extra_headers: dict[str, str] | None = None,
        add_prefix: bool = True,
        raw_headers: dict[str, str] | None = None,
        user_api_key_auth: UserAPIKeyAuth | None = None,
        oauth2_headers: dict[str, str] | None = None,
        client_ip: str | None = None,
        proxy_logging_obj: ProxyLogging | None = None,
        *,
        params: PaginatedRequestParams | None = None,
        catalog_auth_header: str | dict[str, str] | None | EllipsisType = ...,
        record_listing: bool = False,
        listing_updates: ExitStack | None = None,
        use_tool_list_cache: bool = True,
        register_tool_names: bool = True,
    ) -> ListToolsResult:
        from litellm.proxy.mcp_server.tool_registry import (
            global_mcp_tool_registry,
        )

        local_page: Final = await self._local_tools_page(
            server, user_api_key_auth, params, add_prefix, register_tool_names
        )
        if local_page is not None:
            return local_page

        verbose_logger.debug("Connecting to url: %s", server.url)
        verbose_logger.info("_get_tools_from_server for %s...", server.name)

        client = None
        listed_caller: Final = ListedToolsCaller(
            user_api_key_auth=user_api_key_auth,
            mcp_auth_header=_catalog_auth_header(mcp_auth_header, catalog_auth_header),
            raw_headers=raw_headers,
            oauth2_headers=oauth2_headers,
        )
        listed_generation: Final = self.listed_tools_generation(server.server_id)

        try:
            # Tool *listing* must not be blocked by missing per-user env vars —
            # the server's tools should still appear so the client connects. The
            # friendly "missing vars" error is raised only on the tool-*call*
            # path (see _call_regular_mcp_tool).
            resolved_static_headers: Final = await self._resolve_static_headers_with_env_vars(
                server, user_api_key_auth, raise_on_missing=False
            )
            if resolved_static_headers:
                if extra_headers is None:
                    extra_headers = {}
                extra_headers.update(resolved_static_headers)

            # MCPJWTSigner: inject signed JWT for tools/list (the catalog scan's pre_call_hook
            # carries no extra_headers bag, which the signer treats as not its call).
            # Skip entirely when the signer is not configured (avoid an unnecessary
            # dict copy on every list call), when the server has its own static
            # Authorization header, when a per-user mcp_auth_header has already
            # been resolved, or when the caller already supplied an Authorization
            # entry in extra_headers (e.g. a per-user OAuth token resolved
            # upstream) — admin-configured static auth and per-user OAuth must
            # take precedence so the signer doesn't silently overwrite e.g. an
            # upstream API key or a user's OAuth token (MCPClient._get_auth_headers
            # applies extra_headers after writing Authorization from auth_value, so
            # an injected JWT would otherwise clobber the per-user token).
            headers_before_signing: Final = extra_headers
            if user_api_key_auth is not None and not server.spec_path:
                from litellm.proxy.guardrails.guardrail_hooks.mcp_jwt_signer.mcp_jwt_signer import (
                    get_mcp_jwt_signer,
                    inject_mcp_jwt_headers_for_listing,
                )
                from litellm.proxy.mcp_server.upstream import checks_forwarded_token

                static_headers: Final = server.static_headers or {}
                has_static_authorization: Final = any(
                    isinstance(k, str) and k.lower() == "authorization" for k in static_headers
                )
                has_extra_authorization: Final = bool(extra_headers) and any(
                    isinstance(k, str) and k.lower() == "authorization" for k in (extra_headers or {})
                )

                if (
                    get_mcp_jwt_signer() is not None
                    and not has_static_authorization
                    and not mcp_auth_header
                    and not has_extra_authorization
                    and not _server_key_occupies_authorization(server)
                    and not checks_forwarded_token(server)
                ):
                    extra_headers = await inject_mcp_jwt_headers_for_listing(
                        await MCPRequestHandler.guardrail_auths_for_listing(user_api_key_auth, server),
                        extra_headers=extra_headers,
                        raw_headers=raw_headers,
                        server_guardrails=server.guardrails or (),
                        server_tool_prefixes=tuple(iter_known_server_prefixes(server)),
                        known_server_tool_prefixes=self._known_server_tool_prefixes(),
                    )

            stdio_env: Final = self.build_stdio_env(server, raw_headers)

            subject_token: Final = self._tool_subject_token(server, oauth2_headers, raw_headers, user_api_key_auth)

            client = await self.create_mcp_client(  # rebind-ok: pre-existing rebinding on a rename-only line
                server=server,
                mcp_auth_header=mcp_auth_header,
                extra_headers=extra_headers,
                stdio_env=stdio_env,
                subject_token=subject_token,
                user_api_key_auth=user_api_key_auth,
                raw_headers=raw_headers,
                client_ip=client_ip,
                for_tool_listing=True,
            )

            ## HANDLE OPENAPI TOOLS
            if server.spec_path:
                # OpenAPI tools were stored in the registry under the prefix
                # active at registration time — fetch by that same prefix.
                registry_prefix: Final = normalize_server_name(get_server_prefix(server)) + MCP_TOOL_PREFIX_SEPARATOR
                registered: Final = global_mcp_tool_registry.convert_tools_to_mcp_sdk_tool_type(
                    global_mcp_tool_registry.list_tools(tool_prefix=registry_prefix)
                )
                registered_names: Final = MappingProxyType(
                    {t.name.removeprefix(registry_prefix): t.name for t in registered}
                )
                guarded_openapi: Final = await self._guard_tool_catalog(
                    server=server,
                    tools=[t.model_copy(update={"name": t.name.removeprefix(registry_prefix)}) for t in registered],
                    proxy_logging_obj=proxy_logging_obj,
                    user_api_key_auth=user_api_key_auth,
                    raw_headers=raw_headers,
                )
                # OpenAPI tools are stored in the registry with their prefix already
                # applied (e.g. "test_petstore-getinventory").  Do NOT pass them
                # through _create_prefixed_tools — that would add the prefix a second
                # time producing "test_petstore-test_petstore-getinventory".
                self.record_listed_tools(
                    server,
                    guarded_openapi,
                    listed_caller,
                    listed_generation,
                    record_listing=record_listing,
                    proxy_logging_obj=proxy_logging_obj,
                )
                if not add_prefix:
                    return ListToolsResult(tools=list(guarded_openapi))
                return ListToolsResult(
                    tools=[t.model_copy(update={"name": registered_names[t.name]}) for t in guarded_openapi]
                )
            else:
                page: Final = await self._list_upstream_tools(
                    server,
                    client,
                    params,
                    partial(
                        self._discovery_key,
                        server,
                        user_api_key_auth,
                        mcp_auth_header,
                        extra_headers,
                        stdio_env,
                        subject_token,
                        raw_headers=raw_headers,
                        page_cursor=_tool_page_cursor(params),
                    ),
                    use_cache=use_tool_list_cache and extra_headers is headers_before_signing,
                )
                tools = page.tools
                self._remember_upstream_initialize_instructions(server, client)

            guarded_tools: Final = await self._guard_tool_catalog(
                server=server,
                tools=tools,
                proxy_logging_obj=proxy_logging_obj,
                user_api_key_auth=user_api_key_auth,
                raw_headers=raw_headers,
            )
            prefixed_or_original_tools: Final = self._create_prefixed_tools(
                guarded_tools,
                server,
                add_prefix=add_prefix,
                register_bare_names=params is None or (params.cursor is None and not page.next_cursor),
                listing_updates=listing_updates,
                register=register_tool_names,
            )
            self.record_listed_tools(
                server,
                guarded_tools,
                listed_caller,
                listed_generation,
                record_listing=record_listing,
                proxy_logging_obj=proxy_logging_obj,
            )

            return page.model_copy(update={"tools": prefixed_or_original_tools})

        except MCPUpstreamAuthError as upstream_auth_error:
            # Pass-through 401 must surface to single-server routes so the
            # client triggers the upstream OAuth flow. The multi-server
            # aggregator catches this explicitly to keep absorbing.
            await _note_scope_refusal(server, user_api_key_auth, upstream_auth_error)
            if server.is_dcr_bridge and upstream_auth_error.www_authenticate is not None:
                raise MCPUpstreamAuthError(
                    status_code=upstream_auth_error.status_code,
                    www_authenticate=None,
                    server_name=upstream_auth_error.server_name,
                ) from upstream_auth_error
            raise
        except HTTPException as e:
            # A v2 resolver auth challenge (token_exchange's RFC 9728 401, authorization_code's
            # browser-OAuth 401, or a 403) is raised at client-build time, inside this try. Route it
            # through the same MCPUpstreamAuthError channel as pass-through so single-server routes
            # surface the challenge (the client re-authenticates) while the aggregator keeps absorbing.
            # Non-auth HTTP errors stay absorbed so one misconfigured server can't blank the listing.
            if e.status_code in (401, 403):
                headers: Final = e.headers or {}
                challenge_header: Final = headers.get("WWW-Authenticate") or headers.get("www-authenticate")
                raise MCPUpstreamAuthError(
                    status_code=e.status_code,
                    www_authenticate=None if server.is_dcr_bridge else challenge_header,
                    server_name=server.name,
                    public_detail=e.detail if server.auth_type == MCPAuth.oauth2_token_exchange else None,
                ) from e
            verbose_logger.warning("Failed to get tools from server %s: %s", server.name, e)
            raise MCPServerListError(ServerListFault(tag="internal", status_code=e.status_code), server.name) from e
        except MCPServerListError:
            raise
        except Exception as e:
            verbose_logger.warning(
                "Failed to get tools from server %s: %s%s", server.name, type(e).__name__, _upstream_failure_suffix(e)
            )
            await _note_scope_refusal(server, user_api_key_auth, e)
            raise_classified_list_failure(e, server.name, suppress_challenge=server.is_dcr_bridge)

    def _admin_tools_list_ttl(self, server: MCPServer) -> int | None:
        if not self._list_caching_enabled:
            return None
        per_server: Final = server.tools_list_cache_ttl_seconds
        return self._tools_list_cache_ttl if per_server is None else per_server

    def _tools_fetch(
        self, client: MCPClient, server: MCPServer, params: PaginatedRequestParams | None
    ) -> Callable[[], Awaitable[ListToolsResult]]:
        if params is None:
            return partial(self._fetch_tools_with_timeout, client, server.name)
        return partial(
            retry_upstream_rate_limit,
            partial(self._fetch_tools_page_with_timeout, client, server, params),
            server.name,
            deadline_seconds=MCP_TOOL_LISTING_TIMEOUT,
        )

    async def _list_upstream_tools(
        self,
        server: MCPServer,
        client: MCPClient,
        params: PaginatedRequestParams | None,
        key_for_credential: Callable[[str], _DiscoveryKey],
        *,
        use_cache: bool,
    ) -> ListToolsResult:
        fetch_page: Final = self._tools_fetch(client, server, params)

        async def fetch() -> _UpstreamToolListing:
            return _UpstreamToolListing.fetched_by(client, await fetch_page())

        listing: Final = await self._cached_or_upstream_tools(
            server, client, params, key_for_credential, fetch, use_cache
        )
        self._remember_instructions_if_missing(server, listing.upstream_instructions)
        return listing.page_to_serve()

    def _remember_instructions_if_missing(self, server: MCPServer, seen_by_this_caller: str | None) -> None:
        if (
            seen_by_this_caller
            and not server.uses_auth_profile
            and not self._upstream_initialize_instructions_by_server_id.get(server.server_id)
        ):
            self._upstream_initialize_instructions_by_server_id[server.server_id] = seen_by_this_caller

    async def _cached_or_upstream_tools(
        self,
        server: MCPServer,
        client: MCPClient,
        params: PaginatedRequestParams | None,
        key_for_credential: Callable[[str], _DiscoveryKey],
        fetch: Callable[[], Awaitable[_UpstreamToolListing]],
        use_cache: bool,
    ) -> _UpstreamToolListing:
        if isinstance(server, (BuiltinLensServer, BuiltinToolServer)):
            return await fetch()
        if not use_cache or (params is not None and params.cursor is not None):
            return await fetch()

        async def cache_key() -> _DiscoveryKey:
            return key_for_credential(await client.discovery_auth_fingerprint())

        admin_ttl: Final = self._admin_tools_list_ttl(server)
        if admin_ttl is None:
            return await self._list_tools_for_upstream_ttl(server, cache_key, fetch)

        async def fetch_with_admin_ttl() -> _UpstreamToolListing:
            listing: Final = await fetch()
            return listing.model_copy(update={"ttl_ms": admin_ttl * 1000}) if listing.is_whole() else listing

        if admin_ttl <= 0:
            return await fetch_with_admin_ttl()
        return await self._tool_discovery_cache.get(await cache_key(), fetch_with_admin_ttl, capped=False)

    async def _list_tools_for_upstream_ttl(
        self,
        server: MCPServer,
        cache_key: Callable[[], Awaitable[_DiscoveryKey]],
        fetch: Callable[[], Awaitable[_UpstreamToolListing]],
    ) -> _UpstreamToolListing:
        if self._tool_discovery_cache.holds(server.server_id):
            return await self._tool_discovery_cache.get(await cache_key(), fetch)
        invalidations_before: Final = self._tool_discovery_cache.invalidations
        listing: Final = await fetch()
        if not self._list_caching_enabled or listing.ttl_ms <= 0 or not listing.is_whole():
            return listing
        key: Final = await cache_key()
        if self._tool_discovery_cache.invalidations == invalidations_before:
            self._tool_discovery_cache.keep(key, listing)
        return listing

    def clear_initialize_instructions(self) -> None:
        self._upstream_initialize_instructions_by_server_id.clear()
        self._upstream_initialize_instructions_probed_at.clear()

    def invalidate_discovery_lists(self, server_id: str) -> None:
        self._upstream_initialize_instructions_by_server_id.pop(server_id, None)
        self._upstream_initialize_instructions_probed_at.pop(server_id, None)
        self._initialize_listing_unanswered_at.pop(server_id, None)
        self._prompt_discovery_cache.invalidate(server_id)
        self._resource_discovery_cache.invalidate(server_id)
        self._template_discovery_cache.invalidate(server_id)
        self._tool_discovery_cache.invalidate(server_id)

    def invalidate_server_definition_caches(self, server_id: str) -> None:
        from litellm.proxy.mcp_server.discoverable_endpoints import (  # noqa: PLC0415  # lazy: discoverable_endpoints lazily imports this module's manager singleton
            invalidate_oauth_metadata_cache,
        )

        self.invalidate_discovery_lists(server_id)
        self._drop_listed_tools(server_id)
        invalidate_oauth_metadata_cache(server_id)

    def _drop_listed_tools(self, server_id: str) -> None:
        self._listed_tools.drop_server(server_id)

    def _listed_tools_identity(self, server: MCPServer, caller: ListedToolsCaller | None) -> str | None:
        """Key the listed-tool cache by every request input that can change the served catalog.

        The catalog is guardrail-shaped for the caller's admission identity (default-on guardrails,
        key or team selections and opt-outs), so every admitted caller gets its own slot, keyed by
        ``_admission_identity``: the hashed key, user, team and organization, plus the admission
        credential of a caller admitted with neither a key nor a user (a team-only JWT). Forwarded
        headers, header-driven stdio env, the caller bearer on every server whose egress forwards it
        (``_consumes_caller_authorization``) or exchanges it as the OBO or ID-JAG subject, and the
        server-specific auth header also reach upstream and split the slot further. Only unkeyed
        listings with none of those share the ``None`` slot.
        """
        if caller is None:
            return None
        auth: Final = caller.user_api_key_auth
        forwarded: Final = self._forwarded_header_values(server, caller.raw_headers) or None
        header_env: Final = self.build_stdio_env(server, caller.raw_headers)
        stdio_env: Final = None if header_env == self.build_stdio_env(server) else header_env
        caller_bearer: Final = (
            self.extract_subject_token(caller.oauth2_headers, caller.raw_headers, auth)
            if _consumes_caller_authorization(server)
            else self._tool_subject_token(server, caller.oauth2_headers, caller.raw_headers, auth)
        )
        identity: Final = None if auth is None else _admission_identity(auth, caller.raw_headers)
        if not (
            identity or caller.mcp_auth_header or forwarded or stdio_env or caller_bearer or server.auth_profile_id
        ):
            return None
        profile: Final = () if server.auth_profile_id is None else (server.auth_profile_id,)
        material: Final = json.dumps(
            (identity, caller.mcp_auth_header, forwarded, stdio_env, caller_bearer, *profile),
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(material.encode()).hexdigest()

    @staticmethod
    def _forwarded_header_values(
        server: MCPServer, raw_headers: Mapping[str, str] | None
    ) -> tuple[tuple[str, str], ...]:
        if not raw_headers or not server.extra_headers:
            return ()
        forwarded_names: Final = frozenset(name.lower() for name in server.extra_headers)
        return tuple(
            sorted((name.lower(), value) for name, value in raw_headers.items() if name.lower() in forwarded_names)
        )

    def listed_tools_generation(self, server_id: str) -> int:
        return self._listed_tools.generation(server_id)

    def record_listed_tools(
        self,
        server: MCPServer,
        tools: Sequence[MCPTool],
        caller: ListedToolsCaller | None,
        generation: int | None = None,
        *,
        record_listing: bool = True,
        continuation: bool = False,
        proxy_logging_obj: ProxyLogging | None = None,
    ) -> None:
        """Store the catalog served to ``caller``, unless ``proxy_logging_obj`` shows no tools/call hook would read it.
        ``generation`` is the server's listed-tools generation read before the listing's upstream fetch; the record is
        skipped when it no longer matches."""
        if not record_listing:
            return
        if proxy_logging_obj is not None and not proxy_logging_obj.may_read_mcp_tool_definitions():
            return
        self._listed_tools.save_listing(
            server.server_id,
            self._listed_tools_identity(server, caller),
            tools,
            next_page=continuation,
            generation=generation,
        )

    def _discovery_key(
        self,
        server: MCPServer,
        user_api_key_auth: UserAPIKeyAuth | None,
        mcp_auth_header: str | dict[str, str] | None,
        extra_headers: dict[str, str] | None,
        stdio_env: dict[str, str] | None,
        subject_token: str | None,
        credential_fingerprint: str | None = None,
        raw_headers: Mapping[str, str] | None = None,
        page_cursor: tuple[str | None] | None = None,
    ) -> _DiscoveryKey:
        identity: Final = (
            user_api_key_auth.model_dump(
                include={
                    "end_user_id",
                    "user_role",
                    "object_permission_id",
                    "team_object_permission_id",
                    "team_object_permission",
                    "end_user_object_permission",
                },
                mode="json",
            )
            if user_api_key_auth is not None
            else None
        )
        material: Final = json.dumps(
            (
                _configuration_identity(server),
                _admission_identity(user_api_key_auth, raw_headers) if user_api_key_auth is not None else None,
                identity,
                mcp_auth_header,
                extra_headers,
                stdio_env,
                subject_token,
                credential_fingerprint,
                page_cursor,
                *(() if server.auth_profile_id is None else (server.auth_profile_id,)),
            ),
            sort_keys=True,
            separators=(",", ":"),
        )
        return server.server_id, hashlib.sha256(material.encode()).hexdigest()

    @staticmethod
    def warn_if_newly_blocked_stdio(row: LiteLLM_MCPServerTable, previous: MCPServer | None) -> None:
        if previous is None or previous.transport != row.transport:
            warn_if_mcp_stdio_blocked(row.alias or row.server_name, row.transport)

    def _skip_blocked_stdio_listing(self, server: MCPServer, listing: str) -> bool:
        if not is_mcp_stdio_blocked(server.transport):
            return False
        verbose_logger.debug(
            "Skipping %s listing for MCP server %s: %s", listing, server.name, MCP_STDIO_DISABLED_MESSAGE
        )
        return True

    async def get_optional_catalog_page(
        self,
        server: MCPServer,
        request: "CatalogListRequest",
        user_api_key_auth: UserAPIKeyAuth | None,
        *,
        mcp_auth_header: str | dict[str, str] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        raw_headers: Mapping[str, str] | None = None,
        client_ip: str | None = None,
    ) -> "CatalogListResult":
        from mcp.types import ListPromptsResult, ListResourcesResult, ListResourceTemplatesResult

        if isinstance(server, BuiltinToolServer) or self._skip_blocked_stdio_listing(server, "catalog"):
            if request.params is not None and request.params.cursor is not None:
                raise RuntimeError("Upstream catalog is unavailable")
            match request:
                case ListPromptsRequest():
                    return ListPromptsResult(prompts=[])
                case ListResourcesRequest():
                    return ListResourcesResult(resources=[])
                case ListResourceTemplatesRequest():
                    return ListResourceTemplatesResult(resource_templates=[])
                case _:
                    raise RuntimeError("Unexpected catalog request type")
        headers: Final = (
            dict(
                chain(
                    extra_headers.items() if extra_headers else (),
                    server.static_headers.items() if server.static_headers else (),
                )
            )
            or None
        )
        stdio_env: Final = self.build_stdio_env(server, raw_headers)
        subject_token: Final = self._obo_subject_token(server, raw_headers, user_api_key_auth)
        client: Final = await self.create_mcp_client(
            server=server,
            mcp_auth_header=mcp_auth_header,
            extra_headers=headers,
            stdio_env=stdio_env,
            subject_token=subject_token,
            user_api_key_auth=user_api_key_auth,
            raw_headers=raw_headers,
            client_ip=client_ip,
        )
        try:
            page: Final = await client.list_page(request)
        except Exception as error:
            await _note_scope_refusal(server, user_api_key_auth, error)
            raise
        match page:
            case ListPromptsResult():
                return page.model_copy(update={"prompts": self._create_prefixed_prompts(page.prompts, server)})
            case ListResourcesResult():
                return page.model_copy(update={"resources": self._create_prefixed_resources(page.resources, server)})
            case ListResourceTemplatesResult():
                return page.model_copy(
                    update={
                        "resource_templates": self._create_prefixed_resource_templates(page.resource_templates, server)
                    }
                )
            case _:
                raise RuntimeError("Unexpected catalog result type")

    async def get_prompts_from_server(
        self,
        server: MCPServer,
        user_api_key_auth: UserAPIKeyAuth | None,
        mcp_auth_header: str | dict[str, str] | None = None,
        extra_headers: dict[str, str] | None = None,
        add_prefix: bool = True,
        raw_headers: dict[str, str] | None = None,
        client_ip: str | None = None,
    ) -> list[Prompt]:
        if isinstance(server, BuiltinToolServer) or self._skip_blocked_stdio_listing(server, "prompt"):
            return []
        try:
            headers: Final = (
                dict(
                    chain(
                        extra_headers.items() if extra_headers else (),
                        server.static_headers.items() if server.static_headers else (),
                    )
                )
                or None
            )
            stdio_env: Final = self.build_stdio_env(server, raw_headers)
            subject_token: Final = self._obo_subject_token(server, raw_headers, user_api_key_auth)
            client: Final = await self.create_mcp_client(
                server=server,
                mcp_auth_header=mcp_auth_header,
                extra_headers=headers,
                stdio_env=stdio_env,
                subject_token=subject_token,
                user_api_key_auth=user_api_key_auth,
                raw_headers=raw_headers,
                client_ip=client_ip,
            )
            credential_fingerprint: Final = await client.discovery_auth_fingerprint()
            key: Final = self._discovery_key(
                server,
                user_api_key_auth,
                mcp_auth_header,
                headers,
                stdio_env,
                subject_token,
                credential_fingerprint,
                raw_headers=raw_headers,
            )

            async def fetch() -> ListPromptsResult:
                return await client.list_prompts_result(raise_on_error=True)

            items: Final = await self._prompt_discovery_cache.get(key, fetch)
            return self._create_prefixed_prompts(items.prompts, server, add_prefix=add_prefix)
        except Exception as error:
            verbose_logger.warning("Failed to get prompts from server %s: %s", server.name, error)
            await _note_scope_refusal(server, user_api_key_auth, error)
            return []

    async def get_resources_from_server(
        self,
        server: MCPServer,
        user_api_key_auth: UserAPIKeyAuth | None,
        mcp_auth_header: str | dict[str, str] | None = None,
        extra_headers: dict[str, str] | None = None,
        add_prefix: bool = True,
        raw_headers: dict[str, str] | None = None,
        client_ip: str | None = None,
    ) -> list[Resource]:
        listing: Final = await self.list_resources_from_server(
            server=server,
            user_api_key_auth=user_api_key_auth,
            mcp_auth_header=mcp_auth_header,
            extra_headers=extra_headers,
            add_prefix=add_prefix,
            raw_headers=raw_headers,
            client_ip=client_ip,
        )
        if isinstance(listing, ResourceListingFailed):
            verbose_logger.warning("Failed to get resources from server %s: %s", server.name, listing.error)
            return []
        return list(listing)

    async def list_resources_from_server(
        self,
        server: MCPServer,
        user_api_key_auth: UserAPIKeyAuth | None,
        mcp_auth_header: str | Mapping[str, str] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        add_prefix: bool = True,
        raw_headers: Mapping[str, str] | None = None,
        client_ip: str | None = None,
        *,
        for_owner_lookup: bool = False,
    ) -> tuple[Resource, ...] | ResourceListingFailed:
        if isinstance(server, BuiltinToolServer) or self._skip_blocked_stdio_listing(server, "resource"):
            return ()
        auth_header: Final = dict(mcp_auth_header) if isinstance(mcp_auth_header, Mapping) else mcp_auth_header
        try:
            headers: Final = (
                dict(
                    chain(
                        extra_headers.items() if extra_headers else (),
                        server.static_headers.items() if server.static_headers else (),
                    )
                )
                or None
            )
            stdio_env: Final = self.build_stdio_env(server, raw_headers)
            subject_token: Final = self._obo_subject_token(server, raw_headers, user_api_key_auth)
            client: Final = await self.create_mcp_client(
                server=server,
                mcp_auth_header=auth_header,
                extra_headers=headers,
                stdio_env=stdio_env,
                subject_token=subject_token,
                user_api_key_auth=user_api_key_auth,
                raw_headers=raw_headers,
                client_ip=client_ip,
            )
            credential_fingerprint: Final = await client.discovery_auth_fingerprint()
            key: Final = self._discovery_key(
                server,
                user_api_key_auth,
                auth_header,
                headers,
                stdio_env,
                subject_token,
                credential_fingerprint,
                raw_headers=raw_headers,
            )

            async def fetch() -> ListResourcesResult:
                return await client.list_resources_result(raise_on_error=True, for_owner_lookup=for_owner_lookup)

            cache_key: Final = (key[0], f"{key[1]}:owner") if for_owner_lookup else key
            items: Final = await self._resource_discovery_cache.get(
                cache_key, fetch, default_on_omission=for_owner_lookup, isolate_uncached=for_owner_lookup
            )
            return tuple(self._create_prefixed_resources(items.resources, server, add_prefix=add_prefix))
        except Exception as error:
            await _note_scope_refusal(server, user_api_key_auth, error)
            return ResourceListingFailed(server_name=server.name, error=error)

    async def get_resource_templates_from_server(
        self,
        server: MCPServer,
        user_api_key_auth: UserAPIKeyAuth | None,
        mcp_auth_header: str | dict[str, str] | None = None,
        extra_headers: dict[str, str] | None = None,
        add_prefix: bool = True,
        raw_headers: dict[str, str] | None = None,
        client_ip: str | None = None,
    ) -> list[ResourceTemplate]:
        if isinstance(server, BuiltinToolServer) or self._skip_blocked_stdio_listing(server, "resource template"):
            return []
        try:
            headers: Final = (
                dict(
                    chain(
                        extra_headers.items() if extra_headers else (),
                        server.static_headers.items() if server.static_headers else (),
                    )
                )
                or None
            )
            stdio_env: Final = self.build_stdio_env(server, raw_headers)
            subject_token: Final = self._obo_subject_token(server, raw_headers, user_api_key_auth)
            client: Final = await self.create_mcp_client(
                server=server,
                mcp_auth_header=mcp_auth_header,
                extra_headers=headers,
                stdio_env=stdio_env,
                subject_token=subject_token,
                user_api_key_auth=user_api_key_auth,
                raw_headers=raw_headers,
                client_ip=client_ip,
            )
            credential_fingerprint: Final = await client.discovery_auth_fingerprint()
            key: Final = self._discovery_key(
                server,
                user_api_key_auth,
                mcp_auth_header,
                headers,
                stdio_env,
                subject_token,
                credential_fingerprint,
                raw_headers=raw_headers,
            )

            async def fetch() -> ListResourceTemplatesResult:
                return await client.list_resource_templates_result(raise_on_error=True)

            items: Final = await self._template_discovery_cache.get(key, fetch)
            return self._create_prefixed_resource_templates(items.resource_templates, server, add_prefix=add_prefix)
        except Exception as error:
            verbose_logger.warning("Failed to get resource_templates from server %s: %s", server.name, error)
            await _note_scope_refusal(server, user_api_key_auth, error)
            return []

    async def read_resource_from_server(
        self,
        server: MCPServer,
        user_api_key_auth: UserAPIKeyAuth | None,
        url: AnyUrl | str,
        mcp_auth_header: str | dict[str, str] | None = None,
        extra_headers: dict[str, str] | None = None,
        raw_headers: dict[str, str] | None = None,
        client_ip: str | None = None,
        input_responses: InputResponses | None = None,
        request_state: str | None = None,
        allow_input_required: bool = False,
    ) -> ReadResourceResult | InputRequiredResult:
        """Read resource contents from a specific MCP server."""

        verbose_logger.debug("Connecting to url: %s", server.url)
        verbose_logger.info("read_resource_from_server for %s...", server.name)

        if server.static_headers:
            if extra_headers is None:
                extra_headers = {}
            extra_headers.update(server.static_headers)

        stdio_env: Final = self.build_stdio_env(server, raw_headers)
        subject_token: Final = self._obo_subject_token(server, raw_headers, user_api_key_auth)

        client: Final = await self.create_mcp_client(
            server=server,
            mcp_auth_header=mcp_auth_header,
            extra_headers=extra_headers,
            stdio_env=stdio_env,
            subject_token=subject_token,
            raw_headers=raw_headers,
            client_ip=client_ip,
            user_api_key_auth=user_api_key_auth,
        )

        try:
            result: Final = await client.read_resource(
                url,
                input_responses=input_responses,
                request_state=request_state,
                allow_input_required=allow_input_required,
            )
        except Exception as error:
            _challenge_rejected_forwarded_read(server, error)
            await _note_scope_refusal(server, user_api_key_auth, error)
            raise
        return bind_target(result, server) if isinstance(result, InputRequiredResult) else result

    async def get_prompt_from_server(
        self,
        server: MCPServer,
        user_api_key_auth: UserAPIKeyAuth | None,
        prompt_name: str,
        arguments: dict[str, str] | None = None,
        mcp_auth_header: str | dict[str, str] | None = None,
        extra_headers: dict[str, str] | None = None,
        raw_headers: dict[str, str] | None = None,
        client_ip: str | None = None,
        input_responses: InputResponses | None = None,
        request_state: str | None = None,
        allow_input_required: bool = False,
    ) -> GetPromptResult | InputRequiredResult:
        """Fetch a specific prompt definition from a single MCP server."""

        verbose_logger.debug("Connecting to url: %s", server.url)
        verbose_logger.info("get_prompt_from_server for %s...", server.name)

        if server.static_headers:
            if extra_headers is None:
                extra_headers = {}
            extra_headers.update(server.static_headers)

        stdio_env: Final = self.build_stdio_env(server, raw_headers)
        subject_token: Final = self._obo_subject_token(server, raw_headers, user_api_key_auth)

        client: Final = await self.create_mcp_client(
            server=server,
            mcp_auth_header=mcp_auth_header,
            extra_headers=extra_headers,
            stdio_env=stdio_env,
            subject_token=subject_token,
            raw_headers=raw_headers,
            client_ip=client_ip,
            user_api_key_auth=user_api_key_auth,
        )

        get_prompt_request_params: Final = GetPromptRequestParams(
            name=prompt_name,
            arguments=arguments,
            input_responses=input_responses,
            request_state=request_state,
        )
        try:
            result: Final = await client.get_prompt(
                get_prompt_request_params, allow_input_required=allow_input_required
            )
        except Exception as error:
            _challenge_rejected_forwarded_read(server, error)
            await _note_scope_refusal(server, user_api_key_auth, error)
            raise
        return bind_target(result, server) if isinstance(result, InputRequiredResult) else result

    @staticmethod
    def _is_same_authority_metadata_url(url: str, server_url: str) -> bool:
        """Whether the metadata URL shares the server's scheme, host and port."""
        try:
            target: Final = urlparse(url)
            base: Final = urlparse(server_url)
            target_port: Final = target.port or (443 if target.scheme == "https" else 80)
            base_port: Final = base.port or (443 if base.scheme == "https" else 80)
        except Exception:
            return False

        if target.scheme not in ("http", "https") or not target.hostname:
            return False

        return (
            base.scheme == target.scheme
            and (base.hostname or "").lower() == target.hostname.lower()
            and base_port == target_port
        )

    async def _fetch_oauth_discovery_url(self, url: str) -> httpx.Response:
        client: Final = get_async_httpx_client(
            llm_provider=httpxSpecialProvider.MCP,
            params={"timeout": MCP_METADATA_TIMEOUT},
        )
        return await async_safe_get(client, url)

    async def _descovery_metadata(
        self,
        server_url: str,
        *,
        allow_origin_fallback: bool = True,
        warn_when_no_metadata: bool = False,
    ) -> MCPOAuthMetadata | None:
        """Discover OAuth metadata by following RFC 9728 (protected resource metadata discovery).

        ``allow_origin_fallback`` controls the last-resort guess that treats the resource server's own
        origin as its authorization server when nothing is advertised. The browser ``oauth2`` flow keeps
        it (a human sees the redirect), but token_exchange (OBO) sets it False so the gateway never
        exchanges a subject token against an endpoint it inferred rather than one explicitly configured
        or authoritatively advertised via RFC 9728 / RFC 8414.

        ``warn_when_no_metadata`` makes an all-empty result log one WARNING with the per-step attempt
        outcomes (LIT-4658), so a misconfigured server url is diagnosable from default-level logs. The
        server loaders set it; the issuer-anchored resource-scopes lookup keeps it off because empty
        scopes are not a fault there.
        """
        metadata, attempts = await self._discover_metadata_recording_attempts(
            server_url, allow_origin_fallback=allow_origin_fallback
        )
        if metadata is None and warn_when_no_metadata:
            verbose_logger.warning(
                "MCP OAuth endpoint discovery against %s found no authorization server metadata. Attempts: %s. "
                "The MCP server url may be misconfigured, or the upstream may not support OAuth discovery "
                "(RFC 9728 / RFC 8414)",
                redact_mcp_resource_url(server_url) or "<unparseable url>",
                "; ".join(attempts) if attempts else "none recorded",
            )
        return metadata

    async def _discover_metadata_recording_attempts(
        self,
        server_url: str,
        *,
        allow_origin_fallback: bool,
    ) -> tuple[MCPOAuthMetadata | None, tuple[str, ...]]:
        origin: Final = redact_mcp_resource_url(server_url) or "<unparseable url>"
        try:
            client: Final = get_async_httpx_client(
                llm_provider=httpxSpecialProvider.MCP,
                params={"timeout": MCP_METADATA_TIMEOUT},
            )
            response: Final = await async_get_configured_url(client, server_url)
            response.raise_for_status()
            (
                authorization_servers,
                resource_scopes,
            ) = await self._attempt_well_known_discovery(server_url)
            metadata: Final = await self._fetch_authorization_server_metadata(authorization_servers, server_url)
            if metadata is None and not resource_scopes and authorization_servers and response.status_code == 200:
                verbose_logger.warning(
                    "MCP OAuth discovery for %s received 200 OK without RFC 9728 challenge and no discoverable authorization metadata.",
                    origin,
                )
            attempts: Final = (
                f"GET {origin}: HTTP {response.status_code} (no RFC 9728 challenge)",
                *(
                    ("well-known protected-resource lookup found no authorization servers",)
                    if not authorization_servers
                    else ()
                ),
                *(
                    (f"authorization server metadata fetch failed for: {_redacted_origin_list(authorization_servers)}",)
                    if authorization_servers and metadata is None
                    else ()
                ),
            )
            if metadata is None and resource_scopes:
                return MCPOAuthMetadata(scopes=resource_scopes), attempts
            if metadata is not None and resource_scopes:
                metadata.scopes = resource_scopes
            return metadata, attempts
        except HTTPStatusError as exc:
            return await self._discover_after_status_error(server_url, exc, allow_origin_fallback=allow_origin_fallback)
        except Exception as exc:  # pragma: no cover - network/transient issues
            verbose_logger.debug("MCP OAuth discovery failed for %s: %s", server_url, exc)
            return None, (f"GET {origin}: {type(exc).__name__}: {_sanitized_error_text(exc)}",)

    async def _discover_after_status_error(
        self,
        server_url: str,
        exc: HTTPStatusError,
        *,
        allow_origin_fallback: bool,
    ) -> tuple[MCPOAuthMetadata | None, tuple[str, ...]]:
        origin: Final = redact_mcp_resource_url(server_url) or "<unparseable url>"
        verbose_logger.debug(
            "MCP OAuth discovery for %s received status error: %s",
            server_url,
            exc,
        )

        header_value: str | None = None
        if exc.response is not None:
            header_value = _www_authenticate_header(exc.response.headers)
        status_attempt: Final = (
            f"GET {origin}: HTTP {exc.response.status_code}"
            if exc.response is not None
            else f"GET {origin}: status error"
        )

        resource_metadata_url, scopes = self._parse_www_authenticate_header(header_value)

        authorization_servers = []
        resource_scopes = None
        if resource_metadata_url:
            (
                authorization_servers,
                resource_scopes,
            ) = await self._fetch_oauth_metadata_from_resource(resource_metadata_url, server_url)
            lookup_attempt = (
                None
                if authorization_servers
                else "challenge-advertised resource metadata yielded no authorization servers"
            )
        else:
            (
                authorization_servers,
                resource_scopes,
            ) = await self._attempt_well_known_discovery(server_url)
            lookup_attempt = (
                None
                if authorization_servers
                else "no challenge-advertised resource metadata; well-known protected-resource lookup found no authorization servers"
            )

        metadata = None
        used_origin_fallback = False
        if allow_origin_fallback and not authorization_servers:
            try:
                parsed_url: Final = urlparse(server_url)
                if parsed_url.scheme and parsed_url.netloc:
                    authorization_servers = [f"{parsed_url.scheme}://{parsed_url.netloc}"]
                    used_origin_fallback = True
            except Exception:
                authorization_servers = []

        fallback_attempt = None
        if authorization_servers:
            metadata = await self._fetch_authorization_server_metadata(authorization_servers, server_url)
            if metadata is not None and used_origin_fallback:
                metadata.from_origin_fallback = True
            if metadata is None:
                fallback_attempt = (
                    f"origin fallback: no authorization server metadata at {origin}"
                    if used_origin_fallback
                    else f"authorization server metadata fetch failed for: {_redacted_origin_list(authorization_servers)}"
                )

        attempts: Final = tuple(entry for entry in (status_attempt, lookup_attempt, fallback_attempt) if entry)

        preferred_scopes: Final = scopes or resource_scopes
        if metadata is None and preferred_scopes:
            return MCPOAuthMetadata(scopes=preferred_scopes), attempts
        if metadata is not None and preferred_scopes:
            metadata.scopes = preferred_scopes

        return metadata, attempts

    def _parse_www_authenticate_header(self, header_value: str | None) -> tuple[str | None, list[str] | None]:
        if not header_value:
            return None, None

        _, _, params_section = header_value.partition(" ")
        params_section = params_section or header_value

        param_pattern: Final = re.compile(r"([a-zA-Z0-9_]+)\s*=\s*\"?([^\",]+)\"?")
        params: Final[dict[str, str]] = {
            match.group(1).lower(): match.group(2).strip() for match in param_pattern.finditer(params_section)
        }

        resource_metadata_url: Final = params.get("resource_metadata")

        scope_value: Final = params.get("scope")
        scopes_list: Final = [s for s in (scope_value.split() if scope_value else []) if s]
        scopes: Final = scopes_list or None

        return resource_metadata_url, scopes

    async def _fetch_oauth_metadata_from_resource(
        self, resource_metadata_url: str, server_url: str
    ) -> tuple[list[str], list[str] | None]:
        if not resource_metadata_url:
            return [], None

        try:
            response: Final = await self._fetch_oauth_discovery_url(resource_metadata_url)
            response.raise_for_status()
            decoded: Final = _UNTYPED_VALUE.validate_python(response.json())
        except SSRFError as exc:
            verbose_logger.warning(
                "MCP OAuth discovery: refusing to fetch resource metadata from %s "
                "(rejected by SSRF guard for server %s): %s",
                resource_metadata_url,
                server_url,
                exc,
            )
            return [], None
        except Exception as exc:  # pragma: no cover - network issues
            verbose_logger.debug(
                "Failed to fetch MCP OAuth metadata from %s: %s",
                resource_metadata_url,
                exc,
            )
            return [], None

        data: Final = decoded_json_object(decoded)
        raw_servers: Final = as_object_list(data.get("authorization_servers"))
        authorization_servers: Final = (
            [entry for entry in raw_servers if isinstance(entry, str) and entry.strip() != ""]
            if raw_servers is not None
            else []
        )

        scopes: Final = self._extract_scopes(data.get("scopes_supported") or data.get("scopes"))

        return authorization_servers, scopes

    async def _attempt_well_known_discovery(self, server_url: str) -> tuple[list[str], list[str] | None]:
        try:
            parsed: Final = urlparse(server_url)
        except Exception:
            return [], None

        if not parsed.scheme or not parsed.netloc:
            return [], None

        base: Final = f"{parsed.scheme}://{parsed.netloc}"
        path = parsed.path or ""
        path = path.strip("/")

        candidate_urls: Final[list[str]] = []
        if path:
            candidate_urls.append(f"{base}/.well-known/oauth-protected-resource/{path}")
        candidate_urls.append(f"{base}/.well-known/oauth-protected-resource")

        for url in candidate_urls:
            (
                authorization_servers,
                scopes,
            ) = await self._fetch_oauth_metadata_from_resource(url, server_url)
            if authorization_servers:
                return authorization_servers, scopes

        return [], None

    async def _fetch_authorization_server_metadata(
        self, authorization_servers: list[str], server_url: str
    ) -> MCPOAuthMetadata | None:
        for issuer in authorization_servers:
            metadata = await self._fetch_single_authorization_server_metadata(issuer, server_url)
            if metadata is not None:
                return metadata
        return None

    async def _fetch_issuer_anchored_oauth_metadata(
        self, issuer: str, server_url: str | None
    ) -> MCPOAuthMetadata | None:
        """RFC 8414 issuer-anchored discovery for the OAuth endpoints, with resource-driven scopes.

        Fetch authorization-server metadata from the admin-configured issuer's own origin and adopt
        its ``token_endpoint``/``registration_endpoint`` only when the document self-attests that same
        issuer (RFC 8414 §3.3). Because the trust anchor is the pinned issuer rather than anything the
        MCP resource advertises, the endpoints are authoritative for that issuer and cannot be
        substituted by a compromised resource. Fails closed (returns None) on a §3.3 mismatch or a
        fetch failure.

        Scopes are NOT taken from the issuer document. Per the MCP authorization spec Scope Selection
        Strategy and RFC 9728, the scopes a client requests are resource-driven (the WWW-Authenticate
        challenge or the protected-resource ``scopes_supported``), so the resource's advertised scopes
        are fetched separately and used; the resource can influence only the requested scope, which
        the authorization server and user consent bound (RFC 6749 §3.3), never the token endpoint.
        """
        metadata: Final = await self._fetch_single_authorization_server_metadata(issuer, issuer, require_issuer=issuer)
        if metadata is None:
            verbose_logger.warning(
                "MCP OAuth issuer-anchored discovery for issuer %s yielded no metadata whose issuer "
                "matched (RFC 8414 §3.3); OAuth endpoints stay unresolved until a rebuild succeeds",
                issuer,
            )
            return None
        resource_metadata: Final = (
            await self._descovery_metadata(server_url, allow_origin_fallback=False) if server_url else None
        )
        resource_scopes: Final = resource_metadata.scopes if resource_metadata else None
        return metadata.model_copy(update={"scopes": resource_scopes})

    async def _fetch_single_authorization_server_metadata(
        self, issuer_url: str, server_url: str, require_issuer: str | None = None
    ) -> MCPOAuthMetadata | None:
        candidates: Final = self._iter_authorization_server_metadata(issuer_url, server_url, require_issuer)
        return await anext(candidates, None)

    async def _iter_authorization_server_metadata(
        self,
        issuer_url: str,
        server_url: str,
        require_issuer: str | None = None,
        *,
        match_if_present: bool = False,
        deadline: float = math.inf,
    ) -> AsyncIterator[MCPOAuthMetadata]:
        """Yield one issuer's documents in discovery order so callers can check each against their configuration."""
        try:
            parsed: Final = urlparse(issuer_url)
        except Exception:
            return

        if not parsed.scheme or not parsed.netloc:
            return

        base: Final = f"{parsed.scheme}://{parsed.netloc}"
        path: Final = (parsed.path or "").strip("/")

        candidate_urls: Final[list[str]] = []
        if path:
            candidate_urls.append(f"{base}/.well-known/oauth-authorization-server/{path}")
            candidate_urls.append(f"{base}/.well-known/openid-configuration/{path}")
            candidate_urls.append(f"{issuer_url.rstrip('/')}/.well-known/openid-configuration")
        candidate_urls.append(f"{base}/.well-known/oauth-authorization-server")
        candidate_urls.append(f"{base}/.well-known/openid-configuration")
        candidate_urls.append(issuer_url.rstrip("/"))

        for index, url in enumerate(candidate_urls):
            try:
                with anyio.fail_after(_discovery_time_share(deadline, len(candidate_urls) - index)):
                    response = await self._fetch_oauth_discovery_url(url)
                response.raise_for_status()
                data = decoded_json_object(_UNTYPED_VALUE.validate_python(response.json()))
            except SSRFError as exc:
                verbose_logger.warning(
                    "MCP OAuth discovery: refusing to fetch authorization-server "
                    "metadata from %s (rejected by SSRF guard for server %s): %s",
                    url,
                    server_url,
                    exc,
                )
                continue
            except Exception as exc:  # pragma: no cover - network issues
                verbose_logger.debug(
                    "Failed to fetch authorization metadata from %s: %s",
                    url,
                    exc,
                )
                continue

            if any(
                value is not None and not isinstance(value, str)
                for value in (
                    data.get("authorization_endpoint"),
                    data.get("token_endpoint"),
                    data.get("registration_endpoint"),
                )
            ):
                continue
            claimed_issuer = data.get("issuer")
            verbose_logger.debug(
                "Authorization server metadata from %s: issuer=%s grant_types_supported=%s "
                "token_endpoint_auth_methods_supported=%s",
                url,
                claimed_issuer,
                data.get("grant_types_supported"),
                data.get("token_endpoint_auth_methods_supported"),
            )
            if match_if_present and claimed_issuer is not None and claimed_issuer != issuer_url:
                continue
            if require_issuer is not None and not _issuer_matches(claimed_issuer, require_issuer):
                verbose_logger.warning(
                    "MCP OAuth issuer-anchored discovery: metadata at %s self-attests issuer %r, which "
                    "does not match the configured issuer %r (RFC 8414 §3.3); rejecting so a compromised "
                    "resource cannot substitute an attacker authorization server",
                    url,
                    claimed_issuer,
                    require_issuer,
                )
                continue

            scopes = self._extract_scopes(data.get("scopes_supported"))
            try:
                authorization_metadata = OAuthMetadata.model_validate(data)
            except ValidationError:
                authorization_metadata = None
            metadata = MCPOAuthMetadata.model_validate(
                {
                    "authorization_server_metadata": (
                        TypeAdapter(dict[str, object]).validate_python(authorization_metadata.model_dump(mode="json"))
                        if authorization_metadata is not None
                        else None
                    ),
                    "scopes": scopes,
                    "authorization_url": data.get("authorization_endpoint"),
                    "token_url": data.get("token_endpoint"),
                    "registration_url": data.get("registration_endpoint"),
                    "client_id_metadata_document_supported": data.get("client_id_metadata_document_supported") is True,
                    "discovered_issuer": claimed_issuer if isinstance(claimed_issuer, str) and claimed_issuer else None,
                    "authorization_response_iss_parameter_supported": data.get(
                        "authorization_response_iss_parameter_supported"
                    )
                    is True,
                }
            )

            if any(
                [
                    metadata.scopes,
                    metadata.authorization_url,
                    metadata.token_url,
                    metadata.registration_url,
                ]
            ):
                yield metadata

        azure: Final = self._build_azure_authorization_server_metadata(parsed)
        if azure is not None:
            yield azure

    @staticmethod
    def _build_azure_authorization_server_metadata(
        parsed_issuer_url: ParseResult,
    ) -> MCPOAuthMetadata | None:
        path_parts: Final = [part for part in (parsed_issuer_url.path or "").split("/") if part]
        if parsed_issuer_url.netloc not in _AZURE_ENTRA_HOSTS or len(path_parts) != 2 or path_parts[1] != "v2.0":
            return None

        tenant: Final = path_parts[0]
        base: Final = f"{parsed_issuer_url.scheme}://{parsed_issuer_url.netloc}/{tenant}"
        return MCPOAuthMetadata(
            authorization_url=f"{base}/oauth2/v2.0/authorize",
            token_url=f"{base}/oauth2/v2.0/token",
            client_id_metadata_document_supported=False,
        )

    @staticmethod
    def _decrypt_credential_field(
        encrypted_value: str | None,
        key: str,
        credentials_are_encrypted: bool,
    ) -> str | None:
        """Decrypt a single credential field, or return as-is if not encrypted."""
        if not encrypted_value:
            return None
        if credentials_are_encrypted:
            return decrypt_value_helper(
                value=encrypted_value,
                key=key,
                exception_type="debug",
                return_original_value=True,
            )
        return encrypted_value

    def _extract_aws_credentials(
        self,
        credentials_dict: dict[str, str] | None,
        credentials_are_encrypted: bool,
    ) -> dict[str, str | None]:
        """Extract and decrypt AWS SigV4 credential fields from credentials dict."""
        if not credentials_dict:
            return {}
        return {
            "aws_access_key_id": self._decrypt_credential_field(
                credentials_dict.get("aws_access_key_id"),
                "aws_access_key_id",
                credentials_are_encrypted,
            ),
            "aws_secret_access_key": self._decrypt_credential_field(
                credentials_dict.get("aws_secret_access_key"),
                "aws_secret_access_key",
                credentials_are_encrypted,
            ),
            "aws_session_token": self._decrypt_credential_field(
                credentials_dict.get("aws_session_token"),
                "aws_session_token",
                credentials_are_encrypted,
            ),
            "aws_region_name": credentials_dict.get("aws_region_name"),
            "aws_service_name": credentials_dict.get("aws_service_name"),
            "aws_role_name": credentials_dict.get("aws_role_name"),
            "aws_session_name": credentials_dict.get("aws_session_name"),
        }

    def _extract_scopes(self, scopes_value: object) -> list[str] | None:
        if isinstance(scopes_value, str):
            scopes = [s.strip() for s in scopes_value.split() if s.strip()]
            return scopes or None
        scope_entries: Final = as_object_list(scopes_value)
        if scope_entries is not None:
            listed_scopes: Final = [s for s in scope_entries if isinstance(s, str) and s.strip()]
            return listed_scopes or None
        return None

    async def _fetch_tools_with_timeout(
        self,
        client: MCPClient,
        server_name: str,
    ) -> ListToolsResult:
        """
        Fetch tools from MCP client with timeout and error handling.

        Uses anyio.fail_after() instead of asyncio.wait_for() to avoid conflicts
        with the MCP SDK's anyio TaskGroup. See GitHub issue #20715 for details.

        Failures never return an empty tool list. An upstream 401 or 403 raises
        :class:`MCPUpstreamAuthError` carrying the upstream's own
        ``WWW-Authenticate`` challenge when one was sent (a challenge is only
        ever fabricated at the HTTP edge, and only for a 401: a 403 means the
        caller is authenticated but not allowed, so prompting re-auth would be
        wrong, while an upstream-sent 403 challenge is the RFC 6750
        insufficient_scope step-up and relays verbatim). Every other failure
        raises :class:`MCPServerListError` with a classified fault. Each
        boundary then applies its own policy: single-server routes relay the
        truthful status, the multi-server aggregator absorbs the failure into
        that server's listing outcome.

        Args:
            client: MCP client instance
            server_name: Name of the server for logging

        Returns:
            The tools from the server with the upstream freshness of the complete walk
        """
        try:
            with anyio.fail_after(MCP_TOOL_LISTING_TIMEOUT):
                listing: Final = await retry_upstream_rate_limit(
                    lambda: client.list_tools_result(raise_on_error=True),
                    server_name,
                    deadline_seconds=MCP_TOOL_LISTING_TIMEOUT,
                )
                verbose_logger.debug("Tools from %s: %s", server_name, listing.tools)
                return listing
        except TimeoutError as e:
            verbose_logger.warning("Timeout while listing tools from %s", server_name)
            raise MCPServerListError(ServerListFault(tag="timeout"), server_name) from e
        except asyncio.CancelledError as e:
            if _listing_task_was_cancelled(e):
                verbose_logger.debug("Task cancelled while listing tools from %s", server_name)
                raise
            verbose_logger.warning("Listing tools from %s was abandoned by the client session: %s", server_name, e)
            raise MCPServerListError(ServerListFault(tag="internal"), server_name) from e
        except ConnectionError as e:
            verbose_logger.warning("Connection error while listing tools from %s: %s", server_name, e)
            raise MCPServerListError(ServerListFault(tag="unreachable"), server_name) from e
        except Exception as e:
            verbose_logger.warning(
                "Error listing tools from %s: %s%s", server_name, type(e).__name__, _upstream_failure_suffix(e)
            )
            raise_classified_list_failure(e, server_name)

    async def _fetch_tools_page_with_timeout(
        self, client: MCPClient, server: MCPServer, params: PaginatedRequestParams
    ) -> ListToolsResult:
        deadline: Final = (
            MCP_TOOL_LISTING_TIMEOUT if server.timeout is None else max(server.timeout, MCP_TOOL_LISTING_TIMEOUT)
        )
        try:
            with anyio.fail_after(deadline):
                return await client.list_tools_page(params)
        except TimeoutError as e:
            verbose_logger.warning("Timeout while listing tools from %s", server.name)
            raise MCPServerListError(ServerListFault(tag="timeout"), server.name) from e

    _SHORT_PREFIX_MAX_REHASH_ATTEMPTS = 1024

    def assign_unique_short_prefix(
        self,
        server: MCPServer,
        registry: Mapping[str, MCPServer] | None = None,
    ) -> None:
        """Resolve and cache a collision-free short tool prefix on ``server``.

        Called at registration time for every MCP server entering the
        registry.  Mutates ``server.short_prefix`` in place.  No-ops when
        ``LITELLM_USE_SHORT_MCP_TOOL_PREFIX`` is disabled, when the server
        has no ``server_id`` (synthetic temp-server objects), or when a
        prefix is already cached.

        Collision strategy: take the natural hash; if it's already used by
        a *different* server in the combined registry, rehash with an
        incrementing attempt counter until we find an unused slot.  The
        attempt counter is folded into the hash so the resulting prefix is
        still deterministic for a given (server_id, set-of-other-server-ids)
        pair within one process.
        """
        if server.short_prefix:
            return
        prefix: Final = self._unique_short_prefix(server, registry)
        if prefix is not None:
            server.short_prefix = prefix

    def _unique_short_prefix(self, server: MCPServer, registry: Mapping[str, MCPServer] | None) -> str | None:
        if not is_short_mcp_tool_prefix_enabled() or not server.server_id:
            return None

        registry_for_collision_check: Final = registry if registry is not None else self.get_registry()
        lens: Final = self._lens_fallback
        published_lens: Final = (
            {lens.short_prefix: lens.server_id}
            if lens and lens.short_prefix and lens.server_id != server.server_id
            else {}
        )
        used: Final = published_lens | {
            other.short_prefix: other.server_id
            for other in registry_for_collision_check.values()
            if other.server_id != server.server_id and other.short_prefix
        }

        for attempt in range(self._SHORT_PREFIX_MAX_REHASH_ATTEMPTS):
            candidate = compute_short_server_prefix(server.server_id, attempt=attempt)
            if candidate not in used:
                if attempt > 0:
                    verbose_logger.info(
                        "MCP short-prefix collision resolved for server %s: "
                        "natural hash collided with %s, using rehashed prefix "
                        "%s (attempt=%d).",
                        server.server_id,
                        used.get(
                            compute_short_server_prefix(server.server_id, attempt=0),
                            "<unknown>",
                        ),
                        candidate,
                        attempt,
                    )
                return candidate

        raise RuntimeError(
            f"Unable to assign a unique short MCP tool prefix for server "
            f"{server.server_id} after {self._SHORT_PREFIX_MAX_REHASH_ATTEMPTS} "
            "attempts; the 3-character prefix space is too crowded."
        )

    async def _guard_tool_catalog(
        self,
        server: MCPServer,
        tools: Sequence[MCPTool],
        proxy_logging_obj: ProxyLogging | None,
        user_api_key_auth: UserAPIKeyAuth | None,
        raw_headers: Mapping[str, str] | None,
    ) -> tuple[MCPTool, ...]:
        pinned, drift = pin_tool_catalog(tools, server.pinned_tools) if server.pinned_tools else (tuple(tools), None)
        described: Final = apply_description_overrides(pinned, server)
        if proxy_logging_obj is None:
            return described
        await self._report_catalog_alert(
            server, proxy_logging_obj, AlertType.mcp_pinned_tools_changed, drift.alert(server) if drift else None
        )
        scan: Final = await scan_tool_descriptions(described, server, proxy_logging_obj, user_api_key_auth, raw_headers)
        await self._report_catalog_alert(
            server, proxy_logging_obj, AlertType.mcp_tool_description_blocked, scan.alert(server)
        )
        return scan.served

    async def _report_catalog_alert(
        self,
        server: MCPServer,
        proxy_logging_obj: ProxyLogging,
        alert_type: AlertType,
        alert: CatalogAlert | None,
    ) -> None:
        key: Final = (server.server_id, alert_type)
        if alert is None:
            self._forget_catalog_alert(key, signature=None)
            return
        if self._catalog_alert_signatures.get(key) == alert.signature:
            return
        self._catalog_alert_signatures = MappingProxyType({**self._catalog_alert_signatures, key: alert.signature})
        verbose_logger.warning(alert.message)
        try:
            await proxy_logging_obj.slack_alerting_instance.send_alert(
                message=alert.message,
                level="Medium",
                alert_type=alert_type,
                alerting_metadata={},
            )
        except Exception as e:  # noqa: BLE001  # an alerting outage must never fail tools/list
            verbose_logger.warning("Failed to send %s alert for MCP server %s: %s", alert_type.value, server.name, e)
            self._forget_catalog_alert(key, signature=alert.signature)

    def _forget_catalog_alert(self, key: tuple[str, AlertType], signature: str | None) -> None:
        recorded: Final = self._catalog_alert_signatures.get(key)
        if recorded is None or signature not in (None, recorded):
            return
        self._catalog_alert_signatures = MappingProxyType(
            {seen: kept for seen, kept in self._catalog_alert_signatures.items() if seen != key}
        )

    def _create_prefixed_tools(
        self,
        tools: Sequence[MCPTool],
        server: MCPServer,
        add_prefix: bool = True,
        *,
        register_bare_names: bool = True,
        listing_updates: ExitStack | None = None,
        register: bool = True,
    ) -> list[MCPTool]:
        """
        Create prefixed tools and update tool mapping, unless ``register`` is False.

        Args:
            tools: List of original tools from server
            server: Server instance

        Returns:
            List of tools with prefixed names
        """
        prefix: Final = get_server_prefix(server)
        defer_bare_names: Final = register and register_bare_names and listing_updates is not None
        if defer_bare_names and listing_updates is not None:
            listing_updates.callback(self._register_tool_spellings, tools, server, register_bare_names=True)
        if register:
            self._register_tool_spellings(
                tools, server, register_bare_names=register_bare_names and not defer_bare_names
            )
        prefixed_tools: Final = [
            to_gateway_tool(tool, add_server_prefix_to_name(tool.name, prefix) if add_prefix else tool.name)
            for tool in tools
        ]
        verbose_logger.info("Successfully fetched %s tools from server %s", len(prefixed_tools), server.name)
        return prefixed_tools

    def _register_tool_spellings(
        self, tools: Sequence[MCPTool], server: MCPServer, *, register_bare_names: bool
    ) -> None:
        from litellm.proxy.mcp_server.tool_registry import global_mcp_tool_registry

        prefix: Final = get_server_prefix(server)
        known_prefixes: Final = tuple(iter_known_server_prefixes(server)) if tools else ()
        prefix_to_server: Final[Mapping[str, MCPServer]] = (
            self._known_prefix_to_server() if tools else MappingProxyType({})
        )
        longest_prefix: Final = max(map(len, prefix_to_server), default=0)

        for tool in tools:
            # Register every known prefix form (alias, server_name, server_id,
            # short ID) so call_tool can resolve regardless of which form a
            # caller / cached client is using.
            for spelling in (tool.name, *(add_server_prefix_to_name(tool.name, value) for value in known_prefixes)):
                if not register_bare_names and spelling == tool.name:
                    continue
                if (namespace_owner := self._prefix_owner(spelling, prefix_to_server, longest_prefix)) is not None and (
                    namespace_owner.server_id != server.server_id
                ):
                    continue
                if namespace_owner is None and global_mcp_tool_registry.get_tool(spelling) is not None:
                    continue
                self.tool_name_to_mcp_server_name_mapping[spelling] = prefix

    def get_listed_tool(self, server: MCPServer, name: str, caller: ListedToolsCaller | None = None) -> MCPTool | None:
        return self._listed_tools.get(server.server_id, self._listed_tools_identity(server, caller), name)

    def _create_prefixed_prompts(
        self, prompts: Sequence[Prompt], server: MCPServer, add_prefix: bool = True
    ) -> list[Prompt]:
        """
        Create prefixed prompts and update prompt mapping.

        Args:
            prompts: List of original prompts from server
            server: Server instance

        Returns:
            List of prompts with prefixed names
        """
        prefixed_prompts: Final = list[Prompt]()
        prefix: Final = get_server_prefix(server)

        for prompt in prompts:
            prefixed_name = add_server_prefix_to_name(prompt.name, prefix)

            name_to_use = prefixed_name if add_prefix else prompt.name

            prompt.name = name_to_use
            prefixed_prompts.append(prompt)

        verbose_logger.info("Successfully fetched %s prompts from server %s", len(prefixed_prompts), server.name)
        return prefixed_prompts

    def _create_prefixed_resources(
        self, resources: Sequence[Resource], server: MCPServer, add_prefix: bool = True
    ) -> list[Resource]:
        """Prefix resource names and track origin server for read requests."""

        prefixed_resources: Final[list[Resource]] = []
        prefix: Final = get_server_prefix(server)

        for resource in resources:
            name_to_use = add_server_prefix_to_name(resource.name, prefix) if add_prefix else resource.name
            resource.name = name_to_use
            prefixed_resources.append(resource)

        verbose_logger.info("Successfully fetched %s resources from server %s", len(prefixed_resources), server.name)
        return prefixed_resources

    def _create_prefixed_resource_templates(
        self,
        resource_templates: Sequence[ResourceTemplate],
        server: MCPServer,
        add_prefix: bool = True,
    ) -> list[ResourceTemplate]:
        """Prefix resource template names for multi-server scenarios."""

        prefixed_templates: Final[list[ResourceTemplate]] = []
        prefix: Final = get_server_prefix(server)

        for resource_template in resource_templates:
            name_to_use = (
                add_server_prefix_to_name(resource_template.name, prefix) if add_prefix else resource_template.name
            )
            resource_template.name = name_to_use
            prefixed_templates.append(resource_template)

        verbose_logger.info(
            "Successfully fetched %s resource templates from server %s", len(prefixed_templates), server.name
        )
        return prefixed_templates

    def check_allowed_or_banned_tools(self, tool_name: str, server: MCPServer) -> bool:
        """
        Check if the tool is allowed or banned for the given server.

        ``tool_name`` is bare: every caller resolves the boundary against the server's
        registered prefixes before dispatch (``server.py``'s ``original_tool_name``, the
        Responses handler's ``sanitized_tool_name``). Configured entries are matched by
        deriving the spellings routing accepts, never by stripping the entry, which would
        cut a second boundary out of a native name that opens with the server prefix.
        """
        from litellm.proxy.mcp_server.utils import (
            is_tool_allowed_for_server,
        )

        return is_tool_allowed_for_server(tool_name, server)

    def validate_allowed_params(self, tool_name: str, arguments: _ToolArguments, server: MCPServer) -> None:
        """
        Filter arguments to only include allowed parameters for the given tool.

        Args:
            tool_name: Bare tool name, already resolved against the server's
                registered prefixes by the caller
            arguments: Dictionary of arguments to filter
            server: MCPServer configuration

        Returns:
            Filtered dictionary containing only allowed parameters

        Raises:
            HTTPException: If allowed_params is configured for this tool but arguments contain disallowed params
        """
        allowed_params: Final = server.allowed_params or {}
        matched: Final = match_known_tool_name(tool_name, server, allowed_params)
        if matched is None:
            return

        allowed_params_list: Final = allowed_params[matched]

        # Filter arguments to only include allowed parameters
        disallowed_params: Final = [param for param in arguments if param not in allowed_params_list]

        if disallowed_params:
            raise HTTPException(
                status_code=403,
                detail={
                    "error": f"Parameters {disallowed_params} are not allowed for tool {tool_name}. "
                    f"Allowed parameters: {allowed_params_list}. "
                    f"Contact proxy admin to allow these parameters."
                },
            )

    async def check_tool_permission_for_key_team(
        self,
        tool_name: str,
        server: MCPServer,
        user_api_key_auth: UserAPIKeyAuth | None,
    ) -> None:
        """
        Check if a tool is allowed based on key/team object_permission.mcp_tool_permissions.
        Uses MCPRequestHandler.is_tool_allowed_for_server for consistent inheritance logic.
        Raises HTTPException if tool is not allowed.

        Args:
            tool_name: Name of the tool to check
            server: MCPServer object
            user_api_key_auth: User authentication

        Raises:
            HTTPException: If tool is not allowed for this key/team
        """
        from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import (
            MCPRequestHandler,
        )

        if not user_api_key_auth:
            return

        # Check if tool is allowed
        is_allowed: Final = await MCPRequestHandler.is_tool_allowed_for_server(
            tool_name=tool_name,
            server_id=server.server_id,
            user_api_key_auth=user_api_key_auth,
        )

        if not is_allowed:
            raise HTTPException(
                status_code=403,
                detail={
                    "error": f"Tool '{tool_name}' is not allowed for your key/team on server '{server.name}'. Contact proxy admin for access."
                },
            )

    async def _call_openapi_tool_handler(
        self,
        server: MCPServer,
        tool_name: str,
        arguments: _ToolArguments,
        wire_compat: WireCompat = WireCompat.LEGACY,
    ) -> CallToolResult:
        """
        Call an OpenAPI tool handler directly.

        For OpenAPI servers, instead of using MCP protocol, we call the tool handler
        that was registered during OpenAPI spec parsing. This handler makes direct
        HTTP requests to the API.

        Args:
            tool_name: The full tool name (with prefix) to call
            arguments: Tool arguments to pass to the handler

        Returns:
            CallToolResult with the response from the API
        """
        from mcp.types import TextContent

        from litellm.proxy.mcp_server.tool_registry import (
            global_mcp_tool_registry,
        )

        # Registration used add_server_prefix_to_name(base, get_server_prefix(server)),
        # and tool_name is the bare base name by the time call_tool reaches here, so
        # rebuilding the key the same way reproduces it exactly
        self.catalog.assert_current(server)
        registry_key: Final = add_server_prefix_to_name(tool_name, get_server_prefix(server))
        tool: Final = global_mcp_tool_registry.get_tool(registry_key)
        if tool is None:
            # Tool not found in registry
            error_msg = f"OpenAPI tool {tool_name} not found in registry"
            verbose_logger.error(error_msg)
            return CallToolResult(
                content=[TextContent(type="text", text=error_msg)],
                is_error=True,
            )

        try:
            # Call the tool handler with the arguments
            # The handler is an async function that makes the HTTP request
            handler_result: Final = await tool.handler(**arguments)
            return complete_call_tool_result(handler_outcome(handler_result), wire_compat)

        except MCPUpstreamAuthError:
            # The caller must re-authenticate upstream, so this keeps its type all the way to the
            # renderers: the streamable path turns it into an isError result naming the status, and
            # the REST path relays a real 401 with the upstream's WWW-Authenticate. Flattening it
            # into the generic message below would lose both.
            raise
        except Exception as e:
            error_msg = f"Error calling OpenAPI tool {tool_name}: {e}"
            verbose_logger.error(error_msg)
            return CallToolResult(
                content=[TextContent(type="text", text=error_msg)],
                is_error=True,
            )

    async def _resolve_guarded_tool_for_call(
        self,
        name: str,
        server: MCPServer,
        context: OperationContext,
        proxy_logging_obj: ProxyLogging,
        guardrail_auth: UserAPIKeyAuth | None,
        guardrail_context: Mapping[str, object] | None,
        litellm_logging_obj: "LiteLLMLoggingObj | None",
        *,
        register_tool_names: bool = True,
    ) -> MCPTool | BlockedTool | None:
        """The definition the upstream lists now, or None when it does not list ``name``."""
        from litellm.proxy.mcp_server.catalog import prepare_tool_listing_headers

        server_auth_header, extra_headers, catalog_auth_header = await prepare_tool_listing_headers(
            server, context, (server,), None
        )
        upstream: Final = await self.get_tools_from_server(
            server=server,
            mcp_auth_header=dict(server_auth_header) if isinstance(server_auth_header, Mapping) else server_auth_header,
            extra_headers=dict(extra_headers) if extra_headers is not None else None,
            add_prefix=False,
            raw_headers=dict(context.raw_headers) if context.raw_headers is not None else None,
            user_api_key_auth=context.user_api_key_auth,
            oauth2_headers=dict(context.oauth2_headers) if context.oauth2_headers is not None else None,
            client_ip=context.client_ip,
            catalog_auth_header=(
                dict(catalog_auth_header) if isinstance(catalog_auth_header, Mapping) else catalog_auth_header
            ),
            record_listing=False,
            use_tool_list_cache=False,
            register_tool_names=register_tool_names,
        )
        selected: Final = tuple(tool for tool in upstream if tool.name == name)
        if not selected:
            return None
        scan: Final = await scan_tool_descriptions(
            selected,
            server,
            proxy_logging_obj,
            guardrail_auth,
            context.raw_headers,
            guardrail_context=guardrail_context,
            litellm_logging_obj=litellm_logging_obj,
        )
        if not scan.served or scan.blocked:
            return _unavailable_tool(name, server, selected)
        return scan.served[0]

    async def _tool_for_hooks(
        self,
        name: str,
        server: MCPServer,
        saved: MCPTool | None,
        listed_caller: ListedToolsCaller | None,
        guarded: Callable[[], bool],
        guarded_by_metadata: Callable[[], bool],
        fetch: Callable[[bool], Awaitable[MCPTool | BlockedTool | None]],
    ) -> MCPTool | BlockedTool | None:
        """``saved``, or what the upstream lists now when a guardrail would otherwise judge nothing or an old definition.

        A refresh that fails, takes too long or no longer finds the tool falls back to ``saved``, so it never fails a
        call that would have worked without it.
        """
        if saved is None:
            return await self._unsaved_tool_for_hooks(name, server, listed_caller, guarded, guarded_by_metadata, fetch)
        cache: Final = self._listed_tools
        caller: Final = self._listed_tools_identity(server, listed_caller)
        if listed_caller is None or not cache.refresh_due(server.server_id, caller, name):
            return saved
        try:
            if not guarded():
                return saved
            cache.refresh_started(server.server_id, caller, name)
            with anyio.fail_after(_TOOL_DEFINITION_REFRESH_TIMEOUT_SECONDS):
                current: Final = await fetch(False)
        except BaseException as e:
            cache.refresh_failed(server.server_id, caller, name, pause=isinstance(e, Exception))
            if not isinstance(e, Exception):
                raise
            verbose_logger.warning(
                "Could not refresh a tool definition from MCP server %s, using the saved one: %s",
                server.name,
                type(e).__name__,
            )
            return saved
        if isinstance(current, BlockedTool):
            cache.refresh_refused(server.server_id, caller, name)
            self.invalidate_discovery_lists(server.server_id)
        elif current is not None:
            cache.refresh_finished(server.server_id, caller, current)
        return current or saved

    async def _unsaved_tool_for_hooks(
        self,
        name: str,
        server: MCPServer,
        listed_caller: ListedToolsCaller | None,
        guarded: Callable[[], bool],
        guarded_by_metadata: Callable[[], bool],
        fetch: Callable[[bool], Awaitable[MCPTool | BlockedTool | None]],
    ) -> MCPTool | BlockedTool | None:
        """What the upstream lists now, judged live on every call and never saved.

        The call fails without it when a guardrail is chosen by the request's metadata, or the tool was refused before.
        A guardrail that only the tool's name selects gets it when it can be had within the refresh timeout.
        """
        caller: Final = self._listed_tools_identity(server, listed_caller)
        refused: Final = listed_caller is not None and self._listed_tools.was_refused(server.server_id, caller, name)
        if (refused and guarded()) or guarded_by_metadata():
            return await fetch(not refused) or _unavailable_tool(name, server)
        if listed_caller is None or self._listed_tools.paused(server.server_id) or not guarded():
            return None
        try:
            with anyio.fail_after(_TOOL_DEFINITION_REFRESH_TIMEOUT_SECONDS):
                return await fetch(False)
        except Exception as e:  # noqa: BLE001  # whatever stops the listing, the call goes on without a definition
            self._listed_tools.refresh_failed(server.server_id, caller, name, pause=True)
            verbose_logger.warning(
                "Could not fetch a tool definition from MCP server %s, its guardrails will not see one: %s",
                server.name,
                type(e).__name__,
            )
            return None

    async def pre_call_tool_check(
        self,
        name: str,
        arguments: _ToolArguments,
        server_name: str,
        user_api_key_auth: UserAPIKeyAuth | None,
        proxy_logging_obj: ProxyLogging | None,
        server: MCPServer,
        raw_headers: dict[str, str] | None = None,
        litellm_logging_obj: "LiteLLMLoggingObj | None" = None,
        guardrail_context: Mapping[str, object] | None = None,
        tool: MCPTool | None = None,
        listed_caller: ListedToolsCaller | None = None,
        incoming_bearer_token: SecretStr | None | EllipsisType = ...,
        guardrail_auth: UserAPIKeyAuth | None = None,
        mcp_auth_header: str | None = None,
        mcp_server_auth_headers: Mapping[str, Mapping[str, str]] | None = None,
        oauth2_headers: Mapping[str, str] | None = None,
        client_ip: str | None = None,
    ) -> dict[str, Any]:
        """
        Run pre-call checks and guardrail hooks for an MCP tool call.

        Authorization runs unconditionally; only the guardrail hooks, which are
        dispatched through ``proxy_logging_obj``, depend on a logger being
        present. An absent logger must never be able to turn an authorization
        decision into a no-op.

        ``litellm_logging_obj`` is the request's logger, and it is what lands a
        ``pre_mcp_call`` evaluation (or a block) on the spend-log row the Guardrails
        Monitor counts. It stays optional so callers that do no logging are unchanged.

        ``tool`` is the upstream tool definition when the caller already holds it, so guardrails
        can see its description and input schema, not just the name and arguments. Otherwise
        ``listed_caller`` says whose listing to look it up in.

        Returns a dict that may contain:
        - "arguments": hook-modified tool arguments (only if changed)
        - "extra_headers": headers injected by pre_mcp_call guardrail hooks
        """
        ## check if the tool is allowed or banned for the given server
        if not self.check_allowed_or_banned_tools(name, server):
            raise HTTPException(
                status_code=403,
                detail={
                    "error": f"Tool {name} is not allowed for server {server.name}. Contact proxy admin to allow this tool."
                },
            )

        if server.pinned_tools and match_known_tool_name(name, server, server.pinned_tools) is None:
            raise HTTPException(
                status_code=403,
                detail={
                    "error": f"Tool {name} is not in the pinned tool list for server {server.name}. "
                    "Contact proxy admin to re-pin this server."
                },
            )

        ## check tool-level permissions from object_permission
        await self.check_tool_permission_for_key_team(
            tool_name=name,
            server=server,
            user_api_key_auth=user_api_key_auth,
        )

        unresolved_reason: Final = unresolved_guardrails_reason(server)
        if unresolved_reason is not None:
            raise HTTPException(status_code=403, detail={"error": unresolved_reason})

        ## filter parameters based on allowed_params configuration
        self.validate_allowed_params(
            tool_name=name,
            arguments=arguments,
            server=server,
        )

        hook_result: Final[dict[str, object]] = {}
        if proxy_logging_obj is None:
            return hook_result

        base_guardrail_auth: Final = await MCPRequestHandler.guardrail_auth_for_call(
            guardrail_auth=guardrail_auth,
            user_api_key_auth=user_api_key_auth,
            server=server,
            tool_name=name,
        )
        checked_auth: Final = (
            base_guardrail_auth.model_copy(
                update={
                    "mcp_source_team_rpm_limits": await MCPRequestHandler.personal_key_team_rpm_limits(
                        user_api_key_auth, server, name
                    )
                }
            )
            if base_guardrail_auth is not None
            and user_api_key_auth is not None
            and MCPRequestHandler.is_personal_key_inheriting_team_grants(user_api_key_auth)
            and base_guardrail_auth.mcp_source_team_rpm_limits is None
            else base_guardrail_auth
        )

        caller_bearer: Final = (
            MCPRequestHandler.guardrail_bearer_from_raw_headers(raw_headers, user_api_key_auth)
            if incoming_bearer_token is ...
            else incoming_bearer_token
        )

        saved_tool: Final = tool if listed_caller is None else self.get_listed_tool(server, name, listed_caller)
        pre_hook_kwargs: Final = {
            "guardrail_context": guardrail_context,
            "name": name,
            "arguments": arguments,
            "server_name": server_name,
            "mcp_rate_limit_server_name": server.alias or server.server_name or server.name,
            "user_api_key_auth": checked_auth,
            "user_api_key_user_id": checked_auth.user_id if checked_auth else None,
            "user_api_key_team_id": checked_auth.team_id if checked_auth else None,
            "user_api_key_end_user_id": checked_auth.end_user_id if checked_auth else None,
            "user_api_key_hash": (getattr(checked_auth, "api_key_hash", None) if checked_auth else None),
            "incoming_bearer_token": caller_bearer.get_secret_value() if caller_bearer is not None else None,
            "headers": logging_safe_mcp_headers(raw_headers),
            "tool_description": saved_tool.description if saved_tool is not None else None,
            "tool_input_schema": saved_tool.input_schema if saved_tool is not None else None,
        }

        # Create MCP request object for processing
        mcp_request_obj: Final = proxy_logging_obj.create_mcp_request_object_from_kwargs(pre_hook_kwargs)

        # Convert to LLM format for existing guardrail compatibility.
        # Unified guardrails read the seeded logger off the request dict and pass it
        # into ``apply_guardrail``, so ``@log_guardrail_information`` bridges their
        # evaluations itself; the ``finally`` below covers native guardrails, which
        # never receive it. Same seeding the pass-through routes do.
        initial_data: Final = proxy_logging_obj.convert_mcp_to_llm_format(mcp_request_obj, pre_hook_kwargs)

        def guarded() -> bool:
            return proxy_logging_obj.request_has_pre_call_guardrails(
                {**initial_data, MCP_SERVER_GUARDRAILS_KEY: list(server.guardrails or ())},
                GuardrailEventHooks.pre_mcp_call,
            )

        def guarded_by_metadata() -> bool:
            try:
                return proxy_logging_obj.has_pre_call_guardrails(
                    TypeAdapter(Mapping[str, object]).validate_python(initial_data.get("metadata") or {}),
                    event_type=GuardrailEventHooks.pre_mcp_call,
                    server_guardrails=tuple(server.guardrails or ()),
                )
            except Exception:  # noqa: BLE001  # a guardrail that needs the whole call to decide can raise anything here
                return guarded()

        async def fetch(register_tool_names: bool) -> MCPTool | BlockedTool | None:
            return await self._resolve_guarded_tool_for_call(
                name=name,
                server=server,
                context=OperationContext(
                    _caller=user_api_key_auth,
                    mcp_auth_header=mcp_auth_header,
                    mcp_server_auth_headers=mcp_server_auth_headers,
                    oauth2_headers=oauth2_headers,
                    raw_headers=raw_headers,
                    client_ip=client_ip,
                ),
                proxy_logging_obj=proxy_logging_obj,
                guardrail_auth=checked_auth,
                guardrail_context=guardrail_context,
                litellm_logging_obj=litellm_logging_obj if guarded_by_metadata() else None,
                register_tool_names=register_tool_names,
            )

        checked_tool: Final = await self._tool_for_hooks(
            name, server, saved_tool, listed_caller, guarded, guarded_by_metadata, fetch
        )
        refused: Final = checked_tool.definitions if isinstance(checked_tool, BlockedTool) else ()
        if isinstance(checked_tool, BlockedTool) and (not refused or guarded_by_metadata()):
            raise HTTPException(status_code=403, detail={"error": checked_tool.reason})
        definition: Final = checked_tool.definitions[0] if isinstance(checked_tool, BlockedTool) else checked_tool
        sent_arguments: Final = copy.deepcopy(arguments) if refused else arguments
        synthetic_llm_data: Final = {
            **initial_data,
            **(
                {"mcp_tool_description": definition.description, "mcp_input_schema": definition.input_schema}
                if definition is not None
                else {}
            ),
            "litellm_logging_obj": litellm_logging_obj,
            MCP_SERVER_GUARDRAILS_KEY: list(server.guardrails or ()),
        }

        try:
            # Use standard pre_call_hook
            modified_data: Final = await proxy_logging_obj.pre_call_hook(
                user_api_key_dict=checked_auth,
                data=synthetic_llm_data,
                call_type=CallTypes.call_mcp_tool.value,
            )
            rescan: Final = await scan_tool_descriptions(
                refused,
                server,
                proxy_logging_obj,
                checked_auth,
                raw_headers,
                guardrail_context=guardrail_context,
                litellm_logging_obj=litellm_logging_obj,
                arguments=sent_arguments,
            )
            if rescan.blocked:
                raise HTTPException(status_code=403, detail={"error": _unavailable_tool(name, server).reason})
            await proxy_logging_obj.enforce_mcp_server_rate_limits(checked_auth, server)
            if modified_data:
                # Convert response back to MCP format and apply modifications
                modified_kwargs: Final = proxy_logging_obj.convert_mcp_hook_response_to_kwargs(
                    modified_data, pre_hook_kwargs
                )
                if modified_kwargs.get("arguments") != arguments:
                    hook_result["arguments"] = modified_kwargs["arguments"]
                if modified_kwargs.get("extra_headers"):
                    hook_result["extra_headers"] = modified_kwargs["extra_headers"]

        except (
            BlockedPiiEntityError,
            GuardrailRaisedException,
            HTTPException,
        ) as e:
            # Re-raise guardrail exceptions to properly fail the MCP call
            verbose_logger.error("Guardrail blocked MCP tool call pre call: %s", e)
            raise e
        finally:
            # ``finally`` rather than after the ``try``: a block raises straight out of
            # here, and the failure spend-log row that "Total Blocked" counts is built
            # from this logger further up the stack, so the record has to be attached
            # before the exception leaves this frame.
            _record_mcp_guardrail_evaluations(synthetic_llm_data, litellm_logging_obj)

        return hook_result

    def _create_during_hook_task(
        self,
        name: str,
        arguments: _ToolArguments,
        server_name_from_prefix: str | None,
        user_api_key_auth: UserAPIKeyAuth | None,
        proxy_logging_obj: ProxyLogging,
        start_time: datetime.datetime,
        server_guardrails: tuple[str, ...],
        litellm_logging_obj: "LiteLLMLoggingObj | None" = None,
        guardrail_context: Mapping[str, object] | None = None,
        call_beside: CallBeside | None = None,
    ) -> "asyncio.Task[Mapping[str, object] | None]":
        """Create and return a during hook task for MCP tool calls.

        ``litellm_logging_obj`` is the request's logger; see ``pre_call_tool_check``.
        The task is awaited before the tool call's success logging runs, so a
        ``during_mcp_call`` evaluation recorded on it is serialized with that call.
        """
        from litellm.types.llms.base import HiddenParams
        from litellm.types.mcp import MCPDuringCallRequestObject

        request_obj: Final = MCPDuringCallRequestObject(
            tool_name=name,
            arguments=arguments,
            server_name=server_name_from_prefix,
            start_time=start_time.timestamp() if start_time else None,
            hidden_params=HiddenParams(),
        )

        during_hook_kwargs: Final = {
            "guardrail_context": guardrail_context,
            "name": name,
            "arguments": arguments,
            "server_name": server_name_from_prefix,
            "user_api_key_auth": user_api_key_auth,
        }

        # Seeded for the same reason as in ``pre_call_tool_check``.
        synthetic_llm_data: Final = proxy_logging_obj.convert_mcp_to_llm_format(request_obj, during_hook_kwargs)
        synthetic_llm_data["litellm_logging_obj"] = litellm_logging_obj
        synthetic_llm_data[MCP_SERVER_GUARDRAILS_KEY] = list(server_guardrails)

        # Wrapped so the bridge runs inside the task: the caller only holds the task and
        # gathers it later, so there is no other point that still sees a block here.
        async def _run_during_call_hook() -> Mapping[str, object] | None:
            try:
                return await proxy_logging_obj.during_call_hook(
                    user_api_key_dict=user_api_key_auth,
                    data=synthetic_llm_data,
                    call_type=CallTypes.call_mcp_tool.value,
                )
            finally:
                if call_beside is not None:
                    call_beside.record_latency_added()
                _record_mcp_guardrail_evaluations(synthetic_llm_data, litellm_logging_obj)

        if call_beside is None:
            return asyncio.create_task(_run_during_call_hook())
        return call_beside.start_during(_run_during_call_hook())

    def _get_call_semaphore(self, mcp_server: MCPServer) -> asyncio.Semaphore | None:
        limit: Final = mcp_server.max_concurrent_requests
        if limit is None or limit <= 0:
            return None
        cached: Final = self._server_call_semaphores.get(mcp_server.server_id)
        if cached is not None and cached[0] == limit:
            return cached[1]
        semaphore: Final = asyncio.Semaphore(limit)
        self._server_call_semaphores[mcp_server.server_id] = (limit, semaphore)
        return semaphore

    @asynccontextmanager
    async def _limit_outbound_concurrency(self, mcp_server: MCPServer) -> AsyncIterator[None]:
        semaphore: Final = self._get_call_semaphore(mcp_server)
        if semaphore is None:
            yield
            return
        async with semaphore:
            yield

    def _outbound_limit(
        self,
        mcp_server: MCPServer,
        persistent_session: PersistentMCPSession | None,
    ) -> AbstractAsyncContextManager[None]:
        if persistent_session is not None:
            return nullcontext()
        return self._limit_outbound_concurrency(mcp_server)

    async def _upstream_session_for(
        self,
        client: MCPClient,
        mcp_server: MCPServer,
        raw_headers: Mapping[str, str] | None,
    ) -> PersistentMCPSession | None:
        gateway_session_id: Final = next(
            (
                value
                for key, value in (raw_headers.items() if raw_headers else ())
                if key.lower() == "mcp-session-id" and value
            ),
            None,
        )
        if isinstance(mcp_server, (BuiltinLensServer, BuiltinToolServer)):
            return None
        if (
            not has_active_mcp_request_context()
            or gateway_session_id is None
            or gateway_session_id not in self._live_gateway_sessions
            or mcp_server.transport == MCPTransport.stdio
        ):
            return None
        key: Final[_UpstreamSessionKey] = (
            gateway_session_id,
            mcp_server.server_id,
            await client.discovery_auth_fingerprint(),
            client.session_settings(),
        )
        if gateway_session_id not in self._live_gateway_sessions:
            return None
        existing: Final = self._upstream_sessions.get(key)
        if existing is not None and existing.reusable:
            return existing
        opened: Final = client.open_persistent_session(
            lambda: self._limit_outbound_concurrency(self.get_mcp_server_by_id(mcp_server.server_id) or mcp_server)
        )
        self._retiring_upstream_sessions = [
            (gateway_session_id, session)
            for gateway_session_id, session in self._retiring_upstream_sessions
            if not session.closed
        ]
        previous_keys: Final = tuple(
            registered_key for registered_key in self._upstream_sessions if registered_key[:2] == key[:2]
        )
        previous_sessions: Final = tuple(
            (key[0], self._upstream_sessions.pop(previous_key)) for previous_key in previous_keys
        )
        for retired_gateway_session_id, previous_session in previous_sessions:
            previous_session.retire()
            self._retiring_upstream_sessions.append((retired_gateway_session_id, previous_session))
        self._upstream_sessions[key] = opened
        return opened

    def track_gateway_session(self, gateway_session_id: str) -> None:
        self._live_gateway_sessions = self._live_gateway_sessions | frozenset((gateway_session_id,))

    def release_upstream_sessions(self, gateway_session_id: str) -> None:
        self._live_gateway_sessions = self._live_gateway_sessions - frozenset((gateway_session_id,))
        for key in tuple(key for key in self._upstream_sessions if key[0] == gateway_session_id):
            self._upstream_sessions.pop(key).close()
        for retiring_gateway_session_id, session in self._retiring_upstream_sessions:
            if retiring_gateway_session_id == gateway_session_id:
                session.close()
        self._retiring_upstream_sessions = [
            (retiring_gateway_session_id, session)
            for retiring_gateway_session_id, session in self._retiring_upstream_sessions
            if retiring_gateway_session_id != gateway_session_id and not session.closed
        ]

    async def close_all_upstream_sessions(self) -> None:
        sessions: Final = (
            *self._upstream_sessions.values(),
            *(session for _, session in self._retiring_upstream_sessions),
        )
        self._upstream_sessions.clear()
        self._retiring_upstream_sessions.clear()
        self._live_gateway_sessions = frozenset()
        for session in sessions:
            session.close()
        try:
            await asyncio.wait_for(
                asyncio.gather(*(session.wait_closed() for session in sessions)),
                MCP_UPSTREAM_SESSION_SHUTDOWN_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError:
            verbose_logger.warning("Timed out waiting for persistent MCP sessions to close during shutdown")

    def _drop_upstream_session(self, session: PersistentMCPSession | None) -> None:
        matching_keys: Final = tuple(key for key, value in self._upstream_sessions.items() if value is session)
        dropped_sessions: Final = tuple((key[0], self._upstream_sessions.pop(key)) for key in matching_keys)
        for gateway_session_id, dropped in dropped_sessions:
            dropped.close()
            self._retiring_upstream_sessions.append((gateway_session_id, dropped))

    async def _obo_call_tool_with_retry(
        self,
        *,
        client: MCPClient,
        call_tool_params: MCPCallToolRequestParams,
        host_progress_callback: Callable[..., Awaitable[None]] | None,
        mcp_server: MCPServer,
        server_auth_header: str | dict[str, str] | None,
        extra_headers: dict[str, str] | None,
        stdio_env: dict[str, str] | None,
        subject_token: str | None,
        user_api_key_auth: UserAPIKeyAuth | None,
        raw_headers: Mapping[str, str] | None = None,
        client_ip: str | None = None,
        allow_input_required: bool = False,
        persistent_session: PersistentMCPSession | None = None,
    ) -> CallToolResult | InputRequiredResult:
        """Call a token_exchange (OBO) tool; on an upstream 401/403 re-mint the token once and retry.

        The exchanged token is baked into the client at build time, so the retry invalidates the
        cached exchange and rebuilds the client (which re-exchanges). One retry only: a non-auth
        failure or a second auth failure degrades to the normal ``isError`` result, and a re-exchange
        that now fails surfaces its own 401 challenge from ``create_mcp_client``.
        """
        try:
            async with self._outbound_limit(mcp_server, persistent_session):
                return await client.call_tool(
                    call_tool_params,
                    host_progress_callback=host_progress_callback,
                    raise_on_error=True,
                    allow_input_required=allow_input_required,
                    persistent_session=persistent_session,
                )
        except Exception as exc:
            if is_url_elicitation_required(exc):
                raise
            auth_failure: Final = _extract_upstream_auth_failure(exc)
            if auth_failure is None and not isinstance(exc, UpstreamSessionClosedError):
                return MCPClient.error_tool_result(exc)
            if auth_failure is not None:
                spec: Final = to_server_spec(mcp_server)
                if spec is not None:
                    await self._cred_provider.invalidate_credentials(to_subject(user_api_key_auth, subject_token), spec)
                self._drop_upstream_session(persistent_session)
            from litellm.proxy.hooks.parallel_request_limiter_v3 import get_request_stash

            retry_client: Final = await self.create_mcp_client(
                server=mcp_server,
                mcp_auth_header=server_auth_header,
                extra_headers=extra_headers,
                stdio_env=stdio_env,
                subject_token=subject_token,
                user_api_key_auth=user_api_key_auth,
                raw_headers=raw_headers,
                client_ip=client_ip,
                slot_lender=get_request_stash(),
            )
            retry_persistent_session: Final = await self._upstream_session_for(retry_client, mcp_server, raw_headers)
            async with self._outbound_limit(mcp_server, retry_persistent_session):
                return await retry_client.call_tool(
                    call_tool_params,
                    host_progress_callback=host_progress_callback,
                    allow_input_required=allow_input_required,
                    persistent_session=retry_persistent_session,
                )

    async def _call_regular_mcp_tool(
        self,
        mcp_server: MCPServer,
        original_tool_name: str,
        arguments: _ToolArguments,
        tasks: list[asyncio.Task[object]],
        mcp_auth_header: str | None,
        mcp_server_auth_headers: dict[str, dict[str, str]] | None,
        oauth2_headers: dict[str, str] | None,
        raw_headers: dict[str, str] | None,
        proxy_logging_obj: ProxyLogging | None,
        host_progress_callback: Callable[..., Awaitable[None]] | None = None,
        hook_extra_headers: dict[str, str] | None = None,
        user_api_key_auth: UserAPIKeyAuth | None = None,
        client_ip: str | None = None,
        allow_input_required: bool = False,
        input_responses: InputResponses | None = None,
        request_state: str | None = None,
        call_beside: CallBeside | None = None,
    ) -> CallToolResult | InputRequiredResult:
        """
        Call a regular MCP tool using the MCP client.

        Args:
            mcp_server: The MCP server configuration
            original_tool_name: The original tool name (without prefix)
            arguments: Tool arguments
            tasks: List of async tasks to append to (for during hooks)
            mcp_auth_header: MCP auth header (deprecated)
            mcp_server_auth_headers: Optional dict of server-specific auth headers
            oauth2_headers: Optional OAuth2 headers
            raw_headers: Optional raw headers from the request
            proxy_logging_obj: Optional ProxyLogging object for hook integration
            host_progress_callback: Optional callback for progress updates
            hook_extra_headers: Optional headers injected by pre_mcp_call guardrail
                hooks. Merged last into outbound request headers, except a hook
                Authorization header is dropped when an upstream credential already
                occupies the Authorization slot.

        Returns:
            CallToolResult from the MCP server

        Raises:
            BlockedPiiEntityError: If PII is blocked by guardrails
            GuardrailRaisedException: If guardrails block the call
            HTTPException: If an HTTP error occurs
        """
        server_auth_header: Final = _server_auth_header_for(mcp_server, mcp_server_auth_headers, mcp_auth_header)

        subject_token: Final = self._tool_subject_token(mcp_server, oauth2_headers, raw_headers, user_api_key_auth)
        extra_headers: dict[str, str] | None = None
        if mcp_server.auth_type == MCPAuth.oauth2:
            if mcp_server.has_client_credentials:
                # For M2M OAuth servers, Authorization must come from token fetch.
                extra_headers = None
            else:
                extra_headers = dict(oauth2_headers) if oauth2_headers else None
                # Migrated authorization_code: the v2 resolver injects the stored per-user
                # token, so drop the caller-forwarded Authorization (apply-if-absent would
                # otherwise let it shadow the resolved token). Delegate keeps it. Centralized
                # via _should_strip_caller_authorization to match _prepare_mcp_server_headers.
                if extra_headers and should_strip_caller_authorization(
                    mcp_server=mcp_server,
                    raw_headers=raw_headers,
                    user_api_key_auth=user_api_key_auth,
                ):
                    extra_headers = without_header(extra_headers, DEFAULT_CREDENTIAL_HEADER)
        elif mcp_server.is_client_forwarded_token:
            extra_headers = (  # rebind-ok: pre-existing rebinding on a rename-only line
                client_forwarded_authorization_headers(
                    mcp_server=mcp_server,
                    oauth2_headers=oauth2_headers,
                    raw_headers=raw_headers,
                    user_api_key_auth=user_api_key_auth,
                )
            )

        if mcp_server.extra_headers and raw_headers:
            if extra_headers is None:
                extra_headers = {}

            normalized_raw_headers: Final = {str(k).lower(): v for k, v in raw_headers.items() if isinstance(k, str)}
            strip_caller_authorization: Final = should_strip_caller_authorization(
                mcp_server=mcp_server,
                raw_headers=raw_headers,
                user_api_key_auth=user_api_key_auth,
            )

            for header in mcp_server.extra_headers:
                if not isinstance(header, str):
                    continue
                if header.lower() == "authorization" and strip_caller_authorization:
                    continue
                header_value = normalized_raw_headers.get(header.lower())
                if header_value is None:
                    continue
                extra_headers[header] = header_value

        # Interpolate env vars into static_headers. Raises
        # MCPMissingUserEnvVarsError when the calling user has not filled in
        # a required per-user variable — the REST layer converts that into
        # a friendly 412 with a setup URL.
        resolved_static_headers: Final = await self._resolve_static_headers_with_env_vars(mcp_server, user_api_key_auth)
        if resolved_static_headers:
            if extra_headers is None:
                extra_headers = {}
            extra_headers.update(resolved_static_headers)

        if hook_extra_headers:
            from litellm.proxy.mcp_server.upstream import checks_forwarded_token

            if extra_headers is None:
                extra_headers = {}
            hook_has_authorization: Final = any(k.lower() == "authorization" for k in hook_extra_headers)
            existing_has_authorization: Final = any(k.lower() == "authorization" for k in extra_headers)
            server_auth_occupies_authorization: Final = (
                _server_key_occupies_authorization(mcp_server)
                if not server_auth_header
                else any(k.lower() == "authorization" for k in server_auth_header)
                if isinstance(server_auth_header, dict)
                else mcp_server.auth_type != MCPAuth.api_key
            )
            if hook_has_authorization and (
                existing_has_authorization or server_auth_occupies_authorization or checks_forwarded_token(mcp_server)
            ):
                # Mirror the tools/list signer guard: an upstream credential (user OAuth,
                # static header, or configured authentication_token) already occupies the
                # Authorization slot, so the hook must not replace it.
                verbose_logger.warning(
                    "MCPServerManager: dropping hook-injected 'Authorization' header for "
                    "server '%s' because an upstream credential already occupies the "
                    "Authorization slot; the existing credential is kept.",
                    mcp_server.server_name or mcp_server.name,
                )
                extra_headers.update({k: v for k, v in hook_extra_headers.items() if k.lower() != "authorization"})
            else:
                extra_headers.update(hook_extra_headers)

        # Reset to None if no headers were actually added
        if extra_headers is not None and len(extra_headers) == 0:
            extra_headers = None

        stdio_env: Final = self.build_stdio_env(mcp_server, raw_headers)

        from litellm.proxy.hooks.parallel_request_limiter_v3 import get_request_stash

        client: Final = await self.create_mcp_client(
            server=mcp_server,
            mcp_auth_header=server_auth_header,
            extra_headers=extra_headers,
            stdio_env=stdio_env,
            subject_token=subject_token,
            user_api_key_auth=user_api_key_auth,
            raw_headers=raw_headers,
            client_ip=client_ip,
            slot_lender=get_request_stash(),
        )
        if mcp_server.transport not in (MCPTransport.http, MCPTransport.sse):
            scope_response: Final = get_scope_response()
            if scope_response is not None:
                scope_response.allow()
        persistent_session: Final = await self._upstream_session_for(client, mcp_server, raw_headers)

        forwarded_meta: Final = get_client_meta_for_upstream(mcp_server)
        call_tool_params: Final = MCPCallToolRequestParams(
            name=original_tool_name,
            arguments=arguments,
            input_responses=input_responses,
            request_state=request_state,
            _meta=forwarded_meta,
        )

        if _obo_retry_applies(mcp_server, subject_token):
            # OBO / ID-JAG: the exchanged token may have been revoked/rotated upstream since it was
            # cached, so an upstream 401 gets one invalidate + re-mint + retry. Gated to these modes;
            # all others keep the plain single call below.
            tool_call_coro = self._obo_call_tool_with_retry(
                client=client,
                call_tool_params=call_tool_params,
                host_progress_callback=host_progress_callback,
                mcp_server=mcp_server,
                server_auth_header=server_auth_header,
                extra_headers=extra_headers,
                stdio_env=stdio_env,
                subject_token=subject_token,
                user_api_key_auth=user_api_key_auth,
                raw_headers=raw_headers,
                client_ip=client_ip,
                allow_input_required=allow_input_required,
                persistent_session=persistent_session,
            )
        else:
            # Scoped to the two client-forwarded token modes this stack introduced; legacy
            # oauth2 + delegate_auth_to_upstream (is_oauth_passthrough) is being removed, so it is not
            # added here even though the list path still relays for it.
            relays_upstream_auth: Final = mcp_server.is_client_forwarded_token
            managed_per_user: Final = mcp_server.is_gateway_managed_oauth2 and mcp_server.needs_user_oauth_token
            server_label: Final = mcp_server.name or mcp_server.server_name or mcp_server.alias or ""

            async def _call_tool_via_client(client: MCPClient, params: MCPCallToolRequestParams):
                call_deadline: Final = anyio.current_time() + (
                    mcp_server.timeout if mcp_server.timeout is not None else MCP_CLIENT_TIMEOUT
                )
                async with self._outbound_limit(mcp_server, persistent_session):
                    if not relays_upstream_auth and not managed_per_user:
                        return await client.call_tool(
                            params,
                            host_progress_callback=host_progress_callback,
                            allow_input_required=allow_input_required,
                            persistent_session=persistent_session,
                        )
                    # The client-forwarded modes carry the caller's own upstream token, so an upstream
                    # 401 (expired/invalid token) is the caller's to resolve: relay it as
                    # MCPUpstreamAuthError so single-server REST callers turn it into a 401 +
                    # WWW-Authenticate and re-run the upstream OAuth flow. Only 401 is a re-auth signal
                    # (mirrors the list path and MCPUpstreamAuthError's contract); a 403 is a genuine
                    # authorization failure that re-auth won't fix, so it takes the non-auth branch and
                    # stays a visible warning. raise_on_error only re-raises transport failures
                    # (tool-level isError results are still returned normally); a non-auth failure keeps
                    # the same isError degradation the default path produces.
                    try:
                        return await client.call_tool(
                            params,
                            host_progress_callback=host_progress_callback,
                            raise_on_error=True,
                            allow_input_required=allow_input_required,
                            persistent_session=persistent_session,
                        )
                    except Exception as e:
                        if is_url_elicitation_required(e):
                            raise
                        required_scope: Final = upstream_insufficient_scope(e) if managed_per_user else None
                        if required_scope is not None:
                            await _note_scope_refusal(mcp_server, user_api_key_auth, e)
                            raise MCPUpstreamAuthError(
                                status_code=403,
                                www_authenticate=None,
                                server_name=mcp_server.alias or server_label,
                                required_scope=required_scope,
                                server_id=mcp_server.server_id,
                            ) from e
                        auth_info: Final = _extract_upstream_auth_failure(e)
                        recovery_error: Final = per_user_oauth_recovery_error(e) if managed_per_user else None
                        match (recovery_error, auth_info):
                            case (CredError() as oauth_error, (401, www_authenticate)):
                                if oauth_error.tag == "unauthorized":
                                    raise MCPUpstreamAuthError(
                                        status_code=401,
                                        www_authenticate=www_authenticate,
                                        server_name=mcp_server.alias or server_label,
                                        server_id=mcp_server.server_id,
                                        managed_reauth=True,
                                    ) from e
                                raise_public(oauth_error)
                            case _:
                                pass
                        if not relays_upstream_auth or auth_info is None or auth_info[0] != 401:
                            # A genuine (non-auth or 403-forbidden) upstream/transport failure.
                            # raise_on_error demoted the client-layer log to debug, so surface it here at
                            # warning level to keep the outage visible; the caller still gets the graceful
                            # isError result the default masking path would have produced. Log the
                            # exception type only, never str(e), which for an httpx error embeds the
                            # upstream URL (a credential can hide in it).
                            verbose_logger.warning(
                                "Pass-through MCP tool call failed against %s (non-auth, %s)",
                                server_label,
                                type(e).__name__,
                            )
                            return client.error_tool_result(e)
                        _, www_authenticate = auth_info
                        raise MCPUpstreamAuthError(
                            status_code=401,
                            www_authenticate=www_authenticate,
                            server_name=server_label,
                            client_reauth=not await _upstream_still_lists_tools(
                                client, call_deadline - anyio.current_time()
                            ),
                        ) from e

            tool_call_coro = _call_tool_via_client(client, call_tool_params)

        tasks.append(asyncio.create_task(tool_call_coro))
        if call_beside is not None:
            call_beside.watch(tasks[-1])

        _timeout: Final = mcp_server.timeout if mcp_server.timeout is not None else MCP_CLIENT_TIMEOUT
        try:
            mcp_responses: Final = await asyncio.wait_for(
                _gather_before_relaying_url_elicitation(tasks), timeout=_timeout
            )
        except asyncio.TimeoutError:
            raise HTTPException(
                status_code=504,
                detail={
                    "error": "timeout",
                    "message": f"MCP tool call timed out after {_timeout}s",
                },
            )
        except (
            BlockedPiiEntityError,
            GuardrailRaisedException,
            HTTPException,
        ) as e:
            verbose_logger.error("Guardrail blocked MCP tool call during result check: %s", e)
            raise e

        # If proxy_logging_obj is None, the tool call result is at index 0
        # If proxy_logging_obj is not None, the tool call result is at index 1 (after the during hook task)
        result_index: Final = 1 if proxy_logging_obj else 0
        result: Final = mcp_responses[result_index]
        self._remember_upstream_initialize_instructions(mcp_server, client)

        return (
            bind_target(result, mcp_server)
            if isinstance(result, InputRequiredResult)
            else cast("CallToolResult", result)
        )

    # interface-ok: the model tool loop's post-call checks must follow the server call_tool resolves
    def guardrails_for_tool_call(self, server_name: str, name: str) -> tuple[str, ...]:
        """Guardrails listed by the server ``call_tool`` sends this call to.

        Raises ValueError for an unknown tool and a 403 HTTPException for a blocked stdio server."""
        return tuple(self._resolve_mcp_server_for_tool_call(server_name, name).guardrails or ())

    def server_for_tool_call(self, server_name: str, name: str) -> MCPServer | None:
        """The server ``call_tool`` runs this tool on, or None when it would refuse the call."""
        try:
            return self._resolve_mcp_server_for_tool_call(server_name, name)
        except (ValueError, HTTPException):
            return None

    def _resolve_mcp_server_for_tool_call(
        self,
        server_name: str,
        name: str,
    ) -> MCPServer:
        """Resolve MCP server for call_tool (prefixed name, registry, fallback)."""
        prefixed_tool_name: Final = add_server_prefix_to_name(name, server_name)
        mcp_server = self.get_mcp_server_from_tool_name(  # rebind-ok: pre-existing rebinding on a rename-only line
            prefixed_tool_name
        )
        resolved_by_server_name_only = False
        normalized_server_name: Final = normalize_server_name(server_name)

        def _candidate_matches_server_name(candidate: MCPServer) -> bool:
            for identifier in (
                candidate.alias,
                candidate.server_name,
                candidate.name,
                candidate.server_id if isinstance(candidate, BuiltinToolServer) else None,
            ):
                if identifier and normalize_server_name(identifier) == (normalized_server_name):
                    return True
            return False

        if mcp_server is None:
            for candidate in self.get_registry().values():
                if _candidate_matches_server_name(candidate):
                    mcp_server = candidate
                    resolved_by_server_name_only = True
                    break
        if mcp_server is None:
            fallback: Final = self.get_mcp_server_from_tool_name(name)
            if fallback is not None and (not server_name or _candidate_matches_server_name(fallback)):
                mcp_server = fallback
        if mcp_server is None:
            raise ValueError(f"Tool {name} not found")
        if is_mcp_stdio_blocked(mcp_server.transport):
            raise HTTPException(status_code=403, detail=MCP_STDIO_DISABLED_MESSAGE)

        if resolved_by_server_name_only and not self.server_exposes_tool(mcp_server, name):
            raise ValueError(f"Tool {name} not found")

        return mcp_server

    async def has_user_oauth_token(self, server: MCPServer, user_api_key_auth: UserAPIKeyAuth | None) -> bool:
        """Whether the v2 resolver can produce a per-user token for this server right now.

        This is the preemptive 401's existence check, routed through the same resolver that drives
        the egress so every authorization_code resolution (egress and the discovery challenge) runs
        through v2. Returns False for a server the resolver does not own (a None spec).
        """
        spec: Final = to_server_spec(server)
        if spec is None:
            return False
        return await self._cred_provider.has_user_token(to_subject(user_api_key_auth, None), spec)

    async def invalidate_user_oauth_token_cache(self, user_id: str, server_id: str) -> None:
        """Drop every cached token for ``(user_id, server_id)`` after the credential row changes
        (re-auth, revoke, config-change purge): the v2 chain's cache and the legacy per-user token
        cache, so the next resolve reads the new row instead of serving the replaced token until its
        cache TTL, whichever path resolves it. This is the single invalidation point for per-user
        OAuth tokens; callers must not evict individual caches directly. Best-effort: a cache-drop
        failure is logged, never raised, because the DB write already succeeded and the TTL remains
        the backstop.
        """
        self.invalidate_discovery_lists(server_id)
        try:
            await self._per_user_oauth_token_store.invalidate(user_id, server_id)
        except Exception as exc:  # noqa: BLE001 - cache drop is best-effort; TTL is the backstop
            verbose_logger.warning(
                "Failed to invalidate cached MCP OAuth token for user=%s server=%s: %s", user_id, server_id, exc
            )
        try:
            await self._per_user_token_cache.delete(user_id, server_id)
        except Exception as exc:  # noqa: BLE001 - cache drop is best-effort; TTL is the backstop
            verbose_logger.warning(
                "Failed to drop legacy cached MCP OAuth token for user=%s server=%s: %s", user_id, server_id, exc
            )

    async def _resolve_oauth2_headers_for_tool_call(
        self,
        mcp_server: MCPServer,
        oauth2_headers: dict[str, str] | None,
        user_api_key_auth: UserAPIKeyAuth | None,
    ) -> dict[str, str] | None:
        """Look up per-user OAuth headers when the client did not supply a token."""
        if not mcp_server.needs_user_oauth_token or oauth2_headers or user_api_key_auth is None:
            return oauth2_headers

        if to_server_spec(mcp_server) is not None:
            # Migrated to v2: the resolver owns this server's per-user token (inject or fail-closed
            # 401). Building it into extra_headers here would let the v2 graft defer to it and
            # shadow the resolver, double-resolving and hiding the per-server challenge.
            return oauth2_headers

        user_id: Final[str | None] = getattr(user_api_key_auth, "user_id", None)
        if not user_id:
            return oauth2_headers

        try:
            from litellm.proxy.mcp_server.operations import (  # noqa: PLC0415
                _get_user_oauth_extra_headers_from_db,
            )

            stored_headers: Final = await _get_user_oauth_extra_headers_from_db(
                server=mcp_server,
                user_api_key_auth=user_api_key_auth,
            )
            if stored_headers:
                return stored_headers
        except Exception as _lookup_exc:
            verbose_logger.debug(
                "call_tool: per-user token lookup failed for user=%s server=%s: %s",
                user_id,
                mcp_server.server_id,
                _lookup_exc,
            )
        return oauth2_headers

    async def resolve_openapi_upstream_auth(
        self,
        *,
        mcp_server: MCPServer,
        oauth2_headers: dict[str, str] | None,
        raw_headers: dict[str, str] | None,
        mcp_auth_header: str | dict[str, str] | None,
        user_api_key_auth: UserAPIKeyAuth | None,
        forwarded_headers: dict[str, str] | None,
        authorization: str | None = None,
    ) -> tuple[dict[str, str] | None, dict[str, str] | None]:
        """Resolve the gateway-owned upstream credential for a spec_path (OpenAPI) tool call.

        OpenAPI tools egress through a plain httpx call assembled from ContextVars, never through
        ``_create_mcp_client``, so the v2 resolver graft there does not run for them and a resolved
        credential (authorization_code's stored per-user token, client_credentials' minted M2M
        token, token_exchange's exchanged token, passthrough's forwarded caller token) must be
        materialized into headers here. Returns ``(resolved_auth_headers, forwarded_headers)``:
        the resolved headers are authoritative over every other Authorization source (the same
        rule ``resolve_upstream_auth`` applies on the MCPClient path) and ``forwarded_headers`` comes
        back with any header the resolver claimed already dropped. Unmigrated (v1) servers resolve
        through the stored-token lookup instead, and a missing per-user credential raises the same
        discovery challenge the MCPClient path serves, rather than egressing unauthenticated.

        The resolved headers carry only credentials the gateway itself resolved (a stored per-user
        token, a minted or exchanged token). Caller-supplied ``oauth2_headers`` are never promoted
        into them: on the v2 arm they feed only subject-token extraction (the designed RFC 8693
        input), and on the v1 arm their presence disables the stored lookup entirely, so a
        caller's gateway credential can never displace a per-server BYOK header or leak upstream
        as the resolved credential.
        """
        spec: Final = to_server_spec(mcp_server)
        if spec is None:
            await check_forwarded_token(mcp_server, authorization or take_forwarded_authorization(forwarded_headers)[0])
            if oauth2_headers:
                return None, forwarded_headers
            stored_headers = await self._resolve_oauth2_headers_for_tool_call(mcp_server, None, user_api_key_auth)
            return stored_headers, forwarded_headers

        subject_token: str | None = None
        if isinstance(spec.config, (TokenExchangeConfig, IdJagConfig)):
            subject_token = self.extract_subject_token(  # rebind-ok: pre-existing rebinding on a rename-only line
                oauth2_headers, raw_headers, user_api_key_auth
            )
        elif isinstance(spec.config, PassthroughConfig):
            inbound_token, forwarded_headers = take_forwarded_authorization(forwarded_headers)
            per_server_token: Final = passthrough_token_from_mcp_auth_header(mcp_auth_header)
            subject_token = per_server_token if per_server_token is not None else inbound_token

        resolved_auth, forwarded_headers = await resolve_upstream_auth(
            root_path=get_request_root_path(),
            server=mcp_server,
            spec=spec,
            provider=self._cred_provider,
            subject_token=subject_token,
            user_api_key_auth=user_api_key_auth,
            extra_headers=forwarded_headers,
        )
        return await _materialize_auth_headers(resolved_auth), forwarded_headers

    async def _gather_openapi_tool_tasks(
        self,
        tasks: Sequence[Awaitable[object]],
        proxy_logging_obj: ProxyLogging | None,
    ) -> CallToolResult:
        """Await OpenAPI tool tasks and return the tool call result."""
        try:
            mcp_responses: Final = await asyncio.gather(*tasks)
            result_index: Final = 1 if proxy_logging_obj else 0
            return cast(CallToolResult, mcp_responses[result_index])
        except (
            BlockedPiiEntityError,
            GuardrailRaisedException,
            HTTPException,
        ) as e:
            verbose_logger.error("Guardrail blocked MCP tool call during result check: %s", e)
            raise e

    @staticmethod
    def _native_tool_scope(
        server_name: str,
        raw_headers: Mapping[str, str] | None,
    ) -> tuple[str, ...] | None:
        if raw_headers:
            for key, value in raw_headers.items():
                if key.lower() == "x-mcp-servers" and value:
                    parsed = tuple(part.strip() for part in value.split(",") if part.strip())
                    if parsed:
                        return parsed
        return (server_name,) if server_name else None

    async def _call_native_tool(
        self,
        server: BuiltinToolServer,
        server_name: str,
        name: str,
        arguments: _ToolArguments | None,
        user_api_key_auth: UserAPIKeyAuth | None,
        *,
        raw_headers: Mapping[str, str] | None,
        client_ip: str | None,
    ) -> CallToolResult:
        from mcp.types import TextContent

        dispatch: Final = dispatch_memory_tool if isinstance(server, BuiltinMemoryServer) else dispatch_artifact_tool
        result: Final = await dispatch(
            name,
            arguments,
            user_api_key_auth,
            scoped_to=self._native_tool_scope(server_name, raw_headers),
            raw_headers=raw_headers,
            client_ip=client_ip,
        )
        if result is not None:
            return result
        return CallToolResult(
            content=[TextContent(type="text", text=f"Unknown {server.name} tool: {name}")],
            is_error=True,
        )

    async def call_tool(
        self,
        server_name: str,
        name: str,
        arguments: _ToolArguments,
        user_api_key_auth: UserAPIKeyAuth | None = None,
        mcp_auth_header: str | None = None,
        mcp_server_auth_headers: dict[str, dict[str, str]] | None = None,
        proxy_logging_obj: ProxyLogging | None = None,
        oauth2_headers: dict[str, str] | None = None,
        raw_headers: dict[str, str] | None = None,
        host_progress_callback: Callable[..., Awaitable[None]] | None = None,
        litellm_logging_obj: "LiteLLMLoggingObj | None" = None,
        guardrail_context: Mapping[str, object] | None = None,
        client_ip: str | None = None,
        wire_compat: WireCompat = WireCompat.LEGACY,
        input_responses: InputResponses | None = None,
        request_state: str | None = None,
        *,
        guardrail_auth: UserAPIKeyAuth | None = None,
        catalog_auth_header: str | None | EllipsisType = ...,
        listed_tool: MCPTool | None | EllipsisType = ...,
        incoming_bearer_token: SecretStr | None | EllipsisType = ...,
    ) -> CallToolResult | InputRequiredResult:
        """
        Call a tool with the given name and arguments

        Args:
            server_name: Server name
            name: Tool name
            arguments: Tool arguments
            user_api_key_auth: User authentication
            mcp_auth_header: MCP auth header (deprecated)
            mcp_server_auth_headers: Optional dict of server-specific auth headers {server_alias: auth_value}
            catalog_auth_header: The header the client supplied, keying the caller's catalog slot;
                defaults to ``mcp_auth_header`` as received, before BYOK resolution
            proxy_logging_obj: Optional ProxyLogging object for hook integration
            litellm_logging_obj: Optional request logger the guardrail hooks record
                their evaluations onto, so MCP guardrail activity reaches the
                Guardrails Monitor. See ``pre_call_tool_check``


        Returns:
            CallToolResult from the MCP server
        """
        start_time: Final = datetime.datetime.now()
        mcp_server: Final = await resolve_usable_server(
            self._resolve_mcp_server_for_tool_call(server_name, name), user_api_key_auth, preflight_token=False
        )
        if isinstance(mcp_server, BuiltinToolServer):
            return await self._call_native_tool(
                mcp_server,
                server_name,
                name,
                arguments,
                user_api_key_auth,
                raw_headers=raw_headers,
                client_ip=client_ip,
            )
        effective_guardrail_auth: Final = await MCPRequestHandler.guardrail_auth_for_call(
            guardrail_auth=guardrail_auth,
            user_api_key_auth=user_api_key_auth,
            server=mcp_server,
            tool_name=name,
        )
        client_auth_header: Final = _catalog_auth_header(mcp_auth_header, catalog_auth_header)

        # Resolved before any hook runs so a missing BYOK credential (401) never
        # leaves during-hook side effects (audit logging, rate-limit bookkeeping)
        # recorded against a call that ultimately fails.
        mcp_auth_header = await _resolve_byok_mcp_auth_header(
            mcp_server,
            user_api_key_auth,
            mcp_auth_header,
        )
        listed_caller: Final = listed_tools_caller_for(
            mcp_server, user_api_key_auth, client_auth_header, mcp_server_auth_headers, raw_headers, oauth2_headers
        )

        #########################################################
        # Pre MCP Tool Call Hook
        # Allow validation and modification of tool calls before execution
        # Using standard pre_call_hook
        #########################################################
        hook_result: Final = await self.pre_call_tool_check(
            name=name,
            arguments=arguments,
            server_name=server_name,
            user_api_key_auth=user_api_key_auth,
            proxy_logging_obj=proxy_logging_obj,
            server=mcp_server,
            raw_headers=raw_headers,
            litellm_logging_obj=litellm_logging_obj,
            guardrail_context=guardrail_context,
            tool=None if listed_tool is ... else listed_tool,
            listed_caller=listed_caller if listed_tool is ... else None,
            incoming_bearer_token=incoming_bearer_token,
            guardrail_auth=effective_guardrail_auth,
            mcp_auth_header=mcp_auth_header,
            mcp_server_auth_headers=mcp_server_auth_headers,
            oauth2_headers=oauth2_headers,
            client_ip=client_ip,
        )
        if "arguments" in hook_result:
            arguments = hook_result["arguments"]
        await verify_profile_token(mcp_server, user_api_key_auth)

        # Prepare tasks for during hooks
        call_beside: Final = CallBeside()
        tasks: Final = []
        if proxy_logging_obj:
            during_hook_task: Final = self._create_during_hook_task(
                name=name,
                arguments=arguments,
                server_name_from_prefix=server_name,
                user_api_key_auth=effective_guardrail_auth,
                proxy_logging_obj=proxy_logging_obj,
                start_time=start_time,
                litellm_logging_obj=litellm_logging_obj,
                guardrail_context=guardrail_context,
                server_guardrails=tuple(mcp_server.guardrails or ()),
                call_beside=call_beside,
            )
            tasks.append(during_hook_task)

        from litellm.proxy.mcp_server.upstream import checks_forwarded_token

        scope_response: Final = get_scope_response()
        if scope_response is not None and not (
            (
                mcp_server.is_gateway_managed_oauth2
                and mcp_server.needs_user_oauth_token
                and not mcp_server.spec_path
                and mcp_server.transport in (MCPTransport.http, MCPTransport.sse)
            )
            or checks_forwarded_token(mcp_server)
            or scope_response.awaits_forwarded_token
        ):
            scope_response.allow()

        caller_oauth2_headers: Final = oauth2_headers
        oauth2_headers = await self._resolve_oauth2_headers_for_tool_call(mcp_server, oauth2_headers, user_api_key_auth)

        # For OpenAPI servers, call the tool handler directly instead of via MCP client
        if mcp_server.spec_path:
            verbose_logger.debug("Calling OpenAPI tool %s directly via HTTP handler", name)
            if hook_result.get("extra_headers"):
                verbose_logger.warning(
                    "pre_mcp_call hook returned extra_headers for OpenAPI-backed "
                    "MCP server '%s' — header injection is not supported for "
                    "OpenAPI servers; headers will be ignored. Use SSE/HTTP "
                    "transport to enable hook header injection.",
                    server_name,
                )

            auth_header_value, openapi_forwarded_headers, upstream_credential = resolve_openapi_tool_auth(
                mcp_server=mcp_server,
                mcp_auth_header=mcp_auth_header,
                mcp_server_auth_headers=mcp_server_auth_headers,
                raw_headers=raw_headers,
                user_api_key_auth=user_api_key_auth,
            )
            resolved_auth_headers, forwarded_headers = await self.resolve_openapi_upstream_auth(
                mcp_server=mcp_server,
                oauth2_headers=caller_oauth2_headers,
                raw_headers=raw_headers,
                mcp_auth_header=upstream_credential,
                user_api_key_auth=user_api_key_auth,
                forwarded_headers=openapi_forwarded_headers,
                authorization=auth_header_value,
            )
            if scope_response is not None and not scope_response.awaits_forwarded_token:
                scope_response.allow()

            async def _call_openapi_via_handler():
                from litellm.proxy.mcp_server.openapi_to_mcp_generator import (
                    request_auth_header,
                    request_extra_headers,
                    request_resolved_auth_headers,
                )

                auth_token: Final = request_auth_header.set(auth_header_value)
                extra_token: Final = request_extra_headers.set(forwarded_headers)
                resolved_token: Final = request_resolved_auth_headers.set(resolved_auth_headers)
                try:
                    async with self._limit_outbound_concurrency(mcp_server):
                        return await self._call_openapi_tool_handler(mcp_server, name, arguments, wire_compat)
                finally:
                    request_auth_header.reset(auth_token)
                    request_extra_headers.reset(extra_token)
                    request_resolved_auth_headers.reset(resolved_token)

            tasks.append(call_beside.watch(asyncio.create_task(_call_openapi_via_handler())))
        else:
            return await self._call_regular_mcp_tool(
                mcp_server=mcp_server,
                original_tool_name=name,
                arguments=arguments,
                tasks=tasks,
                mcp_auth_header=mcp_auth_header,
                mcp_server_auth_headers=mcp_server_auth_headers,
                oauth2_headers=oauth2_headers,
                raw_headers=raw_headers,
                client_ip=client_ip,
                proxy_logging_obj=proxy_logging_obj,
                host_progress_callback=host_progress_callback,
                hook_extra_headers=hook_result.get("extra_headers"),
                user_api_key_auth=user_api_key_auth,
                allow_input_required=wire_compat is WireCompat.MODERN,
                input_responses=input_responses,
                request_state=request_state,
                call_beside=call_beside,
            )

        return await self._gather_openapi_tool_tasks(tasks, proxy_logging_obj)

    #########################################################
    # End of Methods that call the upstream MCP servers
    #########################################################

    def initialize_tool_name_to_mcp_server_name_mapping(self):
        """
        On startup, initialize the tool name to MCP server name mapping
        """
        try:
            if asyncio.get_running_loop():
                asyncio.create_task(self._initialize_tool_name_to_mcp_server_name_mapping())
        except RuntimeError as e:  # no running event loop
            verbose_logger.exception(
                "No running event loop - skipping tool name to MCP server name mapping initialization: %s", e
            )

    async def _initialize_tool_name_to_mcp_server_name_mapping(self):
        """
        Call list_tools for each server and update the tool name to MCP server name mapping
        Note: This now handles prefixed tool names
        """
        for server in self.get_registry().values():
            if (
                isinstance(server, (BuiltinLensServer, BuiltinToolServer))
                or self.oauth_discovery_slot(server.server_id) is not None
            ):
                continue
            if server.needs_user_oauth_token or server.upstream_resource_metadata_url is not None:
                # Skip OAuth2 servers that rely on user-provided tokens
                continue
            try:
                tools = await self.get_tools_from_server(server)
            except MCPUpstreamAuthError as e:
                # Pass-through servers expect a user-supplied bearer token;
                # at startup we have none, so an upstream 401 is normal.
                # Swallow it so we keep mapping the remaining servers.
                verbose_logger.debug(
                    "Skipping tool name mapping for server %s due to upstream auth error: %s", server.name, e
                )
                continue
            except Exception as e:
                verbose_logger.warning(
                    "Failed to get tools from server %s during tool name mapping initialization: %s", server.name, e
                )
                continue
            for tool in tools:
                # The tool.name here is already prefixed from _get_tools_from_server
                # Extract original name for mapping
                original_name = strip_known_server_prefix(tool.name, server)
                self.tool_name_to_mcp_server_name_mapping[original_name] = server.name
                self.tool_name_to_mcp_server_name_mapping[tool.name] = server.name

    def _builtin_artifacts_server_for_tool(self, tool_name: str) -> MCPServer | None:
        if tool_name not in ARTIFACT_TOOL_NAMES:
            return None
        builtin_artifacts: Final = self.get_mcp_server_by_id(ARTIFACTS_MCP_ID)
        return builtin_artifacts if isinstance(builtin_artifacts, BuiltinArtifactsServer) else None

    def get_mcp_server_from_tool_name(self, tool_name: str) -> MCPServer | None:
        """
        Get the MCP Server from the tool name (handles both prefixed and non-prefixed names)

        Args:
            tool_name: Tool name (can be prefixed or non-prefixed)

        Returns:
            MCPServer if found, None otherwise
        """
        from litellm.proxy.mcp_server.tool_registry import global_mcp_tool_registry

        registered_tool: Final = global_mcp_tool_registry.get_tool(tool_name)
        if registered_tool is not None:
            if registered_tool.server_id is not None:
                return self.get_mcp_server_by_id(registered_tool.server_id)
            return self.server_owning_tool_name_prefix(tool_name)

        registry_servers: Final = list(self.get_registry().values())
        prefix_to_server: Final = self._known_prefix_to_server()

        # First try with the original tool name
        if tool_name in self.tool_name_to_mcp_server_name_mapping:
            server_name: Final = self.tool_name_to_mcp_server_name_mapping[tool_name]
            normalised_lookup: Final = normalize_server_name(server_name)
            if normalised_lookup in prefix_to_server:
                return prefix_to_server[normalised_lookup]
            for server in registry_servers:
                if normalize_server_name(server.name) == normalised_lookup:
                    return server

        # If not found and tool name is prefixed, extract the prefix and
        # match against any known form.
        matched: Final = match_known_server_prefix(tool_name, prefix_to_server.keys())
        if matched is not None:
            matched_prefix, original_tool_name = matched
            matched_server: Final = prefix_to_server.get(matched_prefix)
            if matched_server is not None and (
                self.server_exposes_tool(matched_server, original_tool_name)
                or is_mcp_stdio_blocked(matched_server.transport)
            ):
                return matched_server

        return self._builtin_artifacts_server_for_tool(tool_name)

    _get_mcp_server_from_tool_name = get_mcp_server_from_tool_name

    async def reload_servers_from_database(self, *, skip_unchanged: bool = False) -> None:
        await self.catalog.reload(skip_unchanged=skip_unchanged)

    def get_mcp_servers_from_ids(self, server_ids: list[str]) -> list[MCPServer]:
        servers: Final = list[MCPServer]()
        registry: Final = self.get_registry()
        for server in registry.values():
            if server.server_id in server_ids:
                servers.append(server)
        return servers

    def _get_general_settings(self) -> _InternalNetworkSettings:
        """Get general_settings, importing lazily to avoid circular imports."""
        try:
            from litellm.proxy.proxy_server import (
                general_settings as proxy_general_settings,
            )

            return proxy_general_settings
        except ImportError:
            # Fallback if proxy_server not available
            return {}

    def is_server_accessible_from_ip(self, server: MCPServer, client_ip: str | None) -> bool:
        """
        Check if a server is accessible from the given client IP.

        - If client_ip is None, no IP filtering is applied (internal callers).
        - If the server has available_on_public_internet=True, it's always accessible.
        - Otherwise, only internal/private IPs can access it.
        """
        if client_ip is None:
            return True
        if server.available_on_public_internet:
            return True
        # Check backwards compat: litellm.public_mcp_servers
        public_ids: Final = set(litellm.public_mcp_servers or [])
        if server.server_id in public_ids:
            return True
        # Non-public server: only accessible from internal IPs
        general_settings: Final = self._get_general_settings()
        internal_networks = IPAddressUtils.parse_internal_networks(general_settings.get("mcp_internal_ip_ranges"))
        return IPAddressUtils.is_internal_ip(client_ip, internal_networks)

    _is_server_accessible_from_ip = is_server_accessible_from_ip

    def get_mcp_server_by_id(self, server_id: str, client_ip: str | None = None) -> MCPServer | None:
        """Get the MCP Server from the server id."""
        registry: Final = self.get_registry()
        for server in registry.values():
            if server.server_id == server_id:
                if not self.is_server_accessible_from_ip(server, client_ip):
                    return None
                return server
        return None

    def is_mcp_server_public(self, server_id: str, *, public_ids: Container[str] | None = None) -> bool:
        server: Final = self.registry.get(server_id) or self.config_mcp_servers.get(server_id)
        published_ids: Final = (litellm.public_mcp_servers or ()) if public_ids is None else public_ids
        return server is not None and server_id in published_ids

    def get_public_mcp_servers(self) -> list[MCPServer]:
        """
        Return the MCP servers published to the AI Hub via /v1/mcp/make_public.

        Mirrors /public/model_hub and /public/agent_hub — gates strictly on the
        litellm.public_mcp_servers whitelist. Returns an empty list when no
        servers have been published. The per-server available_on_public_internet
        flag is unrelated — it governs IP-based access in
        _is_server_accessible_from_ip, not hub visibility.
        """
        public_ids: Final = frozenset(litellm.public_mcp_servers or ())
        return [
            server
            for server in self.get_registry().values()
            if self.is_mcp_server_public(server.server_id, public_ids=public_ids)
        ]

    def expand_permission_list(self, identifiers: list[str]) -> list[str]:
        """
        Expand a permission list of server_ids/names/aliases into concrete
        server_ids against the current region's config + DB registry union.

        Entries that match a server_id pass through unchanged. Entries that
        match an alias/server_name/name are replaced with every matching
        server_id (duplicate names grant access to all matches). Entries
        that resolve to nothing pass through as-is and a debug log is
        emitted so admins can diagnose stale/typo permission entries — the
        downstream access-check denies them when compared against the
        concrete request server_id.
        """
        if not identifiers:
            return []
        registry: Final = self.get_registry()
        expanded: Final[set[str]] = set()
        for identifier in identifiers:
            if identifier in registry:
                expanded.add(identifier)
                continue
            matches: list[str] = [
                server_id
                for server_id, server in registry.items()
                if server.alias == identifier or server.server_name == identifier or server.name == identifier
            ]
            if matches:
                expanded.update(matches)
            else:
                # %r quotes and escapes control chars so an admin-controlled
                # identifier with newlines cannot forge log lines.
                verbose_logger.debug(
                    "MCP permission entry %r does not resolve to any known "
                    "server (config + DB union). Passing through — the "
                    "downstream access check will deny it if it's stale.",
                    identifier,
                )
                expanded.add(identifier)
        return list(expanded)

    def expand_tool_permissions(
        self,
        tool_permissions: dict[str, list[str]] | None,
    ) -> dict[str, list[str]]:
        """
        Rewrite an ``mcp_tool_permissions`` dict keyed by id/name/alias so
        every key is a concrete server_id where possible. Tool lists from
        keys that point at the same server are unioned and deduplicated
        first-seen, matching the "duplicate names grant access to all
        matches" semantics of ``expand_permission_list``; the
        ``MCP_ALL_TOOLS_WILDCARD`` entry is preserved as an ordinary list
        entry for the caller to interpret.

        Required so name-based keys don't silently drop their tool
        restrictions when the lookup uses the resolved server_id. Unresolved
        keys pass through via ``expand_permission_list`` so stale id-keyed
        restrictions still apply when the same string is used for lookup.
        """
        if not tool_permissions:
            return {}
        expanded: Final = tuple(
            chain.from_iterable(
                ((server_id, tuple(tools or ())) for server_id in self.expand_permission_list([key]))
                for key, tools in tool_permissions.items()
            )
        )
        return {
            server_id: list(dict.fromkeys(chain.from_iterable(tools for _, tools in group)))
            for server_id, group in groupby(sorted(expanded, key=lambda pair: pair[0]), key=lambda pair: pair[0])
        }

    def get_mcp_server_by_name(self, server_name: str, client_ip: str | None = None) -> MCPServer | None:
        """
        Get the MCP Server from the server name.

        Uses priority-based matching to avoid collisions:
        1. First pass: exact alias match (highest priority)
        2. Second pass: exact server_name match
        3. Third pass: exact name match (lowest priority)

        Args:
            server_name: The server name to look up.
            client_ip: Optional client IP for access control. When provided,
                       non-public servers are hidden from external IPs.
        """
        registry: Final = self.get_registry()
        # Pass 1: Match by alias (highest priority)
        for server in registry.values():
            if server.alias == server_name:
                if not self.is_server_accessible_from_ip(server, client_ip):
                    return None
                return server
        # Pass 2: Match by server_name
        for server in registry.values():
            if server.server_name == server_name:
                if not self.is_server_accessible_from_ip(server, client_ip):
                    return None
                return server
        # Pass 3: Match by name (lowest priority)
        for server in registry.values():
            if server.name == server_name:
                if not self.is_server_accessible_from_ip(server, client_ip):
                    return None
                return server
        return None

    def get_mcp_server_by_identifier(self, identifier: str, client_ip: str | None = None) -> MCPServer | None:
        server: Final = self.get_mcp_server_by_name(identifier, client_ip)
        if server is not None:
            return server
        return next(
            (
                server
                for server in self.get_filtered_registry(client_ip).values()
                if server_answers_to(server, identifier)
            ),
            None,
        )

    def get_filtered_registry(self, client_ip: str | None = None) -> Mapping[str, MCPServer]:
        """
        Get registry filtered by client IP access control.

        Args:
            client_ip: Optional client IP. When provided, non-public servers
                       are hidden from external IPs. When None, returns all servers.
        """
        registry: Final = self.get_registry()
        if client_ip is None:
            return registry
        return {k: v for k, v in registry.items() if self.is_server_accessible_from_ip(v, client_ip)}

    def _generate_stable_server_id(
        self,
        server_name: str,
        url: str,
        transport: str,
        auth_type: str | None = None,
        alias: str | None = None,
    ) -> str:
        """
        Generate a stable server ID based on server parameters using a hash function.

        This is critical to ensure the server_id is stable across server restarts.
        Some users store MCPs on the config.yaml and permission management is based on server_ids.

        Eg a key might have mcp_servers = ["1234"], if the server_id changes across restarts, the key will no longer have access to the MCP.

        Args:
            server_name: Name of the server
            url: Server URL
            transport: Transport type (sse, http, etc.)
            auth_type: Authentication type (optional)
            alias: Server alias (optional)

        Returns:
            A deterministic server ID string
        """
        # Create a string from all the identifying parameters
        params_string: Final = f"{server_name}|{url}|{transport}|{auth_type or ''}|{alias or ''}"

        # Generate SHA-256 hash
        hash_object: Final = hashlib.sha256(params_string.encode("utf-8"))
        hash_hex: Final = hash_object.hexdigest()

        # Take first 32 characters and format as UUID-like string
        return hash_hex[:32]

    async def health_check_server(self, server_id: str, mcp_auth_header: str | None = None) -> LiteLLM_MCPServerTable:
        """
        Perform a health check on a specific MCP server.

        Args:
            server_id: The ID of the server to health check
            mcp_auth_header: Optional authentication header for the MCP server

        Returns:
            Dict containing health check results
        """
        from datetime import datetime

        server: Final = self.get_mcp_server_by_id(server_id)
        if not server:
            verbose_logger.warning("MCP Server %r not found", server_id)
            return LiteLLM_MCPServerTable(
                server_id=server_id,
                server_name=None,
                transport=MCPTransport.http,  # Default transport for not found servers
                status="unknown",
                health_check_error="Server not found",
                last_health_check=datetime.now(),
            )

        if server.spec_path:
            spec_status, spec_error, spec_checked_at = await self._openapi_health_probes(server.spec_path).check()
            return self.build_mcp_server_table(server).model_copy(
                update=MappingProxyType(
                    {
                        "status": spec_status,
                        "health_check_error": spec_error,
                        "last_health_check": spec_checked_at,
                    }
                )
            )

        status: Literal["healthy", "reachable", "unhealthy", "unknown"] = (
            "healthy" if isinstance(server, BuiltinToolServer) else "unknown"
        )
        health_check_error = None

        needs_caller: Final = isinstance(server, BuiltinLensServer) or server.requires_per_user_auth
        missing_credentials: Final = (
            server.auth_type is not None
            and server.auth_type not in (MCPAuth.none, MCPAuth.aws_sigv4)
            and not server.authentication_token
        )
        if isinstance(server, BuiltinToolServer):
            pass
        elif needs_caller or missing_credentials or self._references_per_user_env_var(server):
            status, health_check_error = await _mcp_server_reachability(server, timeout=MCP_HEALTH_CHECK_TIMEOUT)
        else:
            try:
                resolved_static_headers: Final = await self._resolve_static_headers_with_env_vars(
                    server=server,
                    user_api_key_auth=None,
                    raise_on_missing=False,
                )
                extra_headers: Final = dict(resolved_static_headers) if resolved_static_headers else {}
                client: Final = await self.create_mcp_client(
                    server=server,
                    mcp_auth_header=None,
                    extra_headers=extra_headers,
                    stdio_env=None,
                )

                async def _noop(session: object) -> str:
                    return "ok"

                # Add timeout wrapper to prevent hanging
                await asyncio.wait_for(
                    client.run_with_session(_noop, quiet_on_error=True),
                    timeout=MCP_HEALTH_CHECK_TIMEOUT,
                )
                self._remember_upstream_initialize_instructions(server, client)
                status = "healthy"
            except asyncio.TimeoutError:
                health_check_error = f"Health check timed out after {MCP_HEALTH_CHECK_TIMEOUT} seconds"
                status = "unhealthy"
            except asyncio.CancelledError:
                health_check_error = "Health check was cancelled"
                status = "unknown"
            except Exception as e:
                health_check_error = str(e)
                status = "unhealthy"
                verbose_logger.warning(
                    "MCP health check failed for %s: %s%s",
                    server.name,
                    type(e).__name__,
                    _upstream_failure_suffix(e),
                )

        return LiteLLM_MCPServerTable(
            server_id=server.server_id,
            server_name=server.server_name,
            alias=server.alias,
            description=(server.mcp_info or {}).get("description") or server.description,
            url=server.url,
            transport=server.transport,
            auth_type=server.auth_type,
            created_at=server.created_at,
            updated_at=server.updated_at,
            teams=[],
            mcp_access_groups=server.access_groups or [],
            allowed_tools=server.allowed_tools or [],
            extra_headers=server.extra_headers or [],
            mcp_info=server.mcp_info,
            static_headers=server.static_headers,
            env_vars=self._env_vars_to_models(server.env_vars),
            status=status,
            last_health_check=datetime.now(),
            health_check_error=health_check_error,
            command=getattr(server, "command", None),
            args=getattr(server, "args", None) or [],
            env=getattr(server, "env", None) or {},
            issuer=server.issuer,
            authorization_url=server.configured_authorization_url,
            token_url=server.configured_token_url,
            registration_url=server.configured_registration_url,
            oauth2_flow=server.oauth2_flow,
            dcr_bridge=server.dcr_bridge,
            per_server_oauth_discovery=server.per_server_oauth_discovery,
            oauth_identity_binding=server.oauth_identity_binding,
            forward_client_meta=server.forward_client_meta,
            token_exchange_endpoint=server.token_exchange_endpoint,
            audience=server.audience,
            subject_token_type=server.subject_token_type,
            token_exchange_profile=server.token_exchange_profile,
            allow_all_keys=server.allow_all_keys,
            instructions=server.instructions,
            timeout=server.timeout,
            max_concurrent_requests=server.max_concurrent_requests,
            rpm=server.rpm,
            events=server.events,
        )

    async def get_all_mcp_servers_with_health_and_teams(
        self,
        user_api_key_auth: UserAPIKeyAuth | None = None,
        server_ids: list[str] | None = None,
        *,
        checked_server_ids: frozenset[str] = frozenset(),
    ) -> list[LiteLLM_MCPServerTable]:
        """
        Get all MCP servers that the user has access to, with health status and team information.

        Args:
            user_api_key_auth: User authentication info for access control
            server_ids: Optional list of server IDs to filter. If provided, only these servers
                       will be checked (subject to access control). If None, all accessible servers are checked.

        Returns:
            List of MCP server objects with health and team data
        """

        # Get allowed server IDs
        allowed_server_ids: Final = await self.get_allowed_mcp_servers(user_api_key_auth)

        # Filter by requested server_ids if provided
        if server_ids:
            # Only check servers that are both requested AND accessible
            target_server_ids = [sid for sid in server_ids if sid in allowed_server_ids]
        else:
            # Check all accessible servers
            target_server_ids = allowed_server_ids

        return await self._run_health_checks([sid for sid in target_server_ids if sid not in checked_server_ids])

    async def get_all_allowed_mcp_servers(
        self,
        user_api_key_auth: UserAPIKeyAuth | None = None,
    ) -> list[LiteLLM_MCPServerTable]:
        """
        Get all MCP servers that the user has access to.

        Args:
            user_api_key_auth: User authentication info for access control

        Returns:
            List of MCP server objects without health status
        """
        # Get allowed server IDs
        allowed_server_ids: Final = await self.get_allowed_mcp_servers(user_api_key_auth)

        list_mcp_servers: Final[list[LiteLLM_MCPServerTable]] = []

        for server_id in allowed_server_ids:
            server = self.get_mcp_server_by_id(server_id)
            if not server:
                verbose_logger.warning("MCP Server %r not found in registry", server_id)
                continue

            mcp_server_table = self.build_mcp_server_table(server)
            list_mcp_servers.append(mcp_server_table)

        return list_mcp_servers

    @staticmethod
    def _env_vars_to_models(
        env_vars: _EnvVarList | None,
    ) -> list[MCPEnvVar] | None:
        if env_vars is None:
            return None
        return [MCPEnvVar.model_validate(env_var) for env_var in env_vars]

    def build_mcp_server_table(self, server: MCPServer) -> LiteLLM_MCPServerTable:
        return LiteLLM_MCPServerTable(
            server_id=server.server_id,
            is_config=self.is_config_declared_server(server.server_id) and server.server_id not in self.registry,
            server_name=server.server_name,
            alias=server.alias,
            description=(server.mcp_info or {}).get("description") or server.description,
            url=server.url,
            spec_path=server.spec_path,
            transport=server.transport,
            auth_type=server.auth_type,
            credentials=({"scopes": list(server.configured_scopes)} if server.configured_scopes else None),
            created_at=server.created_at,
            updated_at=server.updated_at,
            teams=[],
            mcp_access_groups=server.access_groups or [],
            allowed_tools=server.allowed_tools or [],
            tool_name_to_display_name=server.tool_name_to_display_name,
            tool_name_to_description=server.tool_name_to_description,
            pinned_tools=server.pinned_tools,
            extra_headers=server.extra_headers or [],
            mcp_info=server.mcp_info,
            static_headers=server.static_headers,
            env_vars=self._env_vars_to_models(server.env_vars),
            status=None,  # No health check performed
            last_health_check=None,  # No health check performed
            health_check_error=None,
            command=getattr(server, "command", None),
            args=getattr(server, "args", None) or [],
            env=getattr(server, "env", None) or {},
            issuer=server.issuer,
            authorization_url=server.configured_authorization_url,
            token_url=server.configured_token_url,
            registration_url=server.configured_registration_url,
            oauth2_flow=server.oauth2_flow,
            token_exchange_endpoint=server.token_exchange_endpoint,
            audience=server.audience,
            subject_token_type=server.subject_token_type,
            token_exchange_profile=server.token_exchange_profile,
            allow_all_keys=server.allow_all_keys,
            available_on_public_internet=server.available_on_public_internet,
            delegate_auth_to_upstream=server.delegate_auth_to_upstream,
            oauth_passthrough=getattr(server, "oauth_passthrough", False),
            dcr_bridge=server.dcr_bridge,
            per_server_oauth_discovery=server.per_server_oauth_discovery,
            oauth_identity_binding=server.oauth_identity_binding,
            forward_client_meta=server.forward_client_meta,
            is_byok=server.is_byok,
            byok_description=server.byok_description,
            byok_api_key_help_url=server.byok_api_key_help_url,
            source_url=server.source_url,
            instructions=server.instructions,
            timeout=server.timeout,
            max_concurrent_requests=server.max_concurrent_requests,
            rpm=server.rpm,
            events=server.events,
        )

    _build_mcp_server_table = build_mcp_server_table

    async def get_all_mcp_servers_unfiltered(self) -> list[LiteLLM_MCPServerTable]:
        """Return all MCP servers from registry without applying access controls."""

        registry: Final = self.get_registry()
        if not registry:
            return []

        servers: Final[list[LiteLLM_MCPServerTable]] = []
        for server in registry.values():
            servers.append(self.build_mcp_server_table(server))
        return servers

    async def get_all_mcp_servers_with_health_unfiltered(
        self, server_ids: list[str] | None = None
    ) -> list[LiteLLM_MCPServerTable]:
        """Return health info for all servers in registry regardless of user access."""

        registry: Final = self.get_registry()
        if not registry:
            return []

        if server_ids:
            target_server_ids = [sid for sid in server_ids if sid in registry]
        else:
            target_server_ids = list(registry.keys())

        if not target_server_ids:
            return []

        return await self._run_health_checks(target_server_ids)

    async def _run_health_checks(self, target_server_ids: list[str]) -> list[LiteLLM_MCPServerTable]:
        if not target_server_ids:
            return []

        unique_server_ids: Final = tuple(dict.fromkeys(target_server_ids))
        batch_size: Final = 10
        batches: Final = [
            await asyncio.gather(
                *(self.health_check_server(server_id) for server_id in unique_server_ids[offset : offset + batch_size])
            )
            for offset in range(0, len(unique_server_ids), batch_size)
        ]
        return [server for batch in batches for server in batch if server is not None]


global_mcp_server_manager: Final[MCPServerManager] = MCPServerManager()
