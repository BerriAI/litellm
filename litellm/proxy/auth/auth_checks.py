# What is this?
## Common auth checks between jwt + key based auth
"""
Got Valid Token from Cache, DB
Run checks for:

1. If user can call model
2. If user is in budget
3. If end_user ('user' passed to /chat/completions, /embeddings endpoint) is in budget
"""

import asyncio
import math
import os
import re
import time
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import chain
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Generic, Literal, NoReturn, Optional, Protocol, TypeAlias

from fastapi import HTTPException, Request, status
from pydantic import BaseModel, TypeAdapter, ValidationError
from typing_extensions import NotRequired, ReadOnly, Required, TypedDict, Unpack

import litellm
from litellm._internal_context import with_service_target
from litellm._logging import verbose_proxy_logger
from litellm.caching.dual_cache import DualCache, LimitedSizeOrderedDict
from litellm.constants import (
    CLI_JWT_EXPIRATION_HOURS,
    CLI_SESSION_KEY_PREFIX,
    CURSOR_CLI_PASS_THROUGH_ROUTE_PREFIX,
    DEFAULT_ACCESS_GROUP_CACHE_TTL,
    DEFAULT_IN_MEMORY_TTL,
    DEFAULT_MAX_RECURSE_DEPTH,
    EMAIL_BUDGET_ALERT_MAX_SPEND_ALERT_PERCENTAGE,
    END_USER_RESTRICTED_REGISTRY_MAX_SIZE,
    INVALID_API_KEY_ERROR_MESSAGE,
    LITELLM_PROXY_MASTER_KEY_ALIAS,
    MODEL_ACCESS_GROUP_REGISTRY_MAX_SIZE,
    REGISTRY_ERROR_NEGATIVE_CACHE_TTL,
    TAG_REGISTRY_MAX_SIZE,
)
from litellm.cost.shared.decisions_pricing import decisions_pricing_fields, decisions_request_price
from litellm.cost.shared.pricing_bridge import rate_card
from litellm.litellm_core_utils.access_windows import filter_reserved_deployments
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.dd_tracing import tracer
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.litellm_core_utils.prompt_templates.file_id_utils import configuration_update_tool_definitions
from litellm.litellm_core_utils.resource_ownership import is_proxy_admin
from litellm.litellm_core_utils.routing_common_utils import team_may_use_deployment
from litellm.litellm_core_utils.safe_json_loads import safe_json_loads
from litellm.litellm_core_utils.tool_fields import DropPolicy
from litellm.llms.base_llm.managed_resources.utils import (
    extract_provider_resource_id_from_unified_id,
    is_base64_encoded_unified_id,
)
from litellm.models.project import LiteLLM_ProjectTable
from litellm.models.team import LiteLLM_TeamRebuiltFromToken
from litellm.proxy._types import (
    MODEL_LIST_ROUTES,
    REQUIRED_CUSTOMER_HEADERS_ADAPTER,
    REQUIRED_CUSTOMER_HEADERS_SETTING,
    UI_TEAM_ID,
    CallInfo,
    ConfigGeneralSettings,
    LiteLLM_AccessGroupTable,
    LiteLLM_BudgetTable,
    LiteLLM_EndUserTable,
    Litellm_EntityType,
    LiteLLM_ManagedVectorStoresTable,
    LiteLLM_ObjectPermissionTable,
    LiteLLM_OrganizationTable,
    LiteLLM_ProjectTableCachedObj,
    LiteLLM_TagTable,
    LiteLLM_TeamMembership,
    LiteLLM_TeamTable,
    LiteLLM_TeamTableCachedObj,
    LiteLLM_UserTable,
    LiteLLMRoutes,
    LitellmUserRoles,
    ModelAccessDeniedProxyException,
    NewTeamRequest,
    ProxyErrorTypes,
    ProxyException,
    RoleBasedPermissions,
    SpecialModelNames,
    UserAPIKeyAuth,
)
from litellm.proxy.agent_endpoints.auth.agent_access_groups import (
    AgentAccessGroupCeiling,
    CeilingResolver,
    resolve_agent_access_group_ceiling,
)
from litellm.proxy.agent_endpoints.auth.agent_caller import (
    agent_caller_auth,
    load_agent_caller_team,
    load_agent_caller_user,
)
from litellm.proxy.agent_endpoints.auth.managed_authorization import managed_agent_policy
from litellm.proxy.auth.budget_throttle import (
    budget_throttle_percentage,
    should_throttle_budget_exceeded,
)
from litellm.proxy.auth.dpop import DPOP_JKT_METADATA_KEY
from litellm.proxy.auth.model_access_denied import (
    customer_model_access_denied_client_message,
    model_access_denied_client_message,
)
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.common_utils.budget_alerts import MAX_BUDGET_ALERT_EMAILS, parse_threshold_emails
from litellm.proxy.common_utils.budget_alerts import parse_budget_alert_recipients as _parse_email_list
from litellm.proxy.common_utils.cache_invalidation_pubsub import (
    broadcast_evictions,
    evict_and_broadcast,
    evict_local,
    evict_shared,
    publish_cache_invalidation,
)
from litellm.proxy.common_utils.cache_pydantic_utils import CacheCodec, CacheData
from litellm.proxy.common_utils.customer_usage import customer_usage_key_fields, customer_usage_requested
from litellm.proxy.common_utils.http_parsing_utils import (  # noqa: F401  # legacy module exports
    _safe_get_request_headers,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    _safe_get_request_query_params,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    get_tags_from_request_body,
    safe_get_request_headers,
    safe_get_request_query_params,
)
from litellm.proxy.common_utils.model_listing_utils import alias_map
from litellm.proxy.common_utils.timezone_utils import get_budget_reset_time
from litellm.proxy.common_utils.user_api_key_cache import (
    AUTH_OBJECTS_TARGET,
    END_USER_RESTRICTED_REGISTRY_OVERFLOW_SENTINEL,
    MODEL_ACCESS_GROUP_REGISTRY_OVERFLOW_SENTINEL,
    NO_TEAM_MEMBERSHIP_SENTINEL,
    TAG_REGISTRY_OVERFLOW_SENTINEL,
    UserApiKeyCache,
    get_management_object_ttl,
)
from litellm.proxy.db.db_lookup_gate import bounded_db_lookup, db_lookup_gate
from litellm.proxy.db.db_span import db_span
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler
from litellm.proxy.db.routing_prisma_wrapper import RoutingPrismaWrapper
from litellm.proxy.guardrails.tool_name_extraction import (
    TOOL_CAPABLE_CALL_TYPES,
    extract_request_tool_names,
)
from litellm.proxy.management.roles.authorize import widened_by_roles
from litellm.proxy.route_llm_request import route_request
from litellm.proxy.spend_tracking.budget_reservation import get_budget_window_start
from litellm.proxy.spend_tracking.carried_budget_state import carry_organization_budget_state
from litellm.proxy.utils import PrismaClient, ProxyLogging, log_db_metrics
from litellm.redis.stores.auth_cache import AuthObject
from litellm.redis.stores.spend_counters import (
    SPEND_COUNTERS_TARGET,
    end_user_counter,
    key_counter,
    key_window_counter,
    model_access_group_counter,
    org_counter,
    project_counter,
    tag_counter,
    team_counter,
    team_member_counter,
    team_window_counter,
    user_counter,
    user_window_counter,
)
from litellm.repositories.access_group_repository import AccessGroupRepository
from litellm.repositories.budget_repository import BudgetRepository, BudgetWithWindows
from litellm.repositories.end_user_repository import EndUserRepository
from litellm.repositories.jwt_key_mapping_repository import JWTKeyMappingRepository
from litellm.repositories.model_access_group_budget_repository import (
    ModelAccessGroupBudgetForAuth,
    ModelAccessGroupBudgetRepository,
)
from litellm.repositories.object_permission_repository import ObjectPermissionRepository
from litellm.repositories.organization_repository import OrganizationRepository
from litellm.repositories.prisma_protocols import DatabaseClient, RowT_co
from litellm.repositories.project_repository import ProjectRepository
from litellm.repositories.strict_cache_refill import strict_cache_refill
from litellm.repositories.table_repositories import (
    ManagedVectorStoresRepository,
)
from litellm.repositories.tag_repository import TagRepository
from litellm.repositories.team_membership_repository import TeamMembershipRepository
from litellm.repositories.team_repository import TeamRepository
from litellm.repositories.user_repository import NewUserDefaults, UserRepository, unstored_default_keys
from litellm.repositories.verification_token_repository import VerificationTokenRepository
from litellm.responses.additional_tools import additional_tools_in_input
from litellm.router import Router
from litellm.router_api import RegistryReader, RouterRegistry
from litellm.rust_bridge._rust import RateCard, RustDatabaseFailure
from litellm.secret_managers.main import str_to_bool
from litellm.types.proxy.agent_identity import AgentStamp
from litellm.types.proxy.auth.auth_checks import UserNotFoundError
from litellm.types.proxy.model_access_group_budget import ModelAccessGroupBudget
from litellm.types.router import DeploymentTypedDict, LiteLLMParamsTypedDict
from litellm.utils import get_utc_datetime
from litellm.vector_stores.vector_store_registry import listed_vector_store_ids, vector_store_ids_in_tool

from .auth_checks_organization import (
    add_team_org_context_to_request_body,
    organization_role_based_access_check,
)
from .auth_utils import (
    get_model_from_request,
    get_request_route,
    get_request_route_template,
    mark_authentication_failure,
    request_dispatched_to_pass_through_endpoint,
    request_fallback_model_names,
)

if TYPE_CHECKING:
    from opentelemetry.trace import Span as _Span

    from litellm.proxy.auth.resolvers.grants import UserModelGrant
    from litellm.proxy.spend_tracking.native_budgets import BudgetDecision
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    Span = _Span
else:
    Span = Any


class _PrismaVectorStoreRow(Protocol):
    def dict(self) -> Mapping[str, object]: ...

    def model_dump(self) -> Mapping[str, object]: ...

    def __iter__(self) -> Iterator[tuple[str, object]]: ...


class _PrismaAuthTable(Protocol[RowT_co]):
    async def find_unique(
        self, *, where: Mapping[str, object], include: Mapping[str, object] | None = None
    ) -> RowT_co | None: ...

    async def find_first(
        self, *, where: Mapping[str, object], include: Mapping[str, object] | None = None
    ) -> RowT_co | None: ...

    async def find_many(
        self,
        *,
        where: Mapping[str, object] | None = None,
        include: Mapping[str, object] | None = None,
        take: int | None = None,
    ) -> Sequence[RowT_co]: ...

    async def update(self, *, where: Mapping[str, object], data: Mapping[str, object]) -> RowT_co | None: ...

    async def create(self, *, data: Mapping[str, object], include: Mapping[str, object] | None = None) -> RowT_co: ...


class _PrismaTableHolder(Protocol[RowT_co]):
    @property
    def table(self) -> _PrismaAuthTable[RowT_co]: ...


class _FindOneKwargs(TypedDict):
    where: ReadOnly[Required[Mapping[str, object]]]
    include: ReadOnly[NotRequired[Mapping[str, object] | None]]


class _FindManyKwargs(TypedDict):
    where: ReadOnly[NotRequired[Mapping[str, object] | None]]
    include: ReadOnly[NotRequired[Mapping[str, object] | None]]
    take: ReadOnly[NotRequired[int | None]]


class _DeadlineBoundedTable(Generic[RowT_co]):
    """Every read on the wrapped table fails with ``DBLookupDeadlineExceeded`` once
    ``PROXY_DB_LOOKUP_DEADLINE_SECONDS`` passes, so a stalled database fails the
    request fast instead of parking it in the pod until it fills its memory."""

    __slots__ = ("_lookup", "_table")

    def __init__(self, table: _PrismaAuthTable[RowT_co], lookup: str) -> None:
        self._table: Final = table
        self._lookup: Final = lookup

    async def find_unique(
        self,
        **kwargs: Unpack[_FindOneKwargs],  # kwargs-ok: typed pass-through that forwards exactly what the caller passed
    ) -> RowT_co | None:
        return await bounded_db_lookup(self._table.find_unique(**kwargs), name=self._lookup)

    async def find_first(
        self,
        **kwargs: Unpack[_FindOneKwargs],  # kwargs-ok: typed pass-through that forwards exactly what the caller passed
    ) -> RowT_co | None:
        return await bounded_db_lookup(self._table.find_first(**kwargs), name=self._lookup)

    async def find_many(
        self,
        **kwargs: Unpack[_FindManyKwargs],  # kwargs-ok: typed pass-through that forwards exactly what the caller passed
    ) -> Sequence[RowT_co]:
        return await bounded_db_lookup(self._table.find_many(**kwargs), name=self._lookup)

    async def update(self, *, where: Mapping[str, object], data: Mapping[str, object]) -> RowT_co | None:
        return await self._table.update(where=where, data=data)

    async def create(self, *, data: Mapping[str, object], include: Mapping[str, object] | None = None) -> RowT_co:
        return await self._table.create(data=data, include=include)


def _vector_store_table(repo: _PrismaTableHolder[_PrismaVectorStoreRow]) -> _PrismaAuthTable[_PrismaVectorStoreRow]:
    return _DeadlineBoundedTable(repo.table, "vector_store")


GrantLayer = Literal["key", "team", "user"]


class _VectorStorePermissionsRow(Protocol):
    @property
    def vector_stores(self) -> Sequence[str] | None: ...


class _MemberModelScope(Protocol):
    @property
    def allowed_models(self) -> Sequence[str] | None: ...


class _TeamMembershipModelScope(Protocol):
    @property
    def litellm_budget_table(self) -> _MemberModelScope | None: ...


def _member_allowed_models(membership: _TeamMembershipModelScope) -> Sequence[str]:
    """The member's own model scope, read through a narrowed view of the membership row."""
    budget_table: Final = membership.litellm_budget_table
    return () if budget_table is None else (budget_table.allowed_models or ())


class _RawCacheRead(Protocol):
    async def async_get_cache(self, *, key: AuthObject, local_only: bool = ...) -> object: ...


def _raw_cache(cache: _RawCacheRead) -> _RawCacheRead:
    return cache


def _typed_request_body(request_body: Mapping[str, object]) -> Mapping[str, object]:
    return request_body


typed_general_settings: Final = _typed_request_body


_TRACE_ID_METADATA_ADAPTER: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])
_REQUEST_HEADERS_ADAPTER: Final[TypeAdapter[Mapping[str, str]]] = TypeAdapter(Mapping[str, str])


def _metadata_mapping_has_trace_id(metadata: Mapping[str, object]) -> bool:
    trace_id: Final[object] = metadata.get("trace_id")
    return isinstance(trace_id, str) and bool(trace_id)


def _metadata_has_trace_id(metadata: object) -> bool:
    if not isinstance(metadata, dict):
        return False
    metadata_dict: Final = _TRACE_ID_METADATA_ADAPTER.validate_python(metadata)
    return _metadata_mapping_has_trace_id(metadata_dict)


def _team_metadata_requires_trace_id(team_object: LiteLLM_TeamTable) -> bool:
    if not isinstance(
        team_object.metadata,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # narrow the untyped field
        dict,
    ):
        return False
    return (
        team_object.metadata.get("require_trace_id")  # pyright: ignore[reportUnknownMemberType]  # narrowed to dict
        is True
    )


def _scope_required_customer_headers(scope: object) -> tuple[str, ...]:
    if not _metadata_is_mapping(scope):
        return ()
    return REQUIRED_CUSTOMER_HEADERS_ADAPTER.validate_python(
        _TRACE_ID_METADATA_ADAPTER.validate_python(scope).get(REQUIRED_CUSTOMER_HEADERS_SETTING) or ()
    )


def _metadata_is_mapping(metadata: object) -> bool:
    return isinstance(metadata, Mapping)


class _MetadataScope(Protocol):
    @property
    def metadata(self) -> object: ...


def _scope_metadata(scope: _MetadataScope | None) -> object:
    return scope.metadata if scope is not None else None


def _required_customer_headers(scopes: tuple[object, object, object]) -> tuple[str, ...]:
    return tuple(chain.from_iterable(map(_scope_required_customer_headers, scopes)))


def _missing_customer_header(headers: Mapping[str, str], required: tuple[str, ...]) -> str | None:
    present: Final = frozenset(name.lower() for name, value in headers.items() if value.strip())
    return next((header for header in required if header.lower() not in present), None)


def _is_pass_through_route(route: str, request: Request | None) -> bool:
    return RouteChecks.check_route_access(
        route=route,
        allowed_routes=LiteLLMRoutes.passthrough_routes_wildcard.value,
    ) or request_dispatched_to_pass_through_endpoint(request)


def _route_requires_customer_headers(route: str, request: Request | None) -> bool:
    return (
        RouteChecks.runs_inference_checks(route) or _is_pass_through_route(route, request)
    ) and not RouteChecks.is_info_route(route)


async def required_customer_header_names(
    authenticated: UserAPIKeyAuth, prisma_client: PrismaClient | None, user_api_key_cache: UserApiKeyCache
) -> tuple[str, ...]:
    """The customer headers the proxy, the caller's team and the caller's key require on an inference request."""
    from litellm.proxy import proxy_server

    team: Final = (
        await get_team_object(
            team_id=authenticated.team_id, prisma_client=prisma_client, user_api_key_cache=user_api_key_cache
        )
        if authenticated.team_id is not None and authenticated.team_id != UI_TEAM_ID
        else None
    )
    return _required_customer_headers(
        (
            getattr(proxy_server, "general_settings", None),
            _scope_metadata(team),
            _scope_metadata(authenticated),
        )
    )


async def missing_required_customer_header(
    request: Request | None,
    route: str,
    authenticated: UserAPIKeyAuth,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
) -> str | None:
    """The first header this route's required-customer-header policy needs that the request lacks, or None."""
    if not _route_requires_customer_headers(route, request):
        return None
    return _missing_customer_header(
        _REQUEST_HEADERS_ADAPTER.validate_python(safe_get_request_headers(request=request)),
        await required_customer_header_names(authenticated, prisma_client, user_api_key_cache),
    )


def _request_has_trace_id(request_body: Mapping[str, object], request: Request, *, headers_only: bool = False) -> bool:
    from litellm.proxy.litellm_pre_call_utils import (
        _trace_id_from_traceparent,  # pyright: ignore[reportPrivateUsage]  # reuse W3C traceparent parser
        get_chain_id_from_headers,
        metadata_variable_name_for_request,
    )

    if get_chain_id_from_headers(dict(request.headers)):
        return True
    if headers_only:
        return False
    litellm_trace_id: Final[object] = request_body.get("litellm_trace_id")
    if isinstance(litellm_trace_id, str) and litellm_trace_id:
        return True
    if "litellm_trace_id" not in request_body:
        traceparent: Final[str | None] = request.headers.get("traceparent")
        if isinstance(traceparent, str) and _trace_id_from_traceparent(traceparent):
            return True
    metadata_variable_name: Final = metadata_variable_name_for_request(get_request_route(request), request_body)
    selected_metadata: Final[object] = request_body.get(metadata_variable_name)
    if isinstance(selected_metadata, dict):
        selected_metadata_dict: Final = _TRACE_ID_METADATA_ADAPTER.validate_python(selected_metadata)
        if "trace_id" in selected_metadata_dict:
            return _metadata_mapping_has_trace_id(selected_metadata_dict)
    other_metadata_variable_name: Final = "litellm_metadata" if metadata_variable_name == "metadata" else "metadata"
    return _metadata_has_trace_id(request_body.get(other_metadata_variable_name))


class _JsonLoadsObj(Protocol):
    def __call__(self, data: str) -> object: ...


def _typed_json_loads(fn: _JsonLoadsObj) -> _JsonLoadsObj:
    return fn


_safe_json_loads_obj: Final = _typed_json_loads(safe_json_loads)


last_db_access_time: Final = LimitedSizeOrderedDict(max_size=1000)
db_cache_expiry: Final = DEFAULT_IN_MEMORY_TTL  # refresh every 5s
email_in_use_checked_at: Final = LimitedSizeOrderedDict(max_size=1000)

_TEAM_MEMBERSHIP_INFLIGHT_MAX: Final = 10000
_team_membership_inflight: Final = LimitedSizeOrderedDict(max_size=_TEAM_MEMBERSHIP_INFLIGHT_MAX)

_TEAMS_SEEN_ON_THE_WRITER_MAX: Final = 10000
_teams_seen_on_the_writer: Final = LimitedSizeOrderedDict(max_size=_TEAMS_SEEN_ON_THE_WRITER_MAX)


class _TeamMembershipCacheMiss:
    __slots__ = ()


_TEAM_MEMBERSHIP_CACHE_MISS: Final = _TeamMembershipCacheMiss()

all_routes: Final = LiteLLMRoutes.openai_routes.value + LiteLLMRoutes.management_routes.value


def _membership_from_shared_load(result: object) -> LiteLLM_TeamMembership | None:
    return result if isinstance(result, LiteLLM_TeamMembership) else None


def _log_budget_lookup_failure(entity: str, error: Exception) -> None:
    """
    Log a warning when budget lookup fails; cache will not be populated.

    Skips logging for expected "user not found" cases (bare Exception from
    get_user_object when user_id_upsert=False). Adds a schema migration hint
    when the error appears schema-related.
    """
    # Skip logging for expected "user not found" - not caching is correct
    if str(error) == "" and type(error).__name__ == "Exception":
        return
    err_str: Final = str(error).lower()
    hint = ""
    if any(x in err_str for x in ("column", "schema", "does not exist", "prisma", "migrate")):
        hint = " Run `prisma db push` or `prisma migrate deploy` to fix schema mismatches."
    verbose_proxy_logger.error(
        "Budget lookup failed for %s; cache will not be populated. Each request will hit the database. Error: %s.%s",
        entity,
        error,
        hint,
    )


def _router_settings_source(llm_router: object) -> object:
    """Return the router settings view or router object holding routing configuration."""
    settings_fn: Final = getattr(llm_router, "settings", None)
    return settings_fn() if callable(settings_fn) else llm_router


def _is_pass_through_all_models_enabled(llm_router: object) -> bool:
    """Return True if the router has pass_through_all_models enabled."""
    try:
        general: Final = getattr(_router_settings_source(llm_router), "router_general_settings", None)
        return getattr(general, "pass_through_all_models", False) is True
    except (AttributeError, TypeError, RuntimeError):
        return False


def _has_default_deployment_configured(llm_router: object) -> bool:
    """Return True if the router has a default_deployment configured."""
    try:
        source: Final = _router_settings_source(llm_router)
        if getattr(source, "default_deployment_raises", None) is True:
            return True
        default_deployment: Final[object] = getattr(source, "default_deployment", None)
        if default_deployment is None:
            return False
        return isinstance(default_deployment, (Mapping, str)) or (
            type(default_deployment).__module__ != "unittest.mock"
        )
    except (AttributeError, TypeError, RuntimeError):
        return False


def _deployment_model_info(deployment: DeploymentTypedDict) -> Mapping[str, object]:
    """Return a typed mapping for a deployment's optional ``model_info`` block."""
    mapping: Final = as_str_mapping(deployment)
    if mapping is None:
        return _NO_MODEL_INFO
    return as_str_mapping(mapping.get("model_info")) or _NO_MODEL_INFO


def _is_registered_deployment_id(registry: RouterRegistry, model_name: str) -> bool:
    """Return True when ``model_name`` matches a registered deployment ``model_info.id``."""
    try:
        has_deployment: Final = registry.has_deployment(model_name)
        if type(has_deployment) is bool:
            return has_deployment
    except (AttributeError, TypeError, RuntimeError, KeyError):
        verbose_proxy_logger.debug("Error checking deployment id %s via has_deployment", model_name)
    try:
        all_deployments: Final = registry.deployments() or ()
        for d in all_deployments:
            if _deployment_model_info(d).get("id") == model_name:
                return True
    except (AttributeError, TypeError, RuntimeError, KeyError):
        return False
    return False


def _can_resolve_backend_model_waiver(model_name: str, llm_router: RegistryReader) -> bool:
    """Return True when ``model_name`` may fall back to backend-name zero-cost resolution."""
    if _is_pass_through_all_models_enabled(llm_router) or _has_default_deployment_configured(llm_router):
        return False
    registry: Final = llm_router.registry()
    if _is_registered_deployment_id(registry, model_name):
        return False
    try:
        team_public_names: Final = registry.names(kind="team_public")
    except (AttributeError, TypeError, RuntimeError, KeyError):
        return True
    return model_name not in team_public_names


def _is_group_explicit_zero_cost(grp_info: object) -> bool:
    """Return True when a model group info has explicit zero input and output token costs."""
    if grp_info is None:
        return False
    input_cost: Final = getattr(grp_info, "input_cost_per_token", None)
    output_cost: Final = getattr(grp_info, "output_cost_per_token", None)
    return (
        isinstance(input_cost, (int, float))
        and isinstance(output_cost, (int, float))
        and input_cost <= 0
        and output_cost <= 0
    )


def _get_router_zero_cost_cache(llm_router: RegistryReader) -> dict[str, bool] | None:
    """
    Return the router's per-instance zero-cost cache, or ``None`` for objects
    that don't expose one (e.g. ``MagicMock`` stand-ins in unit tests).

    The cache lives on the ``Router`` instance so it:
        * is invalidated by ``Router._invalidate_model_group_info_cache`` on
          any model add/remove/upsert (including in-place pricing changes via
          ``/model/update``, which go through ``upsert_deployment``);
        * dies with the router itself — no risk of CPython reusing the
          previous router's ``id()`` and serving its cached entries.
    """
    cache: Final = llm_router.registry().zero_cost()
    return cache if isinstance(cache, dict) else None


def is_model_cost_zero(model: str | Sequence[str] | None, llm_router: RegistryReader | None) -> bool:
    """
    Check if a model has zero cost (no configured pricing).

    Uses the router registry's group info to get pricing information.

    Args:
        model: The model name or list of model names
        llm_router: The LiteLLM router instance

    Returns:
        bool: True if all costs for the model are zero, False otherwise
    """
    if model is None or llm_router is None:
        return False

    # Handle list of models
    model_list: Final = [model] if isinstance(model, str) else model

    zero_cost_cache: Final = _get_router_zero_cost_cache(llm_router)

    for model_name in model_list:
        if zero_cost_cache is not None:
            cached = zero_cost_cache.get(model_name)
            if cached is not None:
                if cached is False:
                    return False
                continue
        try:
            model_group_info = llm_router.registry().group(model_name, include_hidden=True)

            if model_group_info is None:
                if not _can_resolve_backend_model_waiver(model_name, llm_router):
                    verbose_proxy_logger.debug(
                        "Backend model %s is ineligible for zero-cost fallback waiver, retaining budget enforcement",
                        model_name,
                    )
                    if zero_cost_cache is not None:
                        zero_cost_cache[model_name] = False
                    return False

                served_candidates = _deployments_served_for(model_name, llm_router)
                if not served_candidates:
                    verbose_proxy_logger.debug("No model group info found for %s, assuming it has cost", model_name)
                    if zero_cost_cache is not None:
                        zero_cost_cache[model_name] = False
                    return False

                candidate_groups: tuple[str, ...] = tuple(
                    dict.fromkeys(d["model_name"] for d in served_candidates if d["model_name"])
                )
                first_group = candidate_groups[0] if len(candidate_groups) == 1 else None
                if first_group is None:
                    verbose_proxy_logger.debug(
                        "Backend model %s has %s matching groups, rejecting ambiguous zero-cost waiver",
                        model_name,
                        len(candidate_groups),
                    )
                    if zero_cost_cache is not None:
                        zero_cost_cache[model_name] = False
                    return False

                for d in served_candidates:
                    grp_name = d["model_name"]
                    if grp_name:
                        grp_info = llm_router.registry().group(grp_name, include_hidden=True)
                        if not _is_group_explicit_zero_cost(grp_info):
                            if zero_cost_cache is not None:
                                zero_cost_cache[model_name] = False
                            return False

                model_group_info = llm_router.registry().group(first_group, include_hidden=True)

            if model_group_info is None:
                # Model not found or no pricing info available
                # Conservative approach: assume it has cost
                verbose_proxy_logger.debug("No model group info found for %s, assuming it has cost", model_name)
                if zero_cost_cache is not None:
                    zero_cost_cache[model_name] = False
                return False

            # Check costs for this model
            # Only allow bypass if BOTH costs are explicitly set to 0 (not None)
            input_cost = model_group_info.input_cost_per_token
            output_cost = model_group_info.output_cost_per_token

            # If costs are not explicitly configured (None), assume it has cost
            if input_cost is None or output_cost is None:
                verbose_proxy_logger.debug(
                    "Model %s has undefined cost (input: %s, output: %s), assuming it has cost",
                    model_name,
                    input_cost,
                    output_cost,
                )
                if zero_cost_cache is not None:
                    zero_cost_cache[model_name] = False
                return False

            # If either cost is non-zero, return False
            if input_cost > 0 or output_cost > 0:
                verbose_proxy_logger.debug(
                    "Model %s has non-zero cost (input: %s, output: %s)", model_name, input_cost, output_cost
                )
                if zero_cost_cache is not None:
                    zero_cost_cache[model_name] = False
                return False

            # Costs are 0 — verify this is from explicit configuration,
            # not from defaulted sparse auto-registration entries.
            # See: https://github.com/BerriAI/litellm/issues/24770
            safe_name = str(model_name).replace("\n", "").replace("\r", "")
            served_deployments = _deployments_served_for(model_name, llm_router)
            if not _is_cost_explicitly_configured(served_deployments):
                verbose_proxy_logger.debug(
                    "Model %s has zero cost but no explicit cost "
                    "configuration in model_cost entry — treating as unknown "
                    "cost (enforce budget)",
                    safe_name,
                )
                if zero_cost_cache is not None:
                    zero_cost_cache[model_name] = False
                return False

            if _has_explicit_positive_cost(served_deployments):
                verbose_proxy_logger.debug(
                    "Model %s routes to a deployment with an explicit positive per-token price (enforce budget)",
                    safe_name,
                )
                if zero_cost_cache is not None:
                    zero_cost_cache[model_name] = False
                return False

            if _has_ptu_flat_cost(served_deployments):
                verbose_proxy_logger.debug(
                    "Model %s prices reserved PTU capacity as a flat cost, so its zero per-token "
                    "rate is not a free model (enforce budget)",
                    safe_name,
                )
                if zero_cost_cache is not None:
                    zero_cost_cache[model_name] = False
                return False

            verbose_proxy_logger.debug(
                "Model %s has zero cost explicitly configured (input: %s, output: %s)",
                safe_name,
                input_cost,
                output_cost,
            )
            if zero_cost_cache is not None:
                zero_cost_cache[model_name] = True

        except Exception as e:
            # If we can't determine the cost, assume it has cost (conservative approach)
            verbose_proxy_logger.debug("Error checking cost for model %s: %s, assuming it has cost", model_name, e)
            return False

    # All models checked have zero cost
    return True


_is_model_cost_zero: Final = is_model_cost_zero


_NO_MODEL_INFO: Final[Mapping[str, object]] = MappingProxyType({})


def _deployments_served_for(model: str, llm_router: RegistryReader) -> Sequence[DeploymentTypedDict]:
    """
    The deployments a request to ``model`` routes to, for the gates that waive budget checks.

    The router resolves a ``model_group_alias`` name to its target exactly once and serves that
    group, never a real deployment that shares the alias's name. ``Router.get_model_list()`` on the
    routed group reads those deployments unless the group is itself an alias key, where it would
    follow the alias a second hop the router never takes; then the deployments named after the
    group count, or the wildcard route serving the group when none carries its name, the same
    fallback ``get_model_list()`` takes.
    """
    registry: Final = llm_router.registry()
    routed_group: Final = registry.resolve(model)
    if registry.resolve(routed_group) == routed_group:
        deployments: Final = registry.deployments(routed_group)
        if deployments:
            return deployments
    named: Final = registry.deployments(model, source="alias")
    if named:
        return named
    pattern_deployments: Final = tuple(
        DeploymentTypedDict(**deployment)
        for deployment in registry.patterns().get_deployments_by_pattern(model=routed_group)
    )
    if pattern_deployments:
        return pattern_deployments
    if not _can_resolve_backend_model_waiver(model, llm_router):
        return ()
    backend_matches: Final = tuple(
        d
        for d in (registry.deployments() or ())
        if (as_str_mapping(d["litellm_params"]) or _EMPTY_COST_ENTRY).get("model") == model
        and not _deployment_model_info(d).get("team_id")
        and not (as_str_mapping(d) or _EMPTY_COST_ENTRY).get("team_id")
    )
    if backend_matches:
        return backend_matches
    return ()


def _has_ptu_flat_cost(deployments: Sequence[DeploymentTypedDict]) -> bool:
    """Whether any of the deployments bills reserved PTU capacity as a flat cost.

    Such a deployment carries an explicit zero per-token price so the flat cost is not charged
    twice, which otherwise reads here as a free model and waives every budget check for it.
    """
    for deployment in deployments:
        model_info = deployment.get("model_info") or _NO_MODEL_INFO
        if model_info.get("ptu_count") is not None and model_info.get("cost_per_ptu_per_hour") is not None:
            return True
    return False


def _is_cost_explicitly_configured(deployments: Sequence[DeploymentTypedDict]) -> bool:
    """
    Check if any of the deployments has cost fields explicitly set in its
    litellm.model_cost entry or deployment configuration.

    When Router._create_deployment() registers a model not in the global
    cost map, it creates a sparse entry like {"id": "<hash>"} with no cost
    fields. _get_model_info_helper() then defaults missing costs to 0.
    This function detects that scenario by checking the raw model_cost entry.

    It also reaches a deployment that prices itself through its ``model_info`` block, whose entry
    lands in the cost map under the deployment id.
    """
    for deployment in deployments:
        model_info = _deployment_model_info(deployment)
        if "input_cost_per_token" in model_info or "output_cost_per_token" in model_info:
            return True
        litellm_params = as_str_mapping(deployment["litellm_params"]) or _EMPTY_COST_ENTRY
        if "input_cost_per_token" in litellm_params or "output_cost_per_token" in litellm_params:
            return True
        card = _deployment_rate_card(deployment)
        if card is not None and card.token_rate_key:
            return True
    return False


def _deployment_rate_card(deployment: DeploymentTypedDict) -> RateCard | None:
    """The rate card of the cost map row a deployment registered under its id."""
    model_id: Final = (deployment.get("model_info") or _EMPTY_COST_ENTRY).get("id")
    return rate_card(model_id) if isinstance(model_id, str) else None


def _prices_tokens_above_zero(card: RateCard | None) -> bool:
    return card is not None and any(
        rate is not None and rate > 0 for rate in (card.input_cost_per_token, card.output_cost_per_token)
    )


def _has_explicit_positive_cost(deployments: Sequence[DeploymentTypedDict]) -> bool:
    """Whether any of the deployments carries an explicit positive per-token or per-query price.

    The group's price is read from the deployments named after the routed group and from
    that group's own alias target, while an alias chain is served from the deployments named
    after its routed group or from a wildcard route; a priced route among those serves the
    request at its own rate whatever the group's price reads.
    """
    for deployment in deployments:
        model_id = (deployment.get("model_info") or _EMPTY_COST_ENTRY).get("id")
        if model_id is None:
            continue
        raw_entry = as_str_mapping(litellm.model_cost.get(model_id)) or _EMPTY_COST_ENTRY
        if _prices_tokens_above_zero(_deployment_rate_card(deployment)) or _is_positive_cost(
            _deployment_query_price(deployment["litellm_params"], raw_entry)
        ):
            return True
    return False


def _deployment_query_price(litellm_params: Mapping[str, object], cost_entry: Mapping[str, object]) -> float | None:
    provider: Final = litellm_params.get("custom_llm_provider") or str(litellm_params.get("model")).partition("/")[0]
    return decisions_request_price({**cost_entry, "litellm_provider": provider}, decisions_pricing_fields(cost_entry))


_EMPTY_COST_ENTRY: Final[Mapping[str, object]] = MappingProxyType({})


def _is_positive_cost(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


def _entry_has_priced_metric(entry: Mapping[str, object]) -> bool:
    if entry.get("tiered_pricing") is not None:
        return True
    for key, value in entry.items():
        if "cost_per" not in key:
            continue
        if _is_positive_cost(value):
            return True
        if isinstance(value, dict) and any(_is_positive_cost(nested) for nested in value.values()):
            return True
    return False


def _entry_declares_price(entry: Mapping[str, object]) -> bool:
    return any("cost_per" in key or key == "tiered_pricing" for key in entry)


def _model_group_has_pricing(model: str, llm_router: "Router") -> bool:
    """
    A model group counts as priced when a deployment overrides any *cost_per* field or
    tiered_pricing in its litellm_params, even at zero, or when its resolved model info carries
    tiered_pricing or a positive price on any billed metric (tokens, characters, seconds, pages,
    images, queries, ...), so models billed by a non-token metric are not treated as unpriced.
    """
    registry: Final = llm_router.registry()
    for deployment in registry.deployments(model) or ():
        litellm_params = deployment.get("litellm_params") or _EMPTY_COST_ENTRY
        if _entry_declares_price(litellm_params):
            return True

        model_id = (deployment.get("model_info") or _EMPTY_COST_ENTRY).get("id")
        if model_id is None:
            continue

        model_info = registry.deployment_model_info(model_id, litellm_params.get("model") or "")
        if model_info is not None and _entry_has_priced_metric(model_info):
            return True

    return False


def _serves_a_wildcard(litellm_params: LiteLLMParamsTypedDict) -> bool:
    return "model" in litellm_params and "*" in litellm_params["model"]


def _is_open_wildcard_group(model: str, llm_router: "Router") -> bool:
    deployments: Final = llm_router.registry().deployments(model) or ()
    return (
        "*" in model
        and len(deployments) > 0
        and all(_serves_a_wildcard(deployment["litellm_params"]) for deployment in deployments)
    )


def _is_watsonx_open_wildcard_pick(route: str, model: str | Sequence[str] | None, llm_router: Router | None) -> bool:
    return (
        route.startswith("/watsonx/")
        and isinstance(model, str)
        and llm_router is not None
        and _is_open_wildcard_group(model, llm_router)
    )


def model_has_no_cost_mapping(model: str | None, llm_router: Router | None) -> bool:
    if not model or llm_router is None:
        return False

    if llm_router.registry().group(model, field="cached_info") is None:
        return False

    if _model_group_has_pricing(model=model, llm_router=llm_router):
        return False

    return not _is_cost_explicitly_configured(llm_router.registry().deployments(model) or ())


def _unpriced_models_in_request(model: str | list[str] | None, llm_router: Router | None) -> tuple[str, ...]:
    candidates: Final = (model,) if isinstance(model, str) else tuple(model or ())
    return tuple(
        candidate for candidate in candidates if model_has_no_cost_mapping(model=candidate, llm_router=llm_router)
    )


def _unpriced_models_block_message(models: tuple[str, ...]) -> str:
    names: Final = ", ".join(f"'{model}'" for model in models)
    subject: Final = f"Model {names} has" if len(models) == 1 else f"Models {names} have"
    return (
        f"{subject} no pricing in the cost map, so litellm cannot price the request. "
        "Requests for unpriced models are blocked because 'block_requests_for_models_without_pricing' "
        "is enabled. Add pricing (input_cost_per_token/output_cost_per_token) to allow the request."
    )


async def _run_project_checks(
    project_object: LiteLLM_ProjectTableCachedObj | None,
    _model: str | list[str] | None,
    llm_router: Router | None,
    skip_budget_checks: bool,
    valid_token: UserAPIKeyAuth | None,
    proxy_logging_obj: ProxyLogging,
) -> None:
    """
    Run all project-level checks: blocked, model access, budget, soft budget.
    Extracted from common_checks() to keep statement count manageable.
    """
    if project_object is None:
        return

    # 1.1. If project is blocked
    if project_object.blocked is True:
        raise Exception(
            f"Project={project_object.project_id} is blocked. Update via `/project/update` if you're an admin."
        )

    # 2.2 If project can call model
    if _model and len(project_object.models) > 0:
        can_project_access_model(
            model=_model,
            project_object=project_object,
            llm_router=llm_router,
            key_model_aliases=key_model_aliases_for_auth_check(valid_token),
        )

    if not skip_budget_checks:
        # 3.0.2. If project is in budget
        await _project_max_budget_check(
            project_object=project_object,
            valid_token=valid_token,
            proxy_logging_obj=proxy_logging_obj,
        )

        # 3.0.3. If project is over soft budget (alert only, doesn't block)
        await _project_soft_budget_check(
            project_object=project_object,
            valid_token=valid_token,
            proxy_logging_obj=proxy_logging_obj,
        )


def _enforce_user_param_check(
    general_settings: Mapping[str, object], request: Request, request_body: Mapping[str, object], route: str
) -> None:
    if not general_settings.get("enforce_user_param", False):
        return

    http_method: Final = request.method if hasattr(request, "method") else None
    is_post_method: Final = http_method and http_method.upper() == "POST"
    is_openai_route: Final = RouteChecks.runs_inference_checks(route=route)
    is_mcp_route: Final = route in LiteLLMRoutes.mcp_routes.value or RouteChecks.check_route_access(
        route=route, allowed_routes=LiteLLMRoutes.mcp_routes.value
    )

    if is_post_method and is_openai_route and not is_mcp_route and "user" not in request_body:
        raise Exception(f"'user' param not passed in. 'enforce_user_param'={general_settings['enforce_user_param']}")


def _reject_clientside_metadata_tags_check(
    general_settings: Mapping[str, object],
    request_body: Mapping[str, object],
    route: str,
    request: Request | None = None,
) -> None:
    if not general_settings.get("reject_clientside_metadata_tags", False):
        return

    original_client_tags: Final = (
        getattr(request.state, "litellm_baggage_client_metadata_tags", None) if request is not None else None
    )
    has_client_tags: Final = (
        original_client_tags
        if isinstance(original_client_tags, bool)
        else (
            "metadata" in request_body
            and isinstance(request_body["metadata"], dict)
            and "tags" in request_body["metadata"]
        )
    )
    if RouteChecks.runs_inference_checks(route=route) and has_client_tags:
        raise ProxyException(
            message=f"Client-side 'metadata.tags' not allowed in request. 'reject_clientside_metadata_tags'={general_settings['reject_clientside_metadata_tags']}. Tags can only be set via key or team metadata, or by configured request_tag_mappings.",
            type=ProxyErrorTypes.bad_request_error,
            param="metadata.tags",
            code=status.HTTP_400_BAD_REQUEST,
        )


def _global_proxy_budget_check(global_proxy_spend: float | None, skip_budget_checks: bool, route: str) -> None:
    if (
        litellm.max_budget > 0
        and not skip_budget_checks
        and global_proxy_spend is not None
        and RouteChecks.runs_inference_checks(route=route)
        and route not in MODEL_LIST_ROUTES
    ):
        native: Final = _native_budget_decision(
            {"check": "proxy", "spend": global_proxy_spend, "max_budget": litellm.max_budget}
        )
        if native.refused:
            raise native.error()


_GUARDRAIL_MODIFICATION_KEYS: Final[tuple[str, ...]] = (
    "guardrails",
    "disable_global_guardrails",
    "disable_global_guardrail",
    "opted_out_global_guardrails",
)


def requests_guardrail_modification(request_body: Mapping[str, object]) -> bool:
    """Whether a request body sets the plural ``guardrails`` list or a per-request toggle that influences whether
    default-on guardrails run (``disable_global_guardrails``, ``disable_global_guardrail`` singular, and
    ``opted_out_global_guardrails``), at the top level or in either metadata key"""
    return (
        _requests_guardrail_modification_in(request_body.get("metadata"))
        or _requests_guardrail_modification_in(request_body.get("litellm_metadata"))
        or _requests_guardrail_modification_in(request_body)
    )


def _requests_guardrail_modification_in(container: object) -> bool:
    coerced: Final = _guardrail_container_as_dict(container)
    if coerced is None:
        return False
    return any(key in coerced for key in _GUARDRAIL_MODIFICATION_KEYS)


def _guardrail_container_as_dict(container: object) -> Mapping[str, object] | None:
    """Accept dict or JSON-string (from multipart/form-data or extra_body).

    Without this, an attacker can smuggle guardrail keys past the check by
    sending ``{"metadata": "{\\"disable_global_guardrails\\": true}"}`` —
    ``isinstance(dict)`` on the string returns False, the check returns
    no-modification, and ``add_litellm_data_to_request`` parses the string
    to a dict downstream.
    """
    if isinstance(container, Mapping):
        return container
    if isinstance(container, str):
        parsed: Final = _safe_json_loads_obj(container)
        return parsed if isinstance(parsed, dict) else None
    return None


def guardrail_modification_check(request_body: Mapping[str, object], team_object: LiteLLM_TeamTable | None) -> None:
    """
    Reject user-supplied metadata flags that would modify guardrail behavior
    unless the team has explicit permission.

    User-supplied values for the bypass toggles are also silently ignored by
    ``_get_admin_metadata`` at read time; this check adds defense in depth by
    failing loudly at the auth layer so operators see an explicit 403 instead
    of a confusing silent-ignore.
    """
    if requests_guardrail_modification(request_body):
        require_guardrail_modification_permission(team_object)


def require_guardrail_modification_permission(team_object: LiteLLM_TeamTable | None) -> None:
    from litellm.proxy.guardrails.guardrail_helpers import can_modify_guardrails

    if not can_modify_guardrails(team_object):
        raise HTTPException(
            status_code=403,
            detail={"error": "Your team does not have permission to modify guardrails."},
        )


async def check_tools_allowlist(
    request_body: dict[str, object],
    valid_token: UserAPIKeyAuth | None,
    team_object: LiteLLM_TeamTable | None,
    route: str,
) -> None:
    """
    Enforce key/team tool allowlist (metadata.allowed_tools). No DB in hot path —
    effective allowlist is read from valid_token.metadata and valid_token.team_metadata.
    Raises ProxyException with tool_access_denied if a tool is not allowed.
    """
    from litellm.litellm_core_utils.api_route_to_call_types import (
        get_call_types_for_route,
    )

    if valid_token is None:
        return
    call_types: Final = get_call_types_for_route(route)
    if not call_types or not any(ct.value in TOOL_CAPABLE_CALL_TYPES for ct in call_types):
        return
    key_meta: Final = (valid_token.metadata or {}) if isinstance(valid_token.metadata, dict) else {}
    team_meta: Final = (valid_token.team_metadata or {}) if isinstance(valid_token.team_metadata, dict) else {}
    key_allowed: Final = key_meta.get("allowed_tools")
    team_allowed: Final = team_meta.get("allowed_tools")
    effective: Final = key_allowed if (isinstance(key_allowed, list) and len(key_allowed) > 0) else team_allowed
    if not isinstance(effective, list) or len(effective) == 0:
        return
    tool_names: Final = extract_request_tool_names(route, request_body)
    if not tool_names:
        return
    allowed_set: Final = {str(t) for t in effective}
    disallowed: Final = [n for n in tool_names if n not in allowed_set]
    if disallowed:
        raise ProxyException(
            message=f"Tool(s) {disallowed} are not in the allowed tools list for this key/team.",
            type=ProxyErrorTypes.tool_access_denied,
            param="tools",
            code=status.HTTP_403_FORBIDDEN,
        )


# Read-only discovery routes that incur no spend. Kept narrower than info_routes so an exhausted
# budget cannot reach side-effectful routes like /health/services (Slack/email/webhook). See #27923.
MODEL_DISCOVERY_ROUTES: Final = frozenset(
    {
        *MODEL_LIST_ROUTES,
        "/model/info",
        "/v1/model/info",
        "/v2/model/info",
        "/model_group/info",
        "/utils/model_info",
    }
)

BUDGET_ENFORCED_SIDE_EFFECT_ROUTES: Final = frozenset(
    {
        "/health",
        "/health/services",
        "/health/test_connection",
        "/auto_router/test_routing",
    }
)

VIDEO_RETRIEVAL_ROUTES: Final = frozenset(
    {
        "/videos/{video_id}",
        "/v1/videos/{video_id}",
        "/videos/{video_id}/content",
        "/v1/videos/{video_id}/content",
    }
)

MCP_DISCOVERY_ROUTES: Final = frozenset({"/mcp-rest/tools/list", "/v1/mcp/tools"})

MCP_ZERO_SPEND_JSONRPC_METHODS: Final = frozenset({"initialize", "notifications/initialized", "ping", "tools/list"})

MCP_ADMISSION_SCOPE_KEY: Final = "mcp_servers"
_SCOPE_NAMES: Final = TypeAdapter(tuple[str, ...])
MCP_TOOL_CALL_ROUTES: Final = frozenset({"/mcp/tools/call", "/mcp-rest/tools/call"})


def is_mcp_discovery_request(route: str, request_body: Mapping[str, object]) -> bool:
    if route in MCP_DISCOVERY_ROUTES:
        return True
    if route in MCP_TOOL_CALL_ROUTES or not (route == "/mcp" or route.startswith("/mcp/")):
        return False
    method: Final = request_body.get("method")
    return isinstance(method, str) and method in MCP_ZERO_SPEND_JSONRPC_METHODS


def _is_mcp_tool_call(route: str, request_body: Mapping[str, object]) -> bool:
    if route in MCP_TOOL_CALL_ROUTES:
        return True
    return (route == "/mcp" or route.startswith("/mcp/")) and request_body.get("method") == "tools/call"


def _mcp_tool_call_name(route: str, request_body: Mapping[str, object]) -> str | None:
    from litellm.proxy.mcp_server.utils import string_field

    if route in MCP_TOOL_CALL_ROUTES:
        name: Final = request_body.get("name")
        return name if isinstance(name, str) else None
    return string_field(request_body.get("params"), "name")


def _server_free_price_for(tool_name: str, server: "MCPServer") -> bool:
    """A server with display names can run a different tool than the one named, so it is never taken as free."""
    from litellm.cost.tools.mcp import (
        mcp_tool_cost_per_query,
    )
    from litellm.proxy.mcp_server.utils import (  # noqa: PLC0415  # the MCP package imports the auth stack
        strip_known_server_prefix,
    )

    if server.tool_name_to_display_name:
        return False
    return (
        mcp_tool_cost_per_query(
            cost_info=(server.mcp_info or {}).get("mcp_server_cost_info"),
            tool_name=strip_known_server_prefix(tool_name, server),
        )
        <= 0
    )


def _is_shown_as_a_display_name(tool_name: str, server: "MCPServer") -> bool:
    return tool_name in (server.tool_name_to_display_name or {}).values()


def _is_reserved_mcp_tool_name(tool_name: str) -> bool:
    from litellm.proxy.mcp_server.tool_search import (  # noqa: PLC0415  # the MCP package imports the auth stack
        MCP_PROXY_TOOL_NAMES,
        VIRTUAL_TOOL_NAMES,
    )

    return tool_name in VIRTUAL_TOOL_NAMES or tool_name in MCP_PROXY_TOOL_NAMES


def _mcp_scope_names(request_body: Mapping[str, object]) -> tuple[str, ...]:
    """The path or header scope of a streamable HTTP call, which can run a prefixed name on another server."""
    try:
        return _SCOPE_NAMES.validate_python(request_body.get(MCP_ADMISSION_SCOPE_KEY) or ())
    except ValueError:
        return ("",)


def is_zero_cost_mcp_tool_call(route: str, request_body: Mapping[str, object]) -> bool:
    """A tool call is free when no MCP server charges, or when every server that could run it is free for it.

    Only a name with a known server prefix, or a REST ``server_id``, says which server runs it. Display names can
    send a name to another tool, so a call stays budget checked when a server that could run it has any, or when
    any server shows a tool under the name."""
    if not _is_mcp_tool_call(route=route, request_body=request_body):
        return False
    from litellm.cost.tools.mcp import (
        mcp_server_charges_for_tool_calls,
    )
    from litellm.proxy.mcp_server.mcp_server_manager import (  # noqa: PLC0415  # the MCP package imports the auth stack
        global_mcp_server_manager,
    )

    servers: Final = tuple(global_mcp_server_manager.get_registry().values())
    if not any(
        mcp_server_charges_for_tool_calls((server.mcp_info or {}).get("mcp_server_cost_info")) for server in servers
    ):
        return True
    tool_name: Final = _mcp_tool_call_name(route=route, request_body=request_body)
    if tool_name is None:
        return False
    requested_server_id: Final = request_body.get("server_id") if route in MCP_TOOL_CALL_ROUTES else None
    named_servers: Final = tuple(
        server
        for server in (
            global_mcp_server_manager.server_owning_tool_name_prefix(tool_name),
            (
                global_mcp_server_manager.get_mcp_server_by_id(requested_server_id)
                or global_mcp_server_manager.get_mcp_server_by_identifier(requested_server_id)
            )
            if isinstance(requested_server_id, str)
            else None,
        )
        if server is not None
    )
    servers_in_scope: Final = tuple(
        global_mcp_server_manager.get_mcp_server_by_identifier(name) for name in _mcp_scope_names(request_body)
    )
    servers_that_could_run_it: Final = tuple(
        server for server in (*named_servers, *servers_in_scope) if server is not None
    )
    if _is_reserved_mcp_tool_name(tool_name) or not named_servers or None in servers_in_scope:
        return False
    if any(_is_shown_as_a_display_name(tool_name, server) for server in servers):
        return False
    return all(_server_free_price_for(tool_name, server) for server in servers_that_could_run_it)


def is_video_retrieval_request(route: str, http_method: str | None) -> bool:
    return http_method == "GET" and RouteChecks.check_route_access(route=route, allowed_routes=VIDEO_RETRIEVAL_ROUTES)


class ModelMaxBudgetHolder(Protocol):
    @property
    def model_max_budget(self) -> Mapping[str, object] | None: ...


def model_max_budget_of(holder: ModelMaxBudgetHolder) -> Mapping[str, object] | None:
    return holder.model_max_budget


def route_skips_budget_checks(route: str) -> bool:
    if route in BUDGET_ENFORCED_SIDE_EFFECT_ROUTES:
        return False
    if route in MODEL_DISCOVERY_ROUTES:
        return True
    if RouteChecks.runs_inference_checks(route=route):
        return False
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (  # noqa: PLC0415  # pass-through endpoints import the auth stack
        InitPassThroughEndpointHelpers,
    )

    return not InitPassThroughEndpointHelpers.is_registered_pass_through_route(route=route)


def request_skips_budget_checks(
    route: str,
    model: str | Sequence[str] | None,
    llm_router: Router | None,
    *,
    request_body: Mapping[str, object] | None = None,
    http_method: str | None = None,
) -> bool:
    if route_skips_budget_checks(route=route) or is_video_retrieval_request(route=route, http_method=http_method):
        return True
    if request_body is not None and (
        is_mcp_discovery_request(route=route, request_body=request_body)
        or is_zero_cost_mcp_tool_call(route=route, request_body=request_body)
    ):
        return True
    return is_model_cost_zero(model=model, llm_router=llm_router)


_OPAQUE_CONTROL_ITEMS: Final = TypeAdapter(tuple[object, ...])


def _opaque_control_items(value: object) -> Iterable[object]:
    return _OPAQUE_CONTROL_ITEMS.validate_python(value) if isinstance(value, (list, tuple)) else ()


def check_opaque_inference_controls(value: object, *, depth: int = 0) -> None:
    if depth >= DEFAULT_MAX_RECURSE_DEPTH:
        raise HTTPException(status_code=403, detail="Opaque inference cannot verify control nesting beyond the limit")
    fields: Final = as_str_mapping(value)
    if fields is None:
        for item in _opaque_control_items(value):
            check_opaque_inference_controls(item, depth=depth + 1)
        return
    for name, control in fields.items():
        if control in (None, {}, [], ()):
            continue
        if name in {"models", "team_models", "allowed_models"} and "*" not in (_opaque_control_items(control)):
            raise HTTPException(status_code=403, detail="Opaque inference cannot enforce model restrictions")
        if name.endswith(("tpm_limit", "tpd_limit", "max_budget", "model_rpm_limit")) or name in {
            "tpm_limit_per_model",
            "rpm_limit_per_model",
            "allowed_model_region",
            "allowed_tools",
            "guardrails",
            "policies",
        }:
            raise HTTPException(status_code=403, detail=f"Opaque inference cannot enforce {name}")
        check_opaque_inference_controls(control, depth=depth + 1)


async def _check_opaque_team_member_budget(
    valid_token: UserAPIKeyAuth,
    team_object: LiteLLM_TeamTable | None,
    membership: LiteLLM_TeamMembership | None,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
) -> None:
    check_opaque_inference_controls({"model_max_budget": valid_token.team_member_model_max_budget})
    if team_object is None or valid_token.user_id is None:
        return
    metadata: Final = _KEY_METADATA_ADAPTER.validate_python(team_object.model_dump().get("metadata"))
    budget_id: Final = metadata.get("team_member_budget_id") if metadata is not None else None
    if not isinstance(budget_id, str):
        return
    try:
        default_budget: Final = await get_team_member_default_budget(
            budget_id=budget_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            raise_on_lookup_error=True,
        )
    except Exception as exc:
        raise HTTPException(status_code=403, detail="Opaque inference cannot verify default member policies") from exc
    if default_budget is None:
        raise HTTPException(status_code=403, detail="Opaque inference cannot verify default member policies")
    effective_budget: Final = resolve_effective_team_member_budget(
        member_budget=membership.litellm_budget_table if membership is not None else None,
        team_default_budget=default_budget,
        now=get_utc_datetime(),
    )
    check_opaque_inference_controls(default_budget.model_copy(update={"max_budget": effective_budget}).model_dump())


async def team_and_key_allow_model(
    model: str,
    team_object: LiteLLM_TeamTable | None,
    valid_token: UserAPIKeyAuth,
    llm_router: Router | None,
    request: Request,
) -> bool:
    """Whether the key's team, when it has one, and the key itself are both allowed `model`."""
    return (
        team_object is None or await _team_allows_model(model, team_object, valid_token, llm_router)
    ) and await _key_allows_model(model, valid_token, llm_router, request)


async def _team_allows_model(
    model: str, team_object: LiteLLM_TeamTable, valid_token: UserAPIKeyAuth, llm_router: Router | None
) -> bool:
    key_model_aliases: Final = key_model_aliases_for_auth_check(valid_token)
    try:
        await can_team_access_model(
            model=model,
            team_object=team_object,
            llm_router=llm_router,
            team_model_aliases=valid_token.team_model_aliases,
            key_model_aliases=key_model_aliases,
        )
    except ProxyException as team_denial:
        return team_denial.type == ProxyErrorTypes.team_model_access_denied and await key_access_group_grants_model(
            model=model,
            valid_token=valid_token,
            team_object=team_object,
            llm_router=llm_router,
            key_model_aliases=key_model_aliases,
        )
    return True


async def _key_allows_model(
    model: str, valid_token: UserAPIKeyAuth, llm_router: Router | None, request: Request
) -> bool:
    if _key_inherits_team_models(valid_token):
        return True
    try:
        await can_key_call_model(
            model=model, llm_model_list=None, valid_token=valid_token, llm_router=llm_router, request=request
        )
    except ProxyException:
        return False
    return True


async def common_checks(
    request_body: dict[str, object],
    team_object: LiteLLM_TeamTable | None,
    user_object: LiteLLM_UserTable | None,
    end_user_object: LiteLLM_EndUserTable | None,
    global_proxy_spend: float | None,
    general_settings: Mapping[str, object],
    route: str,
    llm_router: Router | None,
    proxy_logging_obj: ProxyLogging,
    valid_token: UserAPIKeyAuth | None,
    request: Request,
    skip_budget_checks: bool | None = None,
    project_object: LiteLLM_ProjectTableCachedObj | None = None,
) -> bool:
    """
    Common checks across jwt + key-based auth.

    1. If team is blocked
    1.1. If project is blocked
    2. If team can call model
    2.2 If project can call model
    2.3 Which model access groups authorized this request
    3. If team is in budget
    3.0.2. If project is in budget
    3.0.3. If project is over soft budget (alert only)
    4. If user passed in (JWT or key.user_id) - is in budget
    5. If end_user (either via JWT or 'user' passed to /chat/completions, /embeddings endpoint) is in budget
    6. [OPTIONAL] If 'enforce_end_user' enabled - did developer pass in 'user' param for openai endpoints
    7. [OPTIONAL] If 'litellm.max_budget' is set (>0), is proxy under budget
    8. [OPTIONAL] If guardrails modified - is request allowed to change this
    9. Check if request body is safe
    10. [OPTIONAL] Organization checks - is user_object.organization_id is set, run these checks
    11. [OPTIONAL] Vector store checks - is the object allowed to access the vector store
    """
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup, metadata_variable_name_for_request
    from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

    _model: Final[str | list[str] | None] = get_model_from_request(
        request_data=request_body,
        route=route,
        request_headers=safe_get_request_headers(request=request),
        request_query_params=safe_get_request_query_params(request=request),
        llm_router=llm_router,
        request=request,
        team_id=valid_token.team_id if valid_token is not None else None,
    )

    skip_all_budget_checks: Final = (
        skip_budget_checks
        if skip_budget_checks is not None
        else request_skips_budget_checks(
            route=route,
            model=_model,
            llm_router=llm_router,
            request_body=_typed_request_body(request_body),
            http_method=RouteChecks.get_request_method(request),
        )
    )

    opaque_cursor: Final = route.startswith(f"{CURSOR_CLI_PASS_THROUGH_ROUTE_PREFIX}/")
    membership_user_id: Final = (
        valid_token.user_id
        if valid_token is not None and (bool(_model) or not skip_all_budget_checks or opaque_cursor)
        else None
    )
    team_membership_loaded: Final = team_object is not None and membership_user_id is not None
    loaded_team_membership: Final = (
        await get_team_membership(
            user_id=membership_user_id,
            team_id=team_object.team_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )
        if team_object is not None and membership_user_id is not None
        else None
    )

    if opaque_cursor and valid_token is not None:
        if customer_usage_requested({}, customer_usage_key_fields(valid_token)):
            raise HTTPException(status_code=403, detail="Opaque inference cannot enforce customer-bound key policies")
        for customer_models in valid_token.customer_model_scopes:
            check_opaque_inference_controls({"allowed_models": customer_models})
        if valid_token.agent_id is not None:
            raise HTTPException(
                status_code=403, detail="Opaque inference does not support keys bound to LiteLLM agents"
            )
        if personal_key_team_model_access_applies(valid_token):
            raise HTTPException(status_code=403, detail="Opaque inference cannot enforce inherited personal-key models")
        if valid_token.user_id is not None and user_object is None:
            raise HTTPException(status_code=403, detail="Opaque inference cannot verify the key owner's policies")
        org_id: Final = valid_token.org_id or (team_object.organization_id if team_object is not None else None)
        org_object: Final = (
            await get_org_object(
                org_id=org_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                proxy_logging_obj=proxy_logging_obj,
            )
            if org_id is not None
            else None
        )
        missing_project: Final = valid_token.project_id is not None and project_object is None
        missing_org: Final = org_id is not None and org_object is None
        if missing_project or missing_org:
            raise HTTPException(status_code=403, detail="Opaque inference cannot verify inherited policies")
        for source in (
            valid_token,
            team_object,
            user_object,
            project_object,
            end_user_object,
            loaded_team_membership,
            org_object,
        ):
            if source is not None:
                check_opaque_inference_controls(source.model_dump())
        await _check_opaque_team_member_budget(
            valid_token=valid_token,
            team_object=team_object,
            membership=loaded_team_membership,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
        )
        opaque_tags: Final = tuple(
            dict.fromkeys(
                (
                    *get_tags_from_request_body(_typed_request_body(request_body)),
                    *LiteLLMProxyRequestSetup.get_inherited_tags(valid_token),
                )
            )
        )
        if prisma_client is not None and opaque_tags:
            opaque_tag_objects: Final = await read_tag_objects_batch(
                tag_names=opaque_tags, prisma_client=prisma_client, user_api_key_cache=user_api_key_cache
            )
            if isinstance(opaque_tag_objects, Exception):
                raise HTTPException(status_code=403, detail="Opaque inference cannot verify tag policies")
            for tag_object in opaque_tag_objects.values():
                check_opaque_inference_controls(tag_object.model_dump())

    unpriced_models: Final = (
        _unpriced_models_in_request(model=_model, llm_router=llm_router)
        if litellm.block_requests_for_models_without_pricing
        and RouteChecks.runs_inference_checks(route=route)
        and not _is_watsonx_open_wildcard_pick(route=route, model=_model, llm_router=llm_router)
        else ()
    )
    if unpriced_models:
        raise ProxyException(
            message=_unpriced_models_block_message(unpriced_models),
            type=ProxyErrorTypes.model_cost_map_missing,
            param="model",
            code=status.HTTP_403_FORBIDDEN,
        )

    # 1. If team is blocked
    if team_object is not None and team_object.blocked is True:
        raise Exception(f"Team={team_object.team_id} is blocked. Update via `/team/unblock` if you're an admin.")

    # 2. If team can call model (or key's access_group_ids grant it)
    if _model and team_object:
        with tracer.trace("litellm.proxy.auth.common_checks.can_team_access_model"):
            try:
                await can_team_access_model(
                    model=_model,
                    team_object=team_object,
                    llm_router=llm_router,
                    team_model_aliases=(valid_token.team_model_aliases if valid_token else None),
                    key_model_aliases=key_model_aliases_for_auth_check(valid_token),
                )
            except ProxyException as team_denial:
                if team_denial.type != ProxyErrorTypes.team_model_access_denied:
                    raise
                if not await key_access_group_grants_model(
                    model=_model,
                    valid_token=valid_token,
                    team_object=team_object,
                    llm_router=llm_router,
                    key_model_aliases=key_model_aliases_for_auth_check(valid_token),
                ):
                    raise

    # 2.2. If team member has per-member model scope, enforce it
    if _model and team_object and valid_token and valid_token.user_id:
        with tracer.trace("litellm.proxy.auth.common_checks.check_team_member_model_access"):
            await check_team_member_model_access(
                model=_model,
                team_object=team_object,
                valid_token=valid_token,
                llm_router=llm_router,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                proxy_logging_obj=proxy_logging_obj,
                team_membership=loaded_team_membership,
                team_membership_loaded=team_membership_loaded,
                key_model_aliases=key_model_aliases_for_auth_check(valid_token),
            )

    # Require trace id for agent keys when agent has require_trace_id_on_calls_by_agent
    if valid_token is not None and valid_token.agent_id:
        from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry
        from litellm.proxy.litellm_pre_call_utils import get_chain_id_from_headers

        agent: Final = global_agent_registry.get_agent_by_id(agent_id=valid_token.agent_id)
        if agent is not None:
            require_trace_id: Final = (agent.litellm_params or {}).get("require_trace_id_on_calls_by_agent")
            if require_trace_id:
                headers_dict: Final = dict(request.headers)
                trace_id: Final = get_chain_id_from_headers(headers_dict)
                if not trace_id:
                    raise ProxyException(
                        message="Requests made with this agent's key must include the x-litellm-trace-id header.",
                        type=ProxyErrorTypes.bad_request_error,
                        param=None,
                        code=status.HTTP_400_BAD_REQUEST,
                    )

    pass_through_route: Final = _is_pass_through_route(route, request)
    headers_only: Final = (
        RouteChecks.check_route_access(
            route=route,
            allowed_routes=LiteLLMRoutes.mcp_inference_routes.value,
        )
        or RouteChecks.check_route_access(
            route=route,
            allowed_routes=LiteLLMRoutes.agent_inference_routes.value,
        )
        or pass_through_route
    )
    team_trace_id_gate_applies: Final = (
        team_object is not None
        and _team_metadata_requires_trace_id(team_object)
        and request.method not in ("GET", "HEAD", "OPTIONS")
        and (RouteChecks.runs_inference_checks(route) or pass_through_route)
        and not RouteChecks.check_route_access(
            route=route,
            allowed_routes=LiteLLMRoutes.trace_telemetry_routes.value,
        )
    )
    team_metadata: Final[Mapping[str, object] | None] = (
        _TRACE_ID_METADATA_ADAPTER.validate_python(
            team_object.metadata  # pyright: ignore[reportUnknownMemberType]  # validate the narrowed untyped field
        )
        if team_trace_id_gate_applies and team_object is not None
        else None
    )
    if (
        team_trace_id_gate_applies
        and team_object is not None
        and team_metadata is not None
        and not _request_has_trace_id(
            request_body=_typed_request_body(request_body),
            request=request,
            headers_only=headers_only,
        )
    ):
        raise ProxyException(
            message=(
                f"Team '{team_object.team_id}' requires a trace ID on every LLM, MCP and agent request. "
                "Send an x-litellm-trace-id header. "
                "LLM requests can also send a W3C traceparent header or set metadata.trace_id in the body."
            ),
            type=ProxyErrorTypes.bad_request_error,
            param="trace_id",
            code=status.HTTP_400_BAD_REQUEST,
        )

    required_customer_headers: Final = (
        _required_customer_headers(
            (
                general_settings,  # pyright: ignore[reportUnknownArgumentType]  # validated to Mapping[str, object] inside
                _scope_metadata(team_object),
                _scope_metadata(valid_token),
            )
        )
        if _route_requires_customer_headers(route, request)
        else ()
    )
    missing_customer_header: Final = (
        _missing_customer_header(
            _REQUEST_HEADERS_ADAPTER.validate_python(safe_get_request_headers(request=request)),
            required_customer_headers,
        )
        if required_customer_headers
        else None
    )
    if missing_customer_header is not None:
        raise ProxyException(
            message=f"Missing required customer header {missing_customer_header}",
            type=ProxyErrorTypes.auth_error,
            param=missing_customer_header,
            code=status.HTTP_403_FORBIDDEN,
        )

    await can_agent_call_model(
        model=_model,
        valid_token=valid_token,
        llm_router=llm_router,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )

    ## 2.1 If user can call model (if personal key)
    if (
        _model
        and team_object is None
        and user_object is not None
        and not (_is_dashboard_session(valid_token) and personal_key_team_model_access_applies(valid_token))
    ):
        with tracer.trace("litellm.proxy.auth.common_checks.can_user_call_model"):
            await can_user_call_model(
                model=_model,
                llm_router=llm_router,
                user_object=user_object,
                key_model_aliases=key_model_aliases_for_auth_check(valid_token),
                teamless_caller=teamless_caller_auth(valid_token, request),
            )

    if end_user_object is not None and end_user_object.models:
        with tracer.trace("litellm.proxy.auth.common_checks.can_customer_call_model"):
            if _model:
                can_customer_access_model(
                    model=_model,
                    end_user_object=end_user_object,
                    llm_router=llm_router,
                    valid_token=valid_token,
                    request=request,
                )
            for fallback_model in request_fallback_model_names(_typed_request_body(request_body)):
                can_customer_access_model(
                    model=fallback_model,
                    end_user_object=end_user_object,
                    llm_router=llm_router,
                    valid_token=valid_token,
                )

    if _model and valid_token is not None and personal_key_team_model_access_applies(valid_token):
        await can_personal_key_call_model_via_teams(
            model=(
                *((_model,) if isinstance(_model, str) else _model),
                *request_fallback_model_names(_typed_request_body(request_body)),
            ),
            user_object=user_object,
            valid_token=valid_token,
            llm_router=llm_router,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )

    # 1.1 - 2.2 - 3.0.2 - 3.0.3: Project checks (blocked, model access, budget)
    with tracer.trace("litellm.proxy.auth.common_checks.run_project_checks"):
        await _run_project_checks(
            project_object=project_object,
            _model=_model,
            llm_router=llm_router,
            skip_budget_checks=skip_all_budget_checks,
            valid_token=valid_token,
            proxy_logging_obj=proxy_logging_obj,
        )

    # 2.3 Which model access groups authorized this request
    matched_model_access_groups: Final = await stamp_matched_model_access_groups(
        model=_model,
        valid_token=valid_token,
        team_object=team_object,
        project_object=project_object,
        llm_router=llm_router,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
        team_membership=loaded_team_membership,
        team_membership_loaded=team_membership_loaded,
    )

    # Run before apply_key_tags_pre_auth injects key metadata.tags into request_body.
    _reject_clientside_metadata_tags_check(general_settings, request_body, route, request)

    # If this is a free model, skip all budget checks
    if not skip_all_budget_checks:
        # Key metadata.tags are injected into request_body here so the tag budget
        # check can read them; this mutation must run before the gathered checks.
        if valid_token is not None:
            for tag_target in LiteLLMProxyRequestSetup.pre_auth_tag_merge_targets(request, request_body):
                LiteLLMProxyRequestSetup.pre_seed_litellm_metadata_for_route(request_data=tag_target, route=route)
                LiteLLMProxyRequestSetup.merge_caller_body_tags(
                    request_data=tag_target,
                    metadata_variable_name=metadata_variable_name_for_request(route, tag_target),
                )
                LiteLLMProxyRequestSetup.apply_key_tags_pre_auth(request_data=tag_target, user_api_key_dict=valid_token)
        LiteLLMProxyRequestSetup.apply_authenticated_baggage_tags(request, request_body)

        async def _user_max_budget_check() -> None:
            # 4.1 personal budget
            if user_object is None:
                return
            is_team_key: Final = team_object is not None and team_object.team_id is not None
            if is_team_key and general_settings.get("apply_user_budget_to_team_keys") is not True:
                return

            await _user_multi_budget_check(user_object)
            user_budget: Final = user_object.effective_max_budget()
            if user_budget is None:
                return

            from litellm.proxy.proxy_server import get_current_spend

            user_spend: Final = await get_current_spend(
                counter_key=user_counter(user_object.user_id),
                fallback_spend=user_object.spend or 0.0,
                max_budget=user_budget,
            )
            call_info: Final = CallInfo(
                spend=user_spend,
                max_budget=user_budget,
                user_id=user_object.user_id,
                user_email=user_object.user_email,
                event_group=Litellm_EntityType.USER,
            )
            asyncio.create_task(
                proxy_logging_obj.budget_alerts(
                    type="user_budget",
                    user_info=call_info,
                )
            )
            native: Final = _native_budget_decision(
                {
                    "check": "user",
                    "spend": user_spend,
                    "max_budget": user_budget,
                    "user_id": user_object.user_id,
                }
            )
            if native.refused:
                raise native.error()

        # Each scope reads a distinct counter key with no cross-scope ordering
        # dependency, so the per-scope Redis-first reads run concurrently instead
        # of one sequential await per scope. return_exceptions lets every scope
        # settle, then the first error in scope-priority order propagates exactly
        # as the sequential path raised.
        budget_check_coros: Final = tuple(
            coro
            for coro in (
                team_max_budget_check(
                    team_object=team_object,
                    proxy_logging_obj=proxy_logging_obj,
                    valid_token=valid_token,
                    send_percentage_alerts=RouteChecks.runs_inference_checks(route=route),
                ),
                _team_multi_budget_check(team_object=team_object),
                virtual_key_max_budget_check(
                    valid_token=valid_token, proxy_logging_obj=proxy_logging_obj, user_obj=user_object
                )
                if valid_token is not None
                and valid_token.authenticated_by_custom_auth
                and RouteChecks.runs_inference_checks(route=route)
                else None,
                _virtual_key_multi_budget_check(valid_token=valid_token) if valid_token is not None else None,
                _team_soft_budget_check(
                    team_object=team_object,
                    proxy_logging_obj=proxy_logging_obj,
                    valid_token=valid_token,
                ),
                organization_max_budget_check(
                    valid_token=valid_token,
                    team_object=team_object,
                    prisma_client=prisma_client,
                    user_api_key_cache=user_api_key_cache,
                    proxy_logging_obj=proxy_logging_obj,
                ),
                _tag_max_budget_check(
                    request_body=request_body,
                    prisma_client=prisma_client,
                    user_api_key_cache=user_api_key_cache,
                    proxy_logging_obj=proxy_logging_obj,
                    valid_token=valid_token,
                ),
                _model_access_group_budget_checks(
                    matched_model_access_groups=matched_model_access_groups,
                    prisma_client=prisma_client,
                    user_api_key_cache=user_api_key_cache,
                    proxy_logging_obj=proxy_logging_obj,
                )
                if matched_model_access_groups
                else None,
                _user_max_budget_check(),
                _check_team_member_budget(
                    team_object=team_object,
                    user_object=user_object,
                    valid_token=valid_token,
                    prisma_client=prisma_client,
                    user_api_key_cache=user_api_key_cache,
                    proxy_logging_obj=proxy_logging_obj,
                    team_membership=loaded_team_membership,
                    team_membership_loaded=team_membership_loaded,
                ),
                check_end_user_budget(end_user_obj=end_user_object, route=route)
                if end_user_object is not None and end_user_object.litellm_budget_table is not None
                else None,
            )
            if coro is not None
        )

        with tracer.trace("litellm.proxy.auth.common_checks.budget_checks"):
            budget_results: Final = await asyncio.gather(*budget_check_coros, return_exceptions=True)
        budget_error: Final = next((r for r in budget_results if isinstance(r, BaseException)), None)
        if budget_error is not None:
            raise budget_error
    await _organization_project_tag_model_budget_check(
        model=_model,
        request_body=request_body,
        valid_token=valid_token,
        team_object=team_object,
        project_object=project_object,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
        enforce=not skip_all_budget_checks,
    )

    _enforce_user_param_check(general_settings, request, request_body, route)
    _global_proxy_budget_check(global_proxy_spend, skip_all_budget_checks, route)
    guardrail_modification_check(_typed_request_body(request_body), team_object)

    # 10 [OPTIONAL] Organization RBAC checks
    organization_role_based_access_check(user_object=user_object, route=route, request_body=request_body)

    async def _fetch_team_org_id(team_id: str) -> str | None:
        try:
            team: Final = await get_team_object(
                team_id=team_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                proxy_logging_obj=proxy_logging_obj,
            )
        except HTTPException:
            return None
        return team.organization_id

    request_body_for_route_check: Final = await add_team_org_context_to_request_body(
        route=route,
        request_body=request_body,
        fetch_team_org_id=_fetch_team_org_id,
        route_template=get_request_route_template(request),
    )

    _is_route_allowed: Final = widened_by_roles(_is_api_route_allowed, request, valid_token)(
        route=route,
        request=request,
        request_data=request_body_for_route_check,
        valid_token=valid_token,
        user_obj=user_object,
    )

    # 11. [OPTIONAL] Vector store checks - is the object allowed to access the vector store
    with tracer.trace("litellm.proxy.auth.common_checks.vector_store_access_check"):
        await vector_store_access_check(
            request_body=request_body,
            team_object=team_object,
            valid_token=valid_token,
            user_object=user_object,
            project_object=project_object,
            deny_by_default=_vector_store_deny_by_default(_typed_request_body(general_settings)),
            llm_router=llm_router,
        )

    # 12. [OPTIONAL] Tool allowlist - key/team allowed_tools (no DB in hot path)
    with tracer.trace("litellm.proxy.auth.common_checks.check_tools_allowlist"):
        await check_tools_allowlist(
            request_body=request_body,
            valid_token=valid_token,
            team_object=team_object,
            route=route,
        )

    return True


def _default_internal_user_params() -> Mapping[str, object]:
    return litellm.default_internal_user_params or {}


def _default_role_for_unset_user_role() -> LitellmUserRoles:
    if _default_internal_user_params().get("user_role") == LitellmUserRoles.INTERNAL_USER_VIEW_ONLY:
        return LitellmUserRoles.INTERNAL_USER_VIEW_ONLY
    return LitellmUserRoles.INTERNAL_USER


def effective_user_role(user_role: str | None) -> LitellmUserRoles:
    try:
        return LitellmUserRoles(user_role)
    except ValueError:
        return _default_role_for_unset_user_role()


def get_user_role(
    user_obj: LiteLLM_UserTable | None,
) -> LitellmUserRoles | None:
    if user_obj is None:
        return None
    return effective_user_role(user_obj.user_role)


_get_user_role: Final = get_user_role


def _is_api_route_allowed(
    route: str,
    request: Request,
    request_data: dict[str, object],
    valid_token: UserAPIKeyAuth | None,
    user_obj: LiteLLM_UserTable | None = None,
) -> bool:
    """
    - Route b/w api token check and normal token check
    """
    _user_role: Final = get_user_role(user_obj=user_obj)

    if valid_token is None:
        raise Exception("Invalid proxy server token passed. valid_token=None.")

    if not is_user_proxy_admin(user_obj=user_obj):  # if non-admin
        RouteChecks.non_proxy_admin_allowed_routes_check(
            user_obj=user_obj,
            _user_role=_user_role,
            route=route,
            request=request,
            request_data=request_data,
            valid_token=valid_token,
        )
    return True


def is_user_proxy_admin(user_obj: LiteLLM_UserTable | None) -> bool:
    if user_obj is None:
        return False

    if user_obj.user_role is not None and user_obj.user_role == LitellmUserRoles.PROXY_ADMIN.value:
        return True

    return False


_is_user_proxy_admin: Final = is_user_proxy_admin


def allowed_route_check_inside_route(
    user_api_key_dict: UserAPIKeyAuth,
    requested_user_id: str | None,
) -> bool:
    ret_val = True
    if (
        user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN
        and user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY
    ):
        ret_val = False
    if requested_user_id is not None and user_api_key_dict.user_id is not None:
        if user_api_key_dict.user_id == requested_user_id:
            ret_val = True
    return ret_val


KEY_END_USER_BUDGET_ID_METADATA_FIELD: Final = "end_user_budget_id"
_KEY_METADATA_ADAPTER: Final[TypeAdapter[Mapping[str, object] | None]] = TypeAdapter(Mapping[str, object] | None)
_OBJECTS_ADAPTER: Final[TypeAdapter[tuple[object, ...]]] = TypeAdapter(tuple[object, ...])


def reject_windowed_budget(found: LiteLLM_BudgetTable | BudgetWithWindows) -> LiteLLM_BudgetTable:
    if isinstance(found, BudgetWithWindows):
        from litellm.proxy.management_helpers.utils import raise_budget_windows_unsupported

        raise_budget_windows_unsupported()
    return found


def get_key_end_user_budget_id(key_metadata: Mapping[str, object] | None) -> str | None:
    """The default budget a key assigns to end users that carry no budget of their own."""
    if key_metadata is None:
        return None
    budget_id: Final = key_metadata.get(KEY_END_USER_BUDGET_ID_METADATA_FIELD)
    return budget_id if isinstance(budget_id, str) and budget_id != "" else None


@with_service_target(AUTH_OBJECTS_TARGET)
async def get_default_end_user_budget(
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    parent_otel_span: Span | None = None,
    budget_id: str | None = None,
) -> LiteLLM_BudgetTable | None:
    """
    Fetches the default end user budget from the database.

    ``budget_id`` selects the budget row; when omitted the proxy-wide
    ``litellm.max_end_user_budget_id`` is used. This budget is applied to end
    users who don't have an explicit budget_id set. Results are cached for performance.

    Args:
        prisma_client: Database client instance
        user_api_key_cache: Cache for storing/retrieving budget data
        parent_otel_span: Optional OpenTelemetry span for tracing
        budget_id: Budget row to load instead of the proxy-wide default

    Returns:
        LiteLLM_BudgetTable if configured and found, None otherwise
    """
    default_budget_id: Final = budget_id if budget_id is not None else litellm.max_end_user_budget_id
    if prisma_client is None or default_budget_id is None:
        return None

    cache_key: Final = AuthObject.default_end_user_budget(default_budget_id)

    # Check cache first
    cached_budget: Final = await user_api_key_cache.async_get_cache(
        key=cache_key,
        model_type=LiteLLM_BudgetTable,
    )
    if cached_budget is not None:
        return cached_budget

    # Fetch from database
    try:
        budget_record: Final = await bounded_db_lookup(
            BudgetRepository(prisma_client).find_end_user_default(default_budget_id), name="budget"
        )

        if budget_record is None:
            verbose_proxy_logger.warning(
                "Default end user budget not found in database: %s",
                default_budget_id.replace("\r", "").replace("\n", ""),
            )
            return None

        _budget_obj: Final = reject_windowed_budget(budget_record)
        # Cache the budget for 60 seconds
        await user_api_key_cache.async_set_cache(
            key=cache_key,
            value=_budget_obj,
            model_type=LiteLLM_BudgetTable,
            ttl=get_management_object_ttl(user_api_key_cache),
        )

        return _budget_obj

    except HTTPException:
        raise
    except Exception as e:
        verbose_proxy_logger.error("Error fetching default end user budget: %s", e)
        return None


@with_service_target(AUTH_OBJECTS_TARGET)
async def get_team_member_default_budget(
    budget_id: str,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    raise_on_lookup_error: bool = False,
) -> LiteLLM_BudgetTable | None:
    """
    Fetches the team-level default per-member budget referenced by team.metadata["team_member_budget_id"].

    This budget is applied to team members whose TeamMembership row has no
    linked budget, or whose linked budget has max_budget=NULL. Results are
    cached for performance.

    Args:
        budget_id: The budget_id pulled from team.metadata["team_member_budget_id"]
        prisma_client: Database client instance
        user_api_key_cache: Cache for storing/retrieving budget data

    Returns:
        LiteLLM_BudgetTable if found, None otherwise
    """
    if prisma_client is None:
        return None

    cache_key: Final = AuthObject.team_member_default_budget(budget_id)

    cached_budget: Final = await user_api_key_cache.async_get_cache(
        key=cache_key,
        model_type=LiteLLM_BudgetTable,
    )
    if cached_budget is not None:
        return cached_budget

    try:
        budget_record: Final = await bounded_db_lookup(
            BudgetRepository(prisma_client).find_team_member_default(budget_id), name="budget"
        )
    except Exception:
        verbose_proxy_logger.exception("Error fetching team-default member budget %s", budget_id)
        if raise_on_lookup_error:
            raise
        return None

    if budget_record is None:
        verbose_proxy_logger.warning("Team-default member budget not found in database: %s", budget_id)
        return None

    budget: Final = reject_windowed_budget(budget_record)
    await user_api_key_cache.async_set_cache(
        key=cache_key,
        value=budget,
        model_type=LiteLLM_BudgetTable,
        ttl=get_management_object_ttl(user_api_key_cache),
    )

    return budget


def resolve_effective_team_member_budget(
    member_budget: LiteLLM_BudgetTable | None,
    team_default_budget: LiteLLM_BudgetTable | None,
    now: datetime,
    membership: LiteLLM_TeamMembership | None = None,
) -> float | None:
    if member_budget is not None and member_budget.max_budget is not None:
        if membership is not None:
            return membership.effective_budget_with_rollover(now)
        return member_budget.effective_max_budget(now)
    temp_increase: Final = member_budget.active_temp_budget_increase(now) if member_budget is not None else 0.0
    default_cap: Final = team_default_budget.max_budget if team_default_budget is not None else None
    if default_cap is not None and default_cap > 0:
        return default_cap + temp_increase
    if temp_increase > 0:
        return temp_increase
    lapsed_grant_under_zero_default: Final = (
        default_cap is not None and member_budget is not None and member_budget.temp_budget_increase is not None
    )
    return 0.0 if lapsed_grant_under_zero_default else None


async def resolve_default_end_user_budget(
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
    key_end_user_budget_id: str | None,
    parent_otel_span: Span | None = None,
) -> LiteLLM_BudgetTable | None:
    """
    The default budget for an end user with no budget of its own.

    The key's ``end_user_budget_id`` takes precedence over the proxy-wide
    ``litellm.max_end_user_budget_id``; the proxy-wide default is the fallback when the key
    names no budget or its budget row is missing.
    """
    if key_end_user_budget_id is not None:
        key_budget: Final = await get_default_end_user_budget(
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            parent_otel_span=parent_otel_span,
            budget_id=key_end_user_budget_id,
        )
        if key_budget is not None:
            return key_budget

    if litellm.max_end_user_budget_id is None:
        return None

    return await get_default_end_user_budget(
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        parent_otel_span=parent_otel_span,
    )


async def _apply_default_budget_to_end_user(
    end_user_obj: LiteLLM_EndUserTable,
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
    parent_otel_span: Span | None = None,
    key_end_user_budget_id: str | None = None,
) -> LiteLLM_EndUserTable:
    """
    Returns the end user with the resolved default budget when it has no budget of its own.

    A row whose own ``budget_id`` resolved to a budget is returned unchanged. Otherwise the
    default is resolved on every call and set on a copy: the cached row carries at most the
    proxy-wide default (readers such as the Prometheus customer gauges rely on that), never a
    key's, so requests through keys with different defaults never observe each other's budget.

    Args:
        end_user_obj: The end user object to potentially apply default budget to
        prisma_client: Database client instance
        user_api_key_cache: Cache for storing/retrieving data
        parent_otel_span: Optional OpenTelemetry span for tracing
        key_end_user_budget_id: The requesting key's ``end_user_budget_id``, if any
    """
    if end_user_obj.budget_id is not None and end_user_obj.litellm_budget_table is not None:
        return end_user_obj

    if key_end_user_budget_id is None and litellm.max_end_user_budget_id is None:
        return end_user_obj

    default_budget: Final = await resolve_default_end_user_budget(
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        key_end_user_budget_id=key_end_user_budget_id,
        parent_otel_span=parent_otel_span,
    )

    if default_budget is None:
        return end_user_obj

    verbose_proxy_logger.debug(
        "Applied default budget %s to end user %s", default_budget.budget_id, end_user_obj.user_id
    )
    return end_user_obj.model_copy(update=MappingProxyType({"litellm_budget_table": default_budget}))


async def check_end_user_budget(
    end_user_obj: LiteLLM_EndUserTable,
    route: str,
) -> None:
    """
    Check if end user is within their budget limit.

    Args:
        end_user_obj: The end user object to check
        route: The request route

    Raises:
        litellm.BudgetExceededError: If end user has exceeded their budget
    """
    if RouteChecks.is_info_route(route):
        return

    if end_user_obj.litellm_budget_table is None:
        return

    end_user_budget: Final = end_user_obj.litellm_budget_table.max_budget
    if end_user_budget is None:
        return

    from litellm.proxy.proxy_server import get_current_spend

    end_user_spend: Final = await get_current_spend(
        counter_key=end_user_counter(end_user_obj.user_id),
        fallback_spend=end_user_obj.spend or 0.0,
        max_budget=end_user_budget,
        fallback_authoritative=True,
    )
    native: Final = _native_budget_decision(
        {
            "check": "end_user",
            "spend": end_user_spend,
            "max_budget": end_user_budget,
            "end_user_id": end_user_obj.user_id,
        }
    )
    if native.refused:
        raise native.error()


_check_end_user_budget: Final = check_end_user_budget


class _RegistryNotCached:
    """No cached registry answer, as distinct from the cached answer ``None`` (registry unusable)."""


_REGISTRY_NOT_CACHED: Final = _RegistryNotCached()

#: One lock per registry; module-level because the stampede to collapse is worker-wide.
_TAG_REGISTRY_LOAD_LOCK: Final = asyncio.Lock()
_END_USER_REGISTRY_LOAD_LOCK: Final = asyncio.Lock()
_MODEL_ACCESS_GROUP_REGISTRY_LOAD_LOCK: Final = asyncio.Lock()


@with_service_target(AUTH_OBJECTS_TARGET)
async def _cached_registry(
    cache_key: AuthObject,
    overflow_sentinel: str,
    user_api_key_cache: UserApiKeyCache,
) -> frozenset[str] | None | _RegistryNotCached:
    """The cached registry answer, or ``_REGISTRY_NOT_CACHED`` when the caller has to query."""
    cached: Final = await _raw_cache(user_api_key_cache).async_get_cache(key=cache_key)
    if cached == overflow_sentinel:
        return None
    # Memory hands back the tuple that was written; Redis round-trips it through JSON as a list.
    if isinstance(cached, (list, tuple)):
        return frozenset(entry for entry in cached if isinstance(entry, str))
    return _REGISTRY_NOT_CACHED


@with_service_target(AUTH_OBJECTS_TARGET)
async def _cache_registry_answer(
    cache_key: AuthObject,
    value: tuple[str, ...] | str,
    ttl: float,
    user_api_key_cache: UserApiKeyCache,
) -> None:
    """Best-effort: a cache backend failure must not turn a registry load into a failed request."""
    try:
        await user_api_key_cache.async_set_cache(key=cache_key, value=value, ttl=ttl)
    except Exception as e:  # noqa: BLE001  # best-effort cache write: auth must survive a cache backend error
        verbose_proxy_logger.warning("Failed to cache registry %s: %s", cache_key.key, e)


async def _fetch_and_cache_registry(
    cache_key: AuthObject,
    overflow_sentinel: str,
    max_size: int,
    fetch_ids: Callable[[], Awaitable[tuple[str, ...]]],
    user_api_key_cache: UserApiKeyCache,
) -> frozenset[str] | None:
    """The registry as the database has it, cached whole, or ``None`` when it is unusable."""
    try:
        registry_ids: Final = await fetch_ids()
    except Exception as e:  # noqa: BLE001  # fail-safe: any registry load error must degrade to per-id lookups, never break auth
        verbose_proxy_logger.warning(
            "Registry %s could not be loaded from the database, so per-id lookups will run and the "
            "registry query is suppressed for %ss: %s",
            cache_key.key,
            REGISTRY_ERROR_NEGATIVE_CACHE_TTL,
            e,
        )
        await _cache_registry_answer(
            cache_key=cache_key,
            value=overflow_sentinel,
            ttl=REGISTRY_ERROR_NEGATIVE_CACHE_TTL,
            user_api_key_cache=user_api_key_cache,
        )
        return None

    if len(registry_ids) > max_size:
        await _cache_registry_answer(
            cache_key=cache_key,
            value=overflow_sentinel,
            ttl=get_management_object_ttl(user_api_key_cache),
            user_api_key_cache=user_api_key_cache,
        )
        return None

    await _cache_registry_answer(
        cache_key=cache_key,
        value=registry_ids,
        ttl=get_management_object_ttl(user_api_key_cache),
        user_api_key_cache=user_api_key_cache,
    )
    return frozenset(registry_ids)


async def _load_bounded_registry(
    cache_key: AuthObject,
    overflow_sentinel: str,
    max_size: int,
    load_lock: asyncio.Lock,
    fetch_ids: Callable[[], Awaitable[tuple[str, ...]]],
    user_api_key_cache: UserApiKeyCache,
) -> frozenset[str] | None:
    """
    A bounded id set under one cache key, so an id outside it costs no DB read.

    ``None`` = unusable (overflow or recent DB error): fall back to per-id lookups. An empty
    frozenset is a real, cacheable answer. Loads are single-flighted to stop TTL-expiry stampedes.
    """
    cached: Final = await _cached_registry(cache_key, overflow_sentinel, user_api_key_cache)
    if not isinstance(cached, _RegistryNotCached):
        return cached

    waited_for_another_load: Final = load_lock.locked()
    async with load_lock:
        if waited_for_another_load:
            cached_after_wait: Final = await _cached_registry(cache_key, overflow_sentinel, user_api_key_cache)
            if not isinstance(cached_after_wait, _RegistryNotCached):
                return cached_after_wait

        return await _fetch_and_cache_registry(
            cache_key=cache_key,
            overflow_sentinel=overflow_sentinel,
            max_size=max_size,
            fetch_ids=fetch_ids,
            user_api_key_cache=user_api_key_cache,
        )


async def _load_end_user_restricted_registry(
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
) -> frozenset[str] | None:
    """The set of end-user ids whose ``LiteLLM_EndUserTable`` row carries a restriction."""

    async def fetch_ids() -> tuple[str, ...]:
        return await bounded_db_lookup(
            EndUserRepository(prisma_client).find_restricted_ids(END_USER_RESTRICTED_REGISTRY_MAX_SIZE + 1),
            name="end_user_registry",
        )

    return await _load_bounded_registry(
        cache_key=AuthObject.end_user_restricted_registry(),
        overflow_sentinel=END_USER_RESTRICTED_REGISTRY_OVERFLOW_SENTINEL,
        max_size=END_USER_RESTRICTED_REGISTRY_MAX_SIZE,
        load_lock=_END_USER_REGISTRY_LOAD_LOCK,
        fetch_ids=fetch_ids,
        user_api_key_cache=user_api_key_cache,
    )


async def _end_user_is_known_unrestricted(
    end_user_id: str,
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
    token_end_user_max_budget: float | None,
    key_end_user_budget_id: str | None = None,
) -> bool:
    """
    True when the cached registry proves the id restricts nothing, so its row need not be read.

    Every field ``get_end_user_object`` callers consume (budget, spend under that budget, region,
    default model, models, object permission, blocked) is part of the registry predicate, so an id
    outside it is indistinguishable from one with no row at all. The skip is off whenever mere existence of
    the row is meaningful: ``max_end_user_budget_id`` or the key's ``end_user_budget_id`` grafts a
    default budget onto any row that exists, ``validate_end_user_id_in_db`` rejects ids that resolve
    to no row, and a token-supplied ``end_user_max_budget`` (a ``user_custom_auth`` callable can set
    one against an otherwise unrestricted row) is enforced against the row's recorded spend.
    """
    if (
        litellm.max_end_user_budget_id is not None
        or key_end_user_budget_id is not None
        or litellm.validate_end_user_id_in_db
        or token_end_user_max_budget is not None
    ):
        return False

    registry: Final = await _load_end_user_restricted_registry(
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
    )
    return registry is not None and end_user_id not in registry


@with_service_target(AUTH_OBJECTS_TARGET)
async def get_end_user_object(
    end_user_id: str | None,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    route: str | None = "",
    parent_otel_span: Span | None = None,
    proxy_logging_obj: ProxyLogging | None = None,
    token_end_user_max_budget: float | None = None,
    key_end_user_budget_id: str | None = None,
) -> LiteLLM_EndUserTable | None:
    """
    Returns end user object from database or cache.

    If end user exists but has no budget_id, applies the default budget: the key's
    ``end_user_budget_id`` when set, otherwise ``litellm.max_end_user_budget_id``.

    Args:
        end_user_id: The ID of the end user
        prisma_client: Database client instance
        user_api_key_cache: Cache for storing/retrieving data
        route: The request route
        parent_otel_span: Optional OpenTelemetry span for tracing
        proxy_logging_obj: Optional proxy logging object
        token_end_user_max_budget: ``valid_token.end_user_max_budget``, when the caller holds a
            token. Budget enforcement reads the row's spend, so a row that restricts nothing on
            its own must still be loaded when the token carries a budget for it.
        key_end_user_budget_id: The requesting key's default end-user budget, if any

    Returns:
        LiteLLM_EndUserTable if found, None otherwise
    """
    if prisma_client is None:
        raise Exception("No db connected")

    if end_user_id is None:
        return None

    _key: Final = AuthObject.end_user(end_user_id)

    # Check cache first
    cached_user_obj: Final = await user_api_key_cache.async_get_cache(
        key=_key,
        model_type=LiteLLM_EndUserTable,
    )
    if cached_user_obj is not None:
        return await _apply_default_budget_to_end_user(
            end_user_obj=cached_user_obj,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            parent_otel_span=parent_otel_span,
            key_end_user_budget_id=key_end_user_budget_id,
        )

    if await _end_user_is_known_unrestricted(
        end_user_id=end_user_id,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        token_end_user_max_budget=token_end_user_max_budget,
        key_end_user_budget_id=key_end_user_budget_id,
    ):
        return None

    # Fetch from database
    try:
        response: Final = await bounded_db_lookup(
            EndUserRepository(prisma_client).find_with_budget_and_object_permission(end_user_id), name="end_user"
        )

        if response is None:
            raise Exception

        end_user_row: Final = await _apply_default_budget_to_end_user(
            end_user_obj=response,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            parent_otel_span=parent_otel_span,
        )

        await user_api_key_cache.async_set_cache(
            key=_key,
            value=end_user_row,
            model_type=LiteLLM_EndUserTable,
            ttl=get_management_object_ttl(user_api_key_cache),
        )

        if key_end_user_budget_id is None:
            return end_user_row

        return await _apply_default_budget_to_end_user(
            end_user_obj=end_user_row,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            parent_otel_span=parent_otel_span,
            key_end_user_budget_id=key_end_user_budget_id,
        )

    except Exception:
        return None


_END_USER_VALIDATION_NEGATIVE_TTL: Final = 60
_END_USER_VALIDATION_POSITIVE_TTL: Final = 300


@with_service_target(AUTH_OBJECTS_TARGET)
async def resolve_and_validate_end_user_id(
    raw_end_user_id: str | None,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    parent_otel_span: Span | None = None,
    proxy_logging_obj: ProxyLogging | None = None,
    route: str = "",
    key_end_user_budget_id: str | None = None,
) -> str | None:
    """Optionally drop end-user ids that don't resolve to a known DB row.

    Default: pass-through. LiteLLM's documented pattern is that the `user`
    field is an arbitrary caller-supplied identifier, so validation is
    opt-in behind ``litellm.validate_end_user_id_in_db`` to preserve
    backwards compatibility.

    When the flag is set: accept the id when it matches any of
      - LiteLLM_EndUserTable.user_id
      - LiteLLM_UserTable.user_id
      - LiteLLM_UserTable.user_email (case-insensitive)

    If the id doesn't match but a default end-user budget is configured
    (``litellm.max_end_user_budget_id`` or the key's ``end_user_budget_id``),
    we still preserve the id so that budget is applied downstream; otherwise
    we return None.

    DB lookups reuse ``get_end_user_object`` / ``get_user_object`` so they
    share the same cache as the rest of the auth path instead of adding new
    raw Prisma queries.
    """
    if raw_end_user_id is None:
        return None
    if not litellm.validate_end_user_id_in_db:
        return raw_end_user_id
    if prisma_client is None:
        return raw_end_user_id

    has_default_budget: Final = bool(litellm.max_end_user_budget_id) or key_end_user_budget_id is not None
    cache_key: Final = AuthObject.end_user_validation(raw_end_user_id)
    cached: Final = await _raw_cache(user_api_key_cache).async_get_cache(key=cache_key)
    if cached == "valid":
        return raw_end_user_id
    if cached == "invalid":
        return raw_end_user_id if has_default_budget else None

    lease: Final = await user_api_key_cache.lease(cache_key)
    is_valid: Final = await _end_user_id_exists_in_db(
        end_user_id=raw_end_user_id,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        parent_otel_span=parent_otel_span,
        proxy_logging_obj=proxy_logging_obj,
        route=route,
    )

    if not await user_api_key_cache.async_set_leased(
        lease,
        "valid" if is_valid else "invalid",
        _END_USER_VALIDATION_POSITIVE_TTL if is_valid else _END_USER_VALIDATION_NEGATIVE_TTL,
    ):
        verbose_proxy_logger.debug("End user validation answer was evicted during its read, so it is not remembered")

    return raw_end_user_id if is_valid or has_default_budget else None


async def _end_user_id_exists_in_db(
    end_user_id: str,
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
    parent_otel_span: Span | None = None,
    proxy_logging_obj: ProxyLogging | None = None,
    route: str = "",
) -> bool:
    """True when the id matches an EndUser, User, or user_email row."""
    try:
        end_user_obj: Final = await get_end_user_object(
            end_user_id=end_user_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            parent_otel_span=parent_otel_span,
            proxy_logging_obj=proxy_logging_obj,
            route=route,
        )
        if end_user_obj is not None:
            return True
    except Exception as e:
        verbose_proxy_logger.debug("end_user validation: get_end_user_object lookup failed: %s", e)

    try:
        user_obj: Final = await get_user_object(
            user_id=end_user_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            user_id_upsert=False,
            parent_otel_span=parent_otel_span,
            proxy_logging_obj=proxy_logging_obj,
            check_db_only=False,
            user_email=end_user_id if "@" in end_user_id else None,
        )
        if user_obj is not None:
            return True
    except Exception as e:
        verbose_proxy_logger.debug("end_user validation: get_user_object lookup failed: %s", e)

    return False


async def _load_tag_registry(
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
) -> frozenset[str] | None:
    """The set of tag names that have a row in ``LiteLLM_TagTable``."""

    async def fetch_ids() -> tuple[str, ...]:
        return await bounded_db_lookup(
            TagRepository(prisma_client).names(TAG_REGISTRY_MAX_SIZE + 1), name="tag_registry"
        )

    return await _load_bounded_registry(
        cache_key=AuthObject.tag_registry(),
        overflow_sentinel=TAG_REGISTRY_OVERFLOW_SENTINEL,
        max_size=TAG_REGISTRY_MAX_SIZE,
        load_lock=_TAG_REGISTRY_LOAD_LOCK,
        fetch_ids=fetch_ids,
        user_api_key_cache=user_api_key_cache,
    )


async def _load_model_access_group_registry(
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
) -> frozenset[str] | None:
    """The set of model access group names that have a row in ``LiteLLM_ModelAccessGroupBudgetTable``."""

    async def fetch_ids() -> tuple[str, ...]:
        return await bounded_db_lookup(
            ModelAccessGroupBudgetRepository(prisma_client).names(MODEL_ACCESS_GROUP_REGISTRY_MAX_SIZE + 1),
            name="model_access_group_registry",
        )

    return await _load_bounded_registry(
        cache_key=AuthObject.model_access_group_registry(),
        overflow_sentinel=MODEL_ACCESS_GROUP_REGISTRY_OVERFLOW_SENTINEL,
        max_size=MODEL_ACCESS_GROUP_REGISTRY_MAX_SIZE,
        load_lock=_MODEL_ACCESS_GROUP_REGISTRY_LOAD_LOCK,
        fetch_ids=fetch_ids,
        user_api_key_cache=user_api_key_cache,
    )


@with_service_target(AUTH_OBJECTS_TARGET)
async def _fetch_uncached_model_access_group_budgets(
    uncached_groups: Sequence[str],
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
) -> tuple[tuple[str, ModelAccessGroupBudget], ...]:
    """Budget rows for the groups a cache probe missed.

    No registry gate here, unlike the tag path: the names only ever come from
    ``matched_model_access_groups``, which :func:`collect_matched_model_access_groups` already
    intersected with the registry, so a name that has no row cannot reach this.
    """
    if not uncached_groups:
        return ()

    try:
        budgets: Final = await ModelAccessGroupBudgetRepository(prisma_client).budgets_for_auth(uncached_groups)
        fetched: Final = tuple((budget.access_group_name, _model_access_group_budget(budget)) for budget in budgets)
        for fetched_name, fetched_obj in fetched:
            await user_api_key_cache.async_set_cache(
                key=AuthObject.model_access_group(fetched_name),
                value=fetched_obj,
                model_type=ModelAccessGroupBudget,
                ttl=get_management_object_ttl(user_api_key_cache),
            )
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001  # fail-safe: a budget fetch error must yield "no budget rows", never break auth
        verbose_proxy_logger.debug("Error batch fetching model access group budgets from database: %s", e)
        return ()
    else:
        return fetched


def _model_access_group_budget(budget: ModelAccessGroupBudgetForAuth) -> ModelAccessGroupBudget:
    if budget.has_budget_windows:
        from litellm.proxy.management_helpers.utils import reject_budget_windows

        reject_budget_windows({"budget_limits": budget.has_budget_windows})
    return ModelAccessGroupBudget(
        access_group_name=budget.access_group_name,
        spend=budget.spend,
        max_budget=budget.max_budget,
        soft_budget=budget.soft_budget,
    )


@log_db_metrics
@with_service_target(AUTH_OBJECTS_TARGET)
async def get_model_access_group_budgets_batch(
    access_group_names: Sequence[str],
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
) -> dict[str, ModelAccessGroupBudget]:
    """Budget rows for the given model access groups, served from cache where possible.

    Shared by the two enforcement paths so they read one row per group per request: the
    reservation counters when reservations are on, and :func:`_model_access_group_max_budget_check`
    when ``disable_budget_reservation`` turns them off.
    """
    if prisma_client is None or not access_group_names:
        return {}

    probed: Final = [
        (
            group,
            await user_api_key_cache.async_get_cache(
                key=AuthObject.model_access_group(group), model_type=ModelAccessGroupBudget
            ),
        )
        for group in access_group_names
    ]
    fetched: Final = await _fetch_uncached_model_access_group_budgets(
        uncached_groups=tuple(group for group, budget in probed if budget is None),
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
    )
    return {group: budget for group, budget in (*probed, *fetched) if budget is not None}


@with_service_target(AUTH_OBJECTS_TARGET)
async def _fetch_uncached_tags(
    uncached_tags: Sequence[str],
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
) -> tuple[tuple[str, LiteLLM_TagTable], ...] | Exception:
    """Rows for the tags a cache probe missed; names absent from the registry never reach the DB."""
    if not uncached_tags:
        return ()

    registry: Final = await _load_tag_registry(
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
    )
    tags_to_fetch: Final = (
        tuple(uncached_tags) if registry is None else tuple(tag for tag in uncached_tags if tag in registry)
    )
    if not tags_to_fetch:
        return ()

    try:
        db_tags: Final = await bounded_db_lookup(
            TagRepository(prisma_client).find_many_with_budgets(tags_to_fetch), name="tag"
        )
        fetched: Final = tuple((tag.tag_name, tag) for tag in db_tags)
        for fetched_name, fetched_obj in fetched:
            await user_api_key_cache.async_set_cache(
                key=AuthObject.tag(fetched_name),
                value=fetched_obj,
                model_type=LiteLLM_TagTable,
                ttl=get_management_object_ttl(user_api_key_cache),
            )
    except Exception as e:  # noqa: BLE001  # returned as a value: budget checks fail open, the baggage mapper fails closed
        return e
    else:
        return fetched


async def _probe_and_fetch_tags(
    tag_names: Sequence[str],
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
) -> tuple[Mapping[str, LiteLLM_TagTable], Exception | None]:
    probed: Final = [
        (
            tag_name,
            await user_api_key_cache.async_get_cache(key=AuthObject.tag(tag_name), model_type=LiteLLM_TagTable),
        )
        for tag_name in tag_names
    ]
    fetched: Final = await _fetch_uncached_tags(
        uncached_tags=tuple(tag_name for tag_name, tag_obj in probed if tag_obj is None),
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
    )
    rows: Final = () if isinstance(fetched, Exception) else fetched
    found: Final = {tag_name: tag_obj for tag_name, tag_obj in (*probed, *rows) if tag_obj is not None}
    return found, fetched if isinstance(fetched, Exception) else None


@with_service_target(AUTH_OBJECTS_TARGET)
async def read_tag_objects_batch(
    tag_names: Sequence[str],
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
) -> Mapping[str, LiteLLM_TagTable] | Exception:
    """Like ``get_tag_objects_batch``, but a failed DB read comes back as the error instead of missing tags."""
    found, error = await _probe_and_fetch_tags(tag_names, prisma_client, user_api_key_cache)
    return found if error is None else error


@with_service_target(AUTH_OBJECTS_TARGET)
async def get_tag_objects_batch(
    tag_names: Sequence[str],
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    parent_otel_span: Span | None = None,
    proxy_logging_obj: ProxyLogging | None = None,
) -> dict[str, LiteLLM_TagTable]:
    """
    Batch fetch multiple tag objects from cache and db.

    Optimizes for latency by:
    1. Serving already-cached tags without touching the DB
    2. Skipping tags that no ``LiteLLM_TagTable`` row exists for, via the cached name registry
    3. Batch fetching the remaining uncached tags in one DB query

    Args:
        tag_names: List of tag names to fetch
        prisma_client: Prisma database client
        user_api_key_cache: Cache for storing tag objects
        parent_otel_span: Optional OpenTelemetry span for tracing
        proxy_logging_obj: Optional proxy logging object

    Returns:
        Dictionary mapping tag_name to LiteLLM_TagTable object
    """
    if prisma_client is None or not tag_names:
        return {}

    found, error = await _probe_and_fetch_tags(tag_names, prisma_client, user_api_key_cache)
    if error is not None:
        verbose_proxy_logger.debug("Error batch fetching tags from database: %s", error)
    return dict(found)


async def get_tag_object(
    tag_name: str | None,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    parent_otel_span: Span | None = None,
    proxy_logging_obj: ProxyLogging | None = None,
) -> LiteLLM_TagTable | None:
    """
    Returns tag object from cache or db.

    Uses default cache TTL (same as end_user objects) to avoid drift.

    Args:
        tag_name: Name of the tag to fetch
        prisma_client: Prisma database client
        user_api_key_cache: Cache for storing tag objects
        parent_otel_span: Optional OpenTelemetry span for tracing
        proxy_logging_obj: Optional proxy logging object

    Returns:
        LiteLLM_TagTable object if found, None otherwise
    """
    if prisma_client is None or tag_name is None:
        return None

    # Use batch helper for consistency
    tag_objects: Final = await get_tag_objects_batch(
        tag_names=[tag_name],
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        parent_otel_span=parent_otel_span,
        proxy_logging_obj=proxy_logging_obj,
    )

    return tag_objects.get(tag_name)


def _membership_from_cached_payload(
    cached: object,
) -> LiteLLM_TeamMembership | None | _TeamMembershipCacheMiss:
    if cached is None:
        return _TEAM_MEMBERSHIP_CACHE_MISS
    if cached == NO_TEAM_MEMBERSHIP_SENTINEL:
        return None
    cached_membership: Final = CacheCodec.deserialize(cached, model_type=LiteLLM_TeamMembership)
    return cached_membership if cached_membership is not None else _TEAM_MEMBERSHIP_CACHE_MISS


def _raise_no_db_connected() -> NoReturn:
    raise Exception("No db connected")


@with_service_target(AUTH_OBJECTS_TARGET)
async def _fetch_team_membership_from_db(
    user_id: str,
    team_id: str,
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
    parent_otel_span: Span | None = None,
    proxy_logging_obj: ProxyLogging | None = None,
    *,
    use_writer: bool = False,
) -> LiteLLM_TeamMembership | None:
    _ = parent_otel_span, proxy_logging_obj
    membership: Final = await bounded_db_lookup(
        TeamMembershipRepository(prisma_client).find_with_budget(user_id, team_id, use_writer=use_writer),
        name="team_membership",
    )
    _key: Final = AuthObject.team_membership_reservation(user_id=user_id, team_id=team_id)
    if membership is None:
        await user_api_key_cache.async_set_cache(
            key=_key,
            value=NO_TEAM_MEMBERSHIP_SENTINEL,
            ttl=get_management_object_ttl(user_api_key_cache),
        )
    else:
        await user_api_key_cache.async_set_cache(
            key=_key,
            value=membership,
            model_type=LiteLLM_TeamMembership,
        )
    return membership


@with_service_target(AUTH_OBJECTS_TARGET)
async def _load_team_membership_on_cache_miss(
    user_id: str,
    team_id: str,
    cache_key: AuthObject,
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
    parent_otel_span: Span | None,
    proxy_logging_obj: ProxyLogging | None,
) -> LiteLLM_TeamMembership | None:
    redis_cached: Final = await _raw_cache(user_api_key_cache).async_get_cache(key=cache_key)
    redis_membership: Final = _membership_from_cached_payload(redis_cached)
    if not isinstance(redis_membership, _TeamMembershipCacheMiss):
        return redis_membership

    return await _fetch_team_membership_from_db(
        user_id=user_id,
        team_id=team_id,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        parent_otel_span=parent_otel_span,
        proxy_logging_obj=proxy_logging_obj,
    )


@with_service_target(AUTH_OBJECTS_TARGET)
async def get_team_membership(
    user_id: str,
    team_id: str,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    parent_otel_span: Span | None = None,
    proxy_logging_obj: ProxyLogging | None = None,
    *,
    check_db_only: bool = False,
) -> Optional["LiteLLM_TeamMembership"]:
    """
    Returns team membership object if user is member of team.

    Do a isolated check for team membership vs. doing a combined key + team + user + team-membership check, as key might come in frequently for different users/teams. Larger call will slowdown query time. This way we get to cache the constant (key/team/user info) and only update based on the changing value (team membership).
    """
    if user_id is None or team_id is None:
        return None

    _key: Final = AuthObject.team_membership_reservation(user_id=user_id, team_id=team_id)

    if check_db_only or strict_cache_refill():
        if prisma_client is None:
            _raise_no_db_connected()
        return await _fetch_team_membership_from_db(
            user_id=user_id,
            team_id=team_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            parent_otel_span=parent_otel_span,
            proxy_logging_obj=proxy_logging_obj,
            use_writer=True,
        )

    l1_cached: Final = await _raw_cache(user_api_key_cache).async_get_cache(key=_key, local_only=True)
    l1_membership: Final = _membership_from_cached_payload(l1_cached)
    if not isinstance(l1_membership, _TeamMembershipCacheMiss):
        return l1_membership

    inflight: Final[object] = _team_membership_inflight.get(_key)
    if isinstance(inflight, asyncio.Task):
        return _membership_from_shared_load(await asyncio.shield(inflight))

    if prisma_client is None:
        _raise_no_db_connected()

    task: Final = asyncio.ensure_future(
        _load_team_membership_on_cache_miss(
            user_id=user_id,
            team_id=team_id,
            cache_key=_key,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            parent_otel_span=parent_otel_span,
            proxy_logging_obj=proxy_logging_obj,
        )
    )
    _team_membership_inflight[_key] = task

    def _clear_inflight(_done: object) -> None:
        if _team_membership_inflight.get(_key) is task:
            _team_membership_inflight.pop(_key, None)

    task.add_done_callback(_clear_inflight)
    return _membership_from_shared_load(await asyncio.shield(task))


def _should_check_db(key: str, last_db_access_time: LimitedSizeOrderedDict, db_cache_expiry: int) -> bool:
    """
    Prevent calling db repeatedly for items that don't exist in the db.
    """
    current_time: Final = time.time()
    # if key doesn't exist in last_db_access_time -> check db
    if key not in last_db_access_time or last_db_access_time[key][0] is not None:
        return True
    elif last_db_access_time[key][0] is None:
        if current_time - last_db_access_time[key][1] >= db_cache_expiry:
            return True
    return False


def _user_db_access_key(user_id: str) -> str:
    return f"user_id:{user_id}"


def forget_missing_user(user_id: str) -> None:
    _forget_db_access(key=_user_db_access_key(user_id), last_db_access_time=last_db_access_time)


def _forget_db_access(key: str, last_db_access_time: LimitedSizeOrderedDict) -> None:
    last_db_access_time.pop(key, None)


def _update_last_db_access_time(key: str, value: object | None, last_db_access_time: LimitedSizeOrderedDict):
    if value is not None:
        _forget_db_access(key=key, last_db_access_time=last_db_access_time)
        return
    last_db_access_time[key] = (None, time.time())


ROLE_BASED_PERMISSIONS_ADAPTER: Final[TypeAdapter[list[RoleBasedPermissions]]] = TypeAdapter(list[RoleBasedPermissions])


def read_email_verified(value: object) -> bool | None:
    """Some identity providers send `email_verified` as the string "true" or "false"."""
    if isinstance(value, bool):
        return value
    return str_to_bool(value) if isinstance(value, str) else None


def escape_ilike(value: str) -> str:
    """Prisma runs an insensitive `equals` as ILIKE, where `%` and `_` are wildcards and `\\` escapes them."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _email_fallback_links_any_user() -> bool:
    return str_to_bool(os.environ.get("LITELLM_EMAIL_FALLBACK_LINKS_ANY_USER")) is True


async def find_sso_user_read_only(
    prisma_client: PrismaClient, user_id: str, user_email: str | None, email_verified: bool | None
) -> LiteLLM_UserTable | None:
    return await bounded_db_lookup(
        UserRepository(prisma_client).resolve_for_auth(
            user_id,
            sso_user_id=user_id,
            user_email=user_email,
            email_verified=email_verified,
            links_any_user=_email_fallback_links_any_user(),
            use_writer=True,
            read_only=True,
        ),
        name="user",
    )


async def email_belongs_to_another_user(prisma_client: PrismaClient, user_email: str, user_id: str) -> bool:
    if _email_fallback_links_any_user():
        return False
    return await bounded_db_lookup(
        UserRepository(prisma_client).email_belongs_to_another_user(user_email, user_id), name="user"
    )


@with_service_target(AUTH_OBJECTS_TARGET)
async def _backfill_null_user_email(
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    user_row: LiteLLM_UserTable,
    user_email: str | None,
) -> LiteLLM_UserTable:
    if user_email is None or user_row.user_email is not None or prisma_client is None:
        return user_row
    in_use_key: Final = f"{user_row.user_id}:{user_email.casefold()}"
    if not _should_check_db(
        key=in_use_key, last_db_access_time=email_in_use_checked_at, db_cache_expiry=db_cache_expiry
    ):
        return user_row
    _update_last_db_access_time(key=in_use_key, value=None, last_db_access_time=email_in_use_checked_at)
    stored_email: Final = await UserRepository(prisma_client).backfill_email(
        user_row.user_id, user_email, links_any_user=_email_fallback_links_any_user()
    )
    if stored_email is None:
        return user_row
    updated_row: Final = user_row.model_copy(update={"user_email": stored_email})
    await user_api_key_cache.async_set_cache(
        key=AuthObject.user(user_row.user_id),
        value=updated_row,
        model_type=LiteLLM_UserTable,
        ttl=get_management_object_ttl(user_api_key_cache),
    )
    return updated_row


@log_db_metrics
@with_service_target(AUTH_OBJECTS_TARGET)
async def get_user_object(
    user_id: str | None,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    user_id_upsert: bool,
    parent_otel_span: Span | None = None,
    proxy_logging_obj: ProxyLogging | None = None,
    sso_user_id: str | None = None,
    user_email: str | None = None,
    check_db_only: bool | None = None,
    email_verified: bool | None = None,
) -> LiteLLM_UserTable | None:
    """
    - Check if user id in proxy User Table
    - if valid, return LiteLLM_UserTable object with defined limits
    - if not, then raise an error
    """

    if user_id is None:
        return None

    # check if in cache
    if not check_db_only:
        cached_user_obj: Final = await user_api_key_cache.async_get_cache(
            key=AuthObject.user(user_id),
            model_type=LiteLLM_UserTable,
        )
        if cached_user_obj is not None:
            return await _backfill_null_user_email(
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                user_row=cached_user_obj,
                user_email=user_email,
            )
    # else, check db
    if prisma_client is None:
        raise Exception("No db connected")
    try:
        db_access_time_key: Final = _user_db_access_key(user_id)
        should_check_db: Final = (
            bool(check_db_only)
            or strict_cache_refill()
            or _should_check_db(
                key=db_access_time_key,
                last_db_access_time=last_db_access_time,
                db_cache_expiry=db_cache_expiry,
            )
        )

        if should_check_db:
            _response = await bounded_db_lookup(
                UserRepository(prisma_client).resolve_for_auth(
                    user_id,
                    sso_user_id=sso_user_id,
                    user_email=user_email,
                    email_verified=email_verified,
                    links_any_user=_email_fallback_links_any_user(),
                    use_writer=bool(check_db_only) or strict_cache_refill(),
                ),
                name="user",
            )
        else:
            _response = None

        if _response is None and user_id_upsert:
            from litellm.proxy.management_endpoints.internal_user_endpoints import (
                add_new_user_to_default_team,
                check_if_default_team_set,
            )
            from litellm.proxy.management_helpers.utils import initial_budget_windows_json

            default_params: Final = _default_internal_user_params()
            defaults: Final = NewUserDefaults.model_validate(default_params)
            unstored: Final = unstored_default_keys(default_params)
            if unstored:
                verbose_proxy_logger.warning(
                    "default_internal_user_params keys not stored on a user created at sign-in: %s",
                    ", ".join(unstored),
                )
            inserted: Final = await UserRepository(prisma_client).insert_for_auth(
                user_id,
                sso_user_id=sso_user_id,
                user_email=user_email,
                links_any_user=_email_fallback_links_any_user(),
                defaults=defaults,
                budget_reset_at=(
                    None
                    if defaults.budget_duration is None
                    else get_budget_reset_time(budget_duration=defaults.budget_duration)
                ),
                budget_limits_json=(
                    initial_budget_windows_json(default_params["budget_limits"])
                    if "budget_limits" in default_params
                    else None
                ),
            )
            if inserted.user is None:
                raise UserNotFoundError(user_id=user_id)

            default_teams: Final = check_if_default_team_set() if inserted.created else None
            if default_teams:
                await add_new_user_to_default_team(
                    user_id=user_id,
                    user_email=inserted.user.user_email,
                    user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
                    teams=default_teams,
                    prisma_client=prisma_client,
                )
            _response = inserted.user
        elif _response is None:
            if should_check_db:
                _update_last_db_access_time(
                    key=db_access_time_key,
                    value=None,
                    last_db_access_time=last_db_access_time,
                )
            raise UserNotFoundError(user_id=user_id)

        _response = await _backfill_null_user_email(
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            user_row=_response,
            user_email=user_email,
        )
        response_dict: Final = _response.model_dump()

        # save the user object to cache
        await user_api_key_cache.async_set_cache(
            key=AuthObject.user(user_id),
            value=_response,
            model_type=LiteLLM_UserTable,
            ttl=get_management_object_ttl(user_api_key_cache),
        )

        # save to db access time
        _update_last_db_access_time(
            key=db_access_time_key,
            value=response_dict,
            last_db_access_time=last_db_access_time,
        )

        return _response
    except UserNotFoundError:
        raise
    except Exception as e:
        _log_budget_lookup_failure("user", e)
        raise _user_read_failure(user_id=user_id, error=e)


def _user_read_failure(user_id: str, error: Exception) -> Exception:
    if PrismaDBExceptionHandler.is_database_service_unavailable_error(error):
        return error
    return ValueError(
        f"User doesn't exist in db. 'user_id'={user_id}. Create user via `/user/new` call. Got error - {error}"
    )


@with_service_target(AUTH_OBJECTS_TARGET)
async def _cache_management_object(
    key: AuthObject,
    value: BaseModel | Mapping[str, object],
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging | None,
    *,
    model_type: type[BaseModel],
):
    """
    Persist management objects via ``UserApiKeyCache`` (in-memory + optional Redis).

    ``UserApiKeyCache`` serializes with ``model_type`` so Redis and in-memory stay aligned.
    """
    await user_api_key_cache.async_set_cache(
        key=key,
        value=value,
        model_type=model_type,
        ttl=get_management_object_ttl(user_api_key_cache),
    )


@with_service_target(AUTH_OBJECTS_TARGET)
async def cache_team_object(
    team_id: str,
    team_table: LiteLLM_TeamTableCachedObj,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging | None,
) -> None:
    ## CACHE REFRESH TIME!
    team_table.last_refreshed_at = time.time()

    key: Final = AuthObject.team(team_id)
    usage_cache: Final = None if proxy_logging_obj is None else proxy_logging_obj.internal_usage_cache.dual_cache
    # On a shared Redis the write below replaces the team entry and the alias DEL below removes the alias entry
    # for both caches, so the usage cache only has its own memory to clear.
    redis_shared: Final = usage_cache is not None and usage_cache.redis_cache is user_api_key_cache.redis_connection

    await _invalidate_usage_cache_entry(usage_cache, key.key, redis_shared=redis_shared, stale="team object")

    # team_id is the table primary key — guaranteed unique, safe to write.
    await _cache_management_object(
        key=key,
        value=team_table,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
        model_type=LiteLLM_TeamTableCachedObj,
    )

    # Invalidate the alias-keyed cache so the JWT auth path with
    # `team_alias_jwt_field` (which reads via `get_team_object_by_alias`)
    # doesn't keep serving the pre-mutation team after every team-write
    # endpoint (team_model_add, team_model_delete, update_team, etc.).
    #
    # Why DELETE and not WRITE: `team_alias` has no UNIQUE constraint in
    # schema.prisma. Writing this cache from the generic refresh path
    # would let a team admin who renamed their team to collide with
    # another team's alias silently overwrite the cached team for
    # JWT-by-alias auth (veria-ai review on #28739). Deleting forces the
    # next reader through `get_team_object_by_alias`, which DOES enforce
    # uniqueness (len(teams) > 1 raises HTTPException) before populating
    # the cache from a verified single row.
    if team_table.team_alias:
        alias_key: Final = AuthObject.team_alias(team_table.team_alias).key
        try:
            pipelined_delete: Final = user_api_key_cache.declare_delete(alias_key)
            if pipelined_delete is None:
                await user_api_key_cache.async_delete_cache(key=alias_key)
            else:
                await pipelined_delete
        except Exception as e:  # noqa: BLE001  # best-effort invalidation: any cache backend error must not fail the mutation
            verbose_proxy_logger.warning(
                "Failed to invalidate cached team alias entry %s; "
                "a stale team object may be served until its TTL expires: %s",
                alias_key,
                e,
            )
        await _invalidate_usage_cache_entry(usage_cache, alias_key, redis_shared=redis_shared, stale="team alias")


_cache_team_object: Final = cache_team_object


@with_service_target(SPEND_COUNTERS_TARGET)
async def _invalidate_usage_cache_entry(
    usage_cache: DualCache | None,
    key: str,
    *,
    redis_shared: bool,
    stale: str,
) -> None:
    if usage_cache is None:
        return
    try:
        if redis_shared:
            usage_cache.in_memory_cache.delete_cache(key)
        else:
            await usage_cache.async_delete_cache(key=key)
    except Exception as e:  # noqa: BLE001  # best-effort invalidation: any cache backend error must not fail the write
        verbose_proxy_logger.warning(
            "Failed to invalidate internal usage cache entry %s; a stale %s may be served until its TTL expires: %s",
            key.replace("\r", "").replace("\n", ""),
            stale,
            e,
        )


async def await_inflight_team_membership_load(user_id: str, team_id: str) -> None:
    """Wait for a membership load already reading the DB, so a load that read the row before a
    write committed cannot re-cache the old row after the write's eviction."""
    inflight: Final[object] = _team_membership_inflight.pop(
        AuthObject.team_membership_reservation(user_id=user_id, team_id=team_id), None
    )
    if isinstance(inflight, asyncio.Task) and inflight is not asyncio.current_task():
        await asyncio.wait((inflight,))


@with_service_target(SPEND_COUNTERS_TARGET)
async def invalidate_team_member_spend_state(
    user_id: str,
    team_id: str,
    user_api_key_cache: UserApiKeyCache,
    new_spend: float | None = None,
) -> None:
    """
    Clear every cached read path for one team member's budget so a spend
    reset or a raised cap takes effect on the next request instead of
    waiting on the membership cache's TTL.

    Two independently-keyed cache entries hold the same LiteLLM_TeamMembership
    row: user_api_key_auth.py's admission check writes ``{team_id}_{user_id}``,
    while budget_reservation.py's pre-call reservation and auth_checks.py's own
    get_team_membership() (used by _check_team_member_budget) both write
    ``team_membership:{user_id}:{team_id}``. Both formats must be invalidated
    explicitly; writing one does not refresh the other. All keys are also
    broadcast (LIT-3803): each worker's own in-memory copy (membership object,
    spend counter, or the counter's own short-TTL DB-floor marker) survives
    eviction elsewhere until its TTL, so the handling worker alone clearing its
    copy leaves every other worker still enforcing the pre-reset budget.

    ``new_spend`` is only passed by reset_team_member_spend_fn, which knows the
    exact post-reset value: it is SET everywhere (matching /key/{key}/reset_spend's
    own precedent) rather than deleted, so a worker's next read reflects it
    directly instead of re-deriving it through a DB reseed. team_member_update
    only changes the budget cap, not the tracked spend, so it passes no
    new_spend; the live spend counter is untouched in that case (deleting it
    would force a reseed from the DB's own spend column, which lags the live
    counter via periodic batch writes, briefly under-enforcing the raised cap
    against a spend value lower than what was actually tracked) and only the
    membership caches carrying the new cap are invalidated.

    The floor marker (``spend_db_floor:``, proxy_server.py's
    _authoritative_floor_spend) caches the pre-reset DB spend for
    SPEND_DB_FLOOR_CACHE_TTL_SECONDS; left stale after a real reset, a request
    landing on the pod that cached it can read that higher floor and raise the
    counter right back above the just-reset spend. It is overwritten here with
    the post-reset floor (not merely deleted) and _authoritative_floor_spend
    re-checks the marker after its DB read, so a floor read already in flight
    on this pod when the reset commits cannot clobber it with the pre-reset
    value. Both keys are broadcast as SETs carrying new_spend, not deletes:
    every subscriber (remote pods AND this pod's own, which receives its own
    message) writes the post-reset value, so the self-delivered message cannot
    erase the guard just written here.

    Raises HTTPException(503) if Redis still holds the stale pre-reset counter
    after both the SET and the fallback DELETE fail: budget checks read Redis
    first, so returning success would leave the old value authoritative for
    every worker despite the DB write having committed.
    """
    from litellm.proxy.common_utils.cache_invalidation_pubsub import (
        evict_and_broadcast,
        publish_cache_invalidation,
    )

    await await_inflight_team_membership_load(user_id=user_id, team_id=team_id)

    if new_spend is not None:
        from litellm.proxy.proxy_server import (
            SPEND_DB_FLOOR_CACHE_TTL_SECONDS,
            spend_counter_cache,
            spend_counter_store,
        )

        spend_counter_key: Final = team_member_counter(user_id, team_id)
        spend_db_floor_key: Final = f"spend_db_floor:{spend_counter_key}"

        try:
            await spend_counter_store.set(spend_counter_key, new_spend, ttl=60)
        except Exception as e:  # noqa: BLE001  # fall back to deleting the stale entry before giving up
            verbose_proxy_logger.warning(
                "Failed to set spend counter %s in Redis after reset: %s; deleting it instead so the next "
                "read reseeds from the DB rather than keeping the stale pre-reset value authoritative",
                spend_counter_key,
                e,
            )
            try:
                await spend_counter_store.delete((spend_counter_key,))
            except Exception:  # noqa: BLE001  # stale value now authoritative in Redis; surface instead of reporting success
                verbose_proxy_logger.warning(
                    "Failed to delete stale spend counter %s in Redis after a failed reset write",
                    spend_counter_key,
                    exc_info=True,
                )
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail={
                        "error": "Spend was reset in the database, but Redis is unreachable and still "
                        "holds the pre-reset counter. Retry once Redis is reachable."
                    },
                ) from e
            spend_counter_store.set_local(spend_counter_key, new_spend, ttl=60)

        spend_counter_cache.in_memory_cache.set_cache(
            key=spend_db_floor_key,
            value=new_spend,
            ttl=SPEND_DB_FLOOR_CACHE_TTL_SECONDS,
        )
        await publish_cache_invalidation(cache_key=spend_counter_key, new_value=new_spend, ttl=60)
        await publish_cache_invalidation(
            cache_key=spend_db_floor_key,
            new_value=new_spend,
            ttl=SPEND_DB_FLOOR_CACHE_TTL_SECONDS,
        )

    await evict_and_broadcast(
        cache_keys=(
            AuthObject.team_membership(team_id=team_id, user_id=user_id).key,
            AuthObject.team_membership_reservation(user_id=user_id, team_id=team_id).key,
        ),
        user_api_key_cache=user_api_key_cache,
    )


@with_service_target(AUTH_OBJECTS_TARGET)
async def delete_cache_team_object(
    team_id: str,
    team_alias: str | None,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging | None,
) -> None:
    """
    Evict both keys `_cache_team_object` writes.

    `get_team_object` reads the id key and the JWT `team_alias_jwt_field` path reads the alias key,
    so leaving either behind keeps a deleted team resolvable for auth until its TTL expires.

    Mirrors `delete_cached_project_object`: evicting locally only reaches the worker handling the
    delete, so every key is also broadcast to drop the other workers' in-memory copies.

    Eviction is best-effort, matching `_cache_team_object`. `delete_team` calls this after the team
    rows are already gone, so letting an unreachable cache backend raise here would fail a request
    whose delete has committed.
    """
    keys: Final = (
        AuthObject.team(team_id).key,
        *((AuthObject.team_alias(team_alias).key,) if team_alias else ()),
        AuthObject.customer_app("team", team_id).key,
    )

    for key in keys:
        try:
            user_api_key_cache.delete_cache(key=key)

            ## UPDATE REDIS CACHE ##
            if proxy_logging_obj is not None:
                await proxy_logging_obj.internal_usage_cache.dual_cache.async_delete_cache(key=key)
        except Exception as e:  # noqa: BLE001  # best-effort invalidation: any cache backend error must not abort the delete
            verbose_proxy_logger.warning(
                "Failed to invalidate cached team entry %s on delete; "
                "a deleted team may be served until its TTL expires: %s",
                key,
                e,
            )
        await publish_cache_invalidation(cache_key=key)


async def cache_key_object(
    hashed_token: str,
    user_api_key_obj: UserAPIKeyAuth,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging | None,
) -> None:
    key: Final = AuthObject.virtual_key(hashed_token)

    ## CACHE REFRESH TIME
    user_api_key_obj.last_refreshed_at = time.time()

    cached_key_obj: Final = copy_user_api_key_auth_for_cache(user_api_key_obj=user_api_key_obj)
    await _cache_management_object(
        key=key,
        value=cached_key_obj,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
        model_type=UserAPIKeyAuth,
    )


_cache_key_object: Final = cache_key_object


@with_service_target(AUTH_OBJECTS_TARGET)
async def delete_cache_key_object(
    hashed_token: str,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging | None,
) -> None:
    """
    Evict one key object, best-effort, matching `delete_cache_team_object` and
    `delete_cache_key_objects`.

    Every caller runs this after its own write has already committed, and the in-memory entry is
    dropped before the Redis round trip. Letting a cache-backend error raise here therefore reports
    failure for work that succeeded without making the cache any less stale; the leftover Redis
    entry expires at its TTL either way.

    Also broadcasts the eviction to every other worker (LIT-3803): auth serves this object
    cache-first with no freshness check, so a worker that never receives the broadcast keeps
    admitting requests against the pre-mutation object (e.g. a just-reset spend) until its own
    copy's TTL expires.
    """
    key: Final = hashed_token

    try:
        user_api_key_cache.delete_cache(key=key)

        ## UPDATE REDIS CACHE ##
        if proxy_logging_obj is not None:
            await proxy_logging_obj.internal_usage_cache.dual_cache.async_delete_cache(key=key)
    except Exception as e:  # noqa: BLE001  # best-effort: a cache error must not fail a committed write
        verbose_proxy_logger.warning(
            "Failed to invalidate cached key entry %s; a stale key object may be served until its TTL expires: %s",
            key,
            e,
        )

    await publish_cache_invalidation(cache_key=key)
    await evict_and_broadcast((AuthObject.customer_app_key_resource(hashed_token).key,), user_api_key_cache)
    await evict_budget_windows_absent_marker(entity_type=Litellm_EntityType.KEY, entity_id=hashed_token)


_delete_cache_key_object: Final = delete_cache_key_object


async def evict_budget_windows_absent_marker(entity_type: Litellm_EntityType, entity_id: str) -> None:
    from litellm.proxy.proxy_server import budget_windows_absent_cache, budget_windows_absent_cache_key

    marker: Final = budget_windows_absent_cache_key(entity_type.value, entity_id)
    budget_windows_absent_cache.delete_cache(marker)
    await publish_cache_invalidation(cache_key=marker)


async def delete_cache_key_objects(
    hashed_tokens: Sequence[str],
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging | None,
) -> None:
    """
    Evict a batch of deleted key objects here and on every other worker. Auth resolves a cached key
    object without re-reading its team, so a key left cached after its row is gone keeps buying
    access until its TTL expires.

    Best-effort per key: the rows are already deleted by the time this runs, so an unreachable
    cache backend must not abort the caller partway through its own cascade.

    Every token is dropped from this worker's memory first, then from the auth cache's Redis layer,
    so a deleted key stops authenticating here the instant its rows are gone instead of refilling
    from Redis on the next miss. Every other worker then gets the eviction in one pipelined
    broadcast: a publish per key would pass the publisher's pending cap on a bulk delete, and the
    dropped keys would keep authenticating there until their TTL. The internal usage cache is not
    an auth refill source, so its batch delete runs beside that chain and a hung Redis costs one
    bounded wait there instead of another in line.
    """
    keys: Final = (*hashed_tokens, *(AuthObject.customer_app_key_resource(token).key for token in hashed_tokens))
    evict_local(cache_keys=keys, user_api_key_cache=user_api_key_cache)
    usage_eviction: Final = (
        ()
        if proxy_logging_obj is None
        else (evict_shared(cache_keys=hashed_tokens, cache=proxy_logging_obj.internal_usage_cache.dual_cache),)
    )
    _ = await asyncio.gather(
        _evict_auth_cache_then_broadcast(hashed_tokens=keys, user_api_key_cache=user_api_key_cache),
        *usage_eviction,
    )


async def _evict_auth_cache_then_broadcast(hashed_tokens: Sequence[str], user_api_key_cache: UserApiKeyCache) -> None:
    await evict_shared(cache_keys=hashed_tokens, cache=user_api_key_cache)
    await broadcast_evictions(cache_keys=hashed_tokens)


class _TeamNotFoundDetail(TypedDict):
    error: ReadOnly[str]


class TeamNotFoundError(HTTPException):
    """The team row is provably absent, as opposed to merely unreadable."""

    def __init__(self, team_id: str) -> None:
        detail: Final[_TeamNotFoundDetail] = {
            "error": f"Team doesn't exist in db. Team={team_id}. Create team via `/team/new` call."
        }
        super().__init__(status_code=404, detail=detail)


class ObjectPermissionNotFoundError(HTTPException):
    """The object permission row is provably absent, as opposed to merely unreadable."""

    def __init__(self) -> None:
        super().__init__(status_code=403, detail="Referenced object permission does not exist")


class AccessGroupNotFoundError(HTTPException):
    """The access group row is provably absent, as opposed to merely unreadable. ``get_access_object``
    reports every failure as a 404, so a group that was never created and a database that would not
    answer look the same to its callers. Policy code that must not treat a degraded read as a definitive
    answer keys on this subclass. It stays a 404 with the same detail, so every other caller is unaffected."""

    def __init__(self, access_group_id: str) -> None:
        super().__init__(
            status_code=404,
            detail={"error": f"Access group doesn't exist in db. Access group={access_group_id}."},
        )


async def _find_team_retrying_a_lost_connection(
    team_id: str, prisma_client: PrismaClient, *, use_writer: bool
) -> LiteLLM_TeamTableCachedObj | None:
    teams: Final = TeamRepository(prisma_client)
    try:
        return await teams.find_with_model_aliases(team_id, use_writer=use_writer)
    except RustDatabaseFailure as error:
        if error.kind != "unreachable":
            raise
        verbose_proxy_logger.warning("Team read lost its database connection, retrying once: %s", error)
    return await teams.find_with_model_aliases(team_id, use_writer=use_writer)


def _remember_the_writer_has_team(team_id: str) -> None:
    if team_id in _teams_seen_on_the_writer:
        del _teams_seen_on_the_writer[team_id]
    _teams_seen_on_the_writer[team_id] = time.monotonic_ns()


def _forget_a_team_the_writer_lacked_when_asked(team_id: str, asked_at: int) -> None:
    if team_id in _teams_seen_on_the_writer and _teams_seen_on_the_writer[team_id] < asked_at:
        del _teams_seen_on_the_writer[team_id]


async def _find_team(
    team_id: str, prisma_client: PrismaClient, *, use_writer: bool
) -> LiteLLM_TeamTableCachedObj | None:
    asked_at: Final = time.monotonic_ns()
    async with db_span("_get_team_db_check", "LiteLLM_TeamTable"):
        stored: Final = await bounded_db_lookup(
            _find_team_retrying_a_lost_connection(team_id, prisma_client, use_writer=use_writer), name="team"
        )
    if stored is not None:
        _remember_the_writer_has_team(team_id)
    elif use_writer:
        _forget_a_team_the_writer_lacked_when_asked(team_id, asked_at)
    return stored


def _the_replica_may_lag_on_a_team_the_writer_had(team_id: str, prisma_client: PrismaClient) -> bool:
    return team_id in _teams_seen_on_the_writer and isinstance(prisma_client.db, RoutingPrismaWrapper)


async def _find_team_on_the_writer_when_the_replica_misses_one_it_had(
    team_id: str, prisma_client: PrismaClient, *, use_writer: bool
) -> LiteLLM_TeamTableCachedObj | None:
    stored: Final = await _find_team(team_id, prisma_client, use_writer=use_writer)
    if stored is not None or use_writer or not _the_replica_may_lag_on_a_team_the_writer_had(team_id, prisma_client):
        return stored
    return await _find_team(team_id, prisma_client, use_writer=True)


async def _get_team_db_check(
    team_id: str, prisma_client: PrismaClient, team_id_upsert: bool | None = None, *, use_writer: bool = False
) -> LiteLLM_TeamTableCachedObj | None:
    stored: Final = await _find_team_on_the_writer_when_the_replica_misses_one_it_had(
        team_id, prisma_client, use_writer=use_writer
    )
    if stored is not None or not team_id_upsert:
        return stored
    return await _create_team_or_read_it_from_the_writer(team_id, prisma_client)


async def _create_team_or_read_it_from_the_writer(
    team_id: str, prisma_client: PrismaClient
) -> LiteLLM_TeamTableCachedObj:
    from litellm.proxy.management_endpoints.team_endpoints import new_team

    try:
        created_team_dict: Final = await new_team(
            data=NewTeamRequest(team_id=team_id),
            http_request=Request(scope={"type": "http"}),
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
        )
    except Exception as error:
        on_writer: Final = await _find_team_on_the_writer_after_a_failed_create(team_id, prisma_client, error)
        if on_writer is None:
            raise
        return on_writer
    _remember_the_writer_has_team(team_id)
    return LiteLLM_TeamTableCachedObj.model_validate(created_team_dict)


async def _find_team_on_the_writer_after_a_failed_create(
    team_id: str, prisma_client: PrismaClient, create_error: Exception
) -> LiteLLM_TeamTableCachedObj | None:
    try:
        on_writer: Final = await _find_team(team_id, prisma_client, use_writer=True)
    except Exception as read_error:  # noqa: BLE001  # best-effort read: its failure must not hide the create error
        verbose_proxy_logger.warning(
            "Could not create claimed team %s: %s, and could not read it on the writer: %s",
            team_id,
            create_error,
            read_error,
        )
        return None
    if on_writer is None:
        verbose_proxy_logger.warning("Could not create claimed team %s: %s", team_id, create_error)
    return on_writer


async def _get_team_object_from_user_api_key_cache(
    team_id: str,
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
    last_db_access_time: LimitedSizeOrderedDict,
    db_cache_expiry: int,
    proxy_logging_obj: ProxyLogging | None,
    key: str,
    team_id_upsert: bool | None = None,
    use_writer: bool = False,
) -> LiteLLM_TeamTableCachedObj:
    db_access_time_key: Final = key
    should_check_db: Final = _should_check_db(
        key=db_access_time_key,
        last_db_access_time=last_db_access_time,
        db_cache_expiry=db_cache_expiry,
    )
    if should_check_db:
        response = await _get_team_db_check(
            team_id=team_id,
            prisma_client=prisma_client,
            team_id_upsert=team_id_upsert,
            use_writer=use_writer or strict_cache_refill(),
        )
        # The database answered and the row is not there. Distinct from every
        # other failure here, which leaves the team's grant unknown.
        if response is None:
            raise TeamNotFoundError(team_id=team_id)
    else:
        response = None

    if response is None:
        raise Exception

    _response: Final = response

    # Load object_permission if object_permission_id exists but object_permission is not loaded
    if _response.object_permission_id and not _response.object_permission:
        try:
            _response.object_permission = await get_object_permission(
                object_permission_id=_response.object_permission_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                parent_otel_span=None,
                proxy_logging_obj=proxy_logging_obj,
                check_db_only=use_writer,
            )
        except Exception as e:
            if use_writer or strict_cache_refill():
                raise
            verbose_proxy_logger.debug(
                "Failed to load object_permission for team %s with object_permission_id=%s: %s",
                team_id,
                _response.object_permission_id,
                e,
            )

    # save the team object to cache
    await cache_team_object(
        team_id=team_id,
        team_table=_response,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )

    # save to db access time
    _update_last_db_access_time(
        key=db_access_time_key,
        value=_response,
        last_db_access_time=last_db_access_time,
    )

    return _response


@with_service_target(AUTH_OBJECTS_TARGET)
async def get_team_object_from_cache(
    key: AuthObject,
    user_api_key_cache: UserApiKeyCache,
    parent_otel_span: Span | None,
    *,
    for_auth: bool = False,
    auth_user_id: str | None = None,
) -> LiteLLM_TeamTableCachedObj | None:
    if for_auth:
        return await user_api_key_cache.get_auth_team(key, auth_user_id)
    decoded: Final = await user_api_key_cache.async_get_cache(
        key=key,
        model_type=LiteLLM_TeamTableCachedObj,
    )
    return decoded


_get_team_object_from_cache: Final = get_team_object_from_cache


@dataclass(frozen=True, slots=True)
class TeamReadFailed:
    error: Exception


async def read_team(
    team_id: str,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    parent_otel_span: Span | None = None,
    proxy_logging_obj: ProxyLogging | None = None,
    check_cache_only: bool | None = None,
    check_db_only: bool | None = None,
    team_id_upsert: bool | None = None,
    *,
    for_auth: bool = False,
    auth_user_id: str | None = None,
) -> LiteLLM_TeamTableCachedObj | TeamReadFailed:
    if prisma_client is None:
        raise Exception("No DB Connected. See - https://docs.litellm.ai/docs/proxy/virtual_keys")

    # check if in cache
    key: Final = AuthObject.team(team_id)

    if not check_db_only:
        cached_team_obj: Final = await get_team_object_from_cache(
            key=key,
            user_api_key_cache=user_api_key_cache,
            parent_otel_span=parent_otel_span,
            for_auth=for_auth,
            auth_user_id=auth_user_id,
        )

        if cached_team_obj is not None:
            return cached_team_obj

        if check_cache_only:
            raise HTTPException(
                status_code=404,
                detail={"error": f"Team doesn't exist in cache + check_cache_only=True. Team={team_id}."},
            )

    # else, check db
    try:
        team: Final = await _get_team_object_from_user_api_key_cache(
            team_id=team_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
            last_db_access_time=last_db_access_time,
            db_cache_expiry=db_cache_expiry,
            key=key.key,
            team_id_upsert=team_id_upsert,
            use_writer=bool(check_db_only),
        )
        if not for_auth:
            return team
        member: Final = (
            next((member for member in team.members_with_roles if member.user_id == auth_user_id), None)
            if auth_user_id is not None
            else None
        )
        return team.model_copy(
            update={"members_with_roles": [] if member is None else [member], "members": [], "admins": []}
        ).model_copy(deep=True)
    except TeamNotFoundError:
        raise
    except Exception as error:
        return TeamReadFailed(error)


async def get_team_object(
    team_id: str,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    parent_otel_span: Span | None = None,
    proxy_logging_obj: ProxyLogging | None = None,
    check_cache_only: bool | None = None,
    check_db_only: bool | None = None,
    team_id_upsert: bool | None = None,
    *,
    for_auth: bool = False,
    auth_user_id: str | None = None,
) -> LiteLLM_TeamTableCachedObj:
    """
    - Check if team id in proxy Team Table
    - if valid, return LiteLLM_TeamTable object with defined limits
    - if not, then raise an error

    Raises:
        - HTTPException: If team doesn't exist in db or cache (status_code=404)
    """
    read: Final = await read_team(
        team_id=team_id,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        parent_otel_span=parent_otel_span,
        proxy_logging_obj=proxy_logging_obj,
        check_cache_only=check_cache_only,
        check_db_only=check_db_only,
        team_id_upsert=team_id_upsert,
        for_auth=for_auth,
        auth_user_id=auth_user_id,
    )
    if isinstance(read, TeamReadFailed):
        raise HTTPException(
            status_code=503,
            detail="Team policy is unavailable",
        ) from read.error
    return read


@with_service_target(AUTH_OBJECTS_TARGET)
async def cache_access_object(
    access_group_id: str,
    access_group_table: LiteLLM_AccessGroupTable,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging | None = None,
) -> None:
    key: Final = AuthObject.access_group(access_group_id)
    await user_api_key_cache.async_set_cache(
        key=key,
        value=access_group_table,
        model_type=LiteLLM_AccessGroupTable,
        ttl=DEFAULT_ACCESS_GROUP_CACHE_TTL,
    )


_cache_access_object: Final = cache_access_object


@with_service_target(AUTH_OBJECTS_TARGET)
async def delete_cache_access_object(
    access_group_id: str,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging | None = None,
) -> None:
    key: Final = AuthObject.access_group(access_group_id).key

    await evict_and_broadcast(cache_keys=(key,), user_api_key_cache=user_api_key_cache)

    ## UPDATE REDIS CACHE ##
    if proxy_logging_obj is not None:
        await proxy_logging_obj.internal_usage_cache.dual_cache.async_delete_cache(key=key)


_delete_cache_access_object: Final = delete_cache_access_object


@with_service_target(AUTH_OBJECTS_TARGET)
async def get_access_object(
    access_group_id: str,
    prisma_client: DatabaseClient | None,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging | None = None,
    *,
    check_db_only: bool = False,
) -> LiteLLM_AccessGroupTable:
    """
    - Check if access_group_id in proxy AccessGroupTable
    - Checks cache first unless authoritative writer admission is requested
    - if valid, return LiteLLM_AccessGroupTable object
    - if not, then raise an error

    Raises:
        - HTTPException: If access group doesn't exist in db or cache (status_code=404)
    """
    if prisma_client is None:
        raise Exception("No DB Connected. See - https://docs.litellm.ai/docs/proxy/virtual_keys")

    key: Final = AuthObject.access_group(access_group_id)
    fails_closed: Final = check_db_only or strict_cache_refill()

    cached_access_obj: Final = (
        None
        if check_db_only
        else await user_api_key_cache.async_get_cache(key=key, model_type=LiteLLM_AccessGroupTable)
    )
    if cached_access_obj is not None:
        return cached_access_obj

    # Not in cache - fetch from DB
    try:
        _response: Final = await bounded_db_lookup(
            AccessGroupRepository(prisma_client).find_by_access_group_id(access_group_id, use_writer=fails_closed),
            name="access_group",
        )

        if _response is None:
            raise AccessGroupNotFoundError(access_group_id=access_group_id)

        # Save to cache
        await cache_access_object(
            access_group_id=access_group_id,
            access_group_table=_response,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )

        return _response
    except HTTPException:
        raise
    except Exception as e:
        verbose_proxy_logger.exception(
            "Error getting access group for access_group_id: %s",
            access_group_id,
        )
        raise HTTPException(
            status_code=503 if fails_closed else 404,
            detail=(
                "Access group policy is unavailable"
                if fails_closed
                else {"error": f"Access group doesn't exist in db. Access group={access_group_id}. Error: {e}"}
            ),
        )


@with_service_target(AUTH_OBJECTS_TARGET)
async def get_team_object_by_alias(
    team_alias: str,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    parent_otel_span: Optional["Span"] = None,
    proxy_logging_obj: ProxyLogging | None = None,
) -> LiteLLM_TeamTableCachedObj:
    """
    Look up a team by its team_alias (name) in the database.

    Args:
        team_alias: The team name/alias to look up
        prisma_client: Database client
        user_api_key_cache: Cache for storing results
        parent_otel_span: Optional OpenTelemetry span
        proxy_logging_obj: Optional proxy logging object

    Returns:
        LiteLLM_TeamTableCachedObj: The team object if found

    Raises:
        HTTPException: If team doesn't exist or multiple teams have the same alias
    """
    if prisma_client is None:
        raise Exception("No DB Connected. See - https://docs.litellm.ai/docs/proxy/virtual_keys")

    # Check cache first (keyed by alias)
    cache_key: Final = AuthObject.team_alias(team_alias)

    cached_team_obj: Final = await get_team_object_from_cache(
        key=cache_key,
        user_api_key_cache=user_api_key_cache,
        parent_otel_span=parent_otel_span,
    )

    if cached_team_obj is not None:
        return cached_team_obj

    # Query database by team_alias
    try:
        teams: Final = await bounded_db_lookup(
            TeamRepository(prisma_client).find_up_to_two_by_alias(team_alias), name="team_by_alias"
        )

        if len(teams) == 0:
            raise HTTPException(
                status_code=404,
                detail={
                    "error": f"Team with alias '{team_alias}' doesn't exist in db. Create team via `/team/new` call."
                },
            )

        if len(teams) > 1:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": f"Multiple teams found with alias '{team_alias}'. Please use team_id_jwt_field instead or ensure team aliases are unique."
                },
            )

        team_obj: Final = teams[0]

        # Load object_permission if object_permission_id exists but object_permission is not loaded
        if team_obj.object_permission_id and not team_obj.object_permission:
            try:
                team_obj.object_permission = await get_object_permission(
                    object_permission_id=team_obj.object_permission_id,
                    prisma_client=prisma_client,
                    user_api_key_cache=user_api_key_cache,
                    parent_otel_span=parent_otel_span,
                    proxy_logging_obj=proxy_logging_obj,
                )
            except Exception as e:
                verbose_proxy_logger.debug(
                    "Failed to load object_permission for team %s with object_permission_id=%s: %s",
                    team_obj.team_id,
                    team_obj.object_permission_id,
                    e,
                )

        # Cache the result by both alias and team_id
        await user_api_key_cache.async_set_cache(
            key=cache_key,
            value=team_obj,
            model_type=LiteLLM_TeamTableCachedObj,
            ttl=DEFAULT_IN_MEMORY_TTL,
        )
        # Also cache by team_id for consistency
        team_id_cache_key: Final = AuthObject.team(team_obj.team_id)
        await user_api_key_cache.async_set_cache(
            key=team_id_cache_key,
            value=team_obj,
            model_type=LiteLLM_TeamTableCachedObj,
            ttl=DEFAULT_IN_MEMORY_TTL,
        )

        return team_obj

    except HTTPException:
        raise
    except Exception as e:
        verbose_proxy_logger.exception("Error looking up team by alias: %s", team_alias)
        raise HTTPException(
            status_code=500,
            detail={"error": f"Error looking up team by alias '{team_alias}': {e}"},
        )


@with_service_target(AUTH_OBJECTS_TARGET)
async def get_org_object_by_alias(
    org_alias: str,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    parent_otel_span: Optional["Span"] = None,
    proxy_logging_obj: ProxyLogging | None = None,
) -> LiteLLM_OrganizationTable | None:
    """
    Look up an organization by its organization_alias in the database.

    Args:
        org_alias: The organization name/alias to look up
        prisma_client: Database client
        user_api_key_cache: Cache for storing results
        parent_otel_span: Optional OpenTelemetry span
        proxy_logging_obj: Optional proxy logging object

    Returns:
        LiteLLM_OrganizationTable if found, None otherwise

    Raises:
        HTTPException: If organization not found or multiple orgs have the same alias
    """
    if prisma_client is None:
        raise Exception("No DB Connected. See - https://docs.litellm.ai/docs/proxy/virtual_keys")

    # Check cache first (keyed by alias)
    cache_key: Final = AuthObject.org_alias(org_alias)
    cached_org_obj: Final = await user_api_key_cache.async_get_cache(
        key=cache_key,
        model_type=LiteLLM_OrganizationTable,
    )
    if cached_org_obj is not None:
        return cached_org_obj

    # Query database by organization_alias
    try:
        orgs: Final = await bounded_db_lookup(
            OrganizationRepository(prisma_client).find_up_to_two_by_alias(org_alias), name="organization_by_alias"
        )

        if len(orgs) == 0:
            raise HTTPException(
                status_code=404,
                detail={
                    "error": f"Organization with alias '{org_alias}' doesn't exist in db. Create organization via `/organization/new` call."
                },
            )

        if len(orgs) > 1:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": f"Multiple organizations found with alias '{org_alias}'. Please use org_id_jwt_field instead or ensure organization aliases are unique."
                },
            )

        org_obj: Final = orgs[0]

        # Cache the result
        await user_api_key_cache.async_set_cache(
            key=cache_key,
            value=org_obj,
            model_type=LiteLLM_OrganizationTable,
            ttl=DEFAULT_IN_MEMORY_TTL,
        )
        # Also cache by org_id for consistency
        if org_obj.organization_id is not None:
            await user_api_key_cache.async_set_cache(
                key=AuthObject.org(org_obj.organization_id),
                value=org_obj,
                model_type=LiteLLM_OrganizationTable,
                ttl=DEFAULT_IN_MEMORY_TTL,
            )

        return org_obj

    except HTTPException:
        raise
    except Exception as e:
        verbose_proxy_logger.exception("Error looking up organization by alias: %s", org_alias)
        raise HTTPException(
            status_code=500,
            detail={"error": f"Error looking up organization by alias '{org_alias}': {e}"},
        )


LITELLM_SESSION_TOKEN_PREFIX: Final = "litellm_login_"


class ExperimentalUIJWTToken:
    @staticmethod
    def get_experimental_ui_login_jwt_auth_token(user_info: LiteLLM_UserTable) -> str:
        from datetime import timedelta

        from litellm.proxy.common_utils.encrypt_decrypt_utils import (
            encrypt_bearer_token,
        )

        if user_info.user_role is None:
            raise Exception("User role is required for experimental UI login")

        # Experimental UI flow uses fixed 10-min expiry for security (does not use LITELLM_UI_SESSION_DURATION)
        expiration_time: Final = get_utc_datetime() + timedelta(minutes=10)

        # Format the expiration time as ISO 8601 string
        expires: Final = expiration_time.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "+00:00"

        valid_token: Final = UserAPIKeyAuth(
            token="ui-token",
            key_name="ui-token",
            key_alias="ui-token",
            max_budget=litellm.max_ui_session_budget,
            rpm_limit=100,  # allow user to have a conversation on test key pane of UI
            expires=expires,
            user_id=user_info.user_id,
            team_id="litellm-dashboard",
            models=user_info.models,
            max_parallel_requests=None,
            user_role=LitellmUserRoles(user_info.user_role),
        )

        return encrypt_bearer_token(valid_token.model_dump_json(exclude_none=True), prefix=LITELLM_SESSION_TOKEN_PREFIX)

    @staticmethod
    def get_cli_jwt_auth_token(
        user_info: LiteLLM_UserTable,
        team_id: str | None = None,
        team_alias: str | None = None,
        team_models: Sequence[str] | None = None,
        team_model_aliases: Mapping[str, str] | None = None,
        max_budget: float | None = None,
        allowed_routes: Sequence[str] | None = None,
        expires_in_seconds: int | None = None,
        dpop_jkt: str | None = None,
        agent: AgentStamp | None = None,
    ) -> str:
        """
        Generate a JWT token for CLI authentication with configurable expiration.

        The expiration time can be controlled via the LITELLM_CLI_JWT_EXPIRATION_HOURS
        environment variable (defaults to 24 hours).

        Args:
            user_info: User information from the database
            team_id: Team ID for the user (optional, uses user's team if available)
            team_alias: Team alias for the selected team, if available
            team_models: Model allowlist granted by the selected team
            team_model_aliases: Team model aliases for the selected team
            allowed_routes: Route groups the session may call, enforced like a virtual key's
                ``allowed_routes`` on every route; None leaves every route the role allows
            expires_in_seconds: Lifetime of this token; None uses the configured CLI lifetime
            dpop_jkt: Thumbprint of the client key every request with this token must prove (RFC 9449)

        Returns:
            Encrypted JWT token string
        """
        import secrets
        from datetime import timedelta

        from litellm.proxy.common_utils.encrypt_decrypt_utils import (
            encrypt_bearer_token,
        )

        if user_info.user_role is None:
            raise Exception("User role is required for CLI JWT login")

        # Calculate expiration time (configurable via LITELLM_CLI_JWT_EXPIRATION_HOURS env var)
        expiration_time: Final = get_utc_datetime() + (
            timedelta(hours=CLI_JWT_EXPIRATION_HOURS)
            if expires_in_seconds is None
            else timedelta(seconds=expires_in_seconds)
        )

        # Format the expiration time as ISO 8601 string
        expires: Final = expiration_time.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "+00:00"

        # Use provided team_id, or fall back to user's teams if available
        _team_id = team_id
        if _team_id is None and hasattr(user_info, "teams") and user_info.teams:
            # Use first team if user has teams
            _team_id = user_info.teams[0] if len(user_info.teams) > 0 else None

        session_token: Final = f"{CLI_SESSION_KEY_PREFIX}-{secrets.token_urlsafe(16)}"
        session_alias: Final = f"{CLI_SESSION_KEY_PREFIX}-{user_info.user_id}"

        valid_token: Final = UserAPIKeyAuth(
            token=session_token,
            key_name=session_alias,
            key_alias=session_alias,
            expires=expires,
            max_budget=max_budget,
            user_id=user_info.user_id,
            team_id=_team_id,
            team_alias=team_alias,
            team_models=list(team_models) if team_models is not None else [],
            team_model_aliases=dict(team_model_aliases) if team_model_aliases is not None else None,
            models=[] if _team_id is not None else user_info.models,
            max_parallel_requests=None,
            user_role=LitellmUserRoles(user_info.user_role),
            is_session_token=True,
            allowed_routes=list(allowed_routes) if allowed_routes is not None else None,
            metadata={DPOP_JKT_METADATA_KEY: dpop_jkt} if dpop_jkt is not None else {},
            agent_id=agent.agent_id if agent is not None else None,
            agent_binding_revision=agent.binding_revision if agent is not None else None,
        )

        return encrypt_bearer_token(valid_token.model_dump_json(exclude_none=True), prefix=LITELLM_SESSION_TOKEN_PREFIX)

    @staticmethod
    def get_key_object_from_ui_hash_key(
        hashed_token: str,
    ) -> UserAPIKeyAuth | None:
        import json

        from litellm.proxy.auth.user_api_key_auth import UserAPIKeyAuth
        from litellm.proxy.common_utils.encrypt_decrypt_utils import (
            decrypt_bearer_token,
        )

        decrypted_token: Final = decrypt_bearer_token(hashed_token, prefix=LITELLM_SESSION_TOKEN_PREFIX)
        if decrypted_token is None:
            return None
        try:
            return UserAPIKeyAuth.model_validate(json.loads(decrypted_token))
        except Exception as e:
            undecodable: Final = Exception(
                f"Invalid hash key. Hash key={hashed_token}. Decrypted token={decrypted_token}. Error: {e}"
            )
            mark_authentication_failure(undecodable)
            raise undecodable


async def load_key_object(
    hashed_token: str,
    prisma_client: PrismaClient,
    parent_otel_span: Span | None,
    proxy_logging_obj: ProxyLogging | None,
    deadline_seconds: float | None = None,
    *,
    user_api_key_cache: UserApiKeyCache,
    check_db_only: bool = False,
) -> UserAPIKeyAuth | None:
    """
    The key from the Rust key repository, which also resolves a hash rotated away from a key within its grace
    period, with the object permission it points at nested, cached as ``cache_key_object`` caches it.

    The gate wait and the read share one deadline, so a stalled database fails the request with
    ``DBLookupDeadlineExceeded`` instead of parking it. ``check_db_only`` reads the writer and leaves the cache
    as it is.
    """
    async with db_span("get_key_object", "LiteLLM_VerificationToken"):
        found: Final = await bounded_db_lookup(
            _fetch_key(
                hashed_token, prisma_client, proxy_logging_obj, use_writer=check_db_only or strict_cache_refill()
            ),
            name="key",
            deadline_seconds=deadline_seconds,
        )
    if found is None:
        return None
    key: Final = UserAPIKeyAuth.model_validate(
        dict(
            await _with_object_permission(
                found, prisma_client, proxy_logging_obj, user_api_key_cache, check_db_only=check_db_only
            )
        )
    )
    if not check_db_only:
        await cache_key_object(
            hashed_token=hashed_token,
            user_api_key_obj=key,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )
    return key


async def _with_object_permission(
    key: Mapping[str, object],
    prisma_client: PrismaClient,
    proxy_logging_obj: ProxyLogging | None,
    user_api_key_cache: UserApiKeyCache,
    *,
    check_db_only: bool,
) -> Mapping[str, object]:
    """``key`` with the object permission it points at nested. The permission is read under its own deadline, after
    the key's. ``get_object_permission`` answers None for a permission table that stalls or a row its model refuses,
    which leaves a key the database answered for without it. A writer read must see the permission, so there it
    raises instead and fails the read."""
    object_permission_id: Final = key.get("object_permission_id")
    if not isinstance(object_permission_id, str) or not object_permission_id:
        return key
    permission: Final = await get_object_permission(
        object_permission_id=object_permission_id,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
        check_db_only=check_db_only,
    )
    return key if permission is None else {**key, "object_permission": _dump_keeping_grant_read(permission)}


def _dump_keeping_grant_read(permission: LiteLLM_ObjectPermissionTable) -> Mapping[str, CacheData]:
    dumped: Final = permission.model_dump(mode="json")
    omitted: Final = "mcp_auth_profiles" in permission.model_fields_set and "mcp_auth_profiles" not in dumped
    return {**dumped, "mcp_auth_profiles": permission.mcp_auth_profiles} if omitted else dumped


async def _fetch_key(
    hashed_token: str, prisma_client: PrismaClient, proxy_logging_obj: ProxyLogging | None, *, use_writer: bool
) -> Mapping[str, object] | None:
    async with db_lookup_gate.current():
        try:
            return await VerificationTokenRepository(prisma_client).find_for_auth(hashed_token, use_writer=use_writer)
        except RustDatabaseFailure as e:
            if proxy_logging_obj is not None:
                _ = asyncio.create_task(
                    proxy_logging_obj.failure_handler(original_exception=e, duration=0.0, call_type="get_data")
                )
            raise


async def get_jwt_key_mapping_cache_keys_for_token(
    hashed_token: str,
    prisma_client: PrismaClient,
) -> tuple[str, ...]:
    """Cache keys of every JWT claim mapped to the given virtual key."""
    return await get_jwt_key_mapping_cache_keys_for_tokens((hashed_token,), prisma_client)


async def get_jwt_key_mapping_cache_keys_for_tokens(
    hashed_tokens: Sequence[str],
    prisma_client: PrismaClient,
) -> tuple[str, ...]:
    """Cache keys of every JWT claim mapped to any of the given virtual keys."""
    if not hashed_tokens:
        return ()
    claims: Final = await bounded_db_lookup(
        JWTKeyMappingRepository(prisma_client).mapped_claims(hashed_tokens), name="jwt_key_mapping"
    )
    return tuple(
        AuthObject.jwt_key_mapping(claim.jwt_claim_name, claim.jwt_claim_value, claim.jwt_issuer).key
        for claim in claims
    )


async def get_jwt_key_mapping_object(
    jwt_claim_name: str,
    jwt_claim_value: str,
    prisma_client: PrismaClient,
    jwt_issuer: str | None = None,
) -> str | None:
    """
    Lookup a JWT-to-virtual-key mapping from the database for one exact scope:
    ``jwt_issuer`` (or the global/issuer-agnostic scope when falsy). Does not fall
    back to the global scope itself -- a caller that wants "issuer-scoped mapping,
    else the global one" queries both scopes itself, so each result can be cached
    under its own scope's key (see ``_resolve_jwt_to_virtual_key``).

    Returns the hashed token (str) if a matching active mapping is found, else None.
    """
    async with db_span("get_jwt_key_mapping_object", "LiteLLM_JWTKeyMapping"):
        return await bounded_db_lookup(
            JWTKeyMappingRepository(prisma_client).mapped_token(jwt_claim_name, jwt_claim_value, jwt_issuer),
            name="jwt_key_mapping",
        )


@log_db_metrics
@with_service_target(AUTH_OBJECTS_TARGET)
async def get_key_object(
    hashed_token: str,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    parent_otel_span: Span | None = None,
    proxy_logging_obj: ProxyLogging | None = None,
    check_cache_only: bool | None = None,
    *,
    check_db_only: bool = False,
) -> UserAPIKeyAuth:
    """
    - Check if team id in proxy Team Table
    - if valid, return LiteLLM_TeamTable object with defined limits
    - if not, then raise an error
    """
    if prisma_client is None:
        raise Exception("No DB Connected. See - https://docs.litellm.ai/docs/proxy/virtual_keys")

    # check if in cache
    key: Final = AuthObject.virtual_key(hashed_token)

    # Same flow as before: use cache only when we have a hit we can turn into UserAPIKeyAuth
    # (dict from Redis / model_dump, or UserAPIKeyAuth from in-memory). Otherwise fall through to DB.
    user_api_key_auth: Final = (
        None if check_db_only else await user_api_key_cache.async_get_cache(key=key, model_type=UserAPIKeyAuth)
    )
    if user_api_key_auth is not None:
        return copy_user_api_key_auth_for_cache(user_api_key_obj=user_api_key_auth)

    if check_cache_only:
        raise Exception(f"Key doesn't exist in cache + check_cache_only=True. key={hashed_token}.")

    # else, read the database, which caches the key it finds
    _response: Final = await load_key_object(
        hashed_token=hashed_token,
        prisma_client=prisma_client,
        parent_otel_span=parent_otel_span,
        proxy_logging_obj=proxy_logging_obj,
        user_api_key_cache=user_api_key_cache,
        check_db_only=check_db_only,
    )

    if _response is None:
        raise ProxyException(
            message=INVALID_API_KEY_ERROR_MESSAGE,
            type=ProxyErrorTypes.token_not_found_in_db,
            param="key",
            code=status.HTTP_401_UNAUTHORIZED,
        )

    return _response


def copy_user_api_key_auth_for_cache(
    user_api_key_obj: UserAPIKeyAuth,
) -> UserAPIKeyAuth:
    copied_key_obj: Final = user_api_key_obj.model_copy()
    copied_key_obj.budget_reservation = None
    copied_key_obj.budget_throttle_pct = None
    copied_key_obj.parent_otel_span = None
    copied_key_obj.request_route = None
    return copied_key_obj


_copy_user_api_key_auth_for_cache: Final = copy_user_api_key_auth_for_cache


@with_service_target(AUTH_OBJECTS_TARGET)
async def get_object_permission(
    object_permission_id: str,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    parent_otel_span: Span | None = None,
    proxy_logging_obj: ProxyLogging | None = None,
    check_db_only: bool = False,
    *,
    require_profile_grants: bool = False,
) -> LiteLLM_ObjectPermissionTable | None:
    """
    - Check if object permission id in proxy ObjectPermissionTable
    - if valid, return LiteLLM_ObjectPermissionTable object
    - if not, then raise an error
    - ``require_profile_grants`` reads the writer, under a cache lease, when the cached row lacks the grant column
    """
    if prisma_client is None:
        raise Exception("No DB Connected. See - https://docs.litellm.ai/docs/proxy/virtual_keys")

    # check if in cache
    key: Final = AuthObject.object_permission(object_permission_id)
    deserialized_perm: Final = (
        None
        if check_db_only
        else await user_api_key_cache.async_get_cache(
            key=key,
            model_type=LiteLLM_ObjectPermissionTable,
        )
    )
    if deserialized_perm is not None and (
        not require_profile_grants or "mcp_auth_profiles" in deserialized_perm.model_fields_set
    ):
        return deserialized_perm

    # else, check db
    use_writer: Final = check_db_only or require_profile_grants or strict_cache_refill()
    try:
        lease: Final = await user_api_key_cache.lease(key) if require_profile_grants else None
        _perm_obj: Final = await bounded_db_lookup(
            ObjectPermissionRepository(prisma_client).find_by_object_permission_id(
                object_permission_id, use_writer=use_writer
            ),
            name="object_permission",
        )

        if _perm_obj is None:
            if use_writer:
                raise ObjectPermissionNotFoundError()
            return None
        payload: Final = _dump_keeping_grant_read(_perm_obj)
        ttl: Final = get_management_object_ttl(user_api_key_cache)
        if lease is None:
            await user_api_key_cache.async_set_cache(key=key, value=payload, ttl=ttl)
        elif not await user_api_key_cache.async_set_leased(lease, payload, ttl):
            verbose_proxy_logger.debug("Object permission %s was evicted during its read", object_permission_id)

        return _perm_obj
    except Exception:
        if use_writer:
            raise
        return None


@log_db_metrics
@with_service_target(AUTH_OBJECTS_TARGET)
async def get_managed_vector_store_rows_by_uuids(
    uuids: list[str],
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    parent_otel_span: Span | None = None,
    proxy_logging_obj: ProxyLogging | None = None,
) -> list[LiteLLM_ManagedVectorStoresTable]:
    """
    Fetch managed vector store rows by their internal UUIDs.

    Follows the get_team_object / get_key_object / get_object_permission pattern:
    cache-first lookup (in-memory / Redis), DB fallback only on cache miss.
    Critical-path DB access must go through this helper to avoid raw Prisma
    calls on the hot request path.
    """
    if not uuids or prisma_client is None:
        return []

    result: Final[list[LiteLLM_ManagedVectorStoresTable]] = []
    cache_misses: Final[list[str]] = []

    for uuid in uuids:
        deserialized_vs = await user_api_key_cache.async_get_cache(
            key=AuthObject.managed_vector_store(uuid),
            model_type=LiteLLM_ManagedVectorStoresTable,
        )
        if deserialized_vs is not None:
            result.append(deserialized_vs)
        else:
            cache_misses.append(uuid)

    if not cache_misses:
        return result

    rows: Final = await _vector_store_table(ManagedVectorStoresRepository(prisma_client)).find_many(
        where={"vector_store_id": {"in": cache_misses}},
        take=len(cache_misses),
    )

    for row in rows:
        row_dict = row.model_dump() if hasattr(row, "model_dump") else (row.dict() if hasattr(row, "dict") else None)
        if not isinstance(row_dict, dict) or not row_dict:
            row_dict = dict(row) if hasattr(row, "__dict__") else {}
        if not row_dict:
            continue
        cached_obj = LiteLLM_ManagedVectorStoresTable.model_validate(row_dict)
        await user_api_key_cache.async_set_cache(
            key=AuthObject.managed_vector_store(cached_obj.vector_store_id),
            value=cached_obj,
            model_type=LiteLLM_ManagedVectorStoresTable,
            ttl=get_management_object_ttl(user_api_key_cache),
        )
        result.append(cached_obj)

    return result


class OrganizationNotFoundError(Exception):
    """The organization row is CONFIRMED absent, as opposed to a lookup that failed.

    Subclasses Exception so every existing except Exception caller keeps its current
    behavior; it exists so a caller that wants to treat "no such org" as "no restriction" can do
    that WITHOUT also swallowing an outage and silently dropping a real org ceiling.
    """


@with_service_target(AUTH_OBJECTS_TARGET)
async def get_org_object(
    org_id: str,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    parent_otel_span: Span | None = None,
    proxy_logging_obj: ProxyLogging | None = None,
    include_budget_table: bool = False,
) -> LiteLLM_OrganizationTable | None:
    """
    - Check if org id in proxy Org Table
    - if valid, return LiteLLM_OrganizationTable object
    - if not, then raise an error

    Args:
        org_id: Organization ID to look up
        prisma_client: Database client
        user_api_key_cache: Cache for storing results
        parent_otel_span: Optional OpenTelemetry span
        proxy_logging_obj: Optional proxy logging object
        include_budget_table: If True, includes litellm_budget_table in the query
    """
    if prisma_client is None:
        raise Exception("No DB Connected. See - https://docs.litellm.ai/docs/proxy/virtual_keys")
    if not isinstance(org_id, str):
        return None

    # Use different cache key if budget table is included
    cache_key: Final = AuthObject.org_with_budget(org_id) if include_budget_table else AuthObject.org(org_id)

    # check if in cache
    deserialized_org: Final = await user_api_key_cache.async_get_cache(
        key=cache_key,
        model_type=LiteLLM_OrganizationTable,
    )
    if deserialized_org is not None:
        return deserialized_org
    _org_obj: Final = await bounded_db_lookup(
        OrganizationRepository(prisma_client).find_with_optional_budget(
            org_id, include_budget_table=include_budget_table
        ),
        name="organization",
    )
    if _org_obj is None:
        raise OrganizationNotFoundError(
            f"Organization doesn't exist in db. Organization={org_id}. Create organization via `/organization/new` call."
        )

    # Cache the result
    await user_api_key_cache.async_set_cache(
        key=cache_key,
        value=_org_obj,
        model_type=LiteLLM_OrganizationTable,
        ttl=DEFAULT_IN_MEMORY_TTL,
    )

    return _org_obj


@with_service_target(AUTH_OBJECTS_TARGET)
async def _keep_last_known_org(
    org: LiteLLM_OrganizationTable, org_id: str, user_api_key_cache: UserApiKeyCache
) -> None:
    cache_key: Final = AuthObject.org_with_budget_last_known(org_id)
    held_locally: Final = await user_api_key_cache.async_get_cache(
        key=cache_key, local_only=True, model_type=LiteLLM_OrganizationTable
    )
    if held_locally is not None:
        return
    await user_api_key_cache.async_set_cache(
        key=cache_key,
        value=org,
        model_type=LiteLLM_OrganizationTable,
        ttl=get_management_object_ttl(user_api_key_cache),
    )


@with_service_target(AUTH_OBJECTS_TARGET)
async def get_org_object_for_request(
    org_id: str,
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
    parent_otel_span: Span | None,
    proxy_logging_obj: ProxyLogging | None,
) -> LiteLLM_OrganizationTable | None:
    try:
        org: Final = await get_org_object(
            org_id=org_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            parent_otel_span=parent_otel_span,
            proxy_logging_obj=proxy_logging_obj,
            include_budget_table=True,
        )
    except OrganizationNotFoundError:
        return None
    except Exception as e:
        if not PrismaDBExceptionHandler.is_database_service_unavailable_error_in_chain(e):
            verbose_proxy_logger.debug("org lookup failed, continuing without org limits", exc_info=True)
            return None
        last_known_org: Final = await user_api_key_cache.async_get_cache(
            key=AuthObject.org_with_budget_last_known(org_id),
            model_type=LiteLLM_OrganizationTable,
        )
        if last_known_org is not None:
            return last_known_org
        if PrismaDBExceptionHandler.should_allow_request_on_db_unavailable():
            return None
        raise
    if org is None:
        return None
    await _keep_last_known_org(org, org_id, user_api_key_cache)
    return org


async def get_access_group_tables(
    access_group_ids: Sequence[str],
    prisma_client: DatabaseClient | None = None,
    user_api_key_cache: UserApiKeyCache | None = None,
    proxy_logging_obj: ProxyLogging | None = None,
    check_db_only: bool = False,
    *,
    unreadable: Literal["skip", "raise"] = "skip",
    missing: Literal["skip", "raise"] = "skip",
) -> tuple[LiteLLM_AccessGroupTable, ...]:
    """Load unified access groups by id (cache first, then DB). A group that provably does not exist is
    skipped, it grants nothing, unless ``missing`` is ``"raise"`` and the caller wants to see
    ``AccessGroupNotFoundError`` itself. A group that exists but cannot be read is skipped too unless
    ``check_db_only`` is set or ``unreadable`` is ``"raise"``, in which case the failure propagates so a
    caller enforcing policy can deny instead of shedding a restriction it could not read."""
    if not access_group_ids:
        return ()

    if prisma_client is None or user_api_key_cache is None:
        from litellm.proxy.proxy_server import prisma_client as _prisma_client
        from litellm.proxy.proxy_server import proxy_logging_obj as _proxy_logging_obj
        from litellm.proxy.proxy_server import user_api_key_cache as _user_api_key_cache

        prisma_client = prisma_client or _prisma_client  # rebind-ok: lazy proxy_server fallback
        user_api_key_cache = user_api_key_cache or _user_api_key_cache  # rebind-ok: lazy proxy_server fallback
        proxy_logging_obj = proxy_logging_obj or _proxy_logging_obj  # rebind-ok: lazy proxy_server fallback

    if user_api_key_cache is None:
        return ()

    async def load(ag_id: str) -> LiteLLM_AccessGroupTable | None:
        try:
            return await get_access_object(
                access_group_id=ag_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                proxy_logging_obj=proxy_logging_obj,
                check_db_only=check_db_only,
            )
        except AccessGroupNotFoundError:
            if missing == "raise":
                raise
            verbose_proxy_logger.debug("One of the requested access groups does not exist, it grants nothing")
            return None
        except Exception:
            if check_db_only or unreadable == "raise" or strict_cache_refill():
                raise
            verbose_proxy_logger.debug("Could not fetch one of the requested access groups")
            return None

    loaded: Final = [await load(ag_id) for ag_id in access_group_ids]
    return tuple(ag for ag in loaded if ag is not None)


async def _get_resources_from_access_groups(
    access_group_ids: Sequence[str],
    resource_field: Literal["access_model_names", "access_mcp_server_ids", "access_agent_ids", "access_skill_names"],
    prisma_client: DatabaseClient | None = None,
    user_api_key_cache: UserApiKeyCache | None = None,
    proxy_logging_obj: ProxyLogging | None = None,
    check_db_only: bool = False,
    strict_errors: bool = False,
) -> list[str]:
    """Deduplicated ``resource_field`` values across the resolved access groups. With ``strict_errors`` a
    missing or unreadable group raises instead of being skipped, so policy code never loses a ceiling."""
    strictness: Final[Literal["skip", "raise"]] = "raise" if strict_errors else "skip"
    groups: Final = await get_access_group_tables(
        access_group_ids=access_group_ids,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
        check_db_only=check_db_only,
        unreadable=strictness,
        missing=strictness,
    )
    return list(
        {resource for ag in groups for resource in _access_group_field(ag, resource_field)}  # comprehension-ok: flatten
    )


def _access_group_field(
    group: LiteLLM_AccessGroupTable,
    resource_field: Literal["access_model_names", "access_mcp_server_ids", "access_agent_ids", "access_skill_names"],
) -> list[str]:
    match resource_field:
        case "access_model_names":
            return group.access_model_names
        case "access_mcp_server_ids":
            return group.access_mcp_server_ids
        case "access_agent_ids":
            return group.access_agent_ids
        case "access_skill_names":
            return list(group.access_skill_names or ())


async def get_models_from_access_groups(
    access_group_ids: Sequence[str],
    prisma_client: DatabaseClient | None = None,
    user_api_key_cache: UserApiKeyCache | None = None,
    proxy_logging_obj: ProxyLogging | None = None,
) -> list[str]:
    """
    Collect model names from unified access groups.
    Models are matched by model name for backwards compatibility.
    """
    return await _get_resources_from_access_groups(
        access_group_ids=access_group_ids,
        resource_field="access_model_names",
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )


_get_models_from_access_groups: Final = get_models_from_access_groups


async def get_mcp_server_ids_from_access_groups(
    access_group_ids: list[str],
    prisma_client: PrismaClient | None = None,
    user_api_key_cache: UserApiKeyCache | None = None,
    proxy_logging_obj: ProxyLogging | None = None,
    check_db_only: bool = False,
    *,
    strict_errors: bool = False,
) -> list[str]:
    """
    Collect MCP server IDs from unified access groups.
    MCPs are matched by server ID.
    """
    return await _get_resources_from_access_groups(
        access_group_ids=access_group_ids,
        resource_field="access_mcp_server_ids",
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
        check_db_only=check_db_only,
        strict_errors=strict_errors,
    )


_get_mcp_server_ids_from_access_groups: Final = get_mcp_server_ids_from_access_groups


async def get_agent_ids_from_access_groups(
    access_group_ids: list[str],
    prisma_client: PrismaClient | None = None,
    user_api_key_cache: UserApiKeyCache | None = None,
    proxy_logging_obj: ProxyLogging | None = None,
    check_db_only: bool = False,
) -> list[str]:
    """
    Collect agent IDs from unified access groups.
    Agents are matched by agent ID.
    """
    return await _get_resources_from_access_groups(
        access_group_ids=access_group_ids,
        resource_field="access_agent_ids",
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
        check_db_only=check_db_only,
    )


_get_agent_ids_from_access_groups: Final = get_agent_ids_from_access_groups


async def get_skill_names_from_access_groups(
    access_group_ids: Sequence[str],
    prisma_client: PrismaClient | None = None,
    user_api_key_cache: UserApiKeyCache | None = None,
    proxy_logging_obj: ProxyLogging | None = None,
    check_db_only: bool = False,
    strict_errors: bool = False,
) -> frozenset[str]:
    """Claude Code plugin names granted by unified access groups, matched by plugin name."""
    return frozenset(
        await _get_resources_from_access_groups(
            access_group_ids=access_group_ids,
            resource_field="access_skill_names",
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
            check_db_only=check_db_only,
            strict_errors=strict_errors,
        )
    )


def _resolve_all_team_model_sentinel_for_auth_check(
    models: list[str],
    llm_router: RegistryReader | None,
    team_id: str | None,
) -> list[str]:
    if SpecialModelNames.all_team_models.value not in models or team_id is None or llm_router is None:
        return models
    proxy_models: Final = llm_router.registry().names()
    non_sentinel_models: Final = [model for model in models if model != SpecialModelNames.all_team_models.value]
    if not proxy_models:
        return non_sentinel_models or models
    return list(dict.fromkeys(non_sentinel_models + proxy_models))


_ROUTE_TEMPLATES_THAT_SELECT_NO_DEPLOYMENT: Final = frozenset(
    {
        "/openai/{endpoint:path}",
        "/openai_passthrough/{endpoint:path}",
        "/anthropic/{endpoint:path}",
        "/containers",
        "/v1/containers",
    }
)


def request_selects_no_deployment(request: Request | None) -> bool:
    """
    The native OpenAI and Anthropic pass-throughs and the containers API forward with the gateway's own provider
    credential and never ask the router for a deployment, so no team's deployment can serve or refuse the call.
    Matching the route template keeps routed aliases such as ``/openai/v1/responses`` out.
    """
    return request is not None and get_request_route_template(request) in _ROUTE_TEMPLATES_THAT_SELECT_NO_DEPLOYMENT


def teamless_caller_auth(valid_token: UserAPIKeyAuth | None, request: Request | None = None) -> UserAPIKeyAuth | None:
    if valid_token is None or valid_token.team_id is not None or is_proxy_admin(valid_token):
        return None
    if request_selects_no_deployment(request):
        return None
    return valid_token


def _serves_callers_without_a_team(deployment: Mapping[str, object]) -> bool:
    return team_may_use_deployment((as_str_mapping(deployment.get("model_info")) or {}).get("team_id"), None)


def _a_window_holds_back_a_teamless_deployment(registry: RouterRegistry, model: str) -> bool:
    deployments: Final = tuple(registry.deployments(model, source="all"))
    open_now: Final = filter_reserved_deployments(deployments, None, datetime.now(timezone.utc)).deployments
    return any(_serves_callers_without_a_team(deployment) and deployment not in open_now for deployment in deployments)


def _routing_serves_teamless_caller(registry: RouterRegistry, model: str, caller: UserAPIKeyAuth) -> bool:
    request: Final = MappingProxyType({"model": model, "metadata": MappingProxyType({"user_api_key_auth": caller})})
    try:
        routable: Final = registry.deployments(model, source="routable", request=request)
    except litellm.BadRequestError:
        return True
    if not routable or any(map(_serves_callers_without_a_team, routable)):
        return True
    return _a_window_holds_back_a_teamless_deployment(registry, model)


def _model_access_groups(
    model: str,
    llm_router: RegistryReader,
    models: Sequence[str],
    team_id: str | None,
    teamless_caller: UserAPIKeyAuth | None,
) -> Mapping[str, Sequence[str]]:
    registry: Final = llm_router.registry()
    access_groups: Final = registry.access_groups(model_name=model, team_id=team_id)
    if teamless_caller is None or not any(m in access_groups for m in models):
        return access_groups
    if _routing_serves_teamless_caller(registry, model, teamless_caller):
        return access_groups
    return MappingProxyType({})


def check_model_access_helper(
    model: str,
    llm_router: RegistryReader | None,
    models: list[str],
    team_model_aliases: dict[str, str] | None = None,
    team_id: str | None = None,
    teamless_caller: UserAPIKeyAuth | None = None,
) -> bool:
    access_groups: Final[Mapping[str, Sequence[str]]] = (
        _model_access_groups(model, llm_router, models, team_id, teamless_caller)
        if llm_router
        else MappingProxyType({})
    )

    models = _resolve_all_team_model_sentinel_for_auth_check(
        models=models,
        llm_router=llm_router,
        team_id=team_id,
    )

    if len(access_groups) > 0 and llm_router is not None:  # check if token contains any model access groups
        for idx, m in enumerate(models):  # loop token models, if any of them are an access group add the access group
            if m in access_groups:
                return True

    # Filter out models that are access_groups
    filtered_models: Final = [m for m in models if m not in access_groups]

    if _model_in_team_aliases(model=model, team_model_aliases=team_model_aliases):
        return True

    if model_matches_any_wildcard_pattern_in_list(model=model, allowed_model_list=filtered_models):
        return True

    all_model_access: bool = False

    if (len(filtered_models) == 0 and len(models) == 0) or "*" in filtered_models:
        all_model_access = True

    if SpecialModelNames.all_proxy_models.value in filtered_models:
        all_model_access = True

    if model is not None and model not in filtered_models and all_model_access is False:
        return False
    return True


_check_model_access_helper: Final = check_model_access_helper


def _owning_team_names_for_team_deployment(
    model: str,
    llm_router: RegistryReader | None,
    team_id: str | None,
    team_model_aliases: Mapping[str, str] | None,
) -> tuple[str, ...]:
    if llm_router is None or team_id is None or not model.startswith(f"model_name_{team_id}_"):
        return ()
    deployment: Final = llm_router.registry().deployments(model, source="first_in_group")
    if deployment is None or deployment.model_info.team_id != team_id:
        return ()
    public_name: Final = deployment.model_info.team_public_model_name
    legacy_aliases: Final = tuple(alias for alias, target in (team_model_aliases or {}).items() if target == model)
    return (*((public_name,) if public_name else ()), *legacy_aliases)


def _global_or_router_alias_target(
    model: str, llm_router: RegistryReader | None, *, include_global_aliases: bool = True
) -> str | None:
    if include_global_aliases and model in litellm.model_alias_map:
        return litellm.model_alias_map[model]
    if llm_router is not None and model in llm_router.registry().aliases():
        return llm_router.registry().resolve(model, kind="alias")
    return None


def _can_object_call_model(
    model: str | list[str],
    llm_router: RegistryReader | None,
    models: list[str],
    team_model_aliases: dict[str, str] | None = None,
    team_id: str | None = None,
    key_model_aliases: Mapping[str, str] | None = None,
    object_type: Literal["user", "customer", "team", "key", "org", "project", "agent"] = "user",
    fallback_depth: int = 0,
    team_aliases_grant_access: bool = True,
    teamless_caller: UserAPIKeyAuth | None = None,
) -> Literal[True]:
    """
    Checks if token can call a given model

    Args:
        - model: str
        - llm_router: Optional[Router]
        - models: List[str]
        - team_model_aliases: Optional[Dict[str, str]]
        - object_type: Literal["user", "team", "key", "org"]. We use the object type to raise the correct exception type

    Returns:
        - True: if token allowed to call model

    Raises:
        - Exception: If token not allowed to call model
    """
    if fallback_depth >= DEFAULT_MAX_RECURSE_DEPTH:
        raise Exception(f"Unable to parse model, max fallback depth exceeded - received model: {model}")
    if isinstance(model, list):
        for m in model:
            can_object_call_model(
                model=m,
                llm_router=llm_router,
                models=models,
                team_model_aliases=team_model_aliases,
                team_id=team_id,
                key_model_aliases=key_model_aliases,
                object_type=object_type,
                fallback_depth=fallback_depth + 1,
                team_aliases_grant_access=team_aliases_grant_access,
                teamless_caller=teamless_caller,
            )
        return True

    from litellm.proxy.common_utils.http_parsing_utils import ResolvedModelTarget
    from litellm.router_strategy.complexity_router.context_compaction import native_compaction_parent

    resolved_target: Final = isinstance(model, ResolvedModelTarget)
    compaction_parent: Final = None if resolved_target else native_compaction_parent(model)
    after_team_alias: Final = (
        model if resolved_target or not team_model_aliases else team_model_aliases.get(model, model)
    )
    team_aliases_in_scope: Final = None if resolved_target else team_model_aliases
    live_team_alias_target: Final = (
        _live_team_alias_target(model, team_aliases_in_scope, team_id, llm_router) if team_aliases_in_scope else model
    )
    global_or_router_alias_target: Final = (
        _global_or_router_alias_target(model, llm_router, include_global_aliases=not resolved_target)
        if live_team_alias_target == model
        else None
    )
    team_alias_target: Final = model if team_aliases_grant_access else live_team_alias_target
    team_alias_target_names: Final = (
        ()
        if team_alias_target == model
        else tuple(
            name for name in (team_alias_target, _global_or_router_alias_target(team_alias_target, llm_router)) if name
        )
    )
    after_key_alias: Final = (
        after_team_alias
        if resolved_target or not key_model_aliases
        else key_model_aliases.get(after_team_alias, after_team_alias)
    )
    after_global_alias: Final = (
        after_key_alias if resolved_target else litellm.model_alias_map.get(after_key_alias, after_key_alias)
    )
    dispatched_model: Final = (
        after_global_alias
        if resolved_target or not key_model_aliases
        else key_model_aliases.get(after_global_alias, after_global_alias)
    )
    key_alias_applied: Final = after_key_alias != after_team_alias or dispatched_model != after_global_alias
    potential_models: Final = (
        (dispatched_model,)
        if key_alias_applied
        else (
            *((model, compaction_parent) if compaction_parent is not None else (model,)),
            *((global_or_router_alias_target,) if global_or_router_alias_target else ()),
            *team_alias_target_names,
        )
    )
    owning_team_names: Final = (
        ()
        if key_alias_applied
        else _owning_team_names_for_team_deployment(
            model=team_alias_target,
            llm_router=llm_router,
            team_id=team_id,
            team_model_aliases=team_aliases_in_scope if team_alias_target == model else None,
        )
    )

    ## check model access for alias + underlying model - allow if either is in allowed models
    for m in potential_models:
        if check_model_access_helper(
            model=m,
            llm_router=llm_router,
            models=models,
            team_model_aliases=team_aliases_in_scope if team_aliases_grant_access else None,
            team_id=team_id,
            teamless_caller=teamless_caller,
        ):
            return True
    if any(
        check_model_access_helper(model=name, llm_router=llm_router, models=models, team_id=team_id)
        for name in owning_team_names
    ):
        return True

    internal_message: Final = (
        f"{object_type} not allowed to access model. This {object_type} can only access models={models}. "
        f"Tried to access {model}"
    )
    raise ModelAccessDeniedProxyException(
        message=(
            customer_model_access_denied_client_message(model=model)
            if object_type == "customer"
            else model_access_denied_client_message(model=model)
        ),
        internal_message=internal_message,
        type=ProxyErrorTypes.get_model_access_error_type_for_object(object_type=object_type),
        param="model",
        code=status.HTTP_403_FORBIDDEN,
    )


can_object_call_model: Final = _can_object_call_model


def _resolve_team_alias(
    model: str | list[str],
    team_model_aliases: Mapping[str, str] | None,
    team_id: str | None,
    llm_router: Router | None,
) -> str | list[str]:
    if not team_model_aliases:
        return model
    if isinstance(model, str):
        return _live_team_alias_target(model, team_model_aliases, team_id, llm_router)
    return [_live_team_alias_target(name, team_model_aliases, team_id, llm_router) for name in model]


def _live_team_alias_target(
    model: str, team_model_aliases: Mapping[str, str], team_id: str | None, llm_router: RegistryReader | None
) -> str:
    target: Final = team_model_aliases.get(model)
    if target is None:
        return model
    deleted_team_deployment: Final = (
        llm_router is not None
        and target.startswith(f"model_name_{team_id}_")
        and target not in llm_router.registry().index("model_name")
    )
    return model if deleted_team_deployment else target


async def can_agent_call_model(
    model: str | list[str] | None,  # mutable-ok: the model checks it delegates to take list[str]
    valid_token: UserAPIKeyAuth | None,
    llm_router: Router | None,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
) -> None:
    managed_policy: Final = managed_agent_policy(valid_token)
    if model and valid_token is not None and managed_policy is not None:
        managed_models: Final = (managed_policy.object_permission or {}).get("models", ())
        if not isinstance(managed_models, (list, tuple)) or not managed_models:
            raise ModelAccessDeniedProxyException(
                message="This agent has no model grants",
                internal_message=f"agent {valid_token.agent_id} has no model grants",
                type=ProxyErrorTypes.agent_model_access_denied,
                param="model",
                code=status.HTTP_403_FORBIDDEN,
            )
        can_object_call_model(
            model=_resolve_team_alias(
                model, team_model_aliases_for_auth_check(valid_token), valid_token.team_id, llm_router
            ),
            llm_router=llm_router,
            models=list(managed_models),
            team_id=valid_token.team_id,
            object_type="agent",
            key_model_aliases=key_model_aliases_for_auth_check(valid_token),
            teamless_caller=teamless_caller_auth(valid_token),
        )
    await _check_agent_access_group_model_access(model=model, valid_token=valid_token, llm_router=llm_router)
    await _check_agent_caller_model_access(
        model=model,
        valid_token=valid_token,
        llm_router=llm_router,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )


async def _agent_access_group_ceilings(
    valid_token: UserAPIKeyAuth, resolve_ceiling: CeilingResolver
) -> tuple[AgentAccessGroupCeiling, ...]:
    if not valid_token.agent_id:
        return ()

    from litellm.proxy.agent_endpoints.auth.agent_access_groups import resolve_managed_agent_ceilings

    managed: Final = managed_agent_policy(valid_token)
    if managed is not None:
        return await resolve_managed_agent_ceilings(managed)
    unmanaged: Final = await resolve_ceiling(valid_token.agent_id)
    return (unmanaged,) if unmanaged is not None else ()


def _managed_agent_model_grants(valid_token: UserAPIKeyAuth) -> frozenset[str]:
    managed: Final = managed_agent_policy(valid_token)
    granted: Final = (managed.object_permission or {}).get("models") if managed is not None else None
    if not isinstance(granted, (list, tuple)):
        return frozenset()
    return frozenset(name for name in _OBJECTS_ADAPTER.validate_python(granted) if isinstance(name, str))


async def agent_model_grants(
    valid_token: UserAPIKeyAuth, resolve_ceiling: CeilingResolver = resolve_agent_access_group_ceiling
) -> frozenset[str]:
    ceilings: Final = await _agent_access_group_ceilings(valid_token, resolve_ceiling)
    return _managed_agent_model_grants(valid_token).union(*(ceiling.models for ceiling in ceilings))


async def _check_agent_access_group_model_access(
    model: str | list[str] | None,  # mutable-ok: _can_object_call_model and the client message helper take list[str]
    valid_token: UserAPIKeyAuth | None,
    llm_router: Router | None,
    resolve_ceiling: CeilingResolver = resolve_agent_access_group_ceiling,
) -> Literal[True]:
    """Attached groups naming no model deny every model; the empty allowlist in ``_can_object_call_model`` allows."""
    if not model or valid_token is None:
        return True
    ceilings: Final = await _agent_access_group_ceilings(valid_token, resolve_ceiling)
    dispatched: Final = _resolve_team_alias(
        model, team_model_aliases_for_auth_check(valid_token), valid_token.team_id, llm_router
    )
    for ceiling in ceilings:
        if not ceiling.models:
            raise ModelAccessDeniedProxyException(
                message=model_access_denied_client_message(model=model),
                internal_message=f"agent {valid_token.agent_id} access groups grant no models",
                type=ProxyErrorTypes.agent_model_access_denied,
                param="model",
                code=status.HTTP_403_FORBIDDEN,
            )
        can_object_call_model(
            model=dispatched,
            llm_router=llm_router,
            models=sorted(ceiling.models),
            team_id=valid_token.team_id,
            object_type="agent",
            key_model_aliases=key_model_aliases_for_auth_check(valid_token),
            teamless_caller=teamless_caller_auth(valid_token),
        )
    return True


LoadedCallerTeam: TypeAlias = LiteLLM_TeamTable | None
LoadedCallerUser: TypeAlias = LiteLLM_UserTable | None
CallerTeamLoader: TypeAlias = Callable[[UserAPIKeyAuth], Awaitable[LoadedCallerTeam]]
CallerUserLoader: TypeAlias = Callable[[UserAPIKeyAuth], Awaitable[LoadedCallerUser]]


async def _check_agent_caller_model_access(
    model: str | list[str] | None,  # mutable-ok: the model checks it delegates to take list[str]
    valid_token: UserAPIKeyAuth | None,
    llm_router: Router | None,
    prisma_client: Optional["PrismaClient"],
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
    load_team: CallerTeamLoader = load_agent_caller_team,
    load_user: CallerUserLoader = load_agent_caller_user,
) -> None:
    """An agent key acting for an invoking user may call only what that user's own key could: the
    invoking team's models (and per-member scope) when a team was echoed, else the user's models."""
    if not model or valid_token is None:
        return
    caller_auth: Final = agent_caller_auth(valid_token)
    if caller_auth is None:
        return
    caller_team: Final = await load_team(valid_token)
    caller_key_model_aliases: Final = key_model_aliases_for_auth_check(valid_token)
    if caller_team is not None:
        await can_team_access_model(
            model=model,
            team_object=caller_team,
            llm_router=llm_router,
            prisma_client=prisma_client,
            key_model_aliases=caller_key_model_aliases,
        )
        await check_team_member_model_access(
            model=model,
            team_object=caller_team,
            valid_token=caller_auth,
            llm_router=llm_router,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
            key_model_aliases=caller_key_model_aliases,
        )
        return
    caller_user: Final = await load_user(valid_token)
    if caller_user is None:
        return
    await can_user_call_model(
        model=model,
        llm_router=llm_router,
        user_object=caller_user,
        key_model_aliases=caller_key_model_aliases,
        teamless_caller=teamless_caller_auth(caller_auth.model_copy(update={"user_role": caller_user.user_role})),
    )


def _model_in_team_aliases(model: str, team_model_aliases: dict[str, str] | None = None) -> bool:
    """
    Returns True if `model` being accessed is an alias of a team model

    - `model=gpt-4o`
    - `team_model_aliases={"gpt-4o": "gpt-4o-team-1"}`
        - returns True

    - `model=gp-4o`
    - `team_model_aliases={"o-3": "o3-preview"}`
        - returns False
    """
    if team_model_aliases:
        if model in team_model_aliases:
            return True
    return False


def key_model_aliases_for_auth_check(valid_token: UserAPIKeyAuth | None) -> Mapping[str, str] | None:
    return alias_map(valid_token.aliases) if valid_token is not None and valid_token.aliases else None


def team_model_aliases_for_auth_check(valid_token: UserAPIKeyAuth) -> Mapping[str, str] | None:
    return alias_map(valid_token.team_model_aliases) if valid_token.team_model_aliases else None


def _key_inherits_team_models(valid_token: UserAPIKeyAuth) -> bool:
    return SpecialModelNames.all_team_models.value in (valid_token.models or [])


def _resolve_key_models_for_auth_check(valid_token: UserAPIKeyAuth) -> list[str]:
    """
    Expand key model sentinels before auth checks.

    ``all-team-models`` means inherit the parent team's allowlist -- same
    semantics as ``get_key_models`` in ``model_checks.py``.

    If the key has no team_id, it inherits the full proxy model list
    (equivalent to an empty models field, i.e. unrestricted access).
    """
    models: Final = list(valid_token.models or [])
    if SpecialModelNames.all_team_models.value in models:
        if valid_token.team_id is None:
            return []
        return list(valid_token.team_models or [])
    return models


def _model_access_groups_serving_model(
    model: str | Sequence[str],
    llm_router: Router,
    team_id: str | None,
) -> frozenset[str]:
    """Every model access group whose deployments serve the requested model(s)."""
    requested: Final = (model,) if isinstance(model, str) else tuple(model)
    return frozenset(
        group
        for requested_model in requested
        for group in llm_router.registry().access_groups(model_name=requested_model, team_id=team_id)
    )


async def _team_member_granted_models(
    valid_token: UserAPIKeyAuth,
    team_object: LiteLLM_TeamTable | None,
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
    team_membership: LiteLLM_TeamMembership | None = None,
    team_membership_loaded: bool = False,
) -> Sequence[str]:
    """The member's own ``allowed_models`` scope; empty when the member is not narrowed below the team."""
    if team_object is None or valid_token.user_id is None:
        return ()

    if not team_membership_loaded:
        team_membership = await get_team_membership(
            user_id=valid_token.user_id,
            team_id=team_object.team_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )
    return () if team_membership is None else _member_allowed_models(team_membership)


async def _org_granted_models(
    valid_token: UserAPIKeyAuth,
    team_object: LiteLLM_TeamTable | None,
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
) -> Sequence[str]:
    """The org allowlist reached through the key, or through its team when the key names no org."""
    org_id: Final = valid_token.org_id or (team_object.organization_id if team_object is not None else None)
    if org_id is None:
        return ()

    try:
        org_object: Final = await get_org_object(
            org_id=org_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )
    except Exception as e:  # noqa: BLE001  # fail-safe: attribution degrades to "no org grant", it must never break auth
        verbose_proxy_logger.debug("access group attribution: org lookup failed: %s", e)
        return ()
    return org_object.models if org_object is not None else ()


async def _granted_model_lists(
    valid_token: UserAPIKeyAuth,
    team_object: LiteLLM_TeamTable | None,
    project_object: LiteLLM_ProjectTableCachedObj | None,
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
    team_membership: LiteLLM_TeamMembership | None = None,
    team_membership_loaded: bool = False,
) -> tuple[Sequence[str], ...]:
    """One model allowlist per level that participates in authorizing the request."""
    return (
        _resolve_key_models_for_auth_check(valid_token=valid_token),
        team_object.models if team_object is not None else (),
        await _team_member_granted_models(
            valid_token=valid_token,
            team_object=team_object,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
            team_membership=team_membership,
            team_membership_loaded=team_membership_loaded,
        ),
        project_object.models if project_object is not None else (),
        await _org_granted_models(
            valid_token=valid_token,
            team_object=team_object,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        ),
    )


async def collect_matched_model_access_groups(
    model: str | Sequence[str] | None,
    valid_token: UserAPIKeyAuth | None,
    team_object: LiteLLM_TeamTable | None,
    project_object: LiteLLM_ProjectTableCachedObj | None,
    llm_router: Router | None,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
    team_membership: LiteLLM_TeamMembership | None = None,
    team_membership_loaded: bool = False,
) -> tuple[str, ...]:
    """
    The budgeted model access groups that authorized this request, sorted and deduplicated.

    A group is charged only when its name appears on an allowlist the caller was granted -- key,
    team, team-member scope, project or org -- *and* that group serves the requested model. Asking
    for a model that merely belongs to a group attributes nothing, because nothing about the caller
    named the group.

    Levels are unioned, never ranked: a team granted ``*`` whose member is scoped to one group is
    still a caller gated by that group. An unrestricted allowlist (empty, ``*``) names no group and
    so contributes nothing.

    The whole walk is gated on the budget registry, because collecting every match costs a full scan
    of each allowlist where the plain access check stops at the first hit. An empty registry means no
    group carries a budget, so there is nothing to attribute and no work worth doing.
    """
    if model is None or valid_token is None or llm_router is None or prisma_client is None:
        return ()

    registry: Final = await _load_model_access_group_registry(
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
    )
    if registry is not None and not registry:
        return ()

    covering_groups: Final = _model_access_groups_serving_model(
        model=model,
        llm_router=llm_router,
        team_id=valid_token.team_id,
    )
    budgeted_groups: Final = covering_groups if registry is None else covering_groups & registry
    if not budgeted_groups:
        return ()

    granted: Final = frozenset(
        granted_model
        for granted_models in await _granted_model_lists(
            valid_token=valid_token,
            team_object=team_object,
            project_object=project_object,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
            team_membership=team_membership,
            team_membership_loaded=team_membership_loaded,
        )
        for granted_model in granted_models
    )
    return tuple(sorted(budgeted_groups & granted))


async def stamp_matched_model_access_groups(
    model: str | Sequence[str] | None,
    valid_token: UserAPIKeyAuth | None,
    team_object: LiteLLM_TeamTable | None,
    project_object: LiteLLM_ProjectTableCachedObj | None,
    llm_router: Router | None,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
    team_membership: LiteLLM_TeamMembership | None = None,
    team_membership_loaded: bool = False,
) -> tuple[str, ...]:
    """Record the groups that authorized this request on its auth object, for the post-call spend
    writer and the reservation counters, and hand them back for the budget check."""
    if valid_token is None:
        return ()

    try:
        matched: Final = await collect_matched_model_access_groups(
            model=model,
            valid_token=valid_token,
            team_object=team_object,
            project_object=project_object,
            llm_router=llm_router,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
            team_membership=team_membership,
            team_membership_loaded=team_membership_loaded,
        )
    except Exception as e:  # noqa: BLE001  # fail-safe: attribution is spend telemetry, it must never break auth
        verbose_proxy_logger.debug("model access group attribution failed: %s", e)
        return ()
    if not matched:
        return ()
    matched_groups: Final = list(matched)
    valid_token.matched_model_access_groups = matched_groups  # rebind-ok: request-scoped carrier for the writer
    return matched


async def can_key_call_model(
    model: str | list[str],
    llm_model_list: Sequence[object] | None,
    valid_token: UserAPIKeyAuth,
    llm_router: RegistryReader | None,
    prisma_client: DatabaseClient | None = None,
    team_aliases_grant_access: bool = False,
    request: Request | None = None,
) -> Literal[True]:
    """
    Checks if token can call a given model

    1. First checks native key-level model permissions (current implementation)
    2. If not allowed natively, falls back to access_group_ids on the key

    Returns:
        - True: if token allowed to call model

    Raises:
        - Exception: If token not allowed to call model
    """
    if _is_dashboard_session(valid_token) and personal_key_team_model_access_applies(valid_token):
        from litellm.proxy.proxy_server import (
            prisma_client as dashboard_prisma_client,
        )
        from litellm.proxy.proxy_server import (
            proxy_logging_obj,
            user_api_key_cache,
        )

        owner: Final = await _personal_key_owner(
            valid_token, dashboard_prisma_client, user_api_key_cache, proxy_logging_obj
        )
        return await can_personal_key_call_model_via_teams(
            model=model,
            user_object=owner,
            valid_token=valid_token,
            llm_router=llm_router,
            prisma_client=dashboard_prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )
    key_models: Final = _resolve_key_models_for_auth_check(valid_token=valid_token)
    inherits_team_models: Final = team_aliases_grant_access or _key_inherits_team_models(valid_token)
    try:
        return can_object_call_model(
            model=model,
            llm_router=llm_router,
            models=key_models,
            team_model_aliases=valid_token.team_model_aliases,
            team_id=valid_token.team_id,
            key_model_aliases=key_model_aliases_for_auth_check(valid_token),
            object_type="key",
            team_aliases_grant_access=inherits_team_models,
            teamless_caller=teamless_caller_auth(valid_token, request),
        )
    except ProxyException:
        # Fallback: check key's access_group_ids
        key_access_group_ids: Final = valid_token.access_group_ids or []
        if key_access_group_ids:
            models_from_groups: Final = await get_models_from_access_groups(
                access_group_ids=key_access_group_ids,
                prisma_client=prisma_client,
            )
            if models_from_groups:
                return can_object_call_model(
                    model=model,
                    llm_router=llm_router,
                    models=[*key_models, *models_from_groups],
                    team_model_aliases=valid_token.team_model_aliases,
                    team_id=valid_token.team_id,
                    key_model_aliases=key_model_aliases_for_auth_check(valid_token),
                    object_type="key",
                    team_aliases_grant_access=inherits_team_models,
                    teamless_caller=teamless_caller_auth(valid_token, request),
                )
        raise


async def _personal_key_owner(
    valid_token: UserAPIKeyAuth,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
    *,
    check_db_only: bool = False,
) -> LiteLLM_UserTable | None:
    if valid_token.user_id is None:
        return None
    try:
        return await get_user_object(
            user_id=valid_token.user_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            user_id_upsert=False,
            parent_otel_span=valid_token.parent_otel_span,
            proxy_logging_obj=proxy_logging_obj,
            check_db_only=check_db_only,
        )
    except Exception as e:  # noqa: BLE001  # fail closed: an owner that cannot be loaded grants nothing
        verbose_proxy_logger.warning(
            "Personal key team model access: owner lookup failed, granting nothing: %s",
            e,
        )
        return None


async def can_key_call_resolved_model(
    model: str,
    llm_model_list: Sequence[object] | None,
    valid_token: UserAPIKeyAuth,
    llm_router: RegistryReader | None,
) -> None:
    await _can_key_call_resolved_model(model, llm_model_list, valid_token.dashboard_model_access_auth(), llm_router)


async def _can_key_call_resolved_model(
    model: str,
    llm_model_list: Sequence[object] | None,
    valid_token: UserAPIKeyAuth,
    llm_router: RegistryReader | None,
) -> None:
    from litellm.proxy.auth.customer_hierarchy_auth import check_customer_hierarchy_model_access
    from litellm.proxy.proxy_server import (
        prisma_client,
        proxy_logging_obj,
        user_api_key_cache,
    )

    check_customer_model_access(model=model, valid_token=valid_token, llm_router=llm_router)
    if valid_token.customer_hierarchy is not None:
        check_customer_hierarchy_model_access(
            valid_token.customer_hierarchy, model, llm_router, teamless_caller=teamless_caller_auth(valid_token)
        )
    if not _key_inherits_team_models(valid_token):
        await can_key_call_model(
            model=model,
            llm_model_list=llm_model_list,
            valid_token=valid_token,
            llm_router=llm_router,
        )

    team_object: LiteLLM_TeamTableCachedObj | None = None
    team_object_from_lookup = False
    if valid_token.team_id is not None:
        try:
            team_object = await get_team_object(
                team_id=valid_token.team_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                parent_otel_span=valid_token.parent_otel_span,
                proxy_logging_obj=proxy_logging_obj,
            )
            team_object_from_lookup = True
        except Exception:
            team_object = LiteLLM_TeamTableCachedObj(
                team_id=valid_token.team_id,
                models=valid_token.team_models,
                blocked=valid_token.team_blocked,
                team_alias=valid_token.team_alias,
                metadata=valid_token.team_metadata,
                object_permission_id=valid_token.team_object_permission_id,
                object_permission=valid_token.team_object_permission,
            )

    if team_object is not None:
        try:
            await can_team_access_model(
                model=model,
                team_object=team_object,
                llm_router=llm_router,
                team_model_aliases=valid_token.team_model_aliases,
                key_model_aliases=key_model_aliases_for_auth_check(valid_token),
            )
        except ProxyException as team_denial:
            if team_denial.type != ProxyErrorTypes.team_model_access_denied:
                raise
            if not await key_access_group_grants_model(
                model=model,
                valid_token=valid_token,
                team_object=team_object,
                llm_router=llm_router,
                key_model_aliases=key_model_aliases_for_auth_check(valid_token),
            ):
                raise

        if valid_token.user_id is not None and team_object_from_lookup:
            await check_team_member_model_access(
                model=model,
                team_object=team_object,
                valid_token=valid_token,
                llm_router=llm_router,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                proxy_logging_obj=proxy_logging_obj,
                key_model_aliases=key_model_aliases_for_auth_check(valid_token),
            )

    if personal_key_team_model_access_applies(valid_token) and valid_token.user_id is not None:
        owner: Final = await _personal_key_owner(
            valid_token=valid_token,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )
        await can_personal_key_call_model_via_teams(
            model=model,
            user_object=owner,
            valid_token=valid_token,
            llm_router=llm_router,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )

    if valid_token.project_id is not None:
        project_object: Final = await get_project_object(
            project_id=valid_token.project_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )
        if project_object is not None and len(project_object.models) > 0:
            can_project_access_model(
                model=model,
                project_object=project_object,
                llm_router=llm_router,
                key_model_aliases=key_model_aliases_for_auth_check(valid_token),
            )

    if valid_token.end_user_id is not None and prisma_client is not None:
        key_metadata: Final = _KEY_METADATA_ADAPTER.validate_python(valid_token.metadata)
        end_user_object: Final = await get_end_user_object(
            end_user_id=valid_token.end_user_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
            token_end_user_max_budget=valid_token.end_user_max_budget,
            key_end_user_budget_id=get_key_end_user_budget_id(key_metadata),
        )
        if end_user_object is not None and end_user_object.models:
            can_customer_access_model(
                model=model,
                end_user_object=end_user_object,
                llm_router=llm_router,
                valid_token=valid_token,
            )


def can_org_access_model(
    model: str,
    org_object: LiteLLM_OrganizationTable | None,
    llm_router: Router | None,
    team_model_aliases: dict[str, str] | None = None,
) -> Literal[True]:
    """
    Returns True if the team can access a specific model.

    """
    return can_object_call_model(
        model=model,
        llm_router=llm_router,
        models=org_object.models if org_object else [],
        team_model_aliases=team_model_aliases,
        object_type="org",
    )


async def can_team_access_model(
    model: str | list[str],
    team_object: LiteLLM_TeamTable | None,
    llm_router: RegistryReader | None,
    team_model_aliases: dict[str, str] | None = None,
    key_model_aliases: Mapping[str, str] | None = None,
    prisma_client: DatabaseClient | None = None,
) -> Literal[True]:
    """
    Returns True if the team can access a specific model.

    1. First checks native team-level model permissions (current implementation)
    2. If not allowed natively, falls back to access_group_ids on the team
    """
    try:
        return can_object_call_model(
            model=model,
            llm_router=llm_router,
            models=team_object.models if team_object else [],
            team_model_aliases=team_model_aliases,
            team_id=team_object.team_id if team_object else None,
            key_model_aliases=key_model_aliases,
            object_type="team",
        )
    except ProxyException:
        # Fallback: check team's access_group_ids
        team_access_group_ids: Final = (team_object.access_group_ids or []) if team_object else []
        if team_access_group_ids:
            models_from_groups: Final = await get_models_from_access_groups(
                access_group_ids=team_access_group_ids,
                prisma_client=prisma_client,
            )
            if models_from_groups:
                return can_object_call_model(
                    model=model,
                    llm_router=llm_router,
                    models=list(dict.fromkeys([*(team_object.models if team_object else []), *models_from_groups])),
                    team_model_aliases=team_model_aliases,
                    team_id=team_object.team_id if team_object else None,
                    key_model_aliases=key_model_aliases,
                    object_type="team",
                )
        raise


def _group_grants_key(
    group: LiteLLM_AccessGroupTable, valid_token: UserAPIKeyAuth, team_object: LiteLLM_TeamTable | None
) -> bool:
    key_team_id: Final = valid_token.team_id or (team_object.team_id if team_object is not None else None)
    return (
        bool(key_team_id and key_team_id in (group.assigned_team_ids or []))
        or bool(valid_token.token and valid_token.token in (group.assigned_key_ids or []))
        or group.access_group_id in valid_token.access_group_rule_grants
    )


async def get_authorized_resources_from_key_access_groups(
    valid_token: UserAPIKeyAuth | None,
    team_object: LiteLLM_TeamTable | None,
    resource_field: Literal["access_model_names", "access_mcp_server_ids", "access_agent_ids", "access_skill_names"],
    check_db_only: bool = False,
    strict_errors: bool = False,
) -> list[str]:
    """
    For each access_group_id on the key, fetch the LiteLLM_AccessGroupTable row
    and contribute its `resource_field` only if the group authorizes the caller
    as an owner — that is, the group's `assigned_team_ids` includes the key's
    `team_id`, or the group's `assigned_key_ids` includes the key's token. This
    preserves the team-as-owner boundary while still letting a group reach the
    key without first being added to the team's `access_group_ids` list.
    """
    if valid_token is None:
        return []
    key_access_group_ids: Final = list(valid_token.access_group_ids or [])
    if not key_access_group_ids:
        return []

    from litellm.proxy.proxy_server import prisma_client as _prisma_client
    from litellm.proxy.proxy_server import proxy_logging_obj as _proxy_logging_obj
    from litellm.proxy.proxy_server import user_api_key_cache as _user_api_key_cache

    if _prisma_client is None or _user_api_key_cache is None:
        return []

    authorized_resources: Final[list[str]] = []
    for ag_id in key_access_group_ids:
        try:
            ag = await get_access_object(
                access_group_id=ag_id,
                prisma_client=_prisma_client,
                user_api_key_cache=_user_api_key_cache,
                proxy_logging_obj=_proxy_logging_obj,
                check_db_only=check_db_only,
            )
        except AccessGroupNotFoundError:
            if check_db_only or strict_errors:
                raise
            continue
        except Exception:
            if check_db_only or strict_errors or strict_cache_refill():
                raise
            continue
        if _group_grants_key(ag, valid_token, team_object):
            authorized_resources.extend(getattr(ag, resource_field, []) or [])

    return list(set(authorized_resources))


async def key_access_group_grants_model(
    model: str | list[str],
    valid_token: UserAPIKeyAuth | None,
    team_object: LiteLLM_TeamTable | None,
    llm_router: RegistryReader | None,
    key_model_aliases: Mapping[str, str] | None = None,
) -> bool:
    """
    Returns True if the key's `access_group_ids` expand to models that grant
    access to `model`. Used to let a key's access group override a team's
    model restriction in `common_checks`.
    """
    authorized_models: Final = await get_authorized_resources_from_key_access_groups(
        valid_token=valid_token,
        team_object=team_object,
        resource_field="access_model_names",
    )
    if not authorized_models:
        return False
    try:
        can_object_call_model(
            model=model,
            llm_router=llm_router,
            models=authorized_models,
            team_model_aliases=valid_token.team_model_aliases if valid_token else None,
            team_id=valid_token.team_id if valid_token else None,
            key_model_aliases=key_model_aliases,
            object_type="key",
            teamless_caller=teamless_caller_auth(valid_token),
        )
        return True
    except ProxyException:
        return False


_key_access_group_grants_model: Final = key_access_group_grants_model


def can_project_access_model(
    model: str | list[str],
    project_object: LiteLLM_ProjectTable,
    llm_router: RegistryReader | None,
    key_model_aliases: Mapping[str, str] | None = None,
) -> Literal[True]:
    """
    Returns True if the project can access a specific model.

    Raises ProxyException if access is denied.
    """
    return can_object_call_model(
        model=model,
        llm_router=llm_router,
        models=project_object.models if project_object else [],
        team_id=project_object.team_id if project_object else None,
        key_model_aliases=key_model_aliases,
        object_type="project",
    )


def _can_customer_scope_call_model(
    model: str | Sequence[str],
    models: Sequence[str],
    llm_router: RegistryReader | None,
    valid_token: UserAPIKeyAuth | None,
    request: Request | None = None,
) -> Literal[True]:
    team_model_aliases: Final = team_model_aliases_for_auth_check(valid_token) if valid_token is not None else None
    team_id: Final = valid_token.team_id if valid_token is not None else None
    key_model_aliases: Final = key_model_aliases_for_auth_check(valid_token)

    def check(name: str) -> None:
        team_target: Final = (
            _live_team_alias_target(name, team_model_aliases, team_id, llm_router) if team_model_aliases else name
        )
        if team_target != name and name in models:
            return
        can_object_call_model(
            model=team_target,
            llm_router=llm_router,
            models=list(models),
            key_model_aliases=key_model_aliases,
            object_type="customer",
            teamless_caller=teamless_caller_auth(valid_token, request),
        )

    for name in (model,) if isinstance(model, str) else model:
        check(name)
    return True


def can_customer_access_model(
    model: str | list[str],
    end_user_object: LiteLLM_EndUserTable,
    llm_router: RegistryReader | None,
    valid_token: UserAPIKeyAuth | None,
    request: Request | None = None,
) -> Literal[True]:
    return _can_customer_scope_call_model(model, end_user_object.models or (), llm_router, valid_token, request)


def check_customer_model_access(
    model: str | Sequence[str], valid_token: UserAPIKeyAuth, llm_router: RegistryReader | None
) -> None:
    for scope in valid_token.customer_model_scopes:
        _can_customer_scope_call_model(model, scope, llm_router, valid_token)


def user_grant_allows_model(
    *,
    model: str,
    grant: "UserModelGrant",
    llm_router: RegistryReader | None,
    key_model_aliases: Mapping[str, str] | None = None,
) -> bool:
    from litellm.proxy.auth.resolvers.grants import (
        RestrictedModelGrant,
        UnreadableModelGrant,
        UnrestrictedModelGrant,
    )

    match grant:
        case UnreadableModelGrant():
            return False
        case UnrestrictedModelGrant():
            return True
        case RestrictedModelGrant(models=models):
            if SpecialModelNames.no_default_models.value in models:
                return False
            try:
                return can_object_call_model(
                    model=model,
                    llm_router=llm_router,
                    models=list(models),
                    key_model_aliases=key_model_aliases,
                    object_type="user",
                )
            except ProxyException:
                return False


async def can_user_call_model(
    model: str | list[str],
    llm_router: Router | None,
    user_object: LiteLLM_UserTable | None,
    key_model_aliases: Mapping[str, str] | None = None,
    teamless_caller: UserAPIKeyAuth | None = None,
) -> Literal[True]:
    from litellm.proxy.auth.resolvers.grants import (
        RestrictedModelGrant,
        UnreadableModelGrant,
        UnrestrictedModelGrant,
        read_user_model_grant,
    )

    if user_object is None:
        return True

    match read_user_model_grant(user_object):
        case UnrestrictedModelGrant():
            return True
        case UnreadableModelGrant():
            raise ModelAccessDeniedProxyException(
                message=model_access_denied_client_message(model=model),
                internal_message=f"User model grants are unreadable. Tried to access {model}",
                type=ProxyErrorTypes.key_model_access_denied,
                param="model",
                code=status.HTTP_403_FORBIDDEN,
            )
        case RestrictedModelGrant(models=models):
            if SpecialModelNames.no_default_models.value in models:
                internal_message: Final = (
                    f"User not allowed to access model. No default model access, only team models allowed. "
                    f"Tried to access {model}"
                )
                raise ModelAccessDeniedProxyException(
                    message=model_access_denied_client_message(model=model),
                    internal_message=internal_message,
                    type=ProxyErrorTypes.key_model_access_denied,
                    param="model",
                    code=status.HTTP_403_FORBIDDEN,
                )

            return can_object_call_model(
                model=model,
                llm_router=llm_router,
                models=list(models),
                key_model_aliases=key_model_aliases,
                object_type="user",
                teamless_caller=teamless_caller,
            )


def personal_key_owner_model_access_applies(
    *,
    user_api_key_dict: UserAPIKeyAuth,
    requested_team_object: LiteLLM_TeamTableCachedObj | None,
    key_models: Sequence[str],
    team_models: Sequence[str],
) -> bool:
    return (
        user_api_key_dict.via_virtual_key
        and user_api_key_dict.team_id is None
        and requested_team_object is None
        and user_api_key_dict.user_id is not None
        and user_api_key_dict.api_key != LITELLM_PROXY_MASTER_KEY_ALIAS
        and user_api_key_dict.user_role not in (LitellmUserRoles.PROXY_ADMIN, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY)
        and not key_models
        and not team_models
        and not (_is_dashboard_session(user_api_key_dict) and personal_key_team_model_access_applies(user_api_key_dict))
    )


async def personal_key_owner_visible_models(
    *,
    models: Sequence[str],
    user_api_key_dict: UserAPIKeyAuth,
    llm_router: RegistryReader | None,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache | None,
    proxy_logging_obj: ProxyLogging | None,
) -> tuple[str, ...]:
    from litellm.proxy.auth.resolvers.grants import (
        RestrictedModelGrant,
        UnreadableModelGrant,
        UnrestrictedModelGrant,
        read_user_model_grant,
    )

    if user_api_key_cache is None or user_api_key_dict.user_id is None:
        return ()
    try:
        owner: Final = await get_user_object(
            user_id=user_api_key_dict.user_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            user_id_upsert=False,
            parent_otel_span=user_api_key_dict.parent_otel_span,
            proxy_logging_obj=proxy_logging_obj,
        )
    except Exception:  # noqa: BLE001  # fail closed if user lookup raises any cache/DB error
        verbose_proxy_logger.debug(
            "Failed to load owner models while listing models for a personal virtual key",
            exc_info=True,
        )
        return ()

    grant: Final = read_user_model_grant(owner)
    match grant:
        case UnreadableModelGrant():
            return ()
        case UnrestrictedModelGrant():
            return tuple(models)
        case RestrictedModelGrant():
            aliases: Final = key_model_aliases_for_auth_check(user_api_key_dict)
            return tuple(
                model
                for model in models
                if user_grant_allows_model(
                    model=model,
                    grant=grant,
                    llm_router=llm_router,
                    key_model_aliases=aliases,
                )
            )


def personal_key_team_model_access_applies(valid_token: UserAPIKeyAuth | None) -> bool:
    return (
        valid_token is not None
        and (
            _is_dashboard_session(valid_token)
            or (bool(litellm.personal_key_model_access_from_teams) and valid_token.team_id is None)
        )
        and valid_token.user_id is not None
        and valid_token.api_key != LITELLM_PROXY_MASTER_KEY_ALIAS
        and valid_token.user_role != LitellmUserRoles.PROXY_ADMIN
    )


def personal_key_inherits_team_grants(valid_token: UserAPIKeyAuth | None) -> bool:
    """MCP server, MCP tool and agent inheritance is for a virtual key only. A keyless auth with no
    team (one grant source of an admitted subject, a JWT user) resolves as the plain caller it is."""
    return (
        personal_key_team_model_access_applies(valid_token)
        and valid_token is not None
        and valid_token.team_id is None
        and valid_token.api_key is not None
    )


def _dashboard_user_grants_model(
    model: str,
    valid_token: UserAPIKeyAuth,
    user_object: LiteLLM_UserTable | None,
    llm_router: RegistryReader | None,
) -> bool:
    from litellm.proxy.auth.resolvers.grants import read_user_model_grant

    if not _is_dashboard_session(valid_token) or user_object is None:
        return False
    return user_grant_allows_model(
        model=model,
        grant=read_user_model_grant(user_object),
        llm_router=llm_router,
        key_model_aliases=key_model_aliases_for_auth_check(valid_token),
    )


@dataclass(frozen=True, slots=True)
class _PersonalKeyTeamLoad:
    team: LiteLLM_TeamTableCachedObj | None
    unreadable: bool
    withheld_team: LiteLLM_TeamTableCachedObj | None


async def _load_personal_key_team_with_status(
    team_id: str,
    valid_token: UserAPIKeyAuth,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
    *,
    check_db_only: bool = False,
) -> _PersonalKeyTeamLoad:
    try:
        team_object: Final = await get_team_object(
            team_id=team_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            parent_otel_span=valid_token.parent_otel_span,
            proxy_logging_obj=proxy_logging_obj,
            check_db_only=check_db_only,
        )
    except Exception as e:  # noqa: BLE001  # fail closed: a team that cannot be loaded grants nothing
        verbose_proxy_logger.warning(
            "Personal key team model access: team=%s lookup failed, granting nothing: %s", team_id, e
        )
        return _PersonalKeyTeamLoad(team=None, unreadable=True, withheld_team=None)
    if team_object.blocked is True:
        return _PersonalKeyTeamLoad(team=None, unreadable=False, withheld_team=team_object)
    return _PersonalKeyTeamLoad(team=team_object, unreadable=False, withheld_team=None)


async def _load_personal_key_team(
    team_id: str,
    valid_token: UserAPIKeyAuth,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
    *,
    check_db_only: bool = False,
) -> LiteLLM_TeamTableCachedObj | None:
    loaded: Final = await _load_personal_key_team_with_status(
        team_id=team_id,
        valid_token=valid_token,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
        check_db_only=check_db_only,
    )
    return loaded.team


async def _load_personal_key_teams(
    user_object: LiteLLM_UserTable,
    valid_token: UserAPIKeyAuth,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
    *,
    check_db_only: bool = False,
) -> tuple[LiteLLM_TeamTableCachedObj | None, ...]:
    return tuple(
        await asyncio.gather(
            *(
                _load_personal_key_team(
                    team_id=team_id,
                    valid_token=valid_token,
                    prisma_client=prisma_client,
                    user_api_key_cache=user_api_key_cache,
                    proxy_logging_obj=proxy_logging_obj,
                    check_db_only=check_db_only,
                )
                for team_id in dict.fromkeys(user_object.teams)
            )
        )
    )


async def _team_grants_personal_key_model(
    model: str,
    team_object: LiteLLM_TeamTableCachedObj,
    valid_token: UserAPIKeyAuth,
    llm_router: RegistryReader | None,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
) -> bool:
    key_model_aliases: Final = key_model_aliases_for_auth_check(valid_token)
    try:
        await can_team_access_model(
            model=model,
            team_object=team_object,
            llm_router=llm_router,
            key_model_aliases=key_model_aliases,
            prisma_client=prisma_client,
        )
        await _check_team_member_model_access(
            model=model,
            team_object=team_object,
            valid_token=valid_token,
            llm_router=llm_router,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
            key_model_aliases=key_model_aliases,
        )
        if _is_dashboard_session(valid_token):
            return prisma_client is not None and await _personal_key_team_within_budget(
                team=team_object,
                valid_token=valid_token,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                proxy_logging_obj=proxy_logging_obj,
            )
    except ProxyException:
        return False
    except Exception as e:  # noqa: BLE001  # fail closed: a team check that errors grants nothing
        verbose_proxy_logger.warning(
            "Personal key team model access: team=%s check failed, granting nothing: %s", team_object.team_id, e
        )
        return False
    return True


async def _loaded_teams_allow_model(
    model: str,
    teams: tuple[LiteLLM_TeamTableCachedObj | None, ...],
    valid_token: UserAPIKeyAuth,
    llm_router: RegistryReader | None,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
) -> bool:
    loaded: Final = tuple(team for team in teams if team is not None)
    if not loaded:
        return False
    grants: Final = await asyncio.gather(
        *(
            _team_grants_personal_key_model(
                model=model,
                team_object=team,
                valid_token=valid_token,
                llm_router=llm_router,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                proxy_logging_obj=proxy_logging_obj,
            )
            for team in loaded
        )
    )
    return any(grants)


async def _personal_key_listing_teams(
    user_api_key_dict: UserAPIKeyAuth,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache | None,
    proxy_logging_obj: ProxyLogging | None,
    *,
    check_db_only: bool = False,
) -> tuple[LiteLLM_TeamTableCachedObj | None, ...]:
    if (
        user_api_key_dict.user_id is None
        or prisma_client is None
        or user_api_key_cache is None
        or proxy_logging_obj is None
    ):
        return ()
    owner: Final = await _personal_key_owner(
        valid_token=user_api_key_dict,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
        check_db_only=check_db_only,
    )
    if owner is None:
        return ()
    return await _load_personal_key_teams(
        user_object=owner,
        valid_token=user_api_key_dict,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
        check_db_only=check_db_only,
    )


async def _personal_key_team_within_budget(
    team: LiteLLM_TeamTableCachedObj,
    valid_token: UserAPIKeyAuth,
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
    *,
    check_db_only: bool = False,
) -> bool:
    if (
        valid_token.dashboard_session_origin is not None
        and valid_token.dashboard_session_billing_team_id == team.team_id
    ):
        return True
    source: Final = valid_token.model_copy(
        update={"team_id": team.team_id, "org_id": valid_token.org_id or team.organization_id}
    )
    try:
        await team_max_budget_check(
            team_object=team,
            valid_token=source,
            proxy_logging_obj=proxy_logging_obj,
        )
        await _team_multi_budget_check(team_object=team)
        if check_db_only:
            team_member_user_id: Final = valid_token.user_id
            if team_member_user_id is None:
                return False
            team_membership: Final = await get_team_membership(
                user_id=team_member_user_id,
                team_id=team.team_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                proxy_logging_obj=proxy_logging_obj,
                check_db_only=True,
            )
            await _check_team_member_budget(
                team_object=team,
                user_object=None,
                valid_token=source,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                proxy_logging_obj=proxy_logging_obj,
                team_membership=team_membership,
                team_membership_loaded=True,
            )
        else:
            await _check_team_member_budget(
                team_object=team,
                user_object=None,
                valid_token=source,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                proxy_logging_obj=proxy_logging_obj,
            )
        await organization_max_budget_check(
            valid_token=source,
            team_object=team,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )
    except litellm.BudgetExceededError:
        return False
    except Exception as e:  # noqa: BLE001  # fail closed: a team whose budget cannot be checked grants nothing
        verbose_proxy_logger.warning("Failed to check budget for personal key team %s, skipping: %s", team.team_id, e)
        return False
    return True


@dataclass(frozen=True, slots=True)
class PersonalKeyOwnerTeams:
    teams: tuple[LiteLLM_TeamTableCachedObj, ...]
    unreadable: bool
    withheld: tuple[LiteLLM_TeamTableCachedObj, ...]


async def personal_key_owner_teams_with_status(
    valid_token: UserAPIKeyAuth,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache | None,
    proxy_logging_obj: ProxyLogging | None,
    *,
    check_db_only: bool = False,
) -> PersonalKeyOwnerTeams:
    """The owner's current, loadable, unblocked, within-budget teams: the grant sources a personal key inherits
    MCP server, MCP tool and agent access from under ``personal_key_model_access_from_teams``."""
    if valid_token.user_id is None or prisma_client is None or user_api_key_cache is None or proxy_logging_obj is None:
        return PersonalKeyOwnerTeams(teams=(), unreadable=False, withheld=())
    owner: Final = await _personal_key_owner(
        valid_token=valid_token,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
        check_db_only=check_db_only,
    )
    if owner is None:
        return PersonalKeyOwnerTeams(teams=(), unreadable=False, withheld=())
    team_ids: Final = tuple(team_id for team_id in dict.fromkeys(owner.teams) if team_id and team_id != UI_TEAM_ID)
    team_loads: Final = await asyncio.gather(
        *(
            _load_personal_key_team_with_status(
                team_id=team_id,
                valid_token=valid_token,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                proxy_logging_obj=proxy_logging_obj,
                check_db_only=check_db_only,
            )
            for team_id in team_ids
        )
    )
    blocked_teams: Final = tuple(
        load.withheld_team
        for load in team_loads
        if load.withheld_team is not None
        and (valid_token.org_id is None or load.withheld_team.organization_id in (None, valid_token.org_id))
    )
    loaded_teams: Final = tuple(load.team for load in team_loads if load.team is not None)
    eligible: Final = tuple(
        team
        for team in loaded_teams
        if valid_token.org_id is None or team.organization_id in (None, valid_token.org_id)
    )
    if not eligible:
        return PersonalKeyOwnerTeams(
            teams=(),
            unreadable=any(load.unreadable for load in team_loads),
            withheld=blocked_teams,
        )
    within_budget: Final = await asyncio.gather(
        *(
            _personal_key_team_within_budget(
                team=team,
                valid_token=valid_token,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                proxy_logging_obj=proxy_logging_obj,
                check_db_only=check_db_only,
            )
            for team in eligible
        )
    )
    return PersonalKeyOwnerTeams(
        teams=tuple(team for team, allowed in zip(eligible, within_budget, strict=True) if allowed),
        unreadable=any(load.unreadable for load in team_loads),
        withheld=(
            *blocked_teams,
            *(team for team, allowed in zip(eligible, within_budget, strict=True) if not allowed),
        ),
    )


async def personal_key_owner_teams(
    valid_token: UserAPIKeyAuth,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache | None,
    proxy_logging_obj: ProxyLogging | None,
    *,
    check_db_only: bool = False,
) -> tuple[LiteLLM_TeamTableCachedObj, ...]:
    return (
        await personal_key_owner_teams_with_status(
            valid_token=valid_token,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
            check_db_only=check_db_only,
        )
    ).teams


async def dashboard_model_billing_auth(
    auth: UserAPIKeyAuth,
    model: str | Sequence[str] | None,
    llm_router: RegistryReader | None,
) -> UserAPIKeyAuth:
    from litellm.proxy.auth.team_grants import team_grant_billing_auth_update
    from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

    if not _is_dashboard_session(auth) or not personal_key_team_model_access_applies(auth) or model is None:
        return auth
    origin: Final = auth.dashboard_session_origin or auth
    owner: Final = await _personal_key_owner(origin, prisma_client, user_api_key_cache, proxy_logging_obj)
    if not isinstance(model, str):
        if not all(_dashboard_user_grants_model(entry, origin, owner, llm_router) for entry in model):
            raise HTTPException(status_code=403, detail="Dashboard batches cannot use team-only models")
        return auth
    fields: Final = frozenset(
        name for name in UserAPIKeyAuth.model_fields if name.startswith(("team_", "organization_")) or name == "org_id"
    )
    original_billing: Final = TypeAdapter(Mapping[str, object]).validate_python(origin.model_dump(include=set(fields)))
    base: Final = auth.model_copy(update=original_billing)
    if _dashboard_user_grants_model(model, origin, owner, llm_router):
        if auth.dashboard_session_origin is None:
            base.bind_dashboard_session(origin, model=model)
        return base
    team: Final = await _dashboard_model_billing_team(base, model, llm_router)
    membership: Final = (
        await get_team_membership(
            user_id=origin.user_id,
            team_id=team.team_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )
        if origin.user_id is not None and prisma_client is not None
        else None
    )
    update: Final = await team_grant_billing_auth_update(base, team, membership)
    billed: Final = base.model_copy(update=update)
    if auth.dashboard_session_origin is None:
        billed.bind_dashboard_session(origin, model=model)
    return billed


async def _dashboard_model_billing_team(
    origin: UserAPIKeyAuth, model: str, llm_router: RegistryReader | None
) -> LiteLLM_TeamTableCachedObj:
    from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

    teams: Final = await _personal_key_listing_teams(origin, prisma_client, user_api_key_cache, proxy_logging_obj)
    loaded: Final = tuple(team for team in teams if team is not None)
    allowed: Final = await asyncio.gather(
        *(
            _team_grants_personal_key_model(
                model, team, origin, llm_router, prisma_client, user_api_key_cache, proxy_logging_obj
            )
            for team in loaded
        )
    )
    eligible: Final = tuple(team for team, granted in zip(loaded, allowed, strict=True) if granted)
    if not eligible:
        raise ModelAccessDeniedProxyException(
            message=model_access_denied_client_message(model=model),
            internal_message=f"No eligible owner team grants dashboard model {model}",
            type=ProxyErrorTypes.key_model_access_denied,
            param="model",
            code=status.HTTP_403_FORBIDDEN,
        )
    return min(eligible, key=lambda source: source.team_id)


async def personal_key_team_visible_models(
    models: Sequence[str],
    user_api_key_dict: UserAPIKeyAuth,
    llm_router: Router | None,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache | None,
    proxy_logging_obj: ProxyLogging | None,
    only_model_access_groups: bool = False,
    team_object: LiteLLM_TeamTableCachedObj | None = None,
    return_wildcard_routes: bool = False,
) -> tuple[str, ...]:
    owner: Final = (
        await _personal_key_owner(user_api_key_dict, prisma_client, user_api_key_cache, proxy_logging_obj)
        if _is_dashboard_session(user_api_key_dict)
        and team_object is None
        and user_api_key_cache is not None
        and proxy_logging_obj is not None
        else None
    )
    candidates: Final = (
        tuple(
            dict.fromkeys(
                (
                    *models,
                    *(name for name in llm_router.registry().names() if return_wildcard_routes or "*" not in name),
                )
            )
        )
        if _is_dashboard_session(user_api_key_dict)
        and llm_router is not None
        and not only_model_access_groups
        and team_object is None
        else models
    )
    teams: Final = tuple(
        (team_object,)
        if team_object is not None
        else await _personal_key_listing_teams(
            user_api_key_dict=user_api_key_dict,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )
    )
    return tuple(
        [
            model
            for model in candidates
            if (team_object is None and _dashboard_user_grants_model(model, user_api_key_dict, owner, llm_router))
            or (
                bool(teams)
                and prisma_client is not None
                and user_api_key_cache is not None
                and proxy_logging_obj is not None
                and await _loaded_teams_allow_model(
                    model=model,
                    teams=teams,
                    valid_token=user_api_key_dict,
                    llm_router=llm_router,
                    prisma_client=prisma_client,
                    user_api_key_cache=user_api_key_cache,
                    proxy_logging_obj=proxy_logging_obj,
                )
            )
        ]
    )


async def can_personal_key_call_model_via_teams(
    model: str | Sequence[str],
    user_object: LiteLLM_UserTable | None,
    valid_token: UserAPIKeyAuth,
    llm_router: RegistryReader | None,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
) -> Literal[True]:
    requested_models: Final = (model,) if isinstance(model, str) else tuple(model)
    teams: Final = (
        await _load_personal_key_teams(
            user_object=user_object,
            valid_token=valid_token,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )
        if user_object is not None
        else ()
    )
    for requested_model in requested_models:
        if _dashboard_user_grants_model(requested_model, valid_token, user_object, llm_router):
            continue
        if user_object is None or not await _loaded_teams_allow_model(
            model=requested_model,
            teams=teams,
            valid_token=valid_token,
            llm_router=llm_router,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        ):
            raise ModelAccessDeniedProxyException(
                message=model_access_denied_client_message(model=requested_model),
                internal_message=(
                    f"Personal key model access is derived from the owner's teams. User={valid_token.user_id}, "
                    f"teams={user_object.teams if user_object is not None else None}, "
                    f"model={requested_model}"
                ),
                type=ProxyErrorTypes.key_model_access_denied,
                param="model",
                code=status.HTTP_403_FORBIDDEN,
            )
    return True


def _search_tool_names_from_object_permission(
    object_permission: LiteLLM_ObjectPermissionTable | None,
) -> list[str]:
    """Return allowlisted search tool names from object_permission (empty = unrestricted)."""
    if object_permission is None:
        return []
    raw: Final = object_permission.search_tools
    if not raw:
        return []
    return list(raw)


def _can_object_call_search_tool(
    search_tool_name: str,
    allowed_search_tools: list[str],
    object_type: Literal["key", "team", "project", "user"],
) -> Literal[True]:
    """
    Check if an object (key/team/project/user) can access a specific search tool.

    Similar to _can_object_call_model but for search tools.

    Args:
        search_tool_name: The search tool being requested
        allowed_search_tools: List of allowed search tool names for this object
        object_type: Type of object for error messaging

    Returns:
        True if access is allowed

    Raises:
        ProxyException if access is denied
    """
    # Empty list means all search tools are allowed
    if not allowed_search_tools:
        return True

    # Check if the search tool is in the allowlist
    if search_tool_name in allowed_search_tools:
        return True

    # Access denied
    raise ProxyException(
        message=f"{object_type.capitalize()} not allowed to access search tool: {search_tool_name}. "
        f"Allowed search tools: {allowed_search_tools}",
        type=ProxyErrorTypes.key_model_access_denied,
        param="search_tool_name",
        code=status.HTTP_403_FORBIDDEN,
    )


TeamObjectLoader: TypeAlias = Callable[[], Awaitable[LiteLLM_TeamTable | None]]


@dataclass(frozen=True)
class SearchToolGrants:
    """
    The key, team and user grants that scope one caller's search tools. Every layer in `strict_layers`
    must list the tool, and any other loaded grant only narrows when its list is nonempty
    """

    grants: Mapping[GrantLayer, LiteLLM_ObjectPermissionTable | None]
    strict_layers: frozenset[GrantLayer]


def _search_tool_deny_by_default(general_settings: Mapping[str, object]) -> bool:
    """
    Startup rejects a non-boolean value from the config file. A non-boolean value that reaches
    general_settings another way enables the policy, so only search tool requests are denied.
    """
    try:
        return ConfigGeneralSettings.model_validate(
            MappingProxyType(
                {"search_tool_deny_by_default": general_settings.get("search_tool_deny_by_default", False)}
            )
        ).search_tool_deny_by_default
    except ValidationError:
        return True


def _is_dashboard_session(valid_token: UserAPIKeyAuth | None) -> bool:
    return valid_token is not None and (
        valid_token.team_id == UI_TEAM_ID or valid_token.dashboard_session_origin is not None
    )


def _is_search_tool_strict_identity(valid_token: UserAPIKeyAuth) -> bool:
    if not _is_dashboard_session(valid_token):
        return _is_strict_grant_identity(valid_token)
    return valid_token.user_role not in (
        LitellmUserRoles.PROXY_ADMIN,
        LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
    )


def _search_tool_strict_layers(
    valid_token: UserAPIKeyAuth, team_object: LiteLLM_TeamTable | None
) -> frozenset[GrantLayer]:
    if _is_dashboard_session(valid_token):
        return frozenset(("user",))
    return _strict_grant_layers(True, valid_token, team_object)


def is_search_tool_deny_by_default_applied(valid_token: UserAPIKeyAuth, general_settings: Mapping[str, object]) -> bool:
    return _search_tool_deny_by_default(general_settings) and _is_search_tool_strict_identity(valid_token)


def _search_tool_denied(object_type: GrantLayer, message: str) -> ProxyException:
    return ProxyException(
        message=message,
        type=ProxyErrorTypes.get_search_tool_access_error_type_for_object(object_type),
        param="search_tool_name",
        code=status.HTTP_403_FORBIDDEN,
    )


async def _strict_team_object(load_team_object: TeamObjectLoader) -> LiteLLM_TeamTable | None:
    try:
        return await load_team_object()
    except Exception as e:  # noqa: BLE001  # an unresolved team grants nothing under deny-by-default
        verbose_proxy_logger.debug("Team lookup failed under search_tool_deny_by_default: %s", e)
        return None


async def _strict_user_object(
    valid_token: UserAPIKeyAuth, prisma_client: PrismaClient, user_api_key_cache: UserApiKeyCache
) -> LiteLLM_UserTable | None:
    if valid_token.user_id is None:
        return None
    try:
        return await get_user_object(
            user_id=valid_token.user_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            user_id_upsert=False,
            parent_otel_span=valid_token.parent_otel_span,
        )
    except Exception as e:  # noqa: BLE001  # an unresolved user grants nothing under deny-by-default
        verbose_proxy_logger.debug("User lookup failed under search_tool_deny_by_default: %s", e)
        return None


async def resolve_search_tool_grants(
    valid_token: UserAPIKeyAuth,
    general_settings: Mapping[str, object],
    load_team_object: TeamObjectLoader,
) -> SearchToolGrants:
    """
    Without `general_settings.search_tool_deny_by_default`, or for the master key and admin dashboard sessions,
    the key and team lists only restrict when nonempty. With it, the identities `_strict_grant_layers` names
    must each list the tool, and a missing record, `null`, `[]`, or a team or user that fails to load grants nothing
    """
    if not is_search_tool_deny_by_default_applied(valid_token, general_settings):
        team_object: Final = await load_team_object() if not _is_dashboard_session(valid_token) else None
        return SearchToolGrants(
            grants=MappingProxyType(
                {"key": valid_token.object_permission, "team": team_object.object_permission if team_object else None}
            ),
            strict_layers=frozenset(),
        )

    from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

    strict_team_object: Final = (
        await _strict_team_object(load_team_object) if not _is_dashboard_session(valid_token) else None
    )
    strict_layers: Final = _search_tool_strict_layers(valid_token, strict_team_object)
    if prisma_client is None:
        return SearchToolGrants(grants=MappingProxyType({}), strict_layers=strict_layers)
    user_object: Final = (
        await _strict_user_object(valid_token, prisma_client, user_api_key_cache) if "user" in strict_layers else None
    )
    return SearchToolGrants(
        grants=MappingProxyType(
            dict(
                await _identity_grants(valid_token, strict_team_object, user_object, prisma_client, user_api_key_cache)
            )
        ),
        strict_layers=strict_layers,
    )


def check_search_tool_grants(search_tool_name: str, grants: SearchToolGrants) -> Literal[True]:
    """Raises a 403 ProxyException naming the first key, team or user layer that does not grant the tool"""
    for layer in ("key", "team", "user"):
        grant = grants.grants.get(layer)
        if layer in grants.strict_layers:
            if grant is None or search_tool_name not in (grant.search_tools or ()):
                raise _search_tool_denied(
                    layer,
                    f"{layer.capitalize()} not allowed to access search tool: {search_tool_name}. "
                    f"search_tool_deny_by_default is enabled and the {layer} does not grant it",
                )
        elif grant is not None:
            _can_object_call_search_tool(
                search_tool_name=search_tool_name,
                allowed_search_tools=_search_tool_names_from_object_permission(grant),
                object_type=layer,
            )
    return True


async def can_caller_call_search_tool(
    search_tool_name: str,
    valid_token: UserAPIKeyAuth,
    general_settings: Mapping[str, object],
    load_team_object: TeamObjectLoader,
) -> Literal[True]:
    """Key, team and user search tool authorization shared by /search, web search interception and discovery"""
    return check_search_tool_grants(
        search_tool_name, await resolve_search_tool_grants(valid_token, general_settings, load_team_object)
    )


async def can_token_call_search_tool(search_tool_name: str, valid_token: UserAPIKeyAuth) -> Literal[True]:
    """`can_caller_call_search_tool` against the proxy's own settings, team cache and database"""
    from litellm.proxy.proxy_server import general_settings, prisma_client, proxy_logging_obj, user_api_key_cache

    async def _load_team_object() -> LiteLLM_TeamTable | None:
        if not valid_token.team_id:
            return None
        return await get_team_object(
            team_id=valid_token.team_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            parent_otel_span=valid_token.parent_otel_span,
            proxy_logging_obj=proxy_logging_obj,
        )

    return await can_caller_call_search_tool(
        search_tool_name=search_tool_name,
        valid_token=valid_token,
        general_settings=typed_general_settings(general_settings),
        load_team_object=_load_team_object,
    )


def can_grants_view_search_tool(search_tool_name: str, grants: SearchToolGrants) -> bool:
    try:
        check_search_tool_grants(search_tool_name, grants)
    except ProxyException:
        return False
    return True


def check_unregistered_search_fallback(
    valid_token: UserAPIKeyAuth, general_settings: Mapping[str, object]
) -> Literal[True]:
    """The unregistered provider fallback names no search tool that a grant could list, so deny-by-default denies it"""
    if not is_search_tool_deny_by_default_applied(valid_token, general_settings):
        return True
    layer: Final = min(_search_tool_strict_layers(valid_token, None), key=("key", "team", "user").index)
    raise _search_tool_denied(
        layer,
        "No registered search tool is available and search_tool_deny_by_default is enabled",
    )


async def is_valid_fallback_model(
    model: str,
    llm_router: Router | None,
    user_model: str | None,
) -> Literal[True]:
    """
    Try to route the fallback model request.

    Validate if it can't be routed.

    Help catch invalid fallback models.
    """
    await route_request(
        data={
            "model": model,
            "messages": [{"role": "user", "content": "Who was Alexander?"}],
        },
        llm_router=llm_router,
        user_model=user_model,
        route_type="acompletion",  # route type shouldn't affect the fallback model check
    )

    return True


def _apply_budget_exceeded_throttle(valid_token: UserAPIKeyAuth) -> bool:
    """
    Throttle an over-budget key instead of blocking it, when the key opted in
    via `throttle_on_budget_exceeded` and a global percentage is configured.

    Records the percentage on the request-scoped `budget_throttle_pct` so the
    rate limiter scales the key's TPM/RPM down to it; the persistent limits are
    left untouched so the throttle never compounds across requests. Returns True
    when the key was throttled (caller skips raising), False when it should still
    be hard-blocked.
    """
    pct: Final = budget_throttle_percentage()
    if pct is None or not should_throttle_budget_exceeded(valid_token):
        return False
    valid_token.budget_throttle_pct = pct
    return True


def _native_budget_decision(check: Mapping[str, object]) -> "BudgetDecision":
    from litellm.proxy.spend_tracking.native_budgets import native_budget_decision

    return native_budget_decision(check)


def _budget_exceeded_throttle_pct(valid_token: UserAPIKeyAuth) -> float | None:
    pct: Final = budget_throttle_percentage()
    return pct if pct is not None and should_throttle_budget_exceeded(valid_token) else None


async def virtual_key_max_budget_check(
    valid_token: UserAPIKeyAuth,
    proxy_logging_obj: ProxyLogging,
    user_obj: LiteLLM_UserTable | None = None,
) -> None:
    """
    Raises:
        BudgetExceededError if the token is over it's max budget.
        Triggers a budget alert if the token is over it's max budget.

    """
    if valid_token.max_budget is not None:
        from litellm.proxy.proxy_server import get_current_spend

        fallback_spend: Final = valid_token.spend or 0.0
        counter_key: Final = key_counter(str(valid_token.token))

        # Read spend from cross-pod counter (Redis-first) or cached object (fallback)
        spend: Final = await get_current_spend(
            counter_key=counter_key,
            fallback_spend=fallback_spend,
            max_budget=valid_token.max_budget,
        )

        percentage_alert: Final = await virtual_key_max_budget_alert_check(
            valid_token=valid_token.model_copy(update={"spend": spend}),
            proxy_logging_obj=proxy_logging_obj,
            user_obj=user_obj,
        )
        if percentage_alert is None:
            call_info: Final = CallInfo(
                token=valid_token.token,
                spend=spend,
                max_budget=valid_token.max_budget,
                soft_budget=valid_token.soft_budget,
                user_id=valid_token.user_id,
                team_id=valid_token.team_id,
                organization_id=valid_token.org_id,
                user_email=user_obj.user_email if user_obj is not None else None,
                key_alias=valid_token.key_alias,
                event_group=Litellm_EntityType.KEY,
            )
            asyncio.create_task(proxy_logging_obj.budget_alerts(type="token_budget", user_info=call_info))

        # Defense-in-depth (GHSA-2rv4-xv66-fpjg): spend >= NaN is always False,
        # so a NaN max_budget would silently disable enforcement.  Treat a
        # non-finite max_budget as "no configured limit" rather than as a bypass.
        native: Final = _native_budget_decision(
            {
                "check": "key_max",
                "spend": spend,
                "max_budget": valid_token.max_budget,
                "token": valid_token.token,
                "key_alias": valid_token.key_alias,
                "key_name": valid_token.key_name,
                "throttle_pct": _budget_exceeded_throttle_pct(valid_token),
            }
        )
        if native.decision == "throttle" and _apply_budget_exceeded_throttle(valid_token):
            return
        if native.refused:
            raise native.error()


_virtual_key_max_budget_check: Final = virtual_key_max_budget_check


async def _virtual_key_multi_budget_check(
    valid_token: UserAPIKeyAuth,
):
    """
    Raises BudgetExceededError if any budget window in valid_token.budget_limits is exceeded.

    Each window has its own Redis counter keyed by spend:key:{token}:window:{budget_duration}.
    Using budget_duration (not list index) keeps counters stable when windows are reordered
    or removed during a key update.

    Note: counters are not seeded from DB on Redis cold-start. After a Redis flush,
    per-window spend resets to zero within the current window period. This is an acceptable
    trade-off: the DB stores reset_at timestamps but not per-window accumulated spend.
    """
    if not valid_token.budget_limits:
        return

    from litellm.proxy.proxy_server import get_current_spend

    for window in valid_token.budget_limits:
        w: dict = window if isinstance(window, dict) else window.model_dump()
        counter_key = key_window_counter(str(valid_token.token), str(w["budget_duration"]))
        window_spend = await get_current_spend(
            counter_key=counter_key,
            fallback_spend=0.0,
            max_budget=w["max_budget"],
            window_entity_type="Key",
            window_entity_id=valid_token.token,
            window_duration=str(w["budget_duration"]),
            window_start=get_budget_window_start(w),
        )
        native = _native_budget_decision(
            {
                "check": "key_window",
                "spend": window_spend,
                "max_budget": w["max_budget"],
                "budget_duration": str(w["budget_duration"]),
                "token": valid_token.token,
            }
        )
        if native.refused:
            raise native.error()


async def virtual_key_soft_budget_check(
    valid_token: UserAPIKeyAuth,
    proxy_logging_obj: ProxyLogging,
    user_obj: LiteLLM_UserTable | None = None,
) -> None:
    """
    Triggers a budget alert if the token is over it's soft budget.

    """

    native: Final = _native_budget_decision(
        {"check": "key_soft", "spend": valid_token.spend, "soft_budget": valid_token.soft_budget}
    )
    if native.alerts:
        verbose_proxy_logger.debug(
            "Crossed Soft Budget for token %s, spend %s, soft_budget %s",
            valid_token.token,
            valid_token.spend,
            valid_token.soft_budget,
        )
        call_info: Final = CallInfo(
            token=valid_token.token,
            spend=valid_token.spend,
            max_budget=valid_token.max_budget,
            soft_budget=valid_token.soft_budget,
            user_id=valid_token.user_id,
            team_id=valid_token.team_id,
            team_alias=valid_token.team_alias,
            organization_id=valid_token.org_id,
            user_email=user_obj.user_email if user_obj else None,
            key_alias=valid_token.key_alias,
            event_group=Litellm_EntityType.KEY,
        )

        asyncio.create_task(
            proxy_logging_obj.budget_alerts(
                type="soft_budget",
                user_info=call_info,
            )
        )


_virtual_key_soft_budget_check: Final = virtual_key_soft_budget_check


def _normalize_alert_emails(
    cfg: Mapping[str, str | Sequence[object] | None] | None,
) -> dict[str, list[str]]:
    """Coerce user-supplied threshold→recipients mapping to Dict[str, List[str]].

    Values may legitimately arrive as list, comma-separated string, or None
    from YAML/metadata; _parse_email_list tolerates all three.
    """
    if not cfg:
        return {}
    return {k: _parse_email_list(v) for k, v in cfg.items()}


def _merge_budget_alert_email_configs(
    global_cfg: Mapping[str, str | Sequence[object] | None] | None,
    per_key_cfg: Mapping[str, str | Sequence[object] | None] | None,
) -> dict[str, list[str]] | None:
    """
    Per-threshold additive merge: each threshold's recipient list is the union
    of global + per-key entries (deduped, global-first ordering). Missing
    thresholds on one side are inherited from the other.
    """
    global_cfg_normalized: Final = _normalize_alert_emails(global_cfg)
    per_key_cfg_normalized: Final = _normalize_alert_emails(per_key_cfg)
    if not global_cfg_normalized and not per_key_cfg_normalized:
        return None
    thresholds: Final = set(global_cfg_normalized) | set(per_key_cfg_normalized)
    return {
        t: list(dict.fromkeys(global_cfg_normalized.get(t, []) + per_key_cfg_normalized.get(t, []))) for t in thresholds
    }


async def virtual_key_max_budget_alert_check(
    valid_token: UserAPIKeyAuth,
    proxy_logging_obj: ProxyLogging,
    user_obj: LiteLLM_UserTable | None = None,
    *,
    user_email: str | None = None,
) -> asyncio.Task[None] | None:
    """
    Triggers a budget alert if the token has reached EMAIL_BUDGET_ALERT_MAX_SPEND_ALERT_PERCENTAGE
    (default 80%) of its max budget.
    This is a warning alert before the token actually exceeds the max budget.

    """

    if valid_token.max_budget is not None and valid_token.spend is not None and valid_token.spend > 0:
        owner_email: Final = user_obj.user_email if user_obj else user_email
        alert_email_config: Final[dict[str, list[str]] | None] = _merge_budget_alert_email_configs(
            global_cfg=litellm.default_key_max_budget_alert_emails,
            per_key_cfg=_valid_alert_threshold_config((valid_token.metadata or {}).get("max_budget_alert_emails")),
        )

        if isinstance(alert_email_config, dict) and alert_email_config:
            # New path: only create task if spend has crossed the lowest threshold
            min_pct: Final = min(
                (int(k) for k in alert_email_config if k.isdigit()),
                default=None,
            )
            if min_pct is None or valid_token.spend < valid_token.max_budget * (min_pct / 100.0):
                return

            call_info = CallInfo(
                token=valid_token.token,
                spend=valid_token.spend,
                max_budget=valid_token.max_budget,
                soft_budget=valid_token.soft_budget,
                user_id=valid_token.user_id,
                team_id=valid_token.team_id,
                team_alias=valid_token.team_alias,
                organization_id=valid_token.org_id,
                user_email=owner_email,
                key_alias=valid_token.key_alias,
                event_group=Litellm_EntityType.KEY,
                max_budget_alert_emails=alert_email_config,
            )
            return asyncio.create_task(
                proxy_logging_obj.budget_alerts(
                    type="max_budget_alert",
                    user_info=call_info,
                )
            )
        else:
            # Old path: existing single 80% threshold — completely unchanged
            alert_threshold: Final = valid_token.max_budget * EMAIL_BUDGET_ALERT_MAX_SPEND_ALERT_PERCENTAGE

            if valid_token.spend >= alert_threshold and valid_token.spend < valid_token.max_budget:
                verbose_proxy_logger.debug(
                    "Reached Max Budget Alert Threshold for token %s, spend %s, max_budget %s, alert_threshold %s",
                    valid_token.token,
                    valid_token.spend,
                    valid_token.max_budget,
                    alert_threshold,
                )
                call_info = CallInfo(
                    token=valid_token.token,
                    spend=valid_token.spend,
                    max_budget=valid_token.max_budget,
                    soft_budget=valid_token.soft_budget,
                    user_id=valid_token.user_id,
                    team_id=valid_token.team_id,
                    team_alias=valid_token.team_alias,
                    organization_id=valid_token.org_id,
                    user_email=owner_email,
                    key_alias=valid_token.key_alias,
                    event_group=Litellm_EntityType.KEY,
                )

                return asyncio.create_task(
                    proxy_logging_obj.budget_alerts(
                        type="max_budget_alert",
                        user_info=call_info,
                    )
                )


_virtual_key_max_budget_alert_check: Final = virtual_key_max_budget_alert_check


TEAM_MEMBER_MAX_BUDGET_ALERT_EMAILS_KEY: Final = "team_member_max_budget_alert_emails"
_TEAM_MEMBER_ALERT_CONFIG_ADAPTER: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])


def _is_valid_alert_threshold_pct(pct: str) -> bool:
    return pct.isascii() and pct.isdigit() and len(pct) <= 3 and 1 <= int(pct) <= 100


def _alert_recipients(raw: object) -> Sequence[str] | None:
    emails: Final = _parse_email_list(raw)
    return emails if isinstance(raw, (str, Sequence)) else None


def _valid_alert_threshold_config(raw_config: object) -> Mapping[str, str | Sequence[object] | None] | None:
    try:
        config: Final = _TEAM_MEMBER_ALERT_CONFIG_ADAPTER.validate_python(raw_config)
    except ValidationError:
        return None
    return MappingProxyType(
        {pct: _alert_recipients(emails) for pct, emails in config.items() if _is_valid_alert_threshold_pct(pct)}
    )


def team_member_max_budget_alert_check(
    team_id: str,
    team_alias: str | None,
    team_metadata: Mapping[str, object] | None,
    organization_id: str | None,
    user_id: str,
    user_email: str | None,
    proxy_logging_obj: ProxyLogging,
    spend: float,
    max_budget: float,
) -> asyncio.Task[None] | None:
    raw_config: Final = team_metadata.get(TEAM_MEMBER_MAX_BUDGET_ALERT_EMAILS_KEY) if team_metadata else None
    alert_email_config: Final = _merge_budget_alert_email_configs(
        global_cfg=None, per_key_cfg=_valid_alert_threshold_config(raw_config)
    )
    if not alert_email_config or spend <= 0:
        return
    min_pct: Final = min(int(pct) for pct in alert_email_config)
    if spend < max_budget * (min_pct / 100.0):
        return
    call_info: Final = CallInfo(
        spend=spend,
        max_budget=max_budget,
        user_id=user_id,
        team_id=team_id,
        team_alias=team_alias,
        organization_id=organization_id,
        user_email=user_email,
        event_group=Litellm_EntityType.TEAM_MEMBER,
        max_budget_alert_emails=alert_email_config,
    )
    return asyncio.create_task(proxy_logging_obj.budget_alerts(type="max_budget_alert", user_info=call_info))


TEAM_MAX_BUDGET_ALERT_EMAILS_KEY: Final = MAX_BUDGET_ALERT_EMAILS


def team_max_budget_alert_emails_error(raw_config: object, max_budget: float | None) -> str | None:
    try:
        config: Final = parse_threshold_emails(raw_config)
    except ValueError as exc:
        return str(exc)
    if not config:
        return None
    if max_budget is None or not math.isfinite(max_budget) or max_budget <= 0:
        return f"{TEAM_MAX_BUDGET_ALERT_EMAILS_KEY} requires the team max_budget to be a positive number"
    return None


def team_max_budget_alert_check(
    team_id: str | None,
    team_alias: str | None,
    team_metadata: Mapping[str, object] | None,
    max_budget: float | None,
    proxy_logging_obj: ProxyLogging,
    spend: float,
) -> asyncio.Task[None] | None:
    if max_budget is None or not math.isfinite(max_budget) or max_budget <= 0:
        return
    if spend <= 0:
        return
    alert_email_config: Final = _merge_budget_alert_email_configs(
        global_cfg=None,
        per_key_cfg=_valid_alert_threshold_config(
            team_metadata.get(TEAM_MAX_BUDGET_ALERT_EMAILS_KEY) if team_metadata else None
        ),
    )
    if not alert_email_config:
        return
    if spend < max_budget * (min(int(pct) for pct in alert_email_config) / 100.0):
        return
    call_info: Final = CallInfo(
        spend=spend,
        max_budget=max_budget,
        team_id=team_id,
        team_alias=team_alias,
        event_group=Litellm_EntityType.TEAM,
        max_budget_alert_emails=alert_email_config,
    )
    return asyncio.create_task(proxy_logging_obj.budget_alerts(type="max_budget_alert", user_info=call_info))


_team_member_max_budget_alert_check: Final = team_member_max_budget_alert_check


def _raise_team_member_without_membership(user_id: str, team_id: str) -> None:
    from litellm.proxy.litellm_pre_call_utils import sanitize_for_log

    verbose_proxy_logger.warning(
        "fail_closed_budget_enforcement: rejecting request, user_id=%s has no membership row in team_id=%s "
        "so spend against the team member budget cannot be verified",
        sanitize_for_log(user_id),
        sanitize_for_log(team_id),
    )
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail={
            "error": (
                f"User={user_id} has no membership in Team={team_id}, so their spend against the team member "
                "budget cannot be verified and fail_closed_budget_enforcement is enabled. Add them to the team "
                "with POST /team/member_add."
            )
        },
    )


async def _check_team_member_budget(
    team_object: LiteLLM_TeamTable | None,
    user_object: LiteLLM_UserTable | None,
    valid_token: UserAPIKeyAuth | None,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
    team_membership: LiteLLM_TeamMembership | None = None,
    team_membership_loaded: bool = False,
):
    """Check if team member is over their max budget within the team."""
    if (
        team_object is not None
        and team_object.team_id is not None
        and valid_token is not None
        and valid_token.user_id is not None
    ):
        if not team_membership_loaded:
            team_membership = await get_team_membership(
                user_id=valid_token.user_id,
                team_id=team_object.team_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                proxy_logging_obj=proxy_logging_obj,
            )
        loaded_membership = team_membership

        # Per-member override wins; otherwise fall back to the team-level
        # default configured via team.metadata["team_member_budget_id"].
        member_budget_row: Final = loaded_membership.litellm_budget_table if loaded_membership is not None else None
        now: Final = get_utc_datetime()
        default_budget_id: Final = (team_object.metadata or {}).get("team_member_budget_id")
        team_default_budget: Final = (
            await get_team_member_default_budget(
                budget_id=default_budget_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
            )
            if (member_budget_row is None or member_budget_row.max_budget is None)
            and isinstance(default_budget_id, str)
            else None
        )
        team_member_budget: Final = resolve_effective_team_member_budget(
            member_budget=member_budget_row,
            team_default_budget=team_default_budget,
            now=now,
            membership=loaded_membership,
        )

        if team_member_budget is not None:
            from litellm.proxy.proxy_server import fail_closed_budget_enforcement_enabled, get_current_spend

            if loaded_membership is None and fail_closed_budget_enforcement_enabled():
                _raise_team_member_without_membership(user_id=valid_token.user_id, team_id=team_object.team_id)

            team_member_spend = (loaded_membership.spend if loaded_membership is not None else 0.0) or 0.0

            # Read from cross-pod counter (Redis-first) if available
            team_member_spend = await get_current_spend(
                counter_key=team_member_counter(valid_token.user_id, team_object.team_id),
                fallback_spend=team_member_spend,
                max_budget=team_member_budget,
            )

            native: Final = _native_budget_decision(
                {
                    "check": "team_member",
                    "spend": team_member_spend,
                    "max_budget": team_member_budget,
                    "user_id": valid_token.user_id,
                    "team_id": team_object.team_id,
                }
            )
            if native.skipped:
                return

            team_member_max_budget_alert_check(
                team_id=team_object.team_id,
                team_alias=team_object.team_alias,
                team_metadata=team_object.metadata,
                organization_id=team_object.organization_id,
                user_id=valid_token.user_id,
                user_email=user_object.user_email if user_object is not None else None,
                proxy_logging_obj=proxy_logging_obj,
                spend=team_member_spend,
                max_budget=team_member_budget,
            )

            if native.refused:
                raise native.error()


async def check_team_member_model_access(
    model: str | list[str],
    team_object: LiteLLM_TeamTable,
    valid_token: UserAPIKeyAuth,
    llm_router: RegistryReader | None,
    prisma_client: Optional["PrismaClient"],
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
    team_membership: LiteLLM_TeamMembership | None = None,
    team_membership_loaded: bool = False,
    key_model_aliases: Mapping[str, str] | None = None,
) -> None:
    """
    Check if a team member's per-member model scope allows access to the requested model.

    Only enforced when the member's budget table has a non-empty allowed_models list.
    If allowed_models is empty or absent, the team-level models list applies (no extra restriction).
    """
    if valid_token.user_id is None or team_object.team_id is None:
        return

    if not team_membership_loaded:
        team_membership = await get_team_membership(
            user_id=valid_token.user_id,
            team_id=team_object.team_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )
    loaded_membership = team_membership

    if (
        loaded_membership is None
        or loaded_membership.litellm_budget_table is None
        or not loaded_membership.litellm_budget_table.allowed_models
    ):
        return  # no per-member restriction — inherit team-level check

    member_allowed_models: Final[list[str]] = loaded_membership.litellm_budget_table.allowed_models
    try:
        can_object_call_model(
            model=model,
            llm_router=llm_router,
            models=member_allowed_models,
            object_type="team",
            team_id=team_object.team_id,
            key_model_aliases=key_model_aliases,
        )
    except ProxyException:
        internal_message: Final = (
            f"Team member not allowed to access model. User={valid_token.user_id}, Team={team_object.team_id}, "
            f"Model={model}. Allowed member models = {member_allowed_models}"
        )
        raise ModelAccessDeniedProxyException(
            message=model_access_denied_client_message(model=model),
            internal_message=internal_message,
            type=ProxyErrorTypes.team_model_access_denied,
            param="model",
            code=status.HTTP_403_FORBIDDEN,
        )


_check_team_member_model_access: Final = check_team_member_model_access


async def team_max_budget_check(
    team_object: LiteLLM_TeamTable | None,
    valid_token: UserAPIKeyAuth | None,
    proxy_logging_obj: ProxyLogging,
    *,
    send_percentage_alerts: bool = False,
) -> None:
    """
    Check if the team is over it's max budget.

    Raises:
        BudgetExceededError if the team is over it's max budget.
        Triggers a budget alert if the team is over it's max budget.
    """
    if team_object is not None and team_object.max_budget is not None:
        from litellm.proxy.proxy_server import get_current_spend

        # Read spend from cross-pod counter (Redis-first) or cached object (fallback)
        spend: Final = await get_current_spend(
            counter_key=team_counter(team_object.team_id),
            fallback_spend=team_object.spend or 0.0,
            max_budget=team_object.max_budget,
        )

        if send_percentage_alerts:
            team_max_budget_alert_check(
                team_id=team_object.team_id,
                team_alias=team_object.team_alias,
                team_metadata=team_object.metadata,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # LiteLLM_TeamTable.metadata is a bare dict
                max_budget=team_object.max_budget,
                proxy_logging_obj=proxy_logging_obj,
                spend=spend,
            )

        native: Final = _native_budget_decision(
            {
                "check": "team_max",
                "spend": spend,
                "max_budget": team_object.max_budget,
                "team_id": team_object.team_id,
            }
        )
        if native.refused:
            if valid_token:
                call_info: Final = CallInfo(
                    token=valid_token.token,
                    spend=spend,
                    max_budget=team_object.max_budget,
                    user_id=valid_token.user_id,
                    team_id=valid_token.team_id,
                    team_alias=valid_token.team_alias,
                    organization_id=valid_token.org_id,
                    event_group=Litellm_EntityType.TEAM,
                )
                asyncio.create_task(
                    proxy_logging_obj.budget_alerts(
                        type="team_budget",
                        user_info=call_info,
                    )
                )

            raise native.error()


_team_max_budget_check: Final = team_max_budget_check


async def _user_multi_budget_check(user_object: LiteLLM_UserTable | None) -> None:
    if user_object is None or not user_object.budget_limits:
        return
    from litellm.proxy.proxy_server import get_current_spend

    for window in user_object.budget_limits:
        spend = await get_current_spend(
            counter_key=user_window_counter(user_object.user_id, window.budget_duration),
            fallback_spend=0.0,
            max_budget=window.max_budget,
            window_entity_type="User",
            window_entity_id=user_object.user_id,
            window_duration=window.budget_duration,
            window_start=get_budget_window_start(window),
        )
        native = _native_budget_decision(
            {
                "check": "user_window",
                "spend": spend,
                "max_budget": window.max_budget,
                "budget_duration": window.budget_duration,
                "user_id": user_object.user_id,
            }
        )
        if native.refused:
            raise native.error()


async def _team_multi_budget_check(
    team_object: LiteLLM_TeamTable | None,
):
    """
    Raises BudgetExceededError if any budget window in team_object.budget_limits is exceeded.

    Each window has its own Redis counter keyed by spend:team:{team_id}:window:{budget_duration}.
    Using budget_duration (not list index) keeps counters stable when windows are reordered
    or removed during a team update.
    """
    if team_object is None or not team_object.budget_limits:
        return

    from litellm.proxy.proxy_server import get_current_spend

    for window in team_object.budget_limits:
        w: dict = window if isinstance(window, dict) else window.model_dump()
        counter_key = team_window_counter(team_object.team_id, str(w["budget_duration"]))
        window_spend = await get_current_spend(
            counter_key=counter_key,
            fallback_spend=0.0,
            max_budget=w["max_budget"],
            window_entity_type="Team",
            window_entity_id=team_object.team_id,
            window_duration=str(w["budget_duration"]),
            window_start=get_budget_window_start(w),
        )
        native = _native_budget_decision(
            {
                "check": "team_window",
                "spend": window_spend,
                "max_budget": w["max_budget"],
                "budget_duration": str(w["budget_duration"]),
                "team_id": team_object.team_id,
            }
        )
        if native.refused:
            raise native.error()


async def _team_soft_budget_check(
    team_object: LiteLLM_TeamTable | None,
    valid_token: UserAPIKeyAuth | None,
    proxy_logging_obj: ProxyLogging,
):
    """
    Triggers a budget alert if the team is over it's soft budget.
    """
    if team_object is None:
        return
    native: Final = _native_budget_decision(
        {"check": "team_soft", "spend": team_object.spend, "soft_budget": team_object.soft_budget}
    )
    if native.alerts and team_object.spend is not None:
        verbose_proxy_logger.debug(
            "Crossed Soft Budget for team %s, spend %s, soft_budget %s",
            team_object.team_id,
            team_object.spend,
            team_object.soft_budget,
        )
        if valid_token:
            # Extract alert emails from team metadata
            alert_emails: list[str] | None = None
            if team_object.metadata is not None and isinstance(team_object.metadata, dict):
                soft_budget_alert_emails: Final = team_object.metadata.get("soft_budget_alerting_emails")
                if soft_budget_alert_emails is not None:
                    if isinstance(soft_budget_alert_emails, list):
                        alert_emails = [
                            email for email in soft_budget_alert_emails if isinstance(email, str) and email.strip()
                        ]
                    elif isinstance(soft_budget_alert_emails, str):
                        # Handle comma-separated string
                        alert_emails = [email.strip() for email in soft_budget_alert_emails.split(",") if email.strip()]
                    # Filter out empty strings
                    if alert_emails:
                        alert_emails = [email for email in alert_emails if email]
                    else:
                        alert_emails = None

            # Only send team soft budget alerts if alert_emails are configured
            # Team soft budget alerts are sent via metadata.soft_budget_alerting_emails, not global alerting
            if alert_emails is None or len(alert_emails) == 0:
                verbose_proxy_logger.debug(
                    "Skipping team soft budget alert for team %s: no alert_emails configured in metadata.soft_budget_alerting_emails",
                    team_object.team_id,
                )
                return

            call_info: Final = CallInfo(
                token=valid_token.token,
                spend=team_object.spend,
                max_budget=team_object.max_budget,
                soft_budget=team_object.soft_budget,
                user_id=valid_token.user_id,
                team_id=valid_token.team_id,
                team_alias=valid_token.team_alias,
                organization_id=valid_token.org_id,
                user_email=None,  # Team-level alert, no specific user email
                key_alias=valid_token.key_alias,
                event_group=Litellm_EntityType.TEAM,
                alert_emails=alert_emails,
            )

            asyncio.create_task(
                proxy_logging_obj.budget_alerts(
                    type="soft_budget",
                    user_info=call_info,
                )
            )


async def _project_max_budget_check(
    project_object: LiteLLM_ProjectTableCachedObj | None,
    valid_token: UserAPIKeyAuth | None,
    proxy_logging_obj: ProxyLogging,
):
    """
    Check if the project is over its max budget.

    Raises:
        BudgetExceededError if the project is over its max budget.
        Triggers a budget alert if the project is over its max budget.
    """
    if project_object is None:
        return

    max_budget = None
    if project_object.litellm_budget_table is not None:
        max_budget = project_object.litellm_budget_table.max_budget

    if max_budget is None or not math.isfinite(max_budget):
        return

    from litellm.proxy.proxy_server import get_current_spend

    project_spend: Final = await get_current_spend(
        counter_key=project_counter(project_object.project_id),
        fallback_spend=project_object.spend or 0.0,
        max_budget=max_budget,
    )

    native: Final = _native_budget_decision(
        {
            "check": "project_max",
            "spend": project_spend,
            "max_budget": max_budget,
            "project_id": project_object.project_id,
        }
    )
    if native.refused:
        if valid_token:
            call_info: Final = CallInfo(
                token=valid_token.token,
                spend=project_spend,
                max_budget=max_budget,
                project_id=project_object.project_id,
                user_id=valid_token.user_id,
                team_id=valid_token.team_id,
                team_alias=valid_token.team_alias,
                organization_id=valid_token.org_id,
                event_group=Litellm_EntityType.PROJECT,
            )
            asyncio.create_task(
                proxy_logging_obj.budget_alerts(
                    type="project_budget",
                    user_info=call_info,
                )
            )

        raise native.error()


async def _project_soft_budget_check(
    project_object: LiteLLM_ProjectTableCachedObj | None,
    valid_token: UserAPIKeyAuth | None,
    proxy_logging_obj: ProxyLogging,
):
    """
    Triggers a budget alert if the project is over its soft budget.

    Mirrors _team_soft_budget_check() pattern.
    """
    if project_object is None:
        return

    soft_budget = None
    if project_object.litellm_budget_table is not None:
        soft_budget = project_object.litellm_budget_table.soft_budget

    native: Final = _native_budget_decision(
        {"check": "project_soft", "spend": project_object.spend, "soft_budget": soft_budget}
    )
    if native.alerts:
        verbose_proxy_logger.debug(
            "Crossed Soft Budget for project %s, spend %s, soft_budget %s",
            project_object.project_id,
            project_object.spend,
            soft_budget,
        )
        if valid_token:
            call_info: Final = CallInfo(
                token=valid_token.token,
                spend=project_object.spend,
                max_budget=None,
                soft_budget=soft_budget,
                project_id=project_object.project_id,
                user_id=valid_token.user_id,
                team_id=valid_token.team_id,
                team_alias=valid_token.team_alias,
                organization_id=valid_token.org_id,
                event_group=Litellm_EntityType.PROJECT,
            )
            asyncio.create_task(
                proxy_logging_obj.budget_alerts(
                    type="soft_budget",
                    user_info=call_info,
                )
            )


@with_service_target(AUTH_OBJECTS_TARGET)
async def get_project_object(
    project_id: str,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging | None = None,
) -> LiteLLM_ProjectTableCachedObj | None:
    """
    Fetch project object from cache or DB.

    Follows get_team_object() caching pattern with TTL and last_refreshed_at.

    Returns LiteLLM_ProjectTableCachedObj or None if not found.
    """
    if prisma_client is None:
        return None

    # Check cache first
    cache_key: Final = AuthObject.project(project_id)
    deserialized_project: Final = await user_api_key_cache.async_get_cache(
        key=cache_key,
        model_type=LiteLLM_ProjectTableCachedObj,
    )
    if deserialized_project is not None:
        return deserialized_project

    # Fetch from DB
    project_row: Final = await bounded_db_lookup(
        ProjectRepository(prisma_client).find_with_budget(project_id), name="project"
    )
    if project_row is None:
        return None

    project_obj: Final = LiteLLM_ProjectTableCachedObj.model_validate(project_row.model_dump())

    # Cache with TTL following _cache_management_object pattern
    project_obj.last_refreshed_at = time.time()
    await _cache_management_object(
        key=cache_key,
        value=project_obj,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
        model_type=LiteLLM_ProjectTableCachedObj,
    )

    return project_obj


async def delete_cached_project_object(
    project_id: str,
    user_api_key_cache: UserApiKeyCache,
) -> None:
    """
    Every endpoint that mutates litellm_projecttable must call this, or a stale project (e.g. a
    pre-update empty model allowlist) keeps being enforced until the TTL expires (LIT-3803).
    """
    from litellm.proxy.common_utils.cache_invalidation_pubsub import evict_and_broadcast

    await evict_and_broadcast(
        cache_keys=(AuthObject.project(project_id).key, AuthObject.customer_app("project", project_id).key),
        user_api_key_cache=user_api_key_cache,
    )


async def organization_max_budget_check(
    valid_token: UserAPIKeyAuth | None,
    team_object: LiteLLM_TeamTable | None,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
) -> None:
    """
    Check if the organization is over its max budget.

    This function checks the organization budget using:
    1. First, tries to use valid_token.org_id (if key has organization_id set)
    2. Falls back to team_object.organization_id (if key doesn't have org_id but team does)

    This ensures organization budget checks work even when keys don't have organization_id
    set directly, as long as their team belongs to an organization.

    Raises:
        BudgetExceededError if the organization is over its max budget.
        Triggers a budget alert if the organization is over its max budget.
    """
    if valid_token is None or prisma_client is None:
        return

    # Determine organization_id: first try from token, then fallback to team
    org_id: str | None = None
    if valid_token.org_id is not None:
        org_id = valid_token.org_id
    elif team_object is not None and team_object.organization_id is not None:
        org_id = team_object.organization_id

    # If no organization_id found, skip the check
    if org_id is None:
        return

    # Get organization object with budget table - use get_org_object so it can be mocked in tests
    try:
        org_table: Final = await get_org_object(
            org_id=org_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
            include_budget_table=True,
        )
    except Exception:
        # If organization lookup fails, skip the check
        return

    if org_table is None:
        return

    carry_organization_budget_state(valid_token=valid_token, org_table=org_table)

    # Get max_budget from organization's budget table
    org_max_budget: float | None = None
    if org_table.litellm_budget_table is not None:
        org_max_budget = org_table.litellm_budget_table.max_budget

    if org_max_budget is None:
        return

    # Read spend from cross-pod counter (Redis-first) or cached object (fallback)
    from litellm.proxy.proxy_server import get_current_spend

    org_spend: Final = await get_current_spend(
        counter_key=org_counter(org_id),
        fallback_spend=org_table.spend or 0.0,
        max_budget=org_max_budget,
    )

    # Check if organization spend exceeds max budget
    native: Final = _native_budget_decision(
        {"check": "organization", "spend": org_spend, "max_budget": org_max_budget, "org_id": org_id}
    )
    if native.refused:
        # Trigger budget alert
        call_info: Final = CallInfo(
            token=valid_token.token,
            spend=org_spend,
            max_budget=org_max_budget,
            user_id=valid_token.user_id,
            team_id=valid_token.team_id,
            team_alias=valid_token.team_alias,
            organization_id=org_id,
            event_group=Litellm_EntityType.ORGANIZATION,
        )
        asyncio.create_task(
            proxy_logging_obj.budget_alerts(
                type="organization_budget",
                user_info=call_info,
            )
        )

        raise native.error()


_organization_max_budget_check: Final = organization_max_budget_check


async def _tag_max_budget_check(
    request_body: Mapping[str, object],
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
    valid_token: UserAPIKeyAuth | None,
):
    """
    Check if any tags in the request are over their max budget.

    Raises:
        BudgetExceededError if any tag is over its max budget.
        Triggers a budget alert if any tag is over its max budget.
    """
    from litellm.proxy.common_utils.http_parsing_utils import get_tags_from_request_body

    await tag_max_budget_check_for_tags(
        tags=get_tags_from_request_body(request_body=request_body),
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
        valid_token=valid_token,
    )


async def tag_max_budget_check_for_tags(
    tags: Sequence[str],
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
    valid_token: UserAPIKeyAuth | None,
) -> None:
    if prisma_client is None or not tags:
        return

    tag_objects: Final = await get_tag_objects_batch(
        tag_names=tags,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )

    from litellm.proxy.proxy_server import get_current_spend

    budgeted: Final = tuple(
        (tag_name, tag_object, budget)
        for tag_name in tags
        if (tag_object := tag_objects.get(tag_name)) is not None
        and (budget := tag_object.litellm_budget_table) is not None
        and (budget.max_budget is not None or budget.soft_budget is not None)
    )
    spends: Final = tuple(
        [
            await get_current_spend(
                counter_key=tag_counter(tag_name),
                fallback_spend=tag_object.spend or 0.0,
                max_budget=budget.max_budget,
                fallback_authoritative=True,
            )
            for tag_name, tag_object, budget in budgeted
        ]
    )
    for (tag_name, tag_object, budget), tag_spend in zip(budgeted, spends, strict=True):
        _alert_if_soft_budget_crossed(
            check="tag_soft",
            call_info=CallInfo(
                spend=max(tag_spend, tag_object.spend or 0.0),
                soft_budget=budget.soft_budget,
                tag=tag_name,
                event_group=Litellm_EntityType.TAG,
            ),
            proxy_logging_obj=proxy_logging_obj,
        )
    for (tag_name, _, budget), tag_spend in zip(budgeted, spends, strict=True):
        if budget.max_budget is not None:
            native = _native_budget_decision(
                {"check": "tag", "spend": tag_spend, "max_budget": budget.max_budget, "tag": tag_name}
            )
            if native.refused:
                raise native.error()


def _model_max_budget_of(budget_table: LiteLLM_BudgetTable | None) -> Mapping[str, object] | None:
    return (
        as_str_mapping(
            budget_table.model_max_budget  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # LiteLLM_BudgetTable.model_max_budget is an untyped dict
        )
        or None
        if budget_table is not None
        else None
    )


async def _organization_model_max_budgets(
    valid_token: UserAPIKeyAuth,
    team_object: LiteLLM_TeamTable | None,
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
) -> Mapping[str, Mapping[str, object]]:
    org_id: Final = valid_token.org_id or (team_object.organization_id if team_object is not None else None)
    if org_id is None:
        return {}
    try:
        org_table: Final = await get_org_object(
            org_id=org_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
            include_budget_table=True,
        )
    except Exception:  # noqa: BLE001  # matches organization_max_budget_check, which skips an org it cannot load
        return {}
    model_max_budget: Final = _model_max_budget_of(org_table.litellm_budget_table) if org_table is not None else None
    return {org_id: model_max_budget} if model_max_budget else {}


async def _organization_project_tag_model_budget_check(
    model: str | Sequence[str] | None,
    request_body: Mapping[str, object],
    valid_token: UserAPIKeyAuth | None,
    team_object: LiteLLM_TeamTable | None,
    project_object: LiteLLM_ProjectTableCachedObj | None,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
    enforce: bool,
) -> None:
    if valid_token is None or prisma_client is None or not (enforce or model):
        return
    from litellm.proxy.common_utils.http_parsing_utils import get_tags_from_request_body
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup
    from litellm.proxy.proxy_server import model_max_budget_limiter

    organization_budgets: Final = await _organization_model_max_budgets(
        valid_token=valid_token,
        team_object=team_object,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )
    project_model_max_budget: Final = (
        _model_max_budget_of(project_object.litellm_budget_table) if project_object is not None else None
    )
    project_budgets: Final = (
        {project_object.project_id: project_model_max_budget}
        if project_object is not None and project_model_max_budget
        else {}
    )
    tags: Final = list(
        dict.fromkeys(
            (
                *get_tags_from_request_body(request_body=request_body),
                *LiteLLMProxyRequestSetup.get_inherited_tags(valid_token),
            )
        )
    )
    tag_objects: Final = (
        await get_tag_objects_batch(
            tag_names=tags,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )
        if tags
        else {}
    )
    tag_budgets: Final = {
        tag_name: tag_model_max_budget
        for tag_name, tag_object in tag_objects.items()
        if (tag_model_max_budget := _model_max_budget_of(tag_object.litellm_budget_table))
    }
    valid_token.organization_model_max_budgets = organization_budgets or None  # rebind-ok: request-scoped credential
    valid_token.project_model_max_budgets = project_budgets or None  # rebind-ok: request-scoped credential
    valid_token.tag_model_max_budgets = tag_budgets or None  # rebind-ok: request-scoped credential

    if not enforce:
        return
    for model_name in (model,) if isinstance(model, str) else model or ():
        for organization_id, organization_model_max_budget in organization_budgets.items():
            await model_max_budget_limiter.is_organization_within_model_budget(
                organization_id=organization_id,
                organization_model_max_budget=organization_model_max_budget,
                model=model_name,
                team_id=valid_token.team_id,
            )
        for project_id, project_budget in project_budgets.items():
            await model_max_budget_limiter.is_project_within_model_budget(
                project_id=project_id,
                project_model_max_budget=project_budget,
                model=model_name,
                team_id=valid_token.team_id,
            )
        for tag_name, tag_budget in tag_budgets.items():
            await model_max_budget_limiter.is_tag_within_model_budget(
                tag=tag_name,
                tag_model_max_budget=tag_budget,
                model=model_name,
                team_id=valid_token.team_id,
            )


def _alert_if_soft_budget_crossed(
    check: Literal["tag_soft", "model_access_group_soft"], call_info: CallInfo, proxy_logging_obj: ProxyLogging
) -> None:
    native: Final = _native_budget_decision(
        {"check": check, "spend": call_info.spend, "soft_budget": call_info.soft_budget}
    )
    if native.alerts:
        asyncio.create_task(proxy_logging_obj.budget_alerts(type="soft_budget", user_info=call_info))


async def _model_access_group_soft_budget_check(
    matched_model_access_groups: Sequence[str],
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
) -> None:
    """Send the soft budget alert for each model access group that authorized the request and is over its
    soft budget. The request is never refused."""
    if prisma_client is None or not matched_model_access_groups:
        return

    budgets: Final = await get_model_access_group_budgets_batch(
        access_group_names=matched_model_access_groups,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
    )

    from litellm.proxy.proxy_server import get_current_spend

    for group in matched_model_access_groups:
        budget = budgets.get(group)
        if budget is None or budget.soft_budget is None:
            continue
        _alert_if_soft_budget_crossed(
            check="model_access_group_soft",
            call_info=CallInfo(
                spend=await get_current_spend(
                    counter_key=model_access_group_counter(group),
                    fallback_spend=budget.spend,
                    max_budget=budget.soft_budget,
                    fallback_authoritative=True,
                ),
                soft_budget=budget.soft_budget,
                model_access_group=group,
                event_group=Litellm_EntityType.MODEL_ACCESS_GROUP,
            ),
            proxy_logging_obj=proxy_logging_obj,
        )


async def _model_access_group_budget_checks(
    matched_model_access_groups: Sequence[str],
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
) -> None:
    await _model_access_group_soft_budget_check(
        matched_model_access_groups=matched_model_access_groups,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )
    await _model_access_group_max_budget_check(
        matched_model_access_groups=matched_model_access_groups,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
    )


async def _model_access_group_max_budget_check(
    matched_model_access_groups: Sequence[str],
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
) -> None:
    """Block the request when a model access group that authorized it is over its max budget.

    Only the groups auth already matched are charged and therefore only they are checked, so a
    request that no budgeted group authorized costs nothing here.

    Like the tag check this is a plain read with no reservation, so concurrent requests can
    overshoot the ceiling slightly. The reservation counters are the precise path; this one covers
    the ``disable_budget_reservation`` case.

    The ceiling is exclusive, unlike the tag check it otherwise mirrors: a pool whose recorded
    spend has reached ``max_budget`` has nothing left to give, so the next request is refused.
    Keys and organizations already draw the line there. A non-positive budget means no budget,
    matching what the reservation path treats as unbudgeted.

    Raises:
        BudgetExceededError if a matched group is over its max budget.
    """
    if prisma_client is None or not matched_model_access_groups:
        return

    budgets: Final = await get_model_access_group_budgets_batch(
        access_group_names=matched_model_access_groups,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
    )

    from litellm.proxy.proxy_server import get_current_spend

    for group in matched_model_access_groups:
        budget = budgets.get(group)
        if budget is None or budget.max_budget is None or budget.max_budget <= 0:
            continue

        group_spend = await get_current_spend(
            counter_key=model_access_group_counter(group),
            fallback_spend=budget.spend,
            max_budget=budget.max_budget,
            fallback_authoritative=True,
        )
        native = _native_budget_decision(
            {"check": "model_access_group", "spend": group_spend, "max_budget": budget.max_budget, "group": group}
        )
        if native.refused:
            raise native.error()


def is_model_allowed_by_pattern(model: str, allowed_model_pattern: str) -> bool:
    """
    Check if a model matches an allowed pattern.
    Handles exact matches and wildcard patterns.

    Args:
        model (str): The model to check (e.g., "bedrock/anthropic.claude-3-5-sonnet-20240620")
        allowed_model_pattern (str): The allowed pattern (e.g., "bedrock/*", "*", "openai/*")

    Returns:
        bool: True if model matches the pattern, False otherwise
    """
    if "*" in allowed_model_pattern:
        pattern: Final = f"^{allowed_model_pattern.replace('*', '.*')}$"
        return bool(re.match(pattern, model))

    return False


def model_matches_any_wildcard_pattern_in_list(model: str, allowed_model_list: Sequence[str]) -> bool:
    """
    Returns True if a model matches any wildcard pattern in a list.

    eg.
    - model=`bedrock/us.amazon.nova-micro-v1:0`, allowed_models=`bedrock/*` returns True
    - model=`bedrock/us.amazon.nova-micro-v1:0`, allowed_models=`bedrock/us.*` returns True
    - model=`bedrockzzzz/us.amazon.nova-micro-v1:0`, allowed_models=`bedrock/*` returns False
    """

    if any(
        _is_wildcard_pattern(allowed_model_pattern)
        and is_model_allowed_by_pattern(model=model, allowed_model_pattern=allowed_model_pattern)
        for allowed_model_pattern in allowed_model_list
    ):
        return True

    if any(
        _is_wildcard_pattern(allowed_model_pattern)
        and _model_custom_llm_provider_matches_wildcard_pattern(
            model=model, allowed_model_pattern=allowed_model_pattern
        )
        for allowed_model_pattern in allowed_model_list
    ):
        return True

    return False


def _model_custom_llm_provider_matches_wildcard_pattern(model: str, allowed_model_pattern: str) -> bool:
    """
    Returns True for this scenario:
    - `model=gpt-4o`
    - `allowed_model_pattern=openai/*`

    or
    - `model=claude-3-5-sonnet-20240620`
    - `allowed_model_pattern=anthropic/*`

    A model that already carries a namespace get_llm_provider did not consume
    (e.g. `bedrockz/anthropic.claude-...`) is never granted here: its provider was
    inferred from a fragment of the full string, so rebuilding
    `{provider}/{model}` would produce `bedrock/bedrockz/...` and slip an
    unrecognized namespace through a `bedrock/*` key.
    """
    try:
        stripped_model, custom_llm_provider, _, _ = get_llm_provider(model=model)
    except Exception:
        return False

    if stripped_model == model and "/" in model:
        return False

    return is_model_allowed_by_pattern(
        model=f"{custom_llm_provider}/{stripped_model}",
        allowed_model_pattern=allowed_model_pattern,
    )


def _is_wildcard_pattern(allowed_model_pattern: str) -> bool:
    """
    Returns True if the pattern is a wildcard pattern.

    Checks if `*` is in the pattern.
    """
    return "*" in allowed_model_pattern


def _get_rag_query_vector_store_id(request_body: Mapping[str, object]) -> str | None:
    """
    /v1/rag/query carries its vector store in retrieval_config.vector_store_id,
    not in vector_store_ids or tools[].vector_store_ids.
    """
    retrieval_config: Final = request_body.get("retrieval_config")
    if not isinstance(retrieval_config, dict):
        return None

    vector_store_id: Final = retrieval_config.get("vector_store_id")
    return vector_store_id if isinstance(vector_store_id, str) and vector_store_id else None


def _is_strict_grant_identity(valid_token: UserAPIKeyAuth | None) -> bool:
    return (
        valid_token is not None
        and valid_token.api_key != LITELLM_PROXY_MASTER_KEY_ALIAS
        and valid_token.team_id != UI_TEAM_ID
    )


def _strict_grant_layers(
    deny_by_default: bool, valid_token: UserAPIKeyAuth | None, team_object: LiteLLM_TeamTable | None
) -> frozenset[GrantLayer]:
    """
    The identities that must each grant an object under a deny-by-default policy: a virtual key and its team,
    a keyless team member's team, or a keyless user's own grant. The master key and dashboard sessions need none
    """
    if not deny_by_default or valid_token is None or not _is_strict_grant_identity(valid_token):
        return frozenset()
    virtual_key: Final = valid_token.via_virtual_key and not valid_token.is_session_token
    has_team: Final = team_object is not None or valid_token.team_id is not None
    if not virtual_key and not has_team:
        return frozenset(("user",))
    candidates: Final[tuple[tuple[GrantLayer, bool], ...]] = (("key", virtual_key), ("team", has_team))
    return frozenset(layer for layer, required in candidates if required)


async def _identity_grants(
    valid_token: UserAPIKeyAuth | None,
    team_object: LiteLLM_TeamTable | None,
    user_object: LiteLLM_UserTable | None,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
) -> tuple[tuple[GrantLayer, LiteLLM_ObjectPermissionTable | None], ...]:
    return (
        (
            "key",
            None
            if valid_token is None
            else await _cached_object_permission(
                valid_token.object_permission_id, valid_token.object_permission, prisma_client, user_api_key_cache
            ),
        ),
        (
            "team",
            None
            if team_object is None
            else await _cached_object_permission(
                team_object.object_permission_id, team_object.object_permission, prisma_client, user_api_key_cache
            ),
        ),
        (
            "user",
            None
            if user_object is None
            else await _cached_object_permission(
                user_object.object_permission_id, user_object.object_permission, prisma_client, user_api_key_cache
            ),
        ),
    )


def _vector_store_deny_by_default(general_settings: Mapping[str, object]) -> bool:
    """
    Startup rejects a non-boolean value from the config file. A non-boolean value that reaches
    general_settings another way enables the policy, so only vector store requests are denied.
    """
    try:
        return ConfigGeneralSettings.model_validate(
            MappingProxyType(
                {"vector_store_deny_by_default": general_settings.get("vector_store_deny_by_default", False)}
            )
        ).vector_store_deny_by_default
    except ValidationError:
        return True


_VECTOR_STORE_IDS_ADAPTER: Final[TypeAdapter[Sequence[str]]] = TypeAdapter(Sequence[str])
_TOOLS_ADAPTER: Final[TypeAdapter[Sequence[object]]] = TypeAdapter(Sequence[object])
_TOOL_ADAPTER: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])


def _validated_vector_store_ids(value: object) -> tuple[str, ...]:
    if value is None:
        return ()
    try:
        return tuple(_VECTOR_STORE_IDS_ADAPTER.validate_python(value, strict=True))
    except ValidationError:
        raise _malformed_vector_store_ids() from None


def _malformed_vector_store_ids() -> ProxyException:
    return ProxyException(
        message="vector_store_ids must be a list of strings",
        type="invalid_request_error",
        param="vector_store_ids",
        code=status.HTTP_400_BAD_REQUEST,
    )


def _tools(tools: object) -> tuple[object, ...]:
    try:
        return tuple(_TOOLS_ADAPTER.validate_python(tools, strict=True))
    except ValidationError:
        return ()


def _request_tools(request_body: Mapping[str, object]) -> tuple[object, ...]:
    request_input: Final = request_body.get("input")
    return (
        *_tools(request_body.get("tools")),
        *additional_tools_in_input(request_input),
        *configuration_update_tool_definitions(request_input),
    )


def _tool_vector_store_ids(tool: object) -> tuple[str, ...]:
    try:
        tool_fields: Final = _TOOL_ADAPTER.validate_python(tool, strict=True)
    except ValidationError:
        return ()
    return _validated_vector_store_ids(tool_fields.get("vector_store_ids"))


def _strict_requested_vector_store_ids(request_body: Mapping[str, object]) -> tuple[str, ...]:
    """
    Same fields VectorStoreRegistry.get_vector_store_ids_to_run reads, plus the tools of `additional_tools`
    input items, but a vector_store_ids that is not a list of strings is a 400 instead of being skipped or
    iterated, and tools that are not objects name no store.
    """
    return tuple(
        chain(
            _validated_vector_store_ids(request_body.get("vector_store_ids")),
            chain.from_iterable(_tool_vector_store_ids(tool) for tool in _request_tools(request_body)),
        )
    )


@dataclass(frozen=True, slots=True)
class _UnreadableVectorStoreIds:
    pass


def _top_level_vector_store_ids(
    vector_store_ids: object, drop_policies: Callable[[], tuple[DropPolicy, ...]]
) -> tuple[str, ...] | _UnreadableVectorStoreIds:
    listed: Final = listed_vector_store_ids(vector_store_ids)
    if vector_store_ids is None or vector_store_ids == [*listed]:
        return listed
    if any(policy.drops("vector_store_ids") for policy in drop_policies()):
        return listed
    if isinstance(vector_store_ids, str):
        return (vector_store_ids,)
    return _UnreadableVectorStoreIds()


def _legacy_requested_vector_store_ids(
    request_body: Mapping[str, object], drop_policies: Callable[[], tuple[DropPolicy, ...]]
) -> tuple[str, ...] | _UnreadableVectorStoreIds:
    """
    Reads tools the way VectorStoreRegistry does and leaves a malformed tool to the proxy's tool
    validation. A top-level vector_store_ids string names one store, since a query parameter always
    arrives as a string. Any other value that is not a list of strings names no readable stores unless a
    drop policy the request can resolve to drops it, and then only the string entries of a list name
    stores, as in registry retrieval.
    """
    top_level: Final = _top_level_vector_store_ids(request_body.get("vector_store_ids"), drop_policies)
    if isinstance(top_level, _UnreadableVectorStoreIds):
        return top_level
    return tuple(
        chain(
            top_level,
            chain.from_iterable(vector_store_ids_in_tool(tool) for tool in _request_tools(request_body)),
        )
    )


def _restricts_vector_stores(grants: Sequence[tuple[GrantLayer, _VectorStorePermissionsRow | None]]) -> bool:
    return any(grant is not None and bool(grant.vector_stores) for _, grant in grants)


async def access_group_vector_stores(
    valid_token: UserAPIKeyAuth | None,
    team_object: LiteLLM_TeamTable | None,
    unreadable: Literal["skip", "raise"] = "skip",
) -> Mapping[GrantLayer, tuple[str, ...]]:
    """The stores the key's and its team's access groups list, per layer.
    A deleted group lists nothing. So does a group that cannot be read, unless `unreadable` is "raise"."""
    key_groups: Final = await get_access_group_tables(
        (valid_token.access_group_ids or ()) if valid_token is not None else (), unreadable=unreadable
    )
    team_groups: Final = await get_access_group_tables(
        (team_object.access_group_ids or ()) if team_object is not None else (), unreadable=unreadable
    )
    listed_key_groups: Final = (
        tuple(group for group in key_groups if _group_grants_key(group, valid_token, team_object))
        if valid_token is not None
        else ()
    )
    return MappingProxyType(
        {
            "key": tuple(chain.from_iterable(group.access_vector_store_ids for group in listed_key_groups)),
            "team": tuple(chain.from_iterable(group.access_vector_store_ids for group in team_groups)),
        }
    )


async def _team_read_again(
    valid_token: UserAPIKeyAuth | None, team_object: LiteLLM_TeamTable | None
) -> LiteLLM_TeamTable | None:
    """Auth's stand-in for a team it could not read has none of the team's groups, so the team is read again."""
    team_id: Final = valid_token.team_id if valid_token is not None else None
    if (
        not isinstance(team_object, LiteLLM_TeamRebuiltFromToken)
        or valid_token is None
        or team_id is None
        or team_id == UI_TEAM_ID
    ):
        return team_object
    from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

    return await get_team_object(
        team_id=team_id,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        parent_otel_span=valid_token.parent_otel_span,
        proxy_logging_obj=proxy_logging_obj,
    )


@dataclass(frozen=True, slots=True)
class _OwnAndGroupVectorStores:
    vector_stores: Sequence[str]


def _with_group_stores(
    grant: LiteLLM_ObjectPermissionTable | None, group_stores: Sequence[str]
) -> _VectorStorePermissionsRow | None:
    if not group_stores:
        return grant
    own_stores: Final = (grant.vector_stores if grant is not None else None) or ()
    return _OwnAndGroupVectorStores([*dict.fromkeys((*own_stores, *group_stores))])


async def _vector_store_grants(
    valid_token: UserAPIKeyAuth | None,
    team_object: LiteLLM_TeamTable | None,
    user_object: LiteLLM_UserTable | None,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    strict_layers: frozenset[GrantLayer] = frozenset(),
) -> tuple[tuple[GrantLayer, _VectorStorePermissionsRow | None], ...]:
    """Each identity's own grant. The stores its access groups list count as if they were on its own list.
    A strict team layer can only lose grants without its groups, so it keeps auth's stand-in team."""
    try:
        team: Final = (
            team_object
            if "team" in strict_layers or prisma_client is None
            else await _team_read_again(valid_token, team_object)
        )
        group_stores: Final = await access_group_vector_stores(valid_token, team, unreadable="raise")
    except Exception as e:
        # Skipping an unreadable team or group could empty a list and lift the restriction.
        raise ProxyException(
            message="Could not read the team or its access groups to check vector store access",
            type=ProxyErrorTypes.internal_server_error,
            param="vector_store",
            code=status.HTTP_503_SERVICE_UNAVAILABLE,
        ) from e
    return tuple(
        [
            (layer, _with_group_stores(grant, group_stores.get(layer, ())))
            for layer, grant in await _identity_grants(
                valid_token, team_object, user_object, prisma_client, user_api_key_cache
            )
        ]
    )


def _request_drop_policies(
    request_body: Mapping[str, object], llm_router: Router | None, valid_token: UserAPIKeyAuth | None
) -> tuple[DropPolicy, ...]:
    from litellm.proxy.common_request_processing import counted_drop_policies

    return counted_drop_policies(request_body, llm_router, valid_token.team_id if valid_token is not None else None)


def _require_vector_store_grant(
    object_type: GrantLayer,
    vector_store_ids_to_run: Sequence[str],
    object_permission: _VectorStorePermissionsRow | None,
) -> None:
    if object_permission is None or not object_permission.vector_stores:
        raise ProxyException(
            message=f"{object_type.capitalize()} not allowed to access vector store. Tried to access {vector_store_ids_to_run[0]}. vector_store_deny_by_default is enabled and the {object_type} has no vector store grants",
            type=ProxyErrorTypes.get_vector_store_access_error_type_for_object(object_type),
            param="vector_store",
            code=status.HTTP_401_UNAUTHORIZED,
        )
    _can_object_call_vector_stores(
        object_type=object_type,
        vector_store_ids_to_run=vector_store_ids_to_run,
        object_permissions=object_permission,
    )


async def _cached_object_permission(
    object_permission_id: str | None,
    loaded: LiteLLM_ObjectPermissionTable | None,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
) -> LiteLLM_ObjectPermissionTable | None:
    """
    The grant row auth already attached to the key, team or user, else the cached row by id. Both are
    evicted on every worker when the grant changes, so the request path never reads the table directly.
    """
    if loaded is not None:
        return loaded
    if object_permission_id is None:
        return None
    if prisma_client is None:
        raise ProxyException(
            message="Could not read vector store permission without a database",
            type=ProxyErrorTypes.internal_server_error,
            param="vector_store",
            code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )
    return await get_object_permission(
        object_permission_id=object_permission_id,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
    )


async def vector_store_access_check(
    request_body: Mapping[str, object],
    team_object: LiteLLM_TeamTable | None,
    valid_token: UserAPIKeyAuth | None,
    *,
    user_object: LiteLLM_UserTable | None = None,
    project_object: LiteLLM_ProjectTableCachedObj | None = None,
    deny_by_default: bool = False,
    llm_router: Router | None = None,
):
    """
    Checks whether the caller may use every vector store the request names.

    Requested stores come from `vector_store_ids`, `tools[].vector_store_ids`, the tools of
    `additional_tools` input items and the RAG `retrieval_config.vector_store_id`. Grants come from each identity's
    `object_permission.vector_stores`, plus the stores its access groups list, which count as if they were on it.

    Both modes read the same request fields, with or without a vector store registry, and answer 400
    when the top-level `vector_store_ids` is not a list of strings, which legacy mode does only when the
    key or team has an allowlist and the value is not a string, which it checks as one store id. A
    LiteLLM-managed store id is compared by the provider store id it decodes to, on both sides. Legacy mode skips that value instead when the request, `litellm_settings`, the router defaults or a deployment of the requested
    model drops it (`drop_params`, or `additional_drop_params` naming it), the same settings the proxy's
    tool validation reads, and reads tools the way the registry does, where strict mode answers 400 on a
    malformed one.

    With `deny_by_default=False` (legacy), a key or team only restricts access when its list is
    nonempty.

    With `deny_by_default=True` (`general_settings.vector_store_deny_by_default`), a missing record,
    `null` or `[]` grants nothing:

    - virtual key: the key must grant every store, and so must its team when it has one, even if
      the team failed to load
    - keyless team member (JWT, `lite login` session token): only the resolved team is checked
    - keyless user with no team: the user's own grant is checked
    - master key and dashboard sessions: legacy behavior

    The user's personal grant is only consulted in the keyless no-team case, so it can neither
    rescue nor restrict a key or team request.

    Raises ProxyException (401, `{key,team,user}_vector_store_access_denied`) on the first identity
    that does not grant a requested store, and ProxyException (400, `invalid_request_error`) on a
    malformed `vector_store_ids` the request does not drop and, in legacy mode, an allowlist applies to.
    """
    from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

    #########################################################
    # Get the vector store the user is trying to access
    #########################################################
    typed_request_body: Final = _typed_request_body(request_body)
    requested_ids: Final = (
        _strict_requested_vector_store_ids(typed_request_body)
        if deny_by_default
        else _legacy_requested_vector_store_ids(
            typed_request_body, lambda: _request_drop_policies(typed_request_body, llm_router, valid_token)
        )
    )
    if isinstance(requested_ids, _UnreadableVectorStoreIds):
        project_grant_on_unreadable: Final = (
            await _cached_object_permission(
                project_object.object_permission_id,
                project_object.object_permission,
                prisma_client,
                user_api_key_cache,
            )
            if project_object is not None
            else None
        )
        project_restricts_on_unreadable: Final = (
            project_object is None and valid_token is not None and valid_token.project_id is not None
        ) or (
            project_object is not None
            and (
                (project_grant_on_unreadable is not None and bool(project_grant_on_unreadable.vector_stores))
                or (project_object.object_permission_id is not None and project_grant_on_unreadable is None)
            )
        )
        if (
            _restricts_vector_stores(
                await _vector_store_grants(valid_token, team_object, None, prisma_client, user_api_key_cache)
            )
            or project_restricts_on_unreadable
        ):
            raise _malformed_vector_store_ids()
        return True
    rag_vector_store_id: Final = _get_rag_query_vector_store_id(typed_request_body)
    rag_ids: Final = (rag_vector_store_id,) if rag_vector_store_id is not None else ()
    vector_store_ids_to_run: Final = tuple(dict.fromkeys((*requested_ids, *rag_ids)))
    if not vector_store_ids_to_run:
        return True

    #########################################################
    # Check if the object (key, team, org) has access to the vector store
    #########################################################
    strict_layers: Final = _strict_grant_layers(deny_by_default, valid_token, team_object)
    grants: Final = await _vector_store_grants(
        valid_token,
        team_object,
        user_object if "user" in strict_layers else None,
        prisma_client,
        user_api_key_cache,
        strict_layers,
    )
    for layer, grant in grants:
        if layer in strict_layers:
            _require_vector_store_grant(layer, vector_store_ids_to_run, grant)
        elif grant is not None:
            _can_object_call_vector_stores(
                object_type=layer,
                vector_store_ids_to_run=vector_store_ids_to_run,
                object_permissions=grant,
            )
    if project_object is not None:
        project_grant: Final = await _cached_object_permission(
            project_object.object_permission_id,
            project_object.object_permission,
            prisma_client,
            user_api_key_cache,
        )
        if project_grant is not None:
            _can_object_call_vector_stores(
                object_type="project",
                vector_store_ids_to_run=vector_store_ids_to_run,
                object_permissions=project_grant,
            )
        elif project_object.object_permission_id is not None:
            raise ProxyException(
                message=(
                    f"Project={project_object.project_id} permission "
                    f"{project_object.object_permission_id} could not be loaded for vector store access check."
                ),
                type=ProxyErrorTypes.project_vector_store_access_denied,
                param="vector_store",
                code=status.HTTP_401_UNAUTHORIZED,
            )
    elif valid_token is not None and valid_token.project_id is not None:
        raise ProxyException(
            message=(f"Project={valid_token.project_id} could not be loaded for vector store access check."),
            type=ProxyErrorTypes.project_vector_store_access_denied,
            param="vector_store",
            code=status.HTTP_401_UNAUTHORIZED,
        )
    return True


class _ProxyAuthSettings(Protocol):
    @property
    def general_settings(self) -> Mapping[str, object]: ...


def _proxy_auth_settings(proxy: _ProxyAuthSettings) -> Mapping[str, object]:
    return proxy.general_settings


def names_vector_stores(request_body: Mapping[str, object]) -> bool:
    return request_body.get("vector_store_ids") is not None or any(
        "vector_store_ids" in (as_str_mapping(tool) or {}) for tool in _request_tools(request_body)
    )


async def vector_store_access_check_for_caller(store_ids: tuple[str, ...], caller: UserAPIKeyAuth) -> None:
    await vector_store_access_check_for_request({"vector_store_ids": list(store_ids)}, caller)


async def vector_store_access_check_for_request(request_body: Mapping[str, object], caller: UserAPIKeyAuth) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy._types import UI_TEAM_ID
    from litellm.proxy.auth.user_api_key_auth import team_object_from_token
    from litellm.proxy.proxy_server import (
        llm_router,
        prisma_client,
        proxy_logging_obj,
        user_api_key_cache,
    )

    team: Final = (
        None
        if caller.team_id is None
        else team_object_from_token(caller).model_copy(update={"object_permission": caller.team_object_permission})
        if caller.team_id == UI_TEAM_ID or prisma_client is None
        else await get_team_object(
            team_id=caller.team_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
            parent_otel_span=caller.parent_otel_span,
        )
    )
    deny_by_default: Final = _vector_store_deny_by_default(_proxy_auth_settings(proxy_server))
    user: Final = (
        await get_user_object(
            user_id=caller.user_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            user_id_upsert=False,
            proxy_logging_obj=proxy_logging_obj,
            parent_otel_span=caller.parent_otel_span,
        )
        if prisma_client is not None and "user" in _strict_grant_layers(deny_by_default, caller, team)
        else None
    )
    project: Final = (
        await get_project_object(
            project_id=caller.project_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )
        if prisma_client is not None and caller.project_id is not None
        else None
    )
    await vector_store_access_check(
        request_body=request_body,
        team_object=team,
        valid_token=caller,
        user_object=user,
        project_object=project,
        deny_by_default=deny_by_default,
        llm_router=llm_router,
    )


def _provider_vector_store_id(vector_store_id: str) -> str:
    if not is_base64_encoded_unified_id(vector_store_id):
        return vector_store_id
    return extract_provider_resource_id_from_unified_id(vector_store_id) or vector_store_id


def _can_object_call_vector_stores(
    object_type: Literal["key", "team", "org", "user", "project"],
    vector_store_ids_to_run: Sequence[str],
    object_permissions: _VectorStorePermissionsRow | None,
):
    """
    Raises ProxyException if the object (key, team, org, project) cannot access the specific vector store.
    """
    if object_permissions is None:
        return True

    if object_permissions.vector_stores is None:
        return True

    # If length is 0, then the object has access to all vector stores.
    if len(object_permissions.vector_stores) == 0:
        return True

    allowed_stores: Final = frozenset(map(_provider_vector_store_id, object_permissions.vector_stores))
    for vector_store_id in vector_store_ids_to_run:
        if _provider_vector_store_id(vector_store_id) not in allowed_stores:
            raise ProxyException(
                message=f"User not allowed to access vector store. Tried to access {vector_store_id}. Only allowed to access {object_permissions.vector_stores}",
                type=ProxyErrorTypes.get_vector_store_access_error_type_for_object(object_type),
                param="vector_store",
                code=status.HTTP_401_UNAUTHORIZED,
            )

    return True
