"""
KEY MANAGEMENT

All /key management endpoints

/key/generate
/key/info
/key/update
/key/delete
"""

import asyncio
import copy
import inspect
import json
import math
import os
import re
import secrets
import traceback
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from functools import partial
from itertools import chain, groupby
from types import MappingProxyType, TracebackType
from typing import (
    TYPE_CHECKING,
    Annotated,
    Final,
    Literal,
    Optional,
    Protocol,
    TypeVar,
    cast,
)

import fastapi
import yaml
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response, status
from pydantic import ConfigDict, TypeAdapter
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm._internal_context import with_service_target
from litellm._logging import verbose_proxy_logger
from litellm._uuid import uuid
from litellm.caching.dual_cache import DualCache
from litellm.constants import (
    LENGTH_OF_LITELLM_GENERATED_KEY,
    LITELLM_PROXY_ADMIN_NAME,
    MINIMUM_CUSTOM_KEY_LENGTH,
    UI_SESSION_TOKEN_TEAM_ID,
)
from litellm.integrations.lens.policy import (
    LENS_ENABLED_METADATA_KEY,
    keeping_lens_switch,
    lens_logging_metadata_error,
    lens_switch_changed,
)
from litellm.litellm_core_utils.call_kwargs import optional_str
from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
    attribute_or_none,
    has_attributes,
    int_of,
    iter_items,
    require_attributes,
    sum_of,
    without,
)
from litellm.litellm_core_utils.duration_parser import (
    duration_in_seconds,
    duration_in_seconds_from,
    normalize_budget_window_start,
)
from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.models.credentials import CredentialItem
from litellm.models.project import LiteLLM_ProjectTable
from litellm.proxy._types import *
from litellm.proxy._types import Litellm_EntityType, LiteLLM_VerificationToken, hash_token
from litellm.proxy.auth.auth_checks import (  # noqa: F401  # legacy module exports
    _delete_cache_key_object,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    can_team_access_model,
    delete_cache_key_object,
    delete_cache_key_objects,
    get_jwt_key_mapping_cache_keys_for_token,
    get_key_end_user_budget_id,
    get_org_object,
    get_project_object,
    get_team_object,
)
from litellm.proxy.auth.auth_utils import (
    BUDGET_THROTTLE_METADATA_KEY,
    abbreviate_api_key,
    enforce_batch_limits_are_admin_only,
    enforce_budget_throttle_is_admin_only,
    enforce_output_token_estimates_are_admin_only,
    enforce_vector_store_index_grants_are_admin_only,
    key_config_model_list_denial,
    parse_key_ip_network,
)
from litellm.proxy.auth.customer_hierarchy_auth import validate_required_customer_headers_metadata
from litellm.proxy.auth.master_key_boot_check import SALT_KEY_ENV_VAR
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.chat_store import PrismaChatStore
from litellm.proxy.common_utils.cache_invalidation_pubsub import (
    evict_and_broadcast,
)
from litellm.proxy.common_utils.callback_config_validation import (
    credential_reference_rejection,
    logging_metadata_config_error,
)
from litellm.proxy.common_utils.callback_utils import (
    decrypt_callback_vars,
    decrypted_callback_metadata,
    decrypted_logging_entries,
    encrypt_callback_vars,
)
from litellm.proxy.common_utils.config_sync_pubsub import (
    coordination_redis_cache,
    publish_config_change,
)
from litellm.proxy.common_utils.customer_usage import (
    CustomerUsageFailure,
    customer_usage_fields,
    customer_usage_http_status,
    normalize_customer_key_metadata,
)
from litellm.proxy.common_utils.key_expiry_alerts import key_expiry_alert_metadata_error
from litellm.proxy.common_utils.openai_error_payload import openai_error_param, proxy_exception_for
from litellm.proxy.common_utils.rbac_utils import check_org_admin_can_generate_keys
from litellm.proxy.common_utils.timezone_utils import (
    get_budget_reset_time,
    get_budget_window_reset_fields,
    keeps_budget_reset,
)
from litellm.proxy.common_utils.user_api_key_cache import AUTH_OBJECTS_TARGET, UserApiKeyCache
from litellm.proxy.db.db_span import db_span
from litellm.proxy.db.master_key_migration import reencrypt_auth_profile_secrets, reencrypt_stored_values
from litellm.proxy.db.mcp_grant_sql import grant_sql
from litellm.proxy.guardrails.guardrail_helpers import validate_guardrail_names
from litellm.proxy.hooks.key_management_event_hooks import KeyManagementEventHooks
from litellm.proxy.hooks.model_max_budget_limiter import build_model_max_budget_usage
from litellm.proxy.hooks.rate_limiter_utils import io_limit_entries
from litellm.proxy.management.teams.authz import TEAM_ADMIN_ONLY, TEAM_OR_ORG_ADMIN, is_team_admin
from litellm.proxy.management.teams.dependencies import get_team_access
from litellm.proxy.management_endpoints.common_utils import (  # noqa: F401  # legacy module exports
    _check_disable_global_guardrails_caller_permission,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    _check_passthrough_routes_caller_permission,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    _set_object_metadata_field,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    _team_member_has_permission,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    _user_has_admin_view,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    check_allowed_passthrough_routes_caller_permission,
    check_denied_passthrough_routes_caller_permission,
    check_disable_global_guardrails_caller_permission,
    check_passthrough_routes_caller_permission,
    semantic_cache_metadata_changed,
    set_object_metadata_field,
    team_member_has_permission,
    user_api_key_has_admin_view,
    validate_budget_duration,
    validate_finite_spend,
    validate_semantic_cache_metadata,
)
from litellm.proxy.management_endpoints.key_budget_change import (
    KeyBudgetAdminOnly,
    KeyBudgetChange,
    KeyBudgetLoosened,
    KeyBudgetTightened,
    KeyBudgetUnchanged,
    classify_key_budget_change,
    effective_key_budget,
    resolve_self_serve_budget_policy,
    stored_budget_windows,
)
from litellm.proxy.management_endpoints.model_management_endpoints import (  # noqa: F401  # legacy module exports
    _add_model_to_db,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    add_model_to_db,
)
from litellm.proxy.management_endpoints.router_weights import validate_router_settings_weights
from litellm.proxy.management_endpoints.team_admin_field_permissions import (
    TEAM_ADMIN_MEMBER_KEY_TYPE,
    team_admin_key_edit_verdict,
    team_admin_key_request_or_raise,
    team_admin_may_create_member_keys,
    team_admin_may_edit_member_key_budgets,
    team_admin_member_key_creation_or_raise,
    team_admin_member_key_creation_verdict,
)
from litellm.proxy.management_helpers.access_group_key_sync import (
    sync_key_access_group_membership,
    sync_key_regeneration_access_group_membership,
    sync_key_update_access_group_membership,
)
from litellm.proxy.management_helpers.access_group_team_sync import invalidate_access_group_caches
from litellm.proxy.management_helpers.audit_logs import create_object_audit_log, track_audit_task, with_audit_actor
from litellm.proxy.management_helpers.budget_limits_usage import budget_limit_windows, build_budget_limits_usage
from litellm.proxy.management_helpers.key_settings_audit import with_settings_updated_at
from litellm.proxy.management_helpers.managed_resource_owner_sync import repoint_key_owned_managed_resources
from litellm.proxy.management_helpers.mcp_auth_profile_grant_requests import (
    refuse_default_grants,
    refuse_unwritten_grants,
    requested_grants,
)
from litellm.proxy.management_helpers.mcp_auth_profile_key_grants import (
    KEY_CHANGED,
    REACH_CHANGE_NOT_YET,
    GrantedKeyWriter,
    KeyGrantUpdate,
    KeyPermissions,
    KeyUpdateGuard,
    grant_transaction,
    granted_key_writer,
    key_permissions,
    key_update_grant_write,
    regenerate_reach_guard,
    requested_key_update_grants,
    write_key_grants,
)
from litellm.proxy.management_helpers.object_permission_utils import (  # noqa: F401  # legacy module exports
    ObjectPermissionUpsert,
    _set_object_permission,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    attach_object_permission_to_dict,
    invalidate_cached_object_permissions,
    prepare_object_permission_upsert,
    set_object_permission,
    validate_key_mcp_servers_against_team,
    validate_key_search_tools_against_team,
    validate_key_vector_stores_against_team,
)
from litellm.proxy.management_helpers.team_member_permission_checks import (
    TeamMemberPermissionChecks,
)
from litellm.proxy.management_helpers.utils import management_endpoint_wrapper, validate_scalar_budget_attachment
from litellm.proxy.mcp_server.db import (
    rotate_mcp_server_credentials_master_key,
    rotate_mcp_user_credentials_master_key,
    rotate_mcp_user_env_vars_master_key,
)
from litellm.proxy.mcp_server.outbound_credentials.sso_assertion_store import (
    rotate_sso_identity_assertions_master_key,
)
from litellm.proxy.route_metadata import RouteCategory, route_category
from litellm.proxy.search_endpoints.search_tool_registry import rotate_search_tools_master_key
from litellm.proxy.spend_tracking.committed_spend import committed_spend_key
from litellm.proxy.spend_tracking.spend_tracking_utils import (  # noqa: F401  # legacy module exports
    _is_master_key,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    is_master_key,
)
from litellm.proxy.utils import (
    KeyWriter,
    PrismaClient,
    ProxyLogging,
    _hash_token_if_needed,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    handle_exception_on_proxy,
    hash_token_if_needed,
    is_valid_api_key,
    query_raw_rows,
    require_enterprise_license,
)
from litellm.redis.stores.spend_counters import (
    key_counter,
    key_window_counter,
)
from litellm.repositories.base_repository import BaseRepository, SupportsDict, SupportsModelDump, record_to_dict
from litellm.repositories.budget_limits_repository import (
    BudgetLimitsTransaction,
    lock_budget_limits,
    rebase_budget_limits_update,
)
from litellm.repositories.budget_repository import BudgetRepository
from litellm.repositories.chunked_in import find_many_in
from litellm.repositories.config_repository import ConfigParam, ConfigRepository
from litellm.repositories.credentials_repository import CredentialsRepository
from litellm.repositories.mcp_auth_profile_grant_repository import GRANT_LOCK_WAIT, GRANT_TX_MARGIN, GrantOwner
from litellm.repositories.model_repository import ModelRepository
from litellm.repositories.object_permission_repository import ObjectPermissionRepository
from litellm.repositories.prisma_protocols import TableActions
from litellm.repositories.table_repositories import (
    DeletedVerificationTokenRepository,
    DeprecatedVerificationTokenRepository,
)
from litellm.repositories.team_repository import TeamRepository
from litellm.repositories.user_repository import UserRepository
from litellm.repositories.verification_token_repository import (
    VerificationTokenRepository,
)
from litellm.router import Router
from litellm.secret_managers.base_secret_manager import raise_if_unsafe_secret_name
from litellm.secret_managers.main import get_secret
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.proxy.control_plane.fleet_keys import (
    FleetKeyLimits,
    RegionalFleetKey,
    RegionalFleetKeyPage,
    RegionalFleetKeyRef,
    RegionalFleetKeySelector,
)
from litellm.types.proxy.management_endpoints.key_management_endpoints import (
    BULK_GENERATE_TEAM_ID_PLACEHOLDER,
    BULK_GENERATE_USER_ID_PLACEHOLDER,
    BulkGeneratedTeamKey,
    BulkGenerateTeamKeysRequest,
    BulkGenerateTeamKeysResponse,
    BulkUpdateKeyRequest,
    BulkUpdateKeyResponse,
    BulkUpdateTeamKeysRequest,
    CustomKeyPolicyRequest,
    FailedKeyUpdate,
    FailedTeamKeyMember,
    KeySearchWhere,
    SkippedTeamKeyMember,
    SuccessfulKeyUpdate,
)
from litellm.types.proxy.management_endpoints.ui_sso import LiteLLM_UpperboundKeyGenerateParams
from litellm.types.router import Deployment
from litellm.types.utils import (
    BudgetConfig,
    PersonalUIKeyGenerationConfig,
    StandardKeyGenerationConfig,
    TeamUIKeyGenerationConfig,
)

if TYPE_CHECKING:
    import prisma
    from prisma import Prisma
    from prisma import models as prisma_models


_RepositoryModelT = TypeVar("_RepositoryModelT", bound=BaseModel)


class _UserRowLike(Protocol):
    """Read-only view of the user columns ``/key/list`` expands keys with."""

    @property
    def user_id(self) -> str | None: ...

    @property
    def user_email(self) -> str | None: ...

    @property
    def user_alias(self) -> str | None: ...

    def model_dump(self) -> Mapping[str, object]: ...

    def dict(self) -> Mapping[str, object]: ...


class _TxTables(Protocol):
    @property
    def litellm_proxymodeltable(self) -> TableActions[object]: ...


class _ModelReencryptTransaction(Protocol):
    async def __aenter__(self) -> _TxTables: ...

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
        /,
    ) -> None: ...


class _ModelParamsUpdate(TypedDict):
    litellm_params: ReadOnly["prisma.Json"]


class _ModelRowWhere(TypedDict):
    model_id: ReadOnly[str]


class _KeyUpdateResult(TypedDict):
    token: ReadOnly[str]
    data: ReadOnly[Mapping[str, object]]


class _StoredKeyRouterSettings(LiteLLMBaseModel):
    router_settings: Mapping[str, object] | None = None


class _StoredKeyMetadata(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    metadata: object = None


class _KeyRowWhere(TypedDict):
    token: ReadOnly[str]


class _BudgetRowWhere(TypedDict):
    budget_id: ReadOnly[str]


class _BudgetRowSoftBudgetUpdate(TypedDict):
    soft_budget: ReadOnly[float | None]
    updated_by: ReadOnly[str]


class _BudgetRowSoftBudgetCreate(TypedDict):
    soft_budget: ReadOnly[float]
    created_by: ReadOnly[str]
    updated_by: ReadOnly[str]


class _KeyRowDumpable(Protocol):
    def model_dump(self) -> Mapping[str, object]: ...


class _KeyUpdateTx(BudgetLimitsTransaction, Protocol):
    @property
    def litellm_verificationtoken(self) -> "TableActions[prisma_models.LiteLLM_VerificationToken]": ...

    @property
    def litellm_budgettable(self) -> "TableActions[prisma_models.LiteLLM_BudgetTable]": ...

    @property
    def litellm_objectpermissiontable(self) -> "TableActions[prisma_models.LiteLLM_ObjectPermissionTable]": ...


class _ConfigTableActions(Protocol):
    """Config table surface this module needs; the shared repository seam exposes no ``update``."""

    async def find_many(self) -> Sequence[ConfigParam]: ...

    async def update(
        self,
        *,
        where: Mapping[str, object],
        data: Mapping[str, object],
    ) -> ConfigParam | None: ...


def _prisma_table(
    repository: BaseRepository[_RepositoryModelT],
) -> TableActions[_RepositoryModelT]:
    return cast(  # cast-ok: callers read only the field names the prisma row and repository model share
        "TableActions[_RepositoryModelT]", repository.table
    )


def _writer_project_table(
    prisma_client: PrismaClient,
) -> "TableActions[prisma_models.LiteLLM_ProjectTable]":
    return cast(  # cast-ok: writer_db exposes generated Prisma tables through a dynamic wrapper
        "TableActions[prisma_models.LiteLLM_ProjectTable]",
        prisma_client.writer_db.litellm_projecttable,
    )


def _writer_verification_token_table(
    prisma_client: PrismaClient,
) -> "TableActions[prisma_models.LiteLLM_VerificationToken]":
    return cast(  # cast-ok: writer_db exposes generated Prisma tables through a dynamic wrapper
        "TableActions[prisma_models.LiteLLM_VerificationToken]",
        prisma_client.writer_db.litellm_verificationtoken,
    )


class KeyProjectBindingError(HTTPException):
    pass


class KeyPersistenceError(HTTPException):
    pass


class KeyAliasConflictError(ProxyException):
    pass


def _deleted_verification_token_table(
    prisma_client: PrismaClient,
) -> "TableActions[prisma_models.LiteLLM_DeletedVerificationToken]":
    return DeletedVerificationTokenRepository(prisma_client).table


def _deprecated_verification_token_table(
    prisma_client: PrismaClient,
    tx: "Prisma | None" = None,
) -> "TableActions[prisma_models.LiteLLM_DeprecatedVerificationToken]":
    if tx is not None:
        return cast(  # cast-ok: the transaction exposes the same table actions as the repository
            "TableActions[prisma_models.LiteLLM_DeprecatedVerificationToken]", tx.litellm_deprecatedverificationtoken
        )
    return DeprecatedVerificationTokenRepository(prisma_client).table


def _user_table(prisma_client: PrismaClient) -> TableActions[_UserRowLike]:
    return UserRepository(prisma_client).table


def _credentials_table(prisma_client: PrismaClient) -> TableActions[CredentialItem]:
    return cast(  # cast-ok: the rotation loop reads and rewrites these rows through CredentialItem names only
        "TableActions[CredentialItem]", CredentialsRepository(prisma_client).table
    )


def _model_reencrypt_transaction(prisma_client: PrismaClient) -> _ModelReencryptTransaction:
    return prisma_client.db.tx(timeout=timedelta(minutes=2))


def _config_table(prisma_client: PrismaClient, *, use_writer: bool = False) -> _ConfigTableActions:
    return cast(  # cast-ok: ConfigRepository.table hides the write actions this module needs on that same object
        "_ConfigTableActions", ConfigRepository(prisma_client, use_writer=use_writer).table
    )


class _CustomKeyHooksModule(Protocol):
    user_custom_key_generate: Callable[..., Awaitable[Mapping[str, object]]] | None
    user_custom_key_update: Callable[..., Awaitable[Mapping[str, object]]] | None
    user_custom_key_policy: Callable[..., Awaitable[Mapping[str, object]]] | None


def _custom_key_generate_hook(
    hooks: _CustomKeyHooksModule,
) -> Callable[..., Awaitable[Mapping[str, object]]] | None:
    return hooks.user_custom_key_generate


def _custom_key_update_hook(
    hooks: _CustomKeyHooksModule,
) -> Callable[..., Awaitable[Mapping[str, object]]] | None:
    return hooks.user_custom_key_update


def _custom_key_policy_hook(
    hooks: _CustomKeyHooksModule,
) -> Callable[..., Awaitable[Mapping[str, object]]] | None:
    return hooks.user_custom_key_policy


async def _enforce_custom_key_update_policy(
    hook: Callable[..., Awaitable[Mapping[str, object]]] | None,
    data: UpdateKeyRequest,
) -> None:
    if hook is None:
        return
    if not inspect.iscoroutinefunction(hook):
        raise ValueError("user_custom_key_update must be a coroutine")
    result: Final = await hook(data)
    if not result.get("decision", True):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=result.get("message", "Authentication Failed - Custom Auth Rule"),
        )


async def _enforce_custom_key_policy(
    hook: Callable[..., Awaitable[Mapping[str, object]]] | None,
    build_policy_request: Callable[[], CustomKeyPolicyRequest],
) -> None:
    if hook is None:
        return
    if not inspect.iscoroutinefunction(hook):
        raise ValueError("user_custom_key_policy must be a coroutine")
    result: Final = await hook(build_policy_request())
    if not result.get("decision", True):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=result.get("message", "Authentication Failed - Custom Auth Rule"),
        )


_KEY_UPDATE_JSON_STRING_COLUMNS: Final = frozenset({"router_settings", "budget_limits"})

_KEY_METADATA_REQUEST_FIELDS: Final = frozenset(
    (*LiteLLM_ManagementEndpoint_MetadataFields_Premium, *LiteLLM_ManagementEndpoint_MetadataFields)
)


_DECODED_JSON: Final = TypeAdapter(object)
_ROLLOVER_CAP_VALUE: Final[TypeAdapter[BudgetRolloverCap]] = TypeAdapter(BudgetRolloverCap)
_METADATA_OBJECT: Final = TypeAdapter(Mapping[str, object])
_HASHED_TOKEN: Final = re.compile(r"[0-9a-f]{64}")


def _decode_json_string_column(column: str, value: object) -> object:
    if column in _KEY_UPDATE_JSON_STRING_COLUMNS and isinstance(value, str):
        return _DECODED_JSON.validate_python(json.loads(value))
    return value


def _verification_token_from_row(row: Mapping[str, object]) -> LiteLLM_VerificationToken:
    org_id: Final = row["organization_id"] if "organization_id" in row else row.get("org_id")
    return LiteLLM_VerificationToken.model_validate(MappingProxyType({**row, "org_id": org_id}))


def _effective_key_after_update(
    existing_key_row: LiteLLM_VerificationToken,
    non_default_values: Mapping[str, object],
) -> LiteLLM_VerificationToken:
    overlay: Final = MappingProxyType(
        {column: _decode_json_string_column(column, value) for column, value in non_default_values.items()}
    )
    return _verification_token_from_row(
        MappingProxyType({**existing_key_row.model_dump(), **overlay, "object_permission": None})
    )


def _update_policy_request(
    operation: Literal["update", "regenerate"],
    existing_key_row: LiteLLM_VerificationToken,
    non_default_values: Mapping[str, object],
    request: UpdateKeyRequest | RegenerateKeyRequest,
) -> CustomKeyPolicyRequest:
    return CustomKeyPolicyRequest(
        operation=operation,
        existing_key=_verification_token_from_row(existing_key_row.model_dump()),
        effective_key=_effective_key_after_update(
            existing_key_row=existing_key_row, non_default_values=non_default_values
        ),
        request=request,
    )


def _generate_budget_windows(
    budget_limits: Sequence[BudgetLimitEntry] | None,
) -> tuple[Mapping[str, object], ...] | None:
    if not budget_limits:
        return None
    return tuple(
        MappingProxyType(
            {
                **window.model_dump(),
                **get_budget_window_reset_fields(window.budget_duration),
            }
        )
        for window in budget_limits
    )


def _key_expiry_at(duration: str, start: datetime) -> datetime:
    return start + timedelta(seconds=duration_in_seconds_from(start.astimezone(), duration))


def _effective_key_for_generate(
    data: GenerateKeyRequest,
    now: datetime,
    member_expiry: datetime | None = None,
    *,
    allowed_ips: Sequence[str] | None = None,
) -> LiteLLM_VerificationToken:
    requested: Final = _as_object_dict(data.model_dump(exclude_unset=True, exclude_none=True))
    metadata_fields: Final = MappingProxyType(
        {field: value for field, value in requested.items() if field in _KEY_METADATA_REQUEST_FIELDS}
    )
    column_fields: Final = MappingProxyType(
        {field: value for field, value in requested.items() if field not in _KEY_METADATA_REQUEST_FIELDS}
    )
    metadata: Final = data.metadata or MappingProxyType({})
    folded_metadata: Final = {**metadata, **metadata_fields}
    preset_columns: Final = handle_key_type(data, {**column_fields})
    default_allowed_routes: Final = _default_allowed_routes_for(data, preset_columns.get("allowed_routes"))
    columns: Final = (
        preset_columns
        if default_allowed_routes is None
        else {**preset_columns, "allowed_routes": list(default_allowed_routes)}
    )
    expires: Final = member_expiry or (
        now + timedelta(seconds=duration_in_seconds(duration=data.duration)) if data.duration is not None else None
    )
    budget_reset_at: Final = (
        get_budget_reset_time(budget_duration=data.budget_duration) if data.budget_duration is not None else None
    )
    key_rotation_at: Final = (
        now + timedelta(seconds=duration_in_seconds(duration=data.rotation_interval))
        if data.auto_rotate and data.rotation_interval
        else None
    )
    return _verification_token_from_row(
        MappingProxyType(
            {
                **columns,
                "allowed_ips": list(allowed_ips or ()),
                "metadata": encrypt_callback_vars(folded_metadata, logging_references_approved=True),
                "expires": expires,
                "budget_reset_at": budget_reset_at,
                "key_rotation_at": key_rotation_at,
                "budget_limits": _generate_budget_windows(data.budget_limits),
                "object_permission": None,
            }
        )
    )


_EMPTY_DURATION_MEANS_UNCHANGED: Final = frozenset({"duration", "budget_duration"})


def _regenerate_request_as_update_request(key: str, data: RegenerateKeyRequest) -> UpdateKeyRequest | None:
    changed_fields: Final = MappingProxyType(
        {
            field: value
            for field, value in _as_object_dict(data.model_dump(exclude_unset=True)).items()
            if field in UpdateKeyRequest.model_fields
            and field != "key"
            and not (field in _EMPTY_DURATION_MEANS_UNCHANGED and value == "")
        }
    )
    if not changed_fields:
        return None
    return UpdateKeyRequest.model_validate(MappingProxyType({"key": key, **changed_fields}))


class _LegacyDumpable(Protocol):
    def dict(self) -> Mapping[str, object]: ...


def _legacy_model_dict(row: _LegacyDumpable) -> Mapping[str, object]:
    return row.dict()


def _as_object_dict(values: Mapping[str, object]) -> Mapping[str, object]:
    return values


def _model_items(model: BaseModel) -> Iterator[tuple[str, object]]:
    return iter(model)


class _EnvVarsParam(Protocol):
    @property
    def param_value(self) -> Mapping[str, str] | None: ...


def _env_vars_param_value(param: _EnvVarsParam) -> Mapping[str, str] | None:
    return param.param_value


async def _check_custom_key_allowed(custom_key_value: str | None) -> None:
    """Raise 403 if custom API keys are disabled and a custom key was provided."""
    if custom_key_value is None:
        return

    from litellm.proxy.config_resolvers.settings_rules import coerce_bool
    from litellm.proxy.proxy_server import general_settings

    if coerce_bool(general_settings.get("disable_custom_api_keys", False)) is True:
        verbose_proxy_logger.warning("Custom API key rejected: disable_custom_api_keys is enabled")
        raise HTTPException(
            status_code=403,
            detail={"error": "Custom API key values are disabled by your administrator. Keys must be auto-generated."},
        )


def _is_team_key(data: GenerateKeyRequest | LiteLLM_VerificationToken):
    return data.team_id is not None


def _get_user_in_team(team_table: LiteLLM_TeamTableCachedObj, user_id: str | None) -> Member | None:
    if user_id is None:
        return None
    for member in team_table.members_with_roles:
        if member.user_id is not None and member.user_id == user_id:
            return member

    return None


def get_caller_team_role(
    team_table: LiteLLM_TeamTableCachedObj,
    user_api_key_dict: UserAPIKeyAuth,
) -> Literal["admin", "user"] | None:
    if user_api_key_dict.is_team_service_account and user_api_key_dict.team_id == team_table.team_id:
        return "user"
    member: Final = _get_user_in_team(team_table=team_table, user_id=user_api_key_dict.user_id)
    return None if member is None else member.role


_get_caller_team_role: Final = get_caller_team_role


def calculate_key_rotation_time(rotation_interval: str) -> datetime:
    """
    Helper function to calculate the next rotation time for a key based on the rotation interval.

    Args:
        rotation_interval: String representing the rotation interval (e.g., '30d', '90d', '1h')

    Returns:
        datetime: The calculated next rotation time in UTC
    """
    now: Final = datetime.now(timezone.utc)
    interval_seconds: Final = duration_in_seconds(rotation_interval)
    return now + timedelta(seconds=interval_seconds)


_calculate_key_rotation_time: Final = calculate_key_rotation_time


def _set_key_rotation_fields(
    data: dict,
    auto_rotate: bool,
    rotation_interval: str | None,
    existing_key_alias: str | None = None,
) -> None:
    """
    Helper function to set rotation fields in key data if auto_rotate is enabled.

    Args:
        data: Dictionary to update with rotation fields
        auto_rotate: Whether auto rotation is enabled
        rotation_interval: The rotation interval string (required if auto_rotate is True)
        existing_key_alias: The existing key alias from the database (if any)
    """
    if auto_rotate and rotation_interval:
        if (
            litellm._key_management_settings is not None
            and litellm._key_management_settings.store_virtual_keys is True
            and data.get("key_alias") is None
            and existing_key_alias is None
        ):
            raise ProxyException(
                message="key_alias is required when auto_rotate=True and store_virtual_keys is enabled. This ensures stable secret naming during rotation.",
                type=ProxyErrorTypes.bad_request_error,
                param="key_alias",
                code=400,
            )
        data.update(
            {
                "auto_rotate": auto_rotate,
                "rotation_interval": rotation_interval,
                "key_rotation_at": calculate_key_rotation_time(rotation_interval),
            }
        )


def _is_allowed_to_make_key_request(
    user_api_key_dict: UserAPIKeyAuth,
    user_id: str | None,
    team_id: str | None,
) -> bool:
    """
    Assert user only creates/updates keys for themselves

    Relevant issue: https://github.com/BerriAI/litellm/issues/7336
    """
    ## BASE CASE - PROXY ADMIN
    if user_api_key_dict.user_role is not None and user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value:
        return True

    if user_id is not None:
        assert user_id == user_api_key_dict.user_id, (
            f"User can only create keys for themselves. Got user_id={user_id}, Your ID={user_api_key_dict.user_id}"
        )

    if team_id is not None:
        if user_api_key_dict.team_id is not None and user_api_key_dict.team_id == UI_TEAM_ID:
            return True  # handle https://github.com/BerriAI/litellm/issues/7482

    return True


def _team_key_operation_team_member_check(
    assigned_user_id: str | None,
    team_table: LiteLLM_TeamTableCachedObj,
    user_api_key_dict: UserAPIKeyAuth,
    team_key_generation: TeamUIKeyGenerationConfig,
    route: KeyManagementRoutes,
):
    if assigned_user_id is not None:
        key_assigned_user_in_team: Final = _get_user_in_team(team_table=team_table, user_id=assigned_user_id)

        if key_assigned_user_in_team is None:
            raise HTTPException(
                status_code=400,
                detail=f"User={assigned_user_id} not assigned to team={team_table.team_id}",
            )

    caller_team_role: Final = get_caller_team_role(team_table=team_table, user_api_key_dict=user_api_key_dict)

    is_admin: Final = (
        user_api_key_dict.user_role is not None and user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value
    )

    if is_admin:
        return True
    elif caller_team_role is None:
        raise HTTPException(
            status_code=400,
            detail=f"User={user_api_key_dict.user_id} not assigned to team={team_table.team_id}",
        )
    elif (
        "allowed_team_member_roles" in team_key_generation
        and caller_team_role not in team_key_generation["allowed_team_member_roles"]
    ):
        raise HTTPException(
            status_code=400,
            detail=f"Team member role {caller_team_role} not in allowed_team_member_roles={team_key_generation['allowed_team_member_roles']}",
        )

    TeamMemberPermissionChecks.does_team_member_have_permissions_for_endpoint(
        team_member_role=caller_team_role,
        team_table=team_table,
        route=route,
    )
    return True


def _key_generation_required_param_check(data: GenerateKeyRequest, required_params: list[str] | None):
    if required_params is None:
        return True

    data_dict: Final = data.model_dump(exclude_unset=True)
    for param in required_params:
        if data_dict.get(param) is None:
            raise HTTPException(
                status_code=400,
                detail=f"Required param {param} not in data",
            )
    return True


def _team_key_generation_check(
    team_table: LiteLLM_TeamTableCachedObj,
    user_api_key_dict: UserAPIKeyAuth,
    data: GenerateKeyRequest,
    route: KeyManagementRoutes,
):
    if user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value:
        return True
    if litellm.key_generation_settings is not None and "team_key_generation" in litellm.key_generation_settings:
        _team_key_generation = litellm.key_generation_settings["team_key_generation"]
    else:
        _team_key_generation = TeamUIKeyGenerationConfig(
            allowed_team_member_roles=["admin", "user"],
        )

    _team_key_operation_team_member_check(
        assigned_user_id=data.user_id,
        team_table=team_table,
        user_api_key_dict=user_api_key_dict,
        team_key_generation=_team_key_generation,
        route=route,
    )
    _key_generation_required_param_check(
        data,
        _team_key_generation.get("required_params"),
    )

    # Field-level opt-in: non-admin members may only assign access groups when
    # the team has enabled KEY_ACCESS_GROUP_ASSIGNMENT.
    TeamMemberPermissionChecks.enforce_member_can_assign_access_groups(
        user_api_key_dict=user_api_key_dict,
        team_table=team_table,
        access_group_ids=data.access_group_ids,
    )

    return True


def _personal_key_membership_check(
    user_api_key_dict: UserAPIKeyAuth,
    personal_key_generation: PersonalUIKeyGenerationConfig | None,
):
    if personal_key_generation is None or "allowed_user_roles" not in personal_key_generation:
        return True

    if user_api_key_dict.user_role not in personal_key_generation["allowed_user_roles"]:
        raise HTTPException(
            status_code=400,
            detail=f"Personal key creation has been restricted by admin. Allowed roles={personal_key_generation['allowed_user_roles']}. Your role={user_api_key_dict.user_role}",
        )

    return True


def _object_permission_to_dict(
    object_permission: LiteLLM_ObjectPermissionBase | None,
) -> ObjectPermissionDict | None:
    if object_permission is None:
        return None
    return cast(ObjectPermissionDict, object_permission.model_dump(exclude_unset=True))


def _personal_key_generation_check(user_api_key_dict: UserAPIKeyAuth, data: GenerateKeyRequest):
    TeamMemberPermissionChecks.enforce_member_can_assign_access_groups(
        user_api_key_dict=user_api_key_dict,
        team_table=None,
        access_group_ids=data.access_group_ids,
    )

    if (
        litellm.key_generation_settings is None
        or litellm.key_generation_settings.get("personal_key_generation") is None
    ):
        return True

    _personal_key_generation: Final = litellm.key_generation_settings["personal_key_generation"]

    _personal_key_membership_check(
        user_api_key_dict,
        personal_key_generation=_personal_key_generation,
    )

    _key_generation_required_param_check(
        data,
        _personal_key_generation.get("required_params"),
    )

    return True


def key_generation_check(
    team_table: LiteLLM_TeamTableCachedObj | None,
    user_api_key_dict: UserAPIKeyAuth,
    data: GenerateKeyRequest,
    route: KeyManagementRoutes,
) -> bool:
    """
    Check if admin has restricted key creation to certain roles for teams or individuals
    """

    if user_api_key_dict.is_team_service_account and data.team_id != user_api_key_dict.team_id:
        raise HTTPException(
            status_code=403,
            detail=f"Service account keys can only create keys for their own team. team_id={user_api_key_dict.team_id}",
        )

    ## check if key is for team or individual
    is_team_key: Final = _is_team_key(data=data)
    _is_admin: Final = (
        user_api_key_dict.user_role is not None and user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value
    )
    if data.spend and not _is_admin:
        raise HTTPException(
            status_code=403,
            detail={"error": "Only proxy admins can set spend when creating a key."},
        )
    if is_team_key:
        if team_table is None and litellm.key_generation_settings is not None:
            raise HTTPException(
                status_code=400,
                detail=f"Unable to find team object in database. Team ID: {data.team_id}",
            )
        elif team_table is None:
            if _is_admin:
                return True  # admins can assign team_id without team table
            # Non-admin callers must have a valid team (LIT-1884)
            raise HTTPException(
                status_code=400,
                detail=f"Unable to find team object in database. Team ID: {data.team_id}",
            )
        return _team_key_generation_check(
            team_table=team_table,
            user_api_key_dict=user_api_key_dict,
            data=data,
            route=route,
        )
    else:
        return _personal_key_generation_check(user_api_key_dict=user_api_key_dict, data=data)


def _caller_may_generate_key(
    team_table: LiteLLM_TeamTableCachedObj | None,
    user_api_key_dict: UserAPIKeyAuth,
) -> bool:
    """Non-raising mirror of the role and member-permission gates in `key_generation_check`."""
    settings: Final = litellm.key_generation_settings or StandardKeyGenerationConfig()
    if team_table is None:
        personal: Final = settings.get("personal_key_generation")
        return (
            personal is None
            or "allowed_user_roles" not in personal
            or user_api_key_dict.user_role in personal["allowed_user_roles"]
        )
    team_settings: Final = settings.get(
        "team_key_generation", TeamUIKeyGenerationConfig(allowed_team_member_roles=["admin", "user"])
    )
    caller_team_role: Final = _get_caller_team_role(team_table=team_table, user_api_key_dict=user_api_key_dict)
    if caller_team_role is None or (
        "allowed_team_member_roles" in team_settings
        and caller_team_role not in team_settings["allowed_team_member_roles"]
    ):
        return False
    return caller_team_role == "admin" or TeamMemberPermissionChecks.is_route_granted_to_team_members(
        team_table=team_table, route=KeyManagementRoutes.KEY_GENERATE.value
    )


def raise_on_invalid_key_logging_config(metadata: Mapping[str, object] | None) -> None:
    """Key-level logging writes go through key metadata, not /team/callback.

    Without this the same New Relic config the team endpoint rejects would be
    accepted here and then silently ignored or misrouted at request time.
    """
    error: Final = logging_metadata_config_error(metadata)
    if error is not None:
        raise HTTPException(status_code=400, detail={"error": error})


def raise_on_invalid_key_expiry_alert_days(metadata: Mapping[str, object] | None) -> None:
    """metadata.key_expiry_alert_days must be a day count the expiry alert job can act on."""
    error: Final = key_expiry_alert_metadata_error(metadata)
    if error is not None:
        raise HTTPException(status_code=400, detail={"error": error})


def raise_on_invalid_key_metadata(metadata: Mapping[str, object] | None) -> None:
    """Every key metadata check that rejects a write: logging config and expiry alert days."""
    raise_on_invalid_key_logging_config(metadata)
    raise_on_invalid_key_expiry_alert_days(metadata)
    error: Final = lens_logging_metadata_error(metadata)
    if error is not None:
        raise HTTPException(status_code=400, detail={"error": error})
    validate_required_customer_headers_metadata(metadata)


def raise_on_logging_credential_change(
    requested_metadata: object, existing_key_row: LiteLLM_VerificationToken | None, user_api_key_dict: UserAPIKeyAuth
) -> None:
    stored_metadata: Final = (
        None
        if existing_key_row is None
        else _StoredKeyMetadata.model_validate(existing_key_row, from_attributes=True).metadata
    )
    rejection: Final = credential_reference_rejection(
        decrypted_callback_metadata(requested_metadata),
        decrypted_logging_entries(stored_metadata),
        is_proxy_admin=user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN,
    )
    if rejection is not None:
        raise HTTPException(status_code=rejection.status_code, detail={"error": rejection.message})


def raise_on_key_config_model_list_change(
    requested_config: object, existing_config: object, user_api_key_dict: UserAPIKeyAuth
) -> None:
    denial: Final = key_config_model_list_denial(requested_config, existing_config, user_api_key_dict)
    if denial is not None:
        raise HTTPException(status_code=403, detail={"error": denial})


def raise_on_lens_switch_change(
    requested_metadata: object, existing_key_row: LiteLLM_VerificationToken | None, user_api_key_dict: UserAPIKeyAuth
) -> None:
    """On a gateway that manages Lens collection, only a gateway administrator changes a key's Lens switch."""
    if user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN:
        return
    stored_metadata: Final = (
        None
        if existing_key_row is None
        else _StoredKeyMetadata.model_validate(existing_key_row, from_attributes=True).metadata
    )
    if lens_switch_changed(as_str_mapping(requested_metadata), as_str_mapping(stored_metadata)):
        raise HTTPException(
            status_code=403, detail={"error": "Only a gateway administrator can change Lens collection for a key."}
        )


def common_key_access_checks(
    user_api_key_dict: UserAPIKeyAuth,
    data: GenerateKeyRequest | UpdateKeyRequest,
    llm_router: Router | None,
    premium_user: bool,
    user_id: str | None = None,
) -> Literal[True]:
    """
    Check if user is allowed to make a key request, for this key
    """
    try:
        _is_allowed_to_make_key_request(
            user_api_key_dict=user_api_key_dict,
            user_id=user_id or data.user_id,
            team_id=data.team_id,
        )
    except AssertionError as e:
        raise HTTPException(
            status_code=403,
            detail=str(e),
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e),
        )

    _check_model_access_group(
        models=data.models,
        llm_router=llm_router,
        premium_user=premium_user,
    )
    return True


router: Final = APIRouter()


_KEY_TYPE_PRESET_ROUTES: Final = MappingProxyType(
    {
        LiteLLMKeyType.LLM_API: ("llm_api_routes",),
        LiteLLMKeyType.MANAGEMENT: ("management_routes",),
        LiteLLMKeyType.READ_ONLY: ("info_routes",),
    }
)


_KeyJsonT = TypeVar("_KeyJsonT", bound=dict[str, object])


def handle_key_type(data: GenerateKeyRequest, data_json: _KeyJsonT) -> _KeyJsonT:
    """
    Handle the key type.
    """
    key_type: Final = data.key_type
    if key_type is None:
        data_json.pop("key_type", None)
        return data_json
    data_json["key_type"] = key_type.value
    preset_routes: Final = _KEY_TYPE_PRESET_ROUTES.get(key_type)
    if preset_routes is not None:
        data_json["allowed_routes"] = list(preset_routes)
    return data_json


def _creates_team_service_account(request: GenerateKeyRequest) -> bool:
    return (
        request.user_id is None
        and request.team_id is not None
        and request.metadata is not None
        and request.metadata.get("service_account_id") is not None
    )


def _configured_default_allowed_routes() -> tuple[str, ...] | None:
    default_routes: Final[object] = (litellm.default_key_generate_params or {}).get("allowed_routes")
    if not isinstance(default_routes, list) or not default_routes:
        return None
    routes: Final[tuple[object, ...]] = tuple(default_routes)
    string_routes: Final = tuple(route for route in routes if isinstance(route, str))
    return string_routes if len(string_routes) == len(routes) else None


_TEAM_SERVICE_ACCOUNT_DEFAULT_EXTRA_ROUTES: Final = frozenset(
    {
        "/key/spend/report",
        "/key/info",
        "/key/health",
        "/model/info",
        "/v1/model/info",
        "/v2/model/info",
        "/model_group/info",
    }
)


def _default_allowed_routes_for(request: GenerateKeyRequest, key_routes: object) -> tuple[str, ...] | None:
    configured_routes: Final = _configured_default_allowed_routes()
    if configured_routes is None:
        return None
    if "key_type" not in request.model_fields_set or request.key_type is None:
        return None if key_routes or _creates_team_service_account(request) else configured_routes
    match request.key_type:
        case LiteLLMKeyType.LLM_API:
            llm_api_routes: Final = _KEY_TYPE_PRESET_ROUTES[LiteLLMKeyType.LLM_API]
            if not all(route in configured_routes for route in llm_api_routes):
                return None
            if _creates_team_service_account(request):
                return tuple(
                    route
                    for route in configured_routes
                    if route in llm_api_routes or route in _TEAM_SERVICE_ACCOUNT_DEFAULT_EXTRA_ROUTES
                )
            return configured_routes
        case _:
            return None


_NON_ADMIN_SAFE_ALLOWED_ROUTES_PRESETS: Final = frozenset({"llm_api_routes", "info_routes"})


def _validate_caller_can_change_key_ownership(
    data: BaseModel | None,
    existing_key_row: LiteLLM_VerificationToken,
    user_api_key_dict: UserAPIKeyAuth,
) -> None:
    """
    Non-admin callers must not rebind a key's ``user_id`` to a different
    user. The ``user_id`` on a verification token is what
    ``return_user_api_key_auth_obj`` resolves against ``litellm_usertable``
    to derive the request's role; a non-admin rebinding their own key's
    ``user_id`` to a ``PROXY_ADMIN`` row promotes themselves.

    ``/key/update`` already enforces this inline; ``/key/regenerate`` did
    not. Sharing the check keeps both endpoints — and any future
    regenerate-style endpoint — consistent.
    """
    if user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value:
        return
    if data is None:
        return
    # Distinguish "user_id omitted" from "user_id explicitly set to None".
    # Both leave ``getattr(data, 'user_id', None)`` at None, but only the
    # explicit-null variant survives ``model_dump(exclude_unset=True)`` in
    # ``prepare_key_update_data`` and writes NULL to the token row —
    # detaching the key from its user and bypassing the user-row
    # role check on subsequent requests.
    fields_set: Final = getattr(data, "model_fields_set", None) or set()
    if "user_id" not in fields_set:
        return
    incoming_user_id: Final = getattr(data, "user_id", None)
    if incoming_user_id is None or incoming_user_id == "":
        raise HTTPException(
            status_code=403,
            detail="Non-admin users cannot remove the user_id from a key.",
        )
    existing_user_id: Final = getattr(existing_key_row, "user_id", None)
    if incoming_user_id != existing_user_id:
        raise HTTPException(
            status_code=403,
            detail=(
                f"Non-admin caller is not allowed to rebind the key from "
                f"user={existing_user_id} to user={incoming_user_id}"
            ),
        )


def resolve_key_allowed_ips(
    allowed_ips: list[str] | None,  # mutable-ok: validated JSON list passed through to Prisma
    user_api_key_dict: UserAPIKeyAuth | None,
) -> list[str] | None:  # mutable-ok: validated JSON list passed through to Prisma
    if user_api_key_dict is None or user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN:
        return allowed_ips
    caller_ips: Final = user_api_key_dict.allowed_ips
    if allowed_ips is None:
        return caller_ips
    if not caller_ips:
        raise HTTPException(status_code=403, detail="Only proxy admins can change a key's allowed_ips")
    caller_networks: Final = tuple(parse_key_ip_network(entry) for entry in caller_ips)
    requested_networks: Final = tuple(parse_key_ip_network(entry) for entry in allowed_ips)
    if not requested_networks or any(
        not any(network.version == parent.version and network.subnet_of(parent) for parent in caller_networks)
        for network in requested_networks
    ):
        raise HTTPException(status_code=403, detail="A key's allowed_ips cannot exceed the caller's allowed_ips")
    return allowed_ips


def _check_allowed_routes_caller_permission(
    allowed_routes: Sequence[object] | None,
    user_api_key_dict: UserAPIKeyAuth,
    *,
    allowed_routes_was_provided: bool = False,
    allow_safe_presets: bool = False,
) -> None:
    """
    Require PROXY_ADMIN when `allowed_routes` is present in the request body,
    unless the caller went through the `key_type` preset flow.

    Raw-body call sites pass
    `allowed_routes_was_provided="allowed_routes" in data.model_fields_set` so a
    caller that omits the field (model default flows through) is distinct from
    one that sends any explicit value.

    Post-`handle_key_type` call sites pass `allow_safe_presets=True` with the
    values derived by `handle_key_type`; those values are not from the request
    body, so `allowed_routes_was_provided` stays False and the safe-preset
    carve-out below accepts any list of tokens in
    `_NON_ADMIN_SAFE_ALLOWED_ROUTES_PRESETS`.
    """
    if not allowed_routes_was_provided and not allowed_routes:
        return
    if user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value:
        return
    if (
        allow_safe_presets
        and allowed_routes
        and all(r in _NON_ADMIN_SAFE_ALLOWED_ROUTES_PRESETS for r in allowed_routes)
    ):
        return
    raise HTTPException(
        status_code=403,
        detail={
            "error": (
                "Only proxy admins can set `allowed_routes` on a key. "
                "Use `key_type` to pick a preset route bucket instead."
            )
        },
    )


_READ_ONLY_ALLOWED_ROUTES_PRESET: Final = frozenset(("info_routes",))


def _is_safe_preset_route_transition(
    incoming_allowed_routes: Sequence[object] | None,
    existing_allowed_routes: Sequence[object] | None,
) -> bool:
    """
    True when every route on BOTH sides is a safe `key_type` preset bucket
    (empty = full access, which non-admins already get from a default
    `/key/generate`), with one carve-out: a read-only (`info_routes`) key
    stays read-only, so widening it needs an admin. Requiring the existing
    side to be a safe preset keeps an owner from clearing an admin-set
    custom route restriction (LIT-4139).
    """
    incoming: Final = frozenset(incoming_allowed_routes or ())
    existing: Final = frozenset(existing_allowed_routes or ())
    if not (incoming | existing) <= _NON_ADMIN_SAFE_ALLOWED_ROUTES_PRESETS:
        return False
    return existing != _READ_ONLY_ALLOWED_ROUTES_PRESET or incoming == existing


def _resends_stored_routes(
    data: UpdateKeyRequest | RegenerateKeyRequest,
    existing_key_row: LiteLLM_VerificationToken,
) -> bool:
    return (
        "allowed_routes" in data.model_fields_set
        and data.allowed_routes is not None
        and list(data.allowed_routes) == list(existing_key_row.allowed_routes or ())
    )


def _enforce_allowed_routes_update_permission(
    data: UpdateKeyRequest,
    existing_key_row: LiteLLM_VerificationToken,
    user_api_key_dict: UserAPIKeyAuth,
) -> None:
    if _resends_stored_routes(data, existing_key_row):
        return
    if _is_safe_preset_route_transition(
        incoming_allowed_routes=data.allowed_routes,
        existing_allowed_routes=existing_key_row.allowed_routes,
    ):
        return
    _check_allowed_routes_caller_permission(
        allowed_routes=data.allowed_routes,
        user_api_key_dict=user_api_key_dict,
        allowed_routes_was_provided="allowed_routes" in data.model_fields_set,
    )


def check_permissions_caller_permission(
    data: GenerateRequestBase,
    user_api_key_dict: UserAPIKeyAuth,
) -> None:
    """
    Require PROXY_ADMIN when `permissions` is present in the request body.

    Presence is detected via `data.model_fields_set` so a caller that
    omits the field (default flows through) is distinct from one that
    sends any explicit value.
    """
    permissions_in_request: Final = "permissions" in data.model_fields_set
    if not permissions_in_request and not data.permissions:
        return
    if user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value:
        return
    raise HTTPException(
        status_code=403,
        detail={"error": "Only proxy admins can set `permissions`."},
    )


_check_permissions_caller_permission: Final = check_permissions_caller_permission


def _is_same_json(sent: object, stored: object) -> bool:
    # `==` alone treats 1 as True, and only an identical JSON encoding keeps the value's type
    return sent == stored and json.dumps(sent, sort_keys=True) == json.dumps(stored, sort_keys=True)


def _resends_stored_permissions(
    data: UpdateKeyRequest | RegenerateKeyRequest,
    existing_key_row: LiteLLM_VerificationToken,
) -> bool:
    return (
        "permissions" in data.model_fields_set
        and data.permissions is not None
        and _is_same_json(
            data.permissions,  # pyright: ignore[reportUnknownMemberType]  # request models declare `permissions` as bare dict
            existing_key_row.permissions or {},  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # the key row declares `permissions` as bare Dict
        )
    )


def _check_budget_limits_delegation_ceiling(
    budget_limits: Sequence[BudgetLimitEntry] | None,
    delegation_ceiling: float | None,
    user_api_key_dict: UserAPIKeyAuth,
    is_ui_session_team_key: bool,
    team_table: LiteLLM_TeamTableCachedObj | None,
) -> None:
    """
    Enforce two invariants on `budget_limits`:

    - A CLI session token caller may not set `budget_limits` on a personal
      key (one with no `team_id`); mirrors the scalar `max_budget` guard in
      `_common_key_generation_helper`.
    - Non-admin callers may not set a window above their delegation ceiling.
    """
    if not budget_limits:
        return
    if user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value:
        return
    if is_ui_session_team_key:
        return
    if user_api_key_dict.is_session_token and team_table is None:
        raise HTTPException(
            status_code=400,
            detail={
                "error": ("budget_limits cannot be set without specifying team_id when using a CLI session token.")
            },
        )
    if delegation_ceiling is None:
        return
    over_ceiling: Final = next((w for w in budget_limits if w.max_budget > delegation_ceiling), None)
    if over_ceiling is not None:
        raise HTTPException(
            status_code=400,
            detail={
                "error": (
                    f"budget_limits entry max_budget ({over_ceiling.max_budget}) "
                    f"cannot exceed the caller's own max_budget ({delegation_ceiling})."
                )
            },
        )


def _enforce_budget_delegation_ceiling(
    requested_max_budget: float | None,
    requested_team_id: str | None,
    budget_limits: Sequence[BudgetLimitEntry] | None,
    team_table: LiteLLM_TeamTableCachedObj | None,
    user_api_key_dict: UserAPIKeyAuth,
) -> None:
    # Delegated-authority ceiling (GHSA-q775-qw9r-2r4g): a non-admin caller
    # cannot grant a key a higher budget than their own authority.
    # UI session personal keys are capped by user_max_budget when it is available.
    is_ui_session_token: Final = user_api_key_dict.team_id == UI_SESSION_TOKEN_TEAM_ID
    is_ui_session_team_key: Final = is_ui_session_token and requested_team_id is not None
    if (
        user_api_key_dict.is_session_token
        and user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN.value
        and not is_ui_session_team_key
        and requested_max_budget is not None
        and team_table is None
    ):
        raise HTTPException(
            status_code=400,
            detail={
                "error": (
                    f"max_budget ({requested_max_budget}) cannot be set without "
                    "specifying team_id when using a CLI session token."
                )
            },
        )
    delegation_ceiling: Final = (
        user_api_key_dict.user_max_budget
        if is_ui_session_token and user_api_key_dict.user_max_budget is not None
        else user_api_key_dict.max_budget
        if user_api_key_dict.max_budget is not None
        else (team_table.max_budget if user_api_key_dict.is_session_token and team_table is not None else None)
    )
    if (
        user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN.value
        and not is_ui_session_team_key
        and requested_max_budget is not None
        and delegation_ceiling is not None
        and requested_max_budget > delegation_ceiling
    ):
        raise HTTPException(
            status_code=400,
            detail={
                "error": (
                    f"max_budget ({requested_max_budget}) cannot exceed the caller's "
                    f"own max_budget ({delegation_ceiling})."
                )
            },
        )

    _check_budget_limits_delegation_ceiling(
        budget_limits=budget_limits,
        delegation_ceiling=delegation_ceiling,
        user_api_key_dict=user_api_key_dict,
        is_ui_session_team_key=is_ui_session_team_key,
        team_table=team_table,
    )


async def validate_team_id_used_in_service_account_request(
    team_id: str | None,
    prisma_client: PrismaClient | None,
):
    """
    Validate team_id is used in the request body for generating a service account key
    """
    if team_id is None:
        raise HTTPException(
            status_code=400,
            detail="team_id is required for service account keys. Please specify `team_id` in the request body.",
        )

    if prisma_client is None:
        raise HTTPException(
            status_code=400,
            detail="prisma_client is required for service account keys. Please specify `prisma_client` in the request body.",
        )

    # check if team_id exists in the database
    team: Final = await _prisma_table(TeamRepository(prisma_client)).find_unique(
        where={"team_id": team_id},
    )
    if team is None:
        raise HTTPException(
            status_code=400,
            detail="team_id does not exist in the database. Please specify a valid `team_id` in the request body.",
        )
    return True


def _enforce_upperbound_key_params(
    data: GenerateKeyRequest | UpdateKeyRequest,
    fill_defaults: bool = True,
    existing_key_row: LiteLLM_VerificationToken | None = None,
) -> None:
    """
    Enforce upperbound limits on key parameters.

    For key generation (fill_defaults=True): fills None values with upperbound defaults.
    For key update (fill_defaults=False): only validates explicitly provided values.
    """
    # Always reject NaN / Inf regardless of whether an upperbound config is set
    # (GHSA-2rv4-xv66-fpjg): float('nan') passes every `< 0` check because
    # nan < 0 is False, and spend >= nan is always False, permanently disabling
    # budget enforcement for any key that carries it.
    budget_numeric_fields: Final = (
        ("max_budget", data.max_budget),
        ("max_parallel_requests", data.max_parallel_requests),
        ("tpm_limit", data.tpm_limit),
        ("rpm_limit", data.rpm_limit),
        ("tpd_limit", data.tpd_limit),
        ("soft_budget", data.soft_budget),
    )
    for field_name, field_value in budget_numeric_fields:
        if field_value is not None:
            if not math.isfinite(field_value):
                raise HTTPException(
                    status_code=400,
                    detail={"error": f"{field_name} must be a finite number. Received: {field_value}"},
                )

    upperbound: Final = litellm.upperbound_key_generate_params
    if upperbound is None:
        return

    if existing_key_row is not None:
        _reject_removing_capped_limit(data, upperbound, existing_key_row)
    _enforce_duration_upperbound(data, "duration", data.duration, upperbound.duration, fill_defaults=fill_defaults)
    _enforce_numeric_upperbound(data, "max_budget", data.max_budget, upperbound.max_budget, fill_defaults=fill_defaults)
    _enforce_numeric_upperbound(
        data,
        "max_parallel_requests",
        data.max_parallel_requests,
        upperbound.max_parallel_requests,
        fill_defaults=fill_defaults,
    )
    _enforce_numeric_upperbound(data, "tpm_limit", data.tpm_limit, upperbound.tpm_limit, fill_defaults=fill_defaults)
    _enforce_numeric_upperbound(data, "rpm_limit", data.rpm_limit, upperbound.rpm_limit, fill_defaults=fill_defaults)
    _enforce_duration_upperbound(
        data, "budget_duration", data.budget_duration, upperbound.budget_duration, fill_defaults=fill_defaults
    )


def _reject_removing_capped_limit(
    data: GenerateKeyRequest | UpdateKeyRequest,
    upperbound: LiteLLM_UpperboundKeyGenerateParams,
    existing_key_row: LiteLLM_VerificationToken,
) -> None:
    capped_fields: Final = (
        ("duration", data.duration, upperbound.duration, existing_key_row.expires),
        ("max_budget", data.max_budget, upperbound.max_budget, existing_key_row.max_budget),
        (
            "max_parallel_requests",
            data.max_parallel_requests,
            upperbound.max_parallel_requests,
            existing_key_row.max_parallel_requests,
        ),
        ("tpm_limit", data.tpm_limit, upperbound.tpm_limit, existing_key_row.tpm_limit),
        ("rpm_limit", data.rpm_limit, upperbound.rpm_limit, existing_key_row.rpm_limit),
        ("budget_duration", data.budget_duration, upperbound.budget_duration, existing_key_row.budget_duration),
    )
    removed: Final = next(
        (
            (key, cap)
            for key, value, cap, stored in capped_fields
            if value is None and cap is not None and stored is not None and key in data.model_fields_set
        ),
        None,
    )
    if removed is None:
        return
    raise HTTPException(
        status_code=400,
        detail={"error": f"{removed[0]} cannot be removed, max limit set in config - max_value={removed[1]}"},
    )


def _over_upperbound_error(key: str, value: object, upperbound_value: object) -> HTTPException:
    return HTTPException(
        status_code=400,
        detail={"error": f"{key} is over max limit set in config - user_value={value}; max_value={upperbound_value}"},
    )


def _enforce_numeric_upperbound(
    data: GenerateKeyRequest | UpdateKeyRequest,
    key: str,
    value: float | None,
    upperbound_value: float | None,
    *,
    fill_defaults: bool,
) -> None:
    if upperbound_value is None:
        return
    if value is None:
        if fill_defaults:
            setattr(data, key, upperbound_value)
        return
    if value > upperbound_value:
        raise _over_upperbound_error(key, value, upperbound_value)


def _enforce_duration_upperbound(
    data: GenerateKeyRequest | UpdateKeyRequest,
    key: str,
    value: str | None,
    upperbound_value: str | None,
    *,
    fill_defaults: bool,
) -> None:
    if upperbound_value is None:
        return
    if value is None:
        if fill_defaults:
            setattr(data, key, upperbound_value)
        return
    upperbound_duration: Final = duration_in_seconds(duration=upperbound_value)
    user_duration: Final = float("inf") if value == "-1" else duration_in_seconds(duration=value)
    if user_duration > upperbound_duration:
        raise _over_upperbound_error(key, value, upperbound_value)


def _enterprise_member_key_request(
    data: GenerateKeyRequest, team_table: LiteLLM_TeamTableCachedObj | None, requested_duration: str | None
) -> tuple[GenerateKeyRequest, datetime | None]:
    try:
        from litellm_enterprise.proxy.management_endpoints.key_management_endpoints import (
            apply_enterprise_key_management_params,
        )

        enterprise_data: Final[object] = apply_enterprise_key_management_params(data, team_table)
        configured: Final = GenerateKeyRequest.model_validate(enterprise_data)
    except Exception as e:
        verbose_proxy_logger.debug(
            "litellm.proxy.proxy_server.generate_key_fn(): Enterprise key management params not applied - %s", e
        )
        return data, None
    if requested_duration is None or configured.duration is None or requested_duration == configured.duration:
        return configured, None
    start: Final = datetime.now(timezone.utc)
    try:
        requested_expiry: Final = _key_expiry_at(requested_duration, start)
        configured_expiry: Final = _key_expiry_at(configured.duration, start)
    except (ValueError, OverflowError):
        return configured, None
    if requested_expiry < configured_expiry:
        return configured.model_copy(update={"duration": requested_duration}), requested_expiry
    return configured, configured_expiry


def _team_admin_requests_member_key(
    data: GenerateKeyRequest,
    team_table: LiteLLM_TeamTableCachedObj | None,
    user_api_key_dict: UserAPIKeyAuth,
) -> bool:
    """Whether the caller is a team admin asking for a team key owned by another member of that team."""
    return not (
        user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value
        or team_table is None
        or data.user_id is None
        or data.user_id == user_api_key_dict.user_id
        or _get_user_in_team(team_table=team_table, user_id=data.user_id) is None
        or not is_team_admin(user_api_key_dict=user_api_key_dict, team_obj=team_table)
    )


def _member_key_request(data: GenerateKeyRequest, acting_as_team_admin: bool) -> GenerateKeyRequest:
    if not acting_as_team_admin:
        return data
    return data.model_copy(update={"key_type": TEAM_ADMIN_MEMBER_KEY_TYPE})


async def _stored_user_role(prisma_client: PrismaClient | None, user_id: str | None) -> str | None:
    if prisma_client is None or user_id is None:
        return None
    user_row: Final = await _prisma_table(UserRepository(prisma_client, use_writer=True)).find_unique(
        where={"user_id": user_id}
    )
    return user_row.user_role if user_row is not None else None


def validated_customer_key_metadata(
    metadata: object,
    existing_metadata: object,
    actor: UserAPIKeyAuth | None,
) -> Mapping[str, object] | None:
    binding: Final = normalize_customer_key_metadata(
        customer_usage_fields(metadata) if metadata is not None else None,
        customer_usage_fields(existing_metadata) if existing_metadata is not None else None,
        administrator=actor is not None and actor.user_role == LitellmUserRoles.PROXY_ADMIN.value,
    )
    if isinstance(binding, CustomerUsageFailure):
        raise HTTPException(status_code=customer_usage_http_status(binding.error), detail=binding.error.value)
    return binding


def customer_key_actor(value: object) -> UserAPIKeyAuth | None:
    return value if isinstance(value, UserAPIKeyAuth) else None


async def _new_key_budget(
    data: GenerateKeyRequest, prisma_client: PrismaClient | None, actor: str, *, defer: bool
) -> tuple[str | None, Mapping[str, object] | None]:
    """Return the key's budget ID and any row the key writer must insert in its transaction."""
    if prisma_client is None or data.soft_budget is None:
        return data.budget_id, None
    budget: Final = LiteLLM_BudgetTable(soft_budget=data.soft_budget, model_max_budget=data.model_max_budget or {})
    row: Final = {
        **prisma_client.jsonify_object(budget.json(exclude_none=True)),
        "created_by": actor,
        "updated_by": actor,
    }
    if defer:
        budget_id: Final = str(uuid.uuid4())
        return budget_id, {**row, "budget_id": budget_id}
    created: Final = await BudgetRepository(prisma_client).table.create(data=row)
    return created.budget_id, None


async def _common_key_generation_helper(
    data: GenerateKeyRequest,
    user_api_key_dict: UserAPIKeyAuth,
    litellm_changed_by: str | None,
    team_table: LiteLLM_TeamTableCachedObj | None,
    key_writer: KeyWriter | None = None,
    grants: Mapping[str, str] | None = None,
) -> GenerateKeyResponse:
    from litellm.proxy import proxy_server
    from litellm.proxy.proxy_server import (
        litellm_proxy_admin_name,
        llm_router,
        premium_user,
        prisma_client,
    )

    validated_customer_key_metadata(data.metadata, None, user_api_key_dict)

    acting_as_team_admin: Final = _team_admin_requests_member_key(
        data=data,
        team_table=team_table,
        user_api_key_dict=user_api_key_dict,
    )
    if acting_as_team_admin:
        general_settings: Final = _general_settings()
        team_admin_member_key_creation_or_raise(
            team_admin_member_key_creation_verdict(
                general_settings,
                key_type=data.key_type,
                owner_role=(
                    await _stored_user_role(prisma_client, data.user_id)
                    if team_admin_may_create_member_keys(general_settings)
                    else None
                ),
            )
        )
    common_key_access_checks(
        user_api_key_dict=user_api_key_dict,
        data=data,
        user_id=user_api_key_dict.user_id if acting_as_team_admin else None,
        llm_router=llm_router,
        premium_user=premium_user,
    )

    validate_budget_duration(data.budget_duration)
    if prisma_client is not None:
        await validate_scalar_budget_attachment(prisma_client, data.budget_id)
    requested_metadata: Final = attribute_or_none(data, "metadata")
    if semantic_cache_metadata_changed(requested_metadata, None):
        _enforce_key_semantic_cache_admin(user_api_key_dict, team_table)
        validate_semantic_cache_metadata(requested_metadata)
    raise_on_invalid_key_metadata(data.metadata)
    raise_on_logging_credential_change(data.metadata, None, user_api_key_dict)
    raise_on_lens_switch_change(data.metadata, None, user_api_key_dict)

    allowed_ips: Final = GenerateKeyRequest.validate_allowed_ips(data.allowed_ips)
    effective_allowed_ips: Final = resolve_key_allowed_ips(allowed_ips, user_api_key_dict)

    enforce_budget_throttle_is_admin_only(data=data, stored_throttle=None, user_api_key_dict=user_api_key_dict)

    await _validate_end_user_budget_id_change(
        requested_budget_id=_requested_end_user_budget_id(data),
        existing_budget_id=None,
        user_api_key_dict=user_api_key_dict,
        prisma_client=prisma_client,
    )

    enforce_output_token_estimates_are_admin_only(
        data=data,
        existing_metadata=None,
        user_api_key_dict=user_api_key_dict,
        entity="key",
    )
    enforce_batch_limits_are_admin_only(
        data=data,
        existing_metadata=None,
        user_api_key_dict=user_api_key_dict,
        entity="key",
    )
    raise_on_key_config_model_list_change(data.config, None, user_api_key_dict)
    enforce_vector_store_index_grants_are_admin_only(
        data=data,
        top_level_grants=data.allowed_vector_store_indexes,
        existing_metadata=None,
        user_api_key_dict=user_api_key_dict,
        entity="key",
    )

    if data.metadata is not None and data.metadata.get("service_account_id") is not None and data.team_id is None:
        await validate_team_id_used_in_service_account_request(
            team_id=data.team_id,
            prisma_client=prisma_client,
        )

    # Capture caller-supplied max_budget and team_id before any defaults or
    # upperbound params can fill them, so the ceiling check and its team-key
    # exemption key off what the caller explicitly requested, not a value that
    # default_key_generate_params injected.
    requested_member_duration: Final = data.duration if team_table is not None and data.user_id is not None else None
    _requested_max_budget: Final = data.max_budget
    _requested_team_id: Final = data.team_id
    _requested_metadata: Final = data.metadata  # pyright: ignore[reportUnknownMemberType]  # request models declare `metadata` as bare dict

    # check if user set default key/generate params on config.yaml
    if litellm.default_key_generate_params is not None:
        for elem in _model_items(data):
            key, value = elem
            if (
                value is None
                and (key != "budget_duration" or key not in data.model_fields_set)
                and (
                    key not in {"user_id", "team_id"}
                    or key not in data.model_fields_set
                    or user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN
                )
                and key
                in [
                    "max_budget",
                    "user_id",
                    "team_id",
                    "max_parallel_requests",
                    "tpm_limit",
                    "rpm_limit",
                    "budget_duration",
                    "duration",
                ]
            ):
                default_value = litellm.default_key_generate_params.get(key)
                if default_value is not None:
                    setattr(data, key, default_value)
            elif key == "models" and value == []:
                setattr(data, key, litellm.default_key_generate_params.get(key, []))
            elif key == "metadata" and value == {}:
                setattr(data, key, litellm.default_key_generate_params.get(key, {}))

    # check if user set upperbound key/generate params on config.yaml
    _enforce_upperbound_key_params(data, fill_defaults=True)

    _enforce_budget_delegation_ceiling(
        requested_max_budget=_requested_max_budget,
        requested_team_id=_requested_team_id,
        budget_limits=data.budget_limits,
        team_table=team_table,
        user_api_key_dict=user_api_key_dict,
    )
    check_permissions_caller_permission(
        data=data,
        user_api_key_dict=user_api_key_dict,
    )
    check_disable_global_guardrails_caller_permission(
        data.disable_global_guardrails,
        _requested_metadata,
        user_api_key_dict,
    )
    await validate_guardrail_names(data.guardrails, _requested_metadata, None, prisma_client, license_first=True)

    data, member_expiry = _enterprise_member_key_request(data, team_table, requested_member_duration)

    await _enforce_custom_key_policy(
        hook=_custom_key_policy_hook(proxy_server),
        build_policy_request=lambda: CustomKeyPolicyRequest(
            operation="generate",
            existing_key=None,
            effective_key=_effective_key_for_generate(
                data=_member_key_request(data, acting_as_team_admin),
                now=datetime.now(timezone.utc),
                member_expiry=member_expiry,
                allowed_ips=effective_allowed_ips,
            ),
            request=data,
        ),
    )

    key_defaults: Final = as_str_mapping(attribute_or_none(litellm, "default_key_generate_params"))
    _default_object_permission: Final = key_defaults.get("object_permission") if key_defaults else None
    if data.object_permission is None or not data.object_permission.sends_auth_profile_grants:
        refuse_default_grants("default_key_generate_params", _default_object_permission)

    budget_id, deferred_budget = await _new_key_budget(
        data, prisma_client, user_api_key_dict.user_id or litellm_proxy_admin_name, defer=grants is not None
    )
    created_budget_id: Final = (
        budget_id if prisma_client is not None and data.soft_budget is not None and grants is None else None
    )

    # ADD METADATA FIELDS
    # Set Management Endpoint Metadata Fields
    for field in LiteLLM_ManagementEndpoint_MetadataFields_Premium:
        if getattr(data, field, None) is not None:
            set_object_metadata_field(
                object_data=data,
                field_name=field,
                value=attribute_or_none(data, field),
            )
            delattr(data, field)

    for field in LiteLLM_ManagementEndpoint_MetadataFields:
        if getattr(data, field, None) is not None:
            set_object_metadata_field(
                object_data=data,
                field_name=field,
                value=attribute_or_none(data, field),
            )
            delattr(data, field)

    data_json = data.model_dump(exclude={"allowed_ips"}, exclude_unset=True, exclude_none=True)
    if member_expiry is not None:
        data_json["duration"] = member_expiry

    member_request: Final = _member_key_request(data, acting_as_team_admin)
    data_json = handle_key_type(member_request, data_json)

    # Re-check allowed_routes after handle_key_type, since key_type can derive
    # an elevated bucket (e.g. ["management_routes"]) that wasn't present in
    # the original request body. The safe presets produced by handle_key_type
    # for non-elevated buckets are accepted here; the raw-body pre-checks at
    # the entry of each handler keep their default strictness.
    _check_allowed_routes_caller_permission(
        allowed_routes=data_json.get("allowed_routes"),
        user_api_key_dict=user_api_key_dict,
        allow_safe_presets=True,
    )
    default_allowed_routes: Final = _default_allowed_routes_for(member_request, data_json.get("allowed_routes"))
    if default_allowed_routes is not None:
        data_json["allowed_routes"] = list(default_allowed_routes)

    # if we get max_budget passed to /key/generate, then use it as key_max_budget. Since generate_key_helper_fn is used to make new users
    if "max_budget" in data_json:
        data_json["key_max_budget"] = data_json.pop("max_budget", None)
    if budget_id is not None:
        data_json["budget_id"] = budget_id

    # Only set budget_duration on key when explicitly provided. Keys with budget_id
    # but no explicit budget_duration follow their linked budget tier's schedule;
    # reset_budget_for_litellm_budget_table() resets them when the tier resets.
    # This avoids duplicating budget_duration on keys so tier updates apply automatically.
    if "budget_duration" in data_json:
        data_json["key_budget_duration"] = data_json.pop("budget_duration", None)

    if user_api_key_dict.user_id is not None:
        data_json["created_by"] = user_api_key_dict.user_id
        data_json["updated_by"] = user_api_key_dict.user_id

    # Set tags on the new key
    if "tags" in data_json:
        from litellm.proxy.proxy_server import premium_user

        if premium_user is not True and data_json["tags"] is not None:
            raise ValueError(f"Only premium users can add tags to keys. {CommonProxyErrors.not_premium_user.value}")

        _metadata: Final = data_json.get("metadata")
        if not _metadata:
            data_json["metadata"] = {"tags": data_json["tags"]}
        else:
            data_json["metadata"]["tags"] = data_json["tags"]

        data_json.pop("tags")

    # Validate MCP servers in object_permission are within team scope
    _is_proxy_admin_caller: Final = user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value
    normalized_object_permission: Final = await validate_key_mcp_servers_against_team(
        object_permission=data_json.get("object_permission"),
        team_obj=team_table,
        prisma_client=prisma_client,
        is_proxy_admin=_is_proxy_admin_caller,
    )
    if normalized_object_permission is not None:
        data_json["object_permission"] = normalized_object_permission
    await validate_key_search_tools_against_team(
        object_permission=data_json.get("object_permission"),
        team_obj=team_table,
        is_proxy_admin=_is_proxy_admin_caller,
    )
    await validate_key_vector_stores_against_team(
        object_permission=data_json.get("object_permission"),
        team_obj=team_table,
        is_proxy_admin=_is_proxy_admin_caller,
    )

    # Merge default_key_generate_params.object_permission in *after* the team-scope
    # checks above, so an admin-configured default (e.g. vector_stores, search_tools)
    # is never mistaken for a caller-requested permission and rejected by those
    # non-admin/no-team checks. Only fields the caller left unset are filled in.
    if isinstance(_default_object_permission, dict):
        _caller_object_permission: Final = data_json.get("object_permission")
        if _caller_object_permission is None:
            data_json["object_permission"] = dict(_default_object_permission)
        elif isinstance(_caller_object_permission, dict):
            for _op_field, _op_default_value in _default_object_permission.items():
                _caller_object_permission.setdefault(_op_field, _op_default_value)

    grants_writer: Final = (
        await granted_key_writer(
            prisma_client,
            grants,
            cast("object", data_json.pop("object_permission", None)),  # cast-ok: the values of data_json are Any
            team_id=data.team_id,
            org_id=data.organization_id,
            user_id=data.user_id,
            agent_id=data.agent_id,
            access_group_ids=data.access_group_ids or (),
            budget=deferred_budget,
        )
        if grants is not None
        else None
    )
    should_create_object_permission: Final = prisma_client is not None and isinstance(
        data_json.get("object_permission"), dict
    )
    data_json = await set_object_permission(  # rebind-ok: pre-existing rebinding on a rename-only line
        data_json=data_json,
        prisma_client=prisma_client,
    )
    written_object_permission_id: Final = data_json.get("object_permission_id")
    created_object_permission_id: Final = (
        written_object_permission_id
        if should_create_object_permission and isinstance(written_object_permission_id, str)
        else None
    )

    _validate_key_alias_format(key_alias=data_json.get("key_alias", None))

    # Reject custom key values if disabled by admin
    await _check_custom_key_allowed(data.key)

    # Validate user-provided key format
    if data.key is not None and not data.key.startswith("sk-"):
        _masked: Final = f"{data.key[:4]}****{data.key[-4:]}" if len(data.key) > 8 else "****"
        raise HTTPException(
            status_code=400,
            detail={"error": f"Invalid key format. LiteLLM Virtual Key must start with 'sk-'. Received: {_masked}"},
        )

    if data.key is not None and len(data.key) < MINIMUM_CUSTOM_KEY_LENGTH:
        raise HTTPException(
            status_code=400,
            detail={
                "error": f"Invalid key format. LiteLLM Virtual Key must be at least {MINIMUM_CUSTOM_KEY_LENGTH} characters long."
            },
        )

    # check org key limits - done here to handle inheriting org id from team
    if data.organization_id is not None:
        from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

        if prisma_client:
            # Mirror the membership rule applied to /key/update: when the
            # caller specifies an organization_id, require that they are a
            # member of (or proxy admin over) the target organization.
            _is_proxy_admin: Final = (
                user_api_key_dict.user_role is not None
                and user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value
            )
            _org_inherited_from_team: Final = (
                team_table is not None
                and team_table.organization_id is not None
                and data.organization_id == team_table.organization_id
            )
            if not _is_proxy_admin and not _org_inherited_from_team:
                await _validate_caller_can_assign_key_org(
                    user_api_key_dict=user_api_key_dict,
                    organization_id=data.organization_id,
                    prisma_client=prisma_client,
                )

            org_table: Final = await get_org_object(
                org_id=data.organization_id,
                user_api_key_cache=user_api_key_cache,
                prisma_client=prisma_client,
            )
            if org_table is None:
                raise HTTPException(
                    status_code=400,
                    detail=f"Organization not found for organization_id={data.organization_id}",
                )
            await _check_org_key_limits(
                org_table=org_table,
                data=data,
                prisma_client=prisma_client,
            )

    try:
        await _enforce_unique_key_alias(
            key_alias=data_json.get("key_alias", None),
            prisma_client=prisma_client,
        )
        response = await generate_key_helper_fn(
            request_type="key",
            **data_json,
            allowed_ips=effective_allowed_ips,
            table_name="key",
            llm_router=llm_router,
            actor=user_api_key_dict,
            key_writer=grants_writer or key_writer,
        )
    except (KeyProjectBindingError, KeyPersistenceError, KeyAliasConflictError):
        if prisma_client is not None:
            if created_object_permission_id is not None:
                await ObjectPermissionRepository(prisma_client).table.delete(
                    where={"object_permission_id": created_object_permission_id}
                )
            if created_budget_id is not None:
                await BudgetRepository(prisma_client).table.delete(where={"budget_id": created_budget_id})
        raise

    response["soft_budget"] = data.soft_budget  # include the user-input soft budget in the response

    response = GenerateKeyResponse.model_validate(response)

    response.token = response.token_id  # remap token to use the hash, and leave the key in the `key` field [TODO]: clean up generate_key_helper_fn to do this

    asyncio.create_task(
        KeyManagementEventHooks.async_key_generated_hook(
            data=data,
            response=response,
            user_api_key_dict=user_api_key_dict,
            litellm_changed_by=litellm_changed_by,
        )
    )

    return response


class _ModelLimits(Protocol):
    def items(self) -> Iterable[tuple[object, object]]: ...


class _AddsToAllocation(Protocol):
    def __radd__(self, other: int, /) -> float: ...


def _allocation_total(allocated: int, requested: object) -> float:
    if has_attributes(requested, _AddsToAllocation, "__radd__"):
        return allocated + requested
    sum_of(allocated, requested)
    raise TypeError(f"unsupported operand type(s) for +: 'int' and {type(requested).__name__!r}")


def _check_key_model_specific_limits(
    keys: Sequence[LiteLLM_VerificationToken],
    data: GenerateKeyRequest | UpdateKeyRequest,
    entity_rpm_limit: int | None,
    entity_tpm_limit: int | None,
    entity_model_rpm_limit_dict: Mapping[object, int],
    entity_model_tpm_limit_dict: Mapping[object, int],
    entity_type: str,  # "team" or "organization"
) -> None:
    """
    Generic function to check if a key is allocating model specific limits.
    Raises an error if we're overallocating.
    """
    model_rpm_limit: Final = attribute_or_none(data, "model_rpm_limit") or (
        _DECODED_JSON.validate_python(data.metadata.get("model_rpm_limit", None)) if data.metadata else None
    )
    model_tpm_limit: Final = attribute_or_none(data, "model_tpm_limit") or (
        _DECODED_JSON.validate_python(data.metadata.get("model_tpm_limit", None)) if data.metadata else None
    )
    if model_rpm_limit is None and model_tpm_limit is None:
        return

    # get total model specific tpm/rpm limit
    model_specific_rpm_limit: Final[dict[object, int]] = {}
    model_specific_tpm_limit: Final[dict[object, int]] = {}

    for key in keys:
        if key.metadata.get("model_rpm_limit", None) is not None:
            for model, rpm_limit in key.metadata.get("model_rpm_limit", {}).items():
                model_specific_rpm_limit[model] = model_specific_rpm_limit.get(model, 0) + rpm_limit
        if key.metadata.get("model_tpm_limit", None) is not None:
            for model, tpm_limit in key.metadata.get("model_tpm_limit", {}).items():
                model_specific_tpm_limit[model] = model_specific_tpm_limit.get(model, 0) + tpm_limit

    if model_rpm_limit is not None:
        for model, rpm_limit in require_attributes(model_rpm_limit, _ModelLimits, "items").items():
            if (
                entity_rpm_limit is not None
                and _allocation_total(model_specific_rpm_limit.get(model, 0), rpm_limit) > entity_rpm_limit
            ):
                raise HTTPException(
                    status_code=400,
                    detail=f"Allocated RPM limit={model_specific_rpm_limit.get(model, 0)} + Key RPM limit={rpm_limit} is greater than {entity_type} RPM limit={entity_rpm_limit}",
                )
            elif entity_model_rpm_limit_dict:
                entity_model_specific_rpm_limit = entity_model_rpm_limit_dict.get(model)
                if (
                    entity_model_specific_rpm_limit
                    and _allocation_total(model_specific_rpm_limit.get(model, 0), rpm_limit)
                    > entity_model_specific_rpm_limit
                ):
                    raise HTTPException(
                        status_code=400,
                        detail=f"Allocated RPM limit={model_specific_rpm_limit.get(model, 0)} + Key RPM limit={rpm_limit} is greater than {entity_type} RPM limit={entity_model_specific_rpm_limit}",
                    )

    if model_tpm_limit is not None:
        for model, tpm_limit in require_attributes(model_tpm_limit, _ModelLimits, "items").items():
            if (
                entity_tpm_limit is not None
                and _allocation_total(model_specific_tpm_limit.get(model, 0), tpm_limit) > entity_tpm_limit
            ):
                raise HTTPException(
                    status_code=400,
                    detail=f"Allocated TPM limit={model_specific_tpm_limit.get(model, 0)} + Key TPM limit={tpm_limit} is greater than {entity_type} TPM limit={entity_tpm_limit}",
                )
            elif entity_model_tpm_limit_dict:
                entity_model_specific_tpm_limit = entity_model_tpm_limit_dict.get(model)
                if (
                    entity_model_specific_tpm_limit
                    and _allocation_total(model_specific_tpm_limit.get(model, 0), tpm_limit)
                    > entity_model_specific_tpm_limit
                ):
                    raise HTTPException(
                        status_code=400,
                        detail=f"Allocated TPM limit={model_specific_tpm_limit.get(model, 0)} + Key TPM limit={tpm_limit} is greater than {entity_type} TPM limit={entity_model_specific_tpm_limit}",
                    )


def _check_key_rpm_tpm_limits(
    keys: Sequence[LiteLLM_VerificationToken],
    data: GenerateKeyRequest | UpdateKeyRequest,
    entity_rpm_limit: int | None,
    entity_tpm_limit: int | None,
    entity_type: str,  # "team" or "organization"
) -> None:
    """
    Generic function to check if a key is allocating rpm/tpm limits.
    Raises an error if we're overallocating.
    """
    if keys is not None and len(keys) > 0:
        allocated_tpm = sum(key.tpm_limit for key in keys if key.tpm_limit is not None)
        allocated_rpm = sum(key.rpm_limit for key in keys if key.rpm_limit is not None)
    else:
        allocated_tpm = 0
        allocated_rpm = 0

    if (
        data.tpm_limit is not None
        and entity_tpm_limit is not None
        and data.tpm_limit + allocated_tpm > entity_tpm_limit
    ):
        raise HTTPException(
            status_code=400,
            detail=f"Allocated TPM limit={allocated_tpm} + Key TPM limit={data.tpm_limit} is greater than {entity_type} TPM limit={entity_tpm_limit}",
        )
    if (
        data.rpm_limit is not None
        and entity_rpm_limit is not None
        and data.rpm_limit + allocated_rpm > entity_rpm_limit
    ):
        raise HTTPException(
            status_code=400,
            detail=f"Allocated RPM limit={allocated_rpm} + Key RPM limit={data.rpm_limit} is greater than {entity_type} RPM limit={entity_rpm_limit}",
        )


def check_team_key_model_specific_limits(
    keys: Sequence[LiteLLM_VerificationToken],
    team_table: LiteLLM_TeamTableCachedObj,
    data: GenerateKeyRequest | UpdateKeyRequest,
) -> None:
    """
    Check if the team key is allocating model specific limits. If so, raise an error if we're overallocating.
    """
    entity_model_rpm_limit_dict = {}
    entity_model_tpm_limit_dict = {}
    if team_table.metadata:
        entity_model_rpm_limit_dict = team_table.metadata.get("model_rpm_limit", {})
        entity_model_tpm_limit_dict = team_table.metadata.get("model_tpm_limit", {})

    _check_key_model_specific_limits(
        keys=keys,
        data=data,
        entity_rpm_limit=team_table.rpm_limit,
        entity_tpm_limit=team_table.tpm_limit,
        entity_model_rpm_limit_dict=entity_model_rpm_limit_dict,
        entity_model_tpm_limit_dict=entity_model_tpm_limit_dict,
        entity_type="team",
    )
    _check_key_model_io_limits(
        keys=keys,
        data=data,
        entity_metadata=team_table.metadata,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # LiteLLM_TeamTable.metadata is a bare dict
        entity_tpm_limit=team_table.tpm_limit,
        entity_type="team",
    )


def _io_overallocation(
    label: str, allocated: int, limit: int, entity_limits: Sequence[tuple[str, int | None]], entity_type: str
) -> str | None:
    return next(
        (
            f"Allocated {label} limit={allocated} + Key {label} limit={limit} is greater than {entity_type} {entity_label} limit={entity_limit}"
            for entity_label, entity_limit in entity_limits
            if entity_limit is not None and allocated + limit > entity_limit
        ),
        None,
    )


def _check_key_model_io_limits(
    keys: Sequence[LiteLLM_VerificationToken],
    data: GenerateKeyRequest | UpdateKeyRequest,
    entity_metadata: object,
    entity_tpm_limit: int | None,
    entity_type: str,
) -> None:
    for name, label in (("model_itpm_limit", "ITPM"), ("model_otpm_limit", "OTPM")):
        _check_key_model_io_limit(
            label,
            io_limit_entries(data.metadata, name),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # request models declare `metadata` as bare dict
            _summed_io_limits((key.metadata for key in keys), name),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # LiteLLM_VerificationToken.metadata is a bare dict
            io_limit_entries(entity_metadata, name),
            entity_tpm_limit,
            entity_type,
        )


def _check_key_model_io_limit(
    label: str,
    requested: Mapping[str, int],
    allocated: Mapping[str, int],
    entity_limits: Mapping[str, int],
    entity_tpm_limit: int | None,
    entity_type: str,
) -> None:
    for model, limit in requested.items():
        if detail := _io_overallocation(
            label,
            allocated.get(model, 0),
            limit,
            ((label, entity_limits.get(model) or None), ("TPM", entity_tpm_limit)),
            entity_type,
        ):
            raise HTTPException(status_code=400, detail=detail)


def _summed_io_limits(metadatas: Iterable[object], name: str) -> Mapping[str, int]:
    entries: Final = sorted(chain.from_iterable(io_limit_entries(metadata, name).items() for metadata in metadatas))
    return {model: sum(limit for _, limit in group) for model, group in groupby(entries, key=lambda entry: entry[0])}


def check_team_key_rpm_tpm_limits(
    keys: Sequence[LiteLLM_VerificationToken],
    team_table: LiteLLM_TeamTableCachedObj,
    data: GenerateKeyRequest | UpdateKeyRequest,
) -> None:
    """
    Check if the team key is allocating rpm/tpm limits. If so, raise an error if we're overallocating.
    """
    _check_key_rpm_tpm_limits(
        keys=keys,
        data=data,
        entity_rpm_limit=team_table.rpm_limit,
        entity_tpm_limit=team_table.tpm_limit,
        entity_type="team",
    )


async def _check_team_key_limits(
    team_table: LiteLLM_TeamTableCachedObj,
    data: GenerateKeyRequest | UpdateKeyRequest,
    prisma_client: PrismaClient,
) -> None:
    """
    Check if the team key is allocating guaranteed throughput limits. If so, raise an error if we're overallocating.

    Only runs check if tpm_limit_type or rpm_limit_type is "guaranteed_throughput"
    """
    if data.tpm_limit_type != "guaranteed_throughput" and data.rpm_limit_type != "guaranteed_throughput":
        return
    # get all team keys
    # calculate allocated tpm/rpm limit
    # check if specified tpm/rpm limit is greater than allocated tpm/rpm limit

    keys = await _prisma_table(VerificationTokenRepository(prisma_client)).find_many(
        where={"team_id": team_table.team_id},
    )
    # Exclude the key being updated to avoid double-counting its limits.
    # data.key may be a raw key (sk-...) or a pre-hashed token_id.
    if isinstance(data, UpdateKeyRequest) and data.key is not None:
        hashed_key: Final = hash_token_if_needed(data.key)
        keys = [key for key in keys if key.token != hashed_key]
    check_team_key_model_specific_limits(
        keys=keys,
        team_table=team_table,
        data=data,
    )
    check_team_key_rpm_tpm_limits(
        keys=keys,
        team_table=team_table,
        data=data,
    )


_INHERITED_MODEL_SENTINELS: Final = frozenset(
    {SpecialModelNames.all_team_models.value, SpecialModelNames.all_proxy_models.value}
)


async def _check_project_key_limits(
    project_id: str,
    data: GenerateKeyRequest | UpdateKeyRequest,
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
) -> None:
    """
    Validate that key's models and budget respect its project's limits.

    - Key models must be a subset of project models, except the all-team-models / all-proxy-models
      sentinels, which inherit a parent scope and are narrowed by the project at request time
    - Key max_budget must be <= project max_budget
    """
    project_obj: Final = await get_project_object(
        project_id=project_id,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
    )

    if project_obj is None:
        raise HTTPException(
            status_code=404,
            detail={"error": f"Project not found, project_id={project_id}"},
        )

    # Validate key models are a subset of project models
    if data.models and len(project_obj.models) > 0:
        for m in as_object_list(data.models) or ():
            if m not in project_obj.models and m not in _INHERITED_MODEL_SENTINELS:
                raise HTTPException(
                    status_code=400,
                    detail={
                        "error": f"Model '{m}' not in project's allowed models. Project allowed models={project_obj.models}. Project: {project_id}"
                    },
                )

    # Validate key max_budget <= project max_budget
    project_max_budget = None
    if project_obj.litellm_budget_table is not None:
        project_max_budget = getattr(project_obj.litellm_budget_table, "max_budget", None)

    if data.max_budget is not None and project_max_budget is not None and data.max_budget > project_max_budget:
        raise HTTPException(
            status_code=400,
            detail={
                "error": f"Key max_budget ({data.max_budget}) exceeds project's max_budget ({project_max_budget}). Project: {project_id}"
            },
        )


async def _validate_project_assignment(
    data: UpdateKeyRequest,
    existing_key_row: LiteLLM_VerificationToken,
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
) -> None:
    """Validate assigning a project to a key that does not have one yet."""
    if data.project_id is None or data.project_id == existing_key_row.project_id:
        return
    if existing_key_row.project_id is not None:
        raise HTTPException(
            status_code=400, detail="Project reassignment is not supported. Use null to detach the key."
        )
    project_obj: Final = await get_project_object(
        project_id=data.project_id,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
    )
    if project_obj is None:
        raise HTTPException(
            status_code=404,
            detail={"error": f"Project not found, project_id={data.project_id}"},
        )
    team: Final = data.team_id if "team_id" in data.model_fields_set else existing_key_row.team_id
    if team is None or team != project_obj.team_id:
        raise HTTPException(
            status_code=400,
            detail={
                "error": f"Project {data.project_id} belongs to team {project_obj.team_id}. Keys can only be assigned to a project owned by their own team (key team: {team})"
            },
        )
    await _check_project_key_limits(
        project_id=data.project_id,
        data=data.model_copy(
            update={
                "models": (
                    data.models
                    if "models" in data.model_fields_set
                    else cast(  # cast-ok: LiteLLM_VerificationToken.models is a bare list
                        "list[str] | None", existing_key_row.models
                    )
                ),
                "max_budget": data.max_budget if "max_budget" in data.model_fields_set else existing_key_row.max_budget,
            }
        ),
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
    )


async def _check_key_project_team(
    project_id: str,
    key_team_id: str | None,
    prisma_client: PrismaClient,
) -> str | None:
    project_record: Final = await _writer_project_table(prisma_client).find_unique(where={"project_id": project_id})
    if project_record is None:
        raise KeyProjectBindingError(
            status_code=404,
            detail={"error": f"Project not found, project_id={project_id}"},
        )

    project_obj: Final = LiteLLM_ProjectTable.model_validate(record_to_dict(project_record))

    if project_obj.team_id is None or project_obj.team_id == key_team_id:
        return project_obj.team_id

    raise KeyProjectBindingError(
        status_code=400,
        detail={
            "error": (
                f"Project {project_id} belongs to team {project_obj.team_id}, but the key belongs to "
                f"{key_team_id if key_team_id is not None else 'no team'}. "
                "A key can only be attached to a project owned by its own team."
            )
        },
    )


async def _check_key_project_team_on_mutation(
    data: UpdateKeyRequest | RegenerateKeyRequest,
    existing_key_row: LiteLLM_VerificationToken,
    prisma_client: PrismaClient,
) -> str | None:
    fields_set: Final = data.model_fields_set
    team_changed: Final = "team_id" in fields_set and data.team_id != existing_key_row.team_id
    project_changed: Final = "project_id" in fields_set and data.project_id != existing_key_row.project_id
    if not team_changed and not project_changed:
        return None

    project_id: Final = data.project_id if "project_id" in fields_set else existing_key_row.project_id
    if project_id is None:
        return None

    team_id: Final = data.team_id if "team_id" in fields_set else existing_key_row.team_id
    return await _check_key_project_team(
        project_id=project_id,
        key_team_id=team_id,
        prisma_client=prisma_client,
    )


async def _check_caller_in_project_team(
    project_team_id: str,
    user_api_key_dict: UserAPIKeyAuth,
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
) -> None:
    if user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value:
        return
    team_table: Final = await get_team_object(
        team_id=project_team_id,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        parent_otel_span=user_api_key_dict.parent_otel_span,
        check_db_only=True,
    )
    if get_caller_team_role(team_table=team_table, user_api_key_dict=user_api_key_dict) is None:
        raise HTTPException(
            status_code=403,
            detail={
                "error": (
                    f"Only a proxy admin or a member of team {project_team_id} can attach a key to a project "
                    "owned by that team."
                )
            },
        )


def check_org_key_model_specific_limits(
    keys: Sequence[LiteLLM_VerificationToken],
    org_table: LiteLLM_OrganizationTable,
    data: GenerateKeyRequest | UpdateKeyRequest,
) -> None:
    """
    Check if the organization key is allocating model specific limits. If so, raise an error if we're overallocating.
    """
    # Get org limits from budget table if available
    entity_rpm_limit = None
    entity_tpm_limit = None
    entity_model_rpm_limit_dict = {}
    entity_model_tpm_limit_dict = {}

    if org_table.litellm_budget_table is not None:
        entity_rpm_limit = org_table.litellm_budget_table.rpm_limit
        entity_tpm_limit = org_table.litellm_budget_table.tpm_limit

    if org_table.metadata:
        entity_model_rpm_limit_dict = org_table.metadata.get("model_rpm_limit", {})
        entity_model_tpm_limit_dict = org_table.metadata.get("model_tpm_limit", {})

    _check_key_model_specific_limits(
        keys=keys,
        data=data,
        entity_rpm_limit=entity_rpm_limit,
        entity_tpm_limit=entity_tpm_limit,
        entity_model_rpm_limit_dict=entity_model_rpm_limit_dict,
        entity_model_tpm_limit_dict=entity_model_tpm_limit_dict,
        entity_type="organization",
    )


def check_org_key_rpm_tpm_limits(
    keys: Sequence[LiteLLM_VerificationToken],
    org_table: LiteLLM_OrganizationTable,
    data: GenerateKeyRequest | UpdateKeyRequest,
) -> None:
    """
    Check if the organization key is allocating rpm/tpm limits. If so, raise an error if we're overallocating.
    """
    # Get org limits from budget table if available
    entity_rpm_limit = None
    entity_tpm_limit = None

    if org_table.litellm_budget_table is not None:
        entity_rpm_limit = org_table.litellm_budget_table.rpm_limit
        entity_tpm_limit = org_table.litellm_budget_table.tpm_limit

    _check_key_rpm_tpm_limits(
        keys=keys,
        data=data,
        entity_rpm_limit=entity_rpm_limit,
        entity_tpm_limit=entity_tpm_limit,
        entity_type="organization",
    )


async def _validate_caller_can_assign_key_org(
    user_api_key_dict: UserAPIKeyAuth,
    organization_id: str,
    prisma_client: PrismaClient,
) -> None:
    """Reject ``/key/update`` requests that point a key at an organization
    the caller does not belong to.

    Mirrors the org-membership rule already enforced on ``/key/list`` in
    ``validate_key_list_check``. Proxy admins are checked at the call site.
    """
    if user_api_key_dict.user_id is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cannot assign a key to an organization without a user_id on the caller's token",
        )

    user_row: Final = await _prisma_table(UserRepository(prisma_client)).find_unique(
        where={"user_id": user_api_key_dict.user_id},
        include={"organization_memberships": True},
    )
    memberships: Final = getattr(user_row, "organization_memberships", None) if user_row else None
    member_org_ids: Final = {
        membership.organization_id for membership in (memberships or []) if membership.organization_id is not None
    }
    if organization_id not in member_org_ids:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Caller is not a member of organization_id={organization_id}",
        )


async def _check_org_key_limits(
    org_table: LiteLLM_OrganizationTable,
    data: GenerateKeyRequest | UpdateKeyRequest,
    prisma_client: PrismaClient,
) -> None:
    """
    Check if the organization key is allocating guaranteed throughput limits. If so, raise an error if we're overallocating.

    Only runs check if tpm_limit_type or rpm_limit_type is "guaranteed_throughput"
    """

    rpm_limit_type: Final = getattr(data, "rpm_limit_type", None) or (
        data.metadata.get("rpm_limit_type", None) if data.metadata else None
    )
    tpm_limit_type: Final = getattr(data, "tpm_limit_type", None) or (
        data.metadata.get("tpm_limit_type", None) if data.metadata else None
    )

    if tpm_limit_type != "guaranteed_throughput" and rpm_limit_type != "guaranteed_throughput":
        return
    # get all organization keys
    # calculate allocated tpm/rpm limit
    # check if specified tpm/rpm limit is greater than allocated tpm/rpm limit
    keys = await _prisma_table(VerificationTokenRepository(prisma_client)).find_many(
        where={"organization_id": org_table.organization_id},
    )
    # Exclude the key being updated to avoid double-counting its limits.
    # data.key may be a raw key (sk-...) or a pre-hashed token_id.
    if isinstance(data, UpdateKeyRequest) and data.key is not None:
        hashed_key: Final = hash_token_if_needed(data.key)
        keys = [key for key in keys if key.token != hashed_key]
    check_org_key_model_specific_limits(
        keys=keys,
        org_table=org_table,
        data=data,
    )
    check_org_key_rpm_tpm_limits(
        keys=keys,
        org_table=org_table,
        data=data,
    )


def _default_key_writer() -> None:
    return None


@router.post(
    "/key/generate",
    tags=["key management"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=GenerateKeyResponse,
)
@management_endpoint_wrapper
async def generate_key_fn(
    data: GenerateKeyRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    litellm_changed_by: str | None = Header(
        None,
        description="The litellm-changed-by header enables tracking of actions performed by authorized users on behalf of other users, providing an audit trail for accountability",
    ),
    key_writer: Annotated[KeyWriter | None, Depends(_default_key_writer)] = None,
):
    """
    Generate an API key based on the provided data.

    Docs: https://docs.litellm.ai/docs/proxy/virtual_keys

    Parameters:
    - duration: Optional[str] - Specify the length of time the token is valid for. You can set duration as seconds ("30s"), minutes ("30m"), hours ("30h"), days ("30d").
    - key_alias: Optional[str] - User defined key alias
    - key: Optional[str] - User defined key value. Must start with 'sk-' and be at least 16 characters long. If not set, a 16-digit unique sk-key is created for you.
    - team_id: Optional[str] - The team id of the key
    - user_id: Optional[str] - The user id of the key. Non-admin callers may only pass their own id, except a team admin creating a key in a team they administer for another member of that team, when a proxy admin has added `create_member_keys` to `team_admin_editable_team_fields`. That member must have the `internal_user` or `internal_user_viewer` role, and the key is always an `llm_api` key.
    - agent_id: Optional[str] - The agent id associated with the key.
    - organization_id: Optional[str] - The organization id of the key. If not set, and team_id is set, the organization id will be the same as the team id. If conflict, an error will be raised.
    - project_id: Optional[str] - The project id of the key. When set, models and max_budget are validated against the project's limits.
    - budget_id: Optional[str] - The budget id associated with the key. Created by calling `/budget/new`.
    - end_user_budget_id: Optional[str] - Proxy admin only. Budget id applied to end users first seen through this key that carry no budget of their own. Takes precedence over `litellm_settings.max_end_user_budget_id`.
    - models: Optional[list] - Model_name's a user is allowed to call. (if empty, key is allowed to call all models)
    - aliases: Optional[dict] - Any alias mappings, on top of anything in the config.yaml model list. - https://docs.litellm.ai/docs/proxy/virtual_keys#managing-auth---upgradedowngrade-models
    - config: Optional[dict] - any key-specific configs, overrides config in config.yaml
    - spend: Optional[int] - Amount spent by key. Default is 0. Will be updated by proxy whenever key is used. https://docs.litellm.ai/docs/proxy/virtual_keys#managing-auth---tracking-spend
    - send_invite_email: Optional[bool] - Whether to send an invite email to the user_id, with the generate key
    - max_budget: Optional[float] - Specify max budget for a given key.
    - budget_duration: Optional[str] - Budget is reset at the end of specified duration. If not set, budget is never reset. You can set duration as seconds ("30s"), minutes ("30m"), hours ("30h"), days ("30d").
    - max_parallel_requests: Optional[int] - Rate limit a user based on the number of parallel requests. Raises 429 error, if user's parallel requests > x.
    - metadata: Optional[dict] - Metadata for key, store information for key. Example metadata = {"team": "core-infra", "app": "app2", "email": "bob@example.com" }
    - guardrails: Optional[List[str]] - List of active guardrails for the key
    - policies: Optional[List[str]] - List of policy names to apply to the key. Policies define guardrails, conditions, and inheritance rules.
    - disable_global_guardrails: Optional[bool] - Whether to disable global guardrails for the key. Proxy admin only.
    - throttle_on_budget_exceeded: Optional[bool] - When the key exceeds its max_budget, throttle its tpm/rpm to the global budget_exceeded_throttle_percentage instead of blocking the key entirely.
    - enable_prompt_caching: Optional[bool] - Auto-inject prompt caching breakpoints (Anthropic cache_control markers) on requests made with this key. Supported Claude models on Anthropic, Bedrock, Vertex AI, and Azure AI only.
    - permissions: Optional[dict] - key-specific permissions. Currently just used for turning off pii masking (if connected). Example - {"pii": false}
    - model_max_budget: Optional[Dict[str, BudgetConfig]] - Model-specific budgets keyed by model name, `*` pattern like "claude-opus*", or model access group, e.g. {"gpt-4": {"budget_limit": 0.0005, "time_period": "30d"}}}. IF null or {} then no model specific budget.
    - budget_fallbacks: Optional[Dict[str, List[str]]] - Per-model fallback chain tried in order when that model's own `model_max_budget` is exceeded, e.g. {"gpt-4o": ["gpt-4o-mini"]}.
    - model_rpm_limit: Optional[dict] - key-specific model rpm limit. Example - {"text-davinci-002": 1000, "gpt-3.5-turbo": 1000}. IF null or {} then no model specific rpm limit.
    - model_tpm_limit: Optional[dict] - key-specific model tpm limit. Example - {"text-davinci-002": 1000, "gpt-3.5-turbo": 1000}. IF null or {} then no model specific tpm limit.
    - default_estimated_output_tokens: Optional[int] - Proxy admin only. Expected output tokens reserved for TPM limiting when a request omits max_tokens. Positive integer. Falls back to the team setting, then to the built-in estimate.
    - default_estimated_output_tokens_per_model: Optional[dict] - Proxy admin only. Per-model override of the above. Example - {"gpt-4": 4096, "gpt-3.5-turbo": 1024}. Takes precedence over the key-wide value.
    - mcp_rpm_limit: Optional[dict] - key-specific per-MCP-server rpm limit, keyed by MCP server name (alias if set, else the configured name). Example - {"github": 100, "slack": 200}. IF null or {} then no MCP-specific rpm limit.
    - tag_rpm_limit: Optional[dict] - key-specific per-request-tag rpm limit, keyed by request tag. Example - {"cell-1": 1000, "cell-2": 500}. Each tag gets an independent counter; requests whose tag is absent fall back to the key-level rpm limit.
    - tpm_limit_type: Optional[str] - Type of tpm limit. Options: "best_effort_throughput" (no error if we're overallocating tpm), "guaranteed_throughput" (raise an error if we're overallocating tpm), "dynamic" (dynamically exceed limit when no 429 errors). Defaults to "best_effort_throughput".
    - rpm_limit_type: Optional[str] - Type of rpm limit. Options: "best_effort_throughput" (no error if we're overallocating rpm), "guaranteed_throughput" (raise an error if we're overallocating rpm), "dynamic" (dynamically exceed limit when no 429 errors). Defaults to "best_effort_throughput".
    - allowed_cache_controls: Optional[list] - List of allowed cache control values. Example - ["no-cache", "no-store"]. See all values - https://docs.litellm.ai/docs/proxy/caching#turn-on--off-caching-per-request
    - blocked: Optional[bool] - Whether the key is blocked.
    - rpm_limit: Optional[int] - Specify rpm limit for a given key (Requests per minute)
    - tpm_limit: Optional[int] - Specify tpm limit for a given key (Tokens per minute)
    - tpd_limit: Optional[int] - Specify tpd limit for a given key (Tokens per day). Charged by batch submissions instead of tpm_limit/rpm_limit.
    - soft_budget: Optional[float] - Specify soft budget for a given key. Will trigger a slack alert when this soft budget is reached.
    - tags: Optional[List[str]] - Tags for [tracking spend](https://litellm.vercel.app/docs/proxy/enterprise#tracking-spend-for-custom-tags) and/or doing [tag-based routing](https://litellm.vercel.app/docs/proxy/tag_routing).
    - prompts: Optional[List[str]] - List of prompts that the key is allowed to use.
    - enforced_params: Optional[List[str]] - List of enforced params for the key (Enterprise only). [Docs](https://docs.litellm.ai/docs/enterprise#governance-and-cost)
    - prompts: Optional[List[str]] - List of prompts that the key is allowed to use.
    - allowed_ips: Optional[list[str]] - IPv4 or IPv6 addresses and CIDRs.
      Restricted non-admin callers inherit their list unless they request a narrower one.
    - allowed_routes: Optional[list] - List of allowed routes for the key. Store the actual route or store a wildcard pattern for a set of routes. Example - ["/chat/completions", "/embeddings", "/keys/*"]
    - allowed_passthrough_routes: Optional[list] - List of allowed pass through endpoints for the key. Store the actual endpoint or store a wildcard pattern for a set of endpoints. Example - ["/my-custom-endpoint"]. Use this instead of allowed_routes, if you just want to specify which pass through endpoints the key can access, without specifying the routes. If allowed_routes is specified, allowed_pass_through_endpoints is ignored.
    - denied_passthrough_routes: Optional[list] - List of pass through routes the key may not call, even if allowed by `allowed_passthrough_routes` or `allowed_routes`. Matches exact paths, path prefixes, and trailing `*` wildcards. Applies together with the team's `denied_passthrough_routes`. Example - ["/my-custom-endpoint/admin"].
    - object_permission: Optional[LiteLLM_ObjectPermissionBase] - key-specific object permission. Example - {"vector_stores": ["vector_store_1", "vector_store_2"], "agents": ["agent_1", "agent_2"], "agent_access_groups": ["dev_group"]}. IF null or {} then no object permission.
    - key_type: Optional[str] - Type of key that determines default allowed routes. Options: "llm_api" (can call LLM API routes), "management" (can call management routes), "read_only" (can only call info/read routes), "default" (Full Access in the Admin UI, skips `default_key_generate_params.allowed_routes`). When omitted, the key gets `default_key_generate_params.allowed_routes` if that is set and the request has no `allowed_routes`, else it works like "default".
    - prompts: Optional[List[str]] - List of allowed prompts for the key. If specified, the key will only be able to use these specific prompts.
    - auto_rotate: Optional[bool] - Whether this key should be automatically rotated (regenerated)
    - rotation_interval: Optional[str] - How often to auto-rotate this key (e.g., '30s', '30m', '30h', '30d'). Required if auto_rotate=True.
    - allowed_vector_store_indexes: Optional[List[dict]] - List of allowed vector store indexes for the key. Example - [{"index_name": "my-index", "index_permissions": ["write", "read"]}]. If specified, the key will only be able to use these specific vector store indexes. Only a proxy admin can set or change it. Create index, using `/v1/indexes` endpoint.
    - router_settings: Optional[UpdateRouterConfig] - key-specific router settings. Example - {"model_group_retry_policy": {"gpt-4": {"RateLimitErrorRetries": 5}}}. IF null or {} then no router settings.
    - access_group_ids: Optional[List[str]] - List of access group IDs to associate with the key. Access groups define which models a key can access. Example - ["access_group_1", "access_group_2"].
    - budget_limits: Optional[list] - List of concurrent budget windows for the key. Each window specifies a budget_limit, time_period, and optional budget_duration. Example - [{"budget_limit": 10.0, "time_period": "1d"}, {"budget_limit": 50.0, "time_period": "7d"}].

    Examples:

    1. Allow users to turn on/off pii masking

    ```bash
    curl --location 'http://0.0.0.0:4000/key/generate' \
        --header "Authorization: Bearer $LITELLM_MASTER_KEY" \
        --header 'Content-Type: application/json' \
        --data '{
            "permissions": {"allow_pii_controls": true}
    }'
    ```

    Returns:
    - key: (str) The generated api key
    - expires: (datetime) Datetime object for when key expires.
    - user_id: (str) Unique user id - used for tracking spend across multiple keys for same user id.
    """
    try:
        from litellm.proxy import proxy_server
        from litellm.proxy._types import CommonProxyErrors
        from litellm.proxy.proxy_server import (
            prisma_client,
            user_api_key_cache,
        )

        if prisma_client is None:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={"error": CommonProxyErrors.db_not_connected_error.value},
            )

        verbose_proxy_logger.debug("entered /key/generate")
        grants: Final = requested_grants(data.object_permission, user_api_key_dict) or None

        await check_org_admin_can_generate_keys(user_api_key_dict=user_api_key_dict)

        # Validate budget values are not negative and are finite numbers
        # (GHSA-2rv4-xv66-fpjg): float('nan') passes `< 0` because nan < 0 is False.
        if data.max_budget is not None and (not math.isfinite(data.max_budget) or data.max_budget < 0):
            raise HTTPException(
                status_code=400,
                detail={"error": f"max_budget must be a non-negative finite number. Received: {data.max_budget}"},
            )
        _validate_soft_budget_value(data.soft_budget)

        custom_key_generate_hook: Final[Callable[..., Awaitable[Mapping[str, object]]] | None] = (
            _custom_key_generate_hook(proxy_server)
        )
        if custom_key_generate_hook is not None:
            if inspect.iscoroutinefunction(custom_key_generate_hook):
                result: Final = await custom_key_generate_hook(data)
            else:
                raise ValueError("user_custom_key_generate must be a coroutine")
            decision: Final = result.get("decision", True)
            message: Final = result.get("message", "Authentication Failed - Custom Auth Rule")
            if not decision:
                raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=message)

        _check_allowed_routes_caller_permission(
            allowed_routes=data.allowed_routes,
            user_api_key_dict=user_api_key_dict,
            allowed_routes_was_provided="allowed_routes" in data.model_fields_set,
        )
        check_passthrough_routes_caller_permission(
            data=data,
            user_api_key_dict=user_api_key_dict,
        )

        # For non-admin internal users: auto-assign caller's user_id if not provided
        # This prevents creating unbound keys with no user association (LIT-1884)
        _is_proxy_admin: Final = (
            user_api_key_dict.user_role is not None
            and user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value
        )
        if not _is_proxy_admin and data.user_id is None:
            data.user_id = user_api_key_dict.user_id
            verbose_proxy_logger.warning(
                "key/generate: auto-assigning user_id=%s for non-admin caller",
                user_api_key_dict.user_id,
            )

        team_table: LiteLLM_TeamTableCachedObj | None = None
        if data.team_id is not None:
            try:
                team_table = await get_team_object(
                    team_id=data.team_id,
                    prisma_client=prisma_client,
                    user_api_key_cache=user_api_key_cache,
                    parent_otel_span=user_api_key_dict.parent_otel_span,
                    check_db_only=True,
                )
            except Exception as e:
                verbose_proxy_logger.debug("Error getting team object in `/key/generate`: %s", e)
                # For non-admin callers, team must exist (LIT-1884)
                if not _is_proxy_admin:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Team not found for team_id={data.team_id}. Non-admin users cannot create keys for non-existent teams.",
                    )

        key_generation_check(
            team_table=team_table,
            user_api_key_dict=user_api_key_dict,
            data=data,
            route=KeyManagementRoutes.KEY_GENERATE,
        )

        if team_table is not None:
            await _check_team_key_limits(
                team_table=team_table,
                data=data,
                prisma_client=prisma_client,
            )

        # Validate key against project limits if project_id is set
        if data.project_id is not None:
            await _check_project_key_limits(
                project_id=data.project_id,
                data=data,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
            )

        return await _common_key_generation_helper(
            data=data,
            user_api_key_dict=user_api_key_dict,
            litellm_changed_by=litellm_changed_by,
            team_table=team_table,
            key_writer=key_writer,
            grants=grants,
        )

    except Exception as e:
        verbose_proxy_logger.exception("litellm.proxy.proxy_server.generate_key_fn(): Exception occured - %s", e)
        raise handle_exception_on_proxy(e)


@router.post(
    "/key/service-account/generate",
    openapi_extra=route_category(RouteCategory.AUTH),
    tags=["key management"],
    dependencies=[Depends(user_api_key_auth)],
)
@management_endpoint_wrapper
async def generate_service_account_key_fn(
    data: GenerateKeyRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    litellm_changed_by: str | None = Header(
        None,
        description="The litellm-changed-by header enables tracking of actions performed by authorized users on behalf of other users, providing an audit trail for accountability",
    ),
):
    """
    Generate a Service Account API key based on the provided data. This key does not belong to any user. It belongs to the team.

    Why use a service account key?
    - Prevent key from being deleted when user is deleted.
    - Apply team limits, not team member limits to key.

    Docs: https://docs.litellm.ai/docs/proxy/virtual_keys

    Parameters:
    - duration: Optional[str] - Specify the length of time the token is valid for. You can set duration as seconds ("30s"), minutes ("30m"), hours ("30h"), days ("30d").
    - key_alias: Optional[str] - User defined key alias
    - key: Optional[str] - User defined key value. Must start with 'sk-' and be at least 16 characters long. If not set, a 16-digit unique sk-key is created for you.
    - team_id: Optional[str] - The team id of the key
    - user_id: Optional[str] - [NON-FUNCTIONAL] THIS WILL BE IGNORED. The user id of the key
    - budget_id: Optional[str] - The budget id associated with the key. Created by calling `/budget/new`.
    - end_user_budget_id: Optional[str] - Proxy admin only. Budget id applied to end users first seen through this key that carry no budget of their own. Omit to keep the current value, pass an empty string to clear it.
    - models: Optional[list] - Model_name's a user is allowed to call. (if empty, key is allowed to call all models)
    - aliases: Optional[dict] - Any alias mappings, on top of anything in the config.yaml model list. - https://docs.litellm.ai/docs/proxy/virtual_keys#managing-auth---upgradedowngrade-models
    - config: Optional[dict] - any key-specific configs, overrides config in config.yaml
    - spend: Optional[int] - Amount spent by key. Default is 0. Will be updated by proxy whenever key is used. https://docs.litellm.ai/docs/proxy/virtual_keys#managing-auth---tracking-spend
    - send_invite_email: Optional[bool] - Whether to send an invite email to the user_id, with the generate key
    - max_budget: Optional[float] - Specify max budget for a given key.
    - budget_duration: Optional[str] - Budget is reset at the end of specified duration. If not set, budget is never reset. You can set duration as seconds ("30s"), minutes ("30m"), hours ("30h"), days ("30d").
    - max_parallel_requests: Optional[int] - Rate limit a user based on the number of parallel requests. Raises 429 error, if user's parallel requests > x.
    - metadata: Optional[dict] - Metadata for key, store information for key. Example metadata = {"team": "core-infra", "app": "app2", "email": "bob@example.com" }
    - guardrails: Optional[List[str]] - List of active guardrails for the key
    - permissions: Optional[dict] - key-specific permissions. Currently just used for turning off pii masking (if connected). Example - {"pii": false}
    - model_max_budget: Optional[Dict[str, BudgetConfig]] - Model-specific budgets keyed by model name, `*` pattern like "claude-opus*", or model access group, e.g. {"gpt-4": {"budget_limit": 0.0005, "time_period": "30d"}}}. IF null or {} then no model specific budget.
    - budget_fallbacks: Optional[Dict[str, List[str]]] - Per-model fallback chain tried in order when that model's own `model_max_budget` is exceeded, e.g. {"gpt-4o": ["gpt-4o-mini"]}.
    - model_rpm_limit: Optional[dict] - key-specific model rpm limit. Example - {"text-davinci-002": 1000, "gpt-3.5-turbo": 1000}. IF null or {} then no model specific rpm limit.
    - model_tpm_limit: Optional[dict] - key-specific model tpm limit. Example - {"text-davinci-002": 1000, "gpt-3.5-turbo": 1000}. IF null or {} then no model specific tpm limit.
    - default_estimated_output_tokens: Optional[int] - Proxy admin only. Expected output tokens reserved for TPM limiting when a request omits max_tokens. Positive integer. Falls back to the team setting, then to the built-in estimate.
    - default_estimated_output_tokens_per_model: Optional[dict] - Proxy admin only. Per-model override of the above. Example - {"gpt-4": 4096, "gpt-3.5-turbo": 1024}. Takes precedence over the key-wide value.
    - mcp_rpm_limit: Optional[dict] - key-specific per-MCP-server rpm limit, keyed by MCP server name (alias if set, else the configured name). Example - {"github": 100, "slack": 200}. IF null or {} then no MCP-specific rpm limit.
    - tpm_limit_type: Optional[str] - TPM rate limit type - "best_effort_throughput", "guaranteed_throughput", or "dynamic"
    - rpm_limit_type: Optional[str] - RPM rate limit type - "best_effort_throughput", "guaranteed_throughput", or "dynamic"
    - allowed_cache_controls: Optional[list] - List of allowed cache control values. Example - ["no-cache", "no-store"]. See all values - https://docs.litellm.ai/docs/proxy/caching#turn-on--off-caching-per-request
    - blocked: Optional[bool] - Whether the key is blocked.
    - rpm_limit: Optional[int] - Specify rpm limit for a given key (Requests per minute)
    - tpm_limit: Optional[int] - Specify tpm limit for a given key (Tokens per minute)
    - tpd_limit: Optional[int] - Specify tpd limit for a given key (Tokens per day). Charged by batch submissions instead of tpm_limit/rpm_limit.
    - soft_budget: Optional[float] - Specify soft budget for a given key. Will trigger a slack alert when this soft budget is reached.
    - tags: Optional[List[str]] - Tags for [tracking spend](https://litellm.vercel.app/docs/proxy/enterprise#tracking-spend-for-custom-tags) and/or doing [tag-based routing](https://litellm.vercel.app/docs/proxy/tag_routing).
    - enforced_params: Optional[List[str]] - List of enforced params for the key (Enterprise only). [Docs](https://docs.litellm.ai/docs/enterprise#governance-and-cost)
    - allowed_ips: Optional[list[str]] - IPv4 or IPv6 addresses and CIDRs.
      Restricted non-admin callers inherit their list unless they request a narrower one.
    - allowed_routes: Optional[list] - List of allowed routes for the key. Store the actual route or store a wildcard pattern for a set of routes. Example - ["/chat/completions", "/embeddings", "/keys/*"]
    - object_permission: Optional[LiteLLM_ObjectPermissionBase] - key-specific object permission. Example - {"vector_stores": ["vector_store_1", "vector_store_2"], "agents": ["agent_1", "agent_2"], "agent_access_groups": ["dev_group"]}. IF null or {} then no object permission.
    Examples:
    - allowed_vector_store_indexes: Optional[List[dict]] - List of allowed vector store indexes for the key. Example - [{"index_name": "my-index", "index_permissions": ["write", "read"]}]. If specified, the key will only be able to use these specific vector store indexes. Only a proxy admin can set or change it. Create index, using `/v1/indexes` endpoint.


    1. Allow users to turn on/off pii masking

    ```bash
    curl --location 'http://0.0.0.0:4000/key/generate' \
        --header "Authorization: Bearer $LITELLM_MASTER_KEY" \
        --header 'Content-Type: application/json' \
        --data '{
            "permissions": {"allow_pii_controls": true}
    }'
    ```

    Returns:
    - key: (str) The generated api key
    - expires: (datetime) Datetime object for when key expires.
    - user_id: (str) Unique user id - used for tracking spend across multiple keys for same user id.

    """
    grants: Final = requested_grants(data.object_permission, user_api_key_dict) or None
    from litellm.proxy import proxy_server
    from litellm.proxy._types import CommonProxyErrors
    from litellm.proxy.proxy_server import (
        prisma_client,
        user_api_key_cache,
    )

    if prisma_client is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )

    await check_org_admin_can_generate_keys(user_api_key_dict=user_api_key_dict)

    _check_allowed_routes_caller_permission(
        allowed_routes=data.allowed_routes,
        user_api_key_dict=user_api_key_dict,
        allowed_routes_was_provided="allowed_routes" in data.model_fields_set,
    )
    check_passthrough_routes_caller_permission(
        data=data,
        user_api_key_dict=user_api_key_dict,
    )

    await validate_team_id_used_in_service_account_request(
        team_id=data.team_id,
        prisma_client=prisma_client,
    )

    if data.metadata is None or data.metadata.get("service_account_id") is None:
        service_account_id: Final = data.key_alias or str(uuid.uuid4())
        stamped_metadata: Final = {
            **(data.metadata or MappingProxyType({})),
            "service_account_id": service_account_id,
        }
        data.metadata = stamped_metadata  # rebind-ok: the request carries the stamp so it persists on the key

    verbose_proxy_logger.debug("entered /key/generate")

    custom_key_generate_hook: Final[Callable[..., Awaitable[Mapping[str, object]]] | None] = _custom_key_generate_hook(
        proxy_server
    )
    if custom_key_generate_hook is not None:
        if inspect.iscoroutinefunction(custom_key_generate_hook):
            result: Final = await custom_key_generate_hook(data)
        else:
            raise ValueError("user_custom_key_generate must be a coroutine")
        decision: Final = result.get("decision", True)
        message: Final = result.get("message", "Authentication Failed - Custom Auth Rule")
        if not decision:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=message)
    team_table: LiteLLM_TeamTableCachedObj | None = None
    if data.team_id is not None:
        try:
            team_table = await get_team_object(
                team_id=data.team_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                parent_otel_span=user_api_key_dict.parent_otel_span,
                check_db_only=True,
            )
        except Exception as e:
            verbose_proxy_logger.debug("Error getting team object in `/key/generate`: %s", e)
            team_table = None

    if team_table is not None:
        await _check_team_key_limits(
            team_table=team_table,
            data=data,
            prisma_client=prisma_client,
        )

    key_generation_check(
        team_table=team_table,
        user_api_key_dict=user_api_key_dict,
        data=data,
        route=KeyManagementRoutes.KEY_GENERATE_SERVICE_ACCOUNT,
    )

    data.user_id = None  # do not allow user_id to be set for service account keys

    return await _common_key_generation_helper(
        data=data,
        user_api_key_dict=user_api_key_dict,
        litellm_changed_by=litellm_changed_by,
        team_table=team_table,
        grants=grants,
    )


def prepare_metadata_fields(
    data: BaseModel, non_default_values: dict, existing_metadata: dict, *, logging_references_approved: bool = False
) -> dict:
    """
    Check LiteLLM_ManagementEndpoint_MetadataFields (proxy/_types.py) for fields that are allowed to be updated
    """
    raise_on_invalid_key_metadata(non_default_values.get("metadata"))

    if "metadata" not in non_default_values:  # allow user to set metadata to none
        non_default_values["metadata"] = existing_metadata.copy()

    casted_metadata: Final = cast(dict, non_default_values["metadata"])

    # Reserved metadata fields are immutable once set. Preserve the existing value
    # when omitted, reject any explicit attempt to change it (including null).
    for reserved_field in LiteLLM_Reserved_Metadata_Fields:
        existing_value = existing_metadata.get(reserved_field)
        if existing_value is None:
            continue
        if casted_metadata is None or (
            reserved_field in casted_metadata and casted_metadata[reserved_field] != existing_value
        ):
            raise HTTPException(
                status_code=400,
                detail=f"{reserved_field} is immutable once set and cannot be changed via update.",
            )
        casted_metadata[reserved_field] = existing_value

    data_json: Final = _as_object_dict(data.model_dump(exclude_unset=True, exclude_none=True))

    try:
        for k, v in data_json.items():
            if k in LiteLLM_ManagementEndpoint_MetadataFields:
                if isinstance(v, datetime):
                    casted_metadata[k] = v.isoformat()
                else:
                    casted_metadata[k] = v
            if k in LiteLLM_ManagementEndpoint_MetadataFields_Premium:
                from litellm.proxy.utils import premium_user_check

                if v:
                    premium_user_check(k)
                casted_metadata[k] = v

    except Exception as e:
        verbose_proxy_logger.exception(
            "litellm.proxy.proxy_server.prepare_metadata_fields(): Exception occured - %s", e
        )

    non_default_values["metadata"] = encrypt_callback_vars(
        casted_metadata, logging_references_approved=logging_references_approved
    )
    return non_default_values


def _validate_soft_budget_value(soft_budget: float | None) -> None:
    if soft_budget is not None and (not math.isfinite(soft_budget) or soft_budget < 0):
        raise HTTPException(
            status_code=400,
            detail={"error": f"soft_budget must be a non-negative finite number. Received: {soft_budget}"},
        )


async def _update_key_soft_budget(
    db: _KeyUpdateTx,
    existing_key_row: LiteLLM_VerificationToken,
    soft_budget: float | None,
    changed_by: str,
) -> str | None:
    existing_budget_id: Final = existing_key_row.budget_id
    if existing_budget_id is not None:
        budget_update: Final[_BudgetRowSoftBudgetUpdate] = {"soft_budget": soft_budget, "updated_by": changed_by}
        budget_where: Final[_BudgetRowWhere] = {"budget_id": existing_budget_id}
        await db.litellm_budgettable.update(where=budget_where, data=budget_update)
        return existing_budget_id
    if soft_budget is None:
        return None
    budget_create: Final[_BudgetRowSoftBudgetCreate] = {
        "soft_budget": soft_budget,
        "created_by": changed_by,
        "updated_by": changed_by,
    }
    created_budget: Final = await db.litellm_budgettable.create(data=budget_create)
    return created_budget.budget_id


async def _apply_soft_budget_update(
    data: UpdateKeyRequest,
    non_default_values: Mapping[str, object],
    db: _KeyUpdateTx,
    existing_key_row: LiteLLM_VerificationToken,
    changed_by: str,
) -> Mapping[str, object]:
    remaining: Final = MappingProxyType({k: v for k, v in non_default_values.items() if k != "soft_budget"})
    updated_budget_id: Final = await _update_key_soft_budget(
        db=db,
        existing_key_row=existing_key_row,
        soft_budget=data.soft_budget,
        changed_by=changed_by,
    )
    if updated_budget_id is not None and existing_key_row.budget_id is None:
        return MappingProxyType({**remaining, "budget_id": updated_budget_id})
    return remaining


async def _apply_object_permission_update(
    data_json: Mapping[str, object],
    existing_key_row: LiteLLM_VerificationToken,
    prisma_client: PrismaClient,
    table: "TableActions[prisma_models.LiteLLM_ObjectPermissionTable]",
) -> Mapping[str, object]:
    """Upsert the requested object permission row inside the caller's writer transaction."""
    upsert: Final = await _prepare_key_update_object_permission(
        data_json.get("object_permission"), existing_key_row, prisma_client
    )
    fields: Final = {k: v for k, v in data_json.items() if k != "object_permission"}
    if upsert is None:
        return MappingProxyType(fields)
    row: Final = await table.upsert(
        where={"object_permission_id": upsert.object_permission_id},
        data={"create": upsert.record, "update": upsert.record},
    )
    return MappingProxyType({**fields, "object_permission_id": row.object_permission_id})


async def _write_guarded_project_assignment(
    table: "TableActions[_KeyRowDumpable]",
    hashed_token: str,
    existing_key_row: LiteLLM_VerificationToken,
    data: Mapping[str, object],
) -> "_KeyRowDumpable | None":
    validated_models: Final[Sequence[str]] = (
        cast(  # cast-ok: LiteLLM_VerificationToken.models is a bare list
            "Sequence[str] | None", existing_key_row.models
        )
        or []
    )
    models_guard: Final[Mapping[str, object]] = (
        {"OR": [{"models": {"equals": list[str]()}}, {"models": {"equals": None}}]}
        if not validated_models
        else {"models": {"equals": validated_models}}
    )
    updated_count: Final = await table.update_many(
        where={
            "token": hashed_token,
            "project_id": None,
            "team_id": existing_key_row.team_id,
            **models_guard,
            "max_budget": existing_key_row.max_budget,
            "object_permission_id": existing_key_row.object_permission_id,
        },
        data=data,
    )
    if updated_count == 0:
        raise HTTPException(
            status_code=400,
            detail="Project assignment failed because the key was updated concurrently. Retry the request.",
        )
    return await table.find_unique(
        where={"token": hashed_token},
        include={"object_permission": True},
    )


async def _update_key_row_assigning_project(
    prisma_client: PrismaClient,
    key: str,
    non_default_values: Mapping[str, object],
    existing_key_row: LiteLLM_VerificationToken,
    guard: KeyUpdateGuard | None = None,
) -> _KeyUpdateResult:
    """Assign a project in one writer transaction, guarded on the key's validated state."""
    hashed_token: Final = _hash_token_if_needed(key)
    async with prisma_client.tx() as tx_ctx:
        tx: Final[_KeyUpdateTx] = cast(  # cast-ok: the transaction object exposes the same table actions
            "_KeyUpdateTx", tx_ctx
        )
        if guard is not None:
            await guard.lock_permission(tx, existing_key_row)
        update_values: Final[Mapping[str, object]] = await _apply_object_permission_update(
            data_json=non_default_values,
            existing_key_row=existing_key_row,
            prisma_client=prisma_client,
            table=tx.litellm_objectpermissiontable,
        )
        if guard is not None:
            await _lock_key_snapshot(tx, hashed_token, existing_key_row, guard)
        updated_row: Final = await _write_guarded_project_assignment(
            table=tx.litellm_verificationtoken,
            hashed_token=hashed_token,
            existing_key_row=existing_key_row,
            data=await rebase_budget_limits_update(
                tx,
                "LiteLLM_VerificationToken",
                hashed_token,
                existing_key_row.budget_limits,
                with_settings_updated_at(
                    prisma_client.jsonify_object(MappingProxyType({**update_values, "token": hashed_token}))
                ),
            ),
        )
    updated_data: Final[Mapping[str, object]] = (
        updated_row.model_dump() if updated_row is not None else MappingProxyType({})
    )
    result: Final[_KeyUpdateResult] = {"token": hashed_token, "data": updated_data}
    return result


async def _update_key_row_with_soft_budget(
    prisma_client: PrismaClient,
    key: str,
    data: UpdateKeyRequest,
    non_default_values: Mapping[str, object],
    existing_key_row: LiteLLM_VerificationToken,
    changed_by: str,
    expect_unassigned_project: bool = False,
    guard: KeyUpdateGuard | None = None,
) -> _KeyUpdateResult:
    hashed_token: Final = hash_token_if_needed(key)
    key_where: Final[_KeyRowWhere] = {"token": hashed_token}
    async with prisma_client.tx() as tx_ctx:
        tx: Final[_KeyUpdateTx] = cast(  # cast-ok: the transaction object exposes the same table actions
            "_KeyUpdateTx", tx_ctx
        )
        if guard is not None:
            await guard.lock_permission(tx, existing_key_row)
        update_input: Final[Mapping[str, object]] = (
            await _apply_object_permission_update(
                data_json=non_default_values,
                existing_key_row=existing_key_row,
                prisma_client=prisma_client,
                table=tx.litellm_objectpermissiontable,
            )
            if expect_unassigned_project
            else non_default_values
        )
        if guard is not None:
            await _guard_key_update(tx, hashed_token, existing_key_row, guard)
        update_values: Final = await _apply_soft_budget_update(
            data=data,
            non_default_values=update_input,
            db=tx,
            existing_key_row=existing_key_row,
            changed_by=changed_by,
        )
        include_object_permission: Final[prisma.types.LiteLLM_VerificationTokenInclude] = {"object_permission": True}
        update_payload: Final = await rebase_budget_limits_update(
            tx,
            "LiteLLM_VerificationToken",
            hashed_token,
            existing_key_row.budget_limits,
            with_settings_updated_at(
                prisma_client.jsonify_object(MappingProxyType({**update_values, "token": hashed_token}))
            ),
        )
        updated_row: Final = (
            await _write_guarded_project_assignment(
                table=tx.litellm_verificationtoken,
                hashed_token=hashed_token,
                existing_key_row=existing_key_row,
                data=update_payload,
            )
            if expect_unassigned_project
            else await tx.litellm_verificationtoken.update(
                where=key_where,
                data=update_payload,
                include=include_object_permission,
            )
        )
    updated_data: Final[Mapping[str, object]] = (
        updated_row.model_dump() if updated_row is not None else MappingProxyType({})
    )
    result: Final[_KeyUpdateResult] = {"token": hashed_token, "data": updated_data}
    return result


async def _write_key_update(
    prisma_client: PrismaClient,
    hashed_token: str,
    data: Mapping[str, object],
    existing_key_row: LiteLLM_VerificationToken,
    include: Mapping[str, object] | None = None,
    guard: KeyUpdateGuard | None = None,
    persist_rotation: "Callable[[Prisma | None], Awaitable[None]] | None" = None,
) -> "prisma_models.LiteLLM_VerificationToken | None":
    if guard is None and persist_rotation is not None:
        await persist_rotation(None)
    if guard is None and "budget_limits" not in data and "budget_duration" not in data:
        return await VerificationTokenRepository(prisma_client).table.update(
            where={"token": hashed_token}, data=data, include=include
        )
    # Budget one Prisma request for grace storage in addition to the guarded write.
    transaction: Final = (
        prisma_client.tx(timeout=GRANT_LOCK_WAIT + GRANT_TX_MARGIN + timedelta(seconds=30))
        if guard is not None and persist_rotation is not None
        else prisma_client.tx()
    )
    async with transaction as tx_ctx:
        tx: Final = cast("_KeyUpdateTx", tx_ctx)  # cast-ok: transaction exposes the same table actions
        if guard is not None:
            await guard.lock_permission(tx, existing_key_row)
            await _guard_key_update(tx, hashed_token, existing_key_row, guard)
            if persist_rotation is not None:
                await persist_rotation(tx_ctx)
        rebased: Final = await rebase_budget_limits_update(
            tx, "LiteLLM_VerificationToken", hashed_token, existing_key_row.budget_limits, data
        )
        return await tx.litellm_verificationtoken.update(where={"token": hashed_token}, data=rebased, include=include)


async def _update_key_row(
    prisma_client: PrismaClient,
    key: str,
    update_values: Mapping[str, object],
    existing_key_row: LiteLLM_VerificationToken,
    guard: KeyUpdateGuard | None = None,
) -> _KeyUpdateResult | None:
    if guard is not None or "budget_limits" in update_values or "budget_duration" in update_values:
        hashed_token: Final = hash_token_if_needed(key)
        updated: Final = await _write_key_update(
            prisma_client,
            hashed_token,
            with_settings_updated_at(prisma_client.jsonify_object({**update_values, "token": hashed_token})),
            existing_key_row,
            include={"object_permission": True},
            guard=guard,
        )
        return {"token": hashed_token, "data": updated.model_dump() if updated is not None else {}}
    key_update_data: Final = MappingProxyType({**update_values, "token": key})
    response: Final = await prisma_client.update_data(token=key, data=key_update_data)
    if response is None:
        return None
    return cast("_KeyUpdateResult", response)  # cast-ok: key update_data returns token and data


def _stored_budget_limits(key: LiteLLM_VerificationToken) -> Sequence[Mapping[str, object]] | None:
    return cast(  # cast-ok: the model types budget_limits as bare dicts
        "Sequence[Mapping[str, object]] | None", key.model_dump(include={"budget_limits"})["budget_limits"]
    )


async def _lock_key_snapshot(
    tx: _KeyUpdateTx, token: str, key: LiteLLM_VerificationToken, guard: KeyUpdateGuard
) -> None:
    current: Final = await tx.query_raw(
        grant_sql(
            tx,
            'SELECT 1 FROM {schema}."LiteLLM_VerificationToken" WHERE token = $1 '
            "AND object_permission_id IS NOT DISTINCT FROM $2::text FOR UPDATE",
        ),
        token,
        key.object_permission_id,
    )
    if not current:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail={"error": KEY_CHANGED})
    if guard.check_settings:
        locked: Final = await tx.litellm_verificationtoken.find_unique(where={"token": token})
        guard.check_key(key, locked)


async def _guard_key_update(
    tx: _KeyUpdateTx, token: str, key: LiteLLM_VerificationToken, guard: KeyUpdateGuard
) -> None:
    # Match the grant writer's permission-before-key lock order. A stale snapshot rolls back the upsert.
    upsert: Final = guard.permission
    if upsert is not None:
        await tx.litellm_objectpermissiontable.upsert(
            where={"object_permission_id": upsert.object_permission_id},
            data={"create": upsert.record, "update": upsert.record},
        )
    await _lock_key_snapshot(tx, token, key, guard)


async def _update_key_row_with_grants(
    prisma_client: PrismaClient,
    key: str,
    update_values: Mapping[str, object],
    existing_key_row: LiteLLM_VerificationToken,
    grant_write: KeyGrantUpdate,
) -> _KeyUpdateResult:
    hashed_token: Final = hash_token_if_needed(key)
    async with grant_transaction(prisma_client) as tx_ctx:
        tx: Final = cast("_KeyUpdateTx", tx_ctx)  # cast-ok: the transaction exposes the same table actions
        await grant_write.guard.lock_permission(tx, existing_key_row)
        await _lock_key_snapshot(tx, hashed_token, existing_key_row, grant_write.guard)
        object_permission_id: Final = await write_key_grants(
            tx_ctx, grant_write.intent, GrantOwner("key", hashed_token)
        )
        payload: Final = {**update_values, "token": hashed_token}
        updated: Final = await tx.litellm_verificationtoken.update(
            where={"token": hashed_token},
            data=await rebase_budget_limits_update(
                tx,
                "LiteLLM_VerificationToken",
                hashed_token,
                _stored_budget_limits(existing_key_row),
                with_settings_updated_at(
                    prisma_client.jsonify_object(
                        {**payload, "object_permission_id": object_permission_id} if object_permission_id else payload
                    )
                ),
            ),
            include={"object_permission": True},
        )
    return {"token": hashed_token, "data": updated.model_dump() if updated is not None else {}}


async def _commit_project_or_budget_update(
    prisma_client: PrismaClient,
    key: str,
    data: UpdateKeyRequest,
    update_fields: Mapping[str, object],
    upsert: ObjectPermissionUpsert | None,
    existing_key_row: LiteLLM_VerificationToken,
    changed_by: str,
    is_project_assignment: bool,
    guard: KeyUpdateGuard | None,
) -> tuple[Mapping[str, object], _KeyUpdateResult]:
    if "soft_budget" not in data.model_fields_set:
        return update_fields, await _update_key_row_assigning_project(
            prisma_client, key, update_fields, existing_key_row, guard
        )
    update_values: Final = await _write_prepared_key_update_object_permission(
        update_fields, None if is_project_assignment else upsert, prisma_client, guard
    )
    return update_values, await _update_key_row_with_soft_budget(
        prisma_client=prisma_client,
        key=key,
        data=data,
        non_default_values=update_values,
        existing_key_row=existing_key_row,
        changed_by=changed_by,
        expect_unassigned_project=is_project_assignment,
        guard=replace(guard, permission=None) if is_project_assignment and guard is not None else guard,
    )


async def _commit_key_update(
    prisma_client: PrismaClient,
    key: str,
    key_update_values: Mapping[str, object],
    upsert: ObjectPermissionUpsert | None,
    existing_key_row: LiteLLM_VerificationToken,
    grant_write: KeyGrantUpdate | KeyUpdateGuard | None,
) -> tuple[Mapping[str, object], _KeyUpdateResult | None]:
    if isinstance(grant_write, KeyGrantUpdate):
        written: Final = await _update_key_row_with_grants(
            prisma_client, key, key_update_values, existing_key_row, grant_write
        )
        return key_update_values, written
    update_values: Final = await _write_prepared_key_update_object_permission(
        key_update_values, upsert, prisma_client, grant_write
    )
    return update_values, await _update_key_row(prisma_client, key, update_values, existing_key_row, grant_write)


async def _check_customer_header_team_change(
    data: UpdateKeyRequest | RegenerateKeyRequest,
    existing: LiteLLM_VerificationToken,
    actor: UserAPIKeyAuth,
    prisma_client: PrismaClient | None,
) -> None:
    from litellm.proxy._types import REQUIRED_CUSTOMER_HEADERS_ADAPTER, REQUIRED_CUSTOMER_HEADERS_SETTING
    from litellm.proxy.proxy_server import user_api_key_cache

    if actor.user_role == LitellmUserRoles.PROXY_ADMIN or existing.team_id is None:
        return
    if "team_id" not in data.model_fields_set or data.team_id == existing.team_id:
        return
    team: Final = await get_team_object(
        team_id=existing.team_id,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        check_db_only=True,
    )
    metadata: Final = _METADATA_OBJECT.validate_python(getattr(team, "metadata", None) or {})
    required: Final = metadata.get(REQUIRED_CUSTOMER_HEADERS_SETTING)
    if required is not None and REQUIRED_CUSTOMER_HEADERS_ADAPTER.validate_python(required):
        raise HTTPException(
            status_code=403,
            detail={"error": "Only proxy admins can move a key out of a team with required_customer_headers."},
        )


def _enforce_key_semantic_cache_admin(caller: UserAPIKeyAuth, team: LiteLLM_TeamTable | None) -> None:
    if caller.user_role == LitellmUserRoles.PROXY_ADMIN or (team is not None and is_team_admin(caller, team)):
        return
    raise HTTPException(
        status_code=403,
        detail={"error": "Only proxy admins or the key's team admins can change metadata.cache_params."},
    )


async def _check_key_semantic_cache_update(
    data: UpdateKeyRequest | RegenerateKeyRequest,
    existing_key_row: LiteLLM_VerificationToken,
    caller: UserAPIKeyAuth,
    prisma_client: PrismaClient | None,
) -> None:
    from litellm.proxy.proxy_server import user_api_key_cache

    requested_metadata: Final = attribute_or_none(data, "metadata")
    stored_metadata: Final = attribute_or_none(existing_key_row, "metadata")
    if "metadata" not in data.model_fields_set or not semantic_cache_metadata_changed(
        requested_metadata, stored_metadata
    ):
        return
    if caller.user_role == LitellmUserRoles.PROXY_ADMIN:
        validate_semantic_cache_metadata(requested_metadata, stored_metadata)
        return
    existing_team: Final = existing_key_row.team_id
    target_team: Final = data.team_id if "team_id" in data.model_fields_set else existing_team
    for team_id in dict.fromkeys((existing_team, target_team)):
        _enforce_key_semantic_cache_admin(
            caller,
            (
                await get_team_object(
                    team_id=team_id,
                    prisma_client=prisma_client,
                    user_api_key_cache=user_api_key_cache,
                    check_db_only=True,
                )
                if team_id is not None
                else None
            ),
        )
    validate_semantic_cache_metadata(requested_metadata, stored_metadata)


async def prepare_key_update_data(
    data: UpdateKeyRequest | RegenerateKeyRequest,
    existing_key_row: LiteLLM_VerificationToken,
    *,
    prisma_client: PrismaClient | None = None,
    llm_router: Router | None = None,
    user_api_key_dict: UserAPIKeyAuth | None = None,
):
    if user_api_key_dict is not None:
        if data.allowed_ips is not None:
            resolve_key_allowed_ips(data.allowed_ips, user_api_key_dict)
        await _check_key_semantic_cache_update(data, existing_key_row, user_api_key_dict, prisma_client)
        raise_on_logging_credential_change(data.metadata, existing_key_row, user_api_key_dict)
        await _check_customer_header_team_change(data, existing_key_row, user_api_key_dict, prisma_client)
    if data.router_settings is not None or (
        "router_settings" not in data.model_fields_set
        and "team_id" in data.model_fields_set
        and data.team_id != existing_key_row.team_id
    ):
        effective_settings: Final = (
            data.router_settings
            if data.router_settings is not None
            else _StoredKeyRouterSettings.model_validate(existing_key_row, from_attributes=True).router_settings
        )
        await validate_router_settings_weights(
            effective_settings,
            team_id=data.team_id if "team_id" in data.model_fields_set else existing_key_row.team_id,
            prisma_client=prisma_client,
            llm_router=llm_router,
        )
    excluded_fields: Final = (
        frozenset({LENS_ENABLED_METADATA_KEY, "allowed_ips"})
        if data.allowed_ips is None
        else frozenset({LENS_ENABLED_METADATA_KEY})
    )
    data_json: Final[dict[str, object]] = data.model_dump(  # mutable-ok: update preparation enriches this payload
        exclude_unset=True, exclude=set(excluded_fields)
    )
    if (
        data.object_permission is not None
        and data.object_permission.auth_profile_grant_fields
        and data_json.get("object_permission") == {}
    ):
        data_json.pop("object_permission")
    if "metadata" in data_json:
        customer_binding: Final = validated_customer_key_metadata(
            data.metadata,
            _StoredKeyMetadata.model_validate(existing_key_row, from_attributes=True).metadata,
            user_api_key_dict,
        )
        data_json["metadata"] = dict(customer_binding) if customer_binding is not None else None
    if isinstance(data, UpdateKeyRequest) and "lens_enabled" in data.model_fields_set:
        stored_metadata: Final = _StoredKeyMetadata.model_validate(existing_key_row, from_attributes=True).metadata
        requested_metadata: Final = (
            _StoredKeyMetadata.model_validate(data_json).metadata if "metadata" in data_json else stored_metadata
        )
        data_json["metadata"] = {
            **(as_str_mapping(requested_metadata) or {}),
            LENS_ENABLED_METADATA_KEY: data.lens_enabled,
        }
    if (
        user_api_key_dict is not None
        and user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN
        and "metadata" in data_json
    ):
        sent_metadata: Final = as_str_mapping(_StoredKeyMetadata.model_validate(data_json).metadata)
        kept_metadata: Final = (
            keeping_lens_switch(
                sent_metadata,
                as_str_mapping(_StoredKeyMetadata.model_validate(existing_key_row, from_attributes=True).metadata),
            )
            if sent_metadata is not None
            else None
        )
        data_json["metadata"] = None if kept_metadata is None else dict(kept_metadata)
        raise_on_lens_switch_change(kept_metadata, existing_key_row, user_api_key_dict)
    data_json.pop("key", None)
    data_json.pop("new_key", None)
    data_json.pop("grace_period", None)  # Request-only param, not a DB column
    if _resends_stored_routes(data, existing_key_row):
        data_json.pop("allowed_routes", None)
    if _resends_stored_permissions(data, existing_key_row):
        data_json.pop("permissions", None)
    if (
        data.metadata is not None
        and data.metadata.get("service_account_id") is not None
        and (data.team_id or existing_key_row.team_id) is None
    ):
        raise HTTPException(
            status_code=400,
            detail="team_id is required for service account keys. Please specify `team_id` in the request body.",
        )
    non_default_values = {}
    # ADD METADATA FIELDS
    # Set Management Endpoint Metadata Fields
    for field in LiteLLM_ManagementEndpoint_MetadataFields_Premium:
        if getattr(data, field, None) is not None:
            set_object_metadata_field(
                object_data=data,
                field_name=field,
                value=attribute_or_none(data, field),
            )
    for k, v in data_json.items():
        if k in LiteLLM_ManagementEndpoint_MetadataFields or k in LiteLLM_ManagementEndpoint_MetadataFields_Premium:
            continue
        non_default_values[k] = v

    if "duration" in non_default_values:
        duration: Final = non_default_values.pop("duration")
        if duration is None or duration == "-1":
            # Set expires to None to indicate the key never expires
            non_default_values["expires"] = None
        elif duration and (isinstance(duration, str)) and len(duration) > 0:
            duration_s: Final = duration_in_seconds(duration=duration)
            expires: Final = datetime.now(timezone.utc) + timedelta(seconds=duration_s)
            non_default_values["expires"] = expires

    if "budget_duration" in non_default_values:
        budget_duration: Final = non_default_values.pop("budget_duration")
        if budget_duration is None:
            non_default_values["budget_duration"] = None
            non_default_values["budget_reset_at"] = None
        elif isinstance(budget_duration, str) and len(budget_duration) > 0:
            non_default_values["budget_duration"] = budget_duration
            if not keeps_budget_reset(
                budget_duration, existing_key_row.budget_duration, existing_key_row.budget_reset_at
            ):
                non_default_values["budget_reset_at"] = get_budget_reset_time(budget_duration=budget_duration)

    if "budget_limits" in non_default_values:
        requested_windows: Final = budget_limit_windows(data.budget_limits)
        if requested_windows:
            stored_windows: Final = stored_budget_windows(existing_key_row)
            non_default_values["budget_limits"] = json.dumps(
                [_window_with_reset_at(window, stored_windows) for window in requested_windows]
            )
        else:
            # [] / None clears the field; prisma-client-py has no DbNull
            # sentinel for Json? columns, so store the JSON literal null
            non_default_values["budget_limits"] = json.dumps(None)

    _metadata: Final = existing_key_row.metadata or {}

    # validate model_max_budget
    if "model_max_budget" in non_default_values:
        validate_model_max_budget(non_default_values["model_max_budget"])

    # Serialize router_settings to JSON if present
    if "router_settings" in non_default_values and non_default_values["router_settings"] is not None:
        non_default_values["router_settings"] = safe_dumps(non_default_values["router_settings"])

    non_default_values = prepare_metadata_fields(
        data=data,
        non_default_values=non_default_values,
        existing_metadata=_metadata,
        logging_references_approved=(
            user_api_key_dict is not None and data.metadata is not None and "logging" in data.metadata
        ),
    )

    return non_default_values


async def _prepare_key_update_object_permission(
    object_permission_data: object,
    existing_key_row: LiteLLM_VerificationToken,
    prisma_client: PrismaClient,
) -> ObjectPermissionUpsert | None:
    if object_permission_data is None:
        return None

    parsed_object_permission: Final[object] = (
        json.loads(object_permission_data) if isinstance(object_permission_data, str) else object_permission_data
    )
    permission_data: Final[dict[str, object]] = (
        TypeAdapter(dict[str, object]).validate_python(parsed_object_permission)
        if isinstance(parsed_object_permission, dict)
        else {}
    )
    upsert: Final = await prepare_object_permission_upsert(
        new_object_permission=permission_data,
        existing_object_permission_id=existing_key_row.object_permission_id,
        prisma_client=prisma_client,
    )
    # Do not replay a stale MCP scope when an independent permission (e.g. vector stores) changes.
    return ObjectPermissionUpsert(
        object_permission_id=upsert.object_permission_id,
        record={k: v for k, v in upsert.record.items() if k in permission_data or k == "object_permission_id"},
    )


async def _write_prepared_key_update_object_permission(
    data_json: Mapping[str, object],
    upsert: ObjectPermissionUpsert | None,
    prisma_client: PrismaClient,
    guard: KeyUpdateGuard | None = None,
) -> Mapping[str, object]:
    if upsert is None:
        return data_json
    if guard is not None:
        return {**data_json, "object_permission_id": upsert.object_permission_id}

    await ObjectPermissionRepository(prisma_client).table.upsert(
        where={"object_permission_id": upsert.object_permission_id},
        data={"create": upsert.record, "update": upsert.record},
    )
    return MappingProxyType({**data_json, "object_permission_id": upsert.object_permission_id})


def is_different_team(data: UpdateKeyRequest, existing_key_row: LiteLLM_VerificationToken) -> bool:
    if data.team_id is None:
        return False
    if existing_key_row.team_id is None:
        return True
    return data.team_id != existing_key_row.team_id


def _validate_max_budget(max_budget: float | None) -> None:
    """
    Validate that max_budget is not negative.

    Args:
        max_budget: The max_budget value to validate

    Raises:
        HTTPException: If max_budget is negative
    """
    if max_budget is not None and (not math.isfinite(max_budget) or max_budget < 0):
        raise HTTPException(
            status_code=400,
            detail={"error": f"max_budget must be a non-negative finite number. Received: {max_budget}"},
        )


async def _get_and_validate_existing_key(
    token: str | None, prisma_client: PrismaClient | None, key_alias: str | None = None
) -> LiteLLM_VerificationToken:
    """
    Get existing key from database and validate it exists.

    Args:
        token: The key token to look up
        prisma_client: Prisma client instance
        key_alias: Alias to look the key up by when token is not provided

    Returns:
        LiteLLM_VerificationToken: The existing key row

    Raises:
        ProxyException: 404 if key is not found, 400 if the alias matches multiple keys
    """
    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": "Database not connected"},
        )

    if token is not None:
        hashed_token: Final = hash_token_if_needed(token=token)

        existing_key_row: Final[LiteLLM_VerificationToken | None] = await _prisma_table(
            VerificationTokenRepository(prisma_client)
        ).find_unique(where={"token": hashed_token}, include={"object_permission": True})

        if existing_key_row is None:
            raise ProxyException(
                message="Key not found.",
                type=ProxyErrorTypes.not_found_error,
                param="key",
                code=status.HTTP_404_NOT_FOUND,
            )

        return existing_key_row

    if key_alias is None:
        raise ProxyException(
            message="either key or key_alias must be provided",
            type=ProxyErrorTypes.bad_request_error,
            param="key",
            code=status.HTTP_400_BAD_REQUEST,
        )

    rows: Sequence[LiteLLM_VerificationToken] = await _prisma_table(
        VerificationTokenRepository(prisma_client)
    ).find_many(where={"key_alias": key_alias}, take=2)

    if len(rows) == 0:
        raise ProxyException(
            message=f"Key not found. No key with key_alias='{key_alias}'.",
            type=ProxyErrorTypes.not_found_error,
            param="key_alias",
            code=status.HTTP_404_NOT_FOUND,
        )

    if len(rows) > 1:
        raise ProxyException(
            message=f"Multiple keys share key_alias='{key_alias}', so it cannot be used as an identifier.",
            type=ProxyErrorTypes.bad_request_error,
            param="key_alias",
            code=status.HTTP_400_BAD_REQUEST,
        )

    return rows[0]


def _resolve_token_to_update(data: UpdateKeyRequest, existing_key_row: LiteLLM_VerificationToken) -> str:
    if data.key is not None:
        return data.key
    if existing_key_row.token is None:
        raise ProxyException(
            message="Key not found.",
            type=ProxyErrorTypes.not_found_error,
            param="key",
            code=status.HTTP_404_NOT_FOUND,
        )
    return existing_key_row.token


async def _process_single_key_update(
    update_key_request: UpdateKeyRequest,
    user_api_key_dict: UserAPIKeyAuth,
    litellm_changed_by: str | None,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
    llm_router: Router | None,
    user_custom_key_update: Callable[..., Awaitable[Mapping[str, object]]] | None = None,
    existing_key_row: LiteLLM_VerificationToken | None = None,
    user_custom_key_policy: Callable[..., Awaitable[Mapping[str, object]]] | None = None,
) -> dict[str, object]:
    """
    Process a single key update with all validations and checks.

    This function encapsulates all the logic for updating a single key,
    including validation, permission checks, team checks, and database updates.

    Args:
        update_key_request: Fully-constructed UpdateKeyRequest for the target key
        user_api_key_dict: The authenticated user's API key info
        litellm_changed_by: Optional header for tracking who made the change
        prisma_client: Prisma client instance
        user_api_key_cache: User API key cache
        proxy_logging_obj: Proxy logging object
        llm_router: LLM router instance
        existing_key_row: Optional pre-fetched key row to avoid redundant lookups

    Returns:
        Dict containing the updated key information

    Raises:
        HTTPException: For various validation and permission errors
    """
    grants: Final = requested_key_update_grants(update_key_request, user_api_key_dict)
    # Validate max_budget
    _validate_max_budget(update_key_request.max_budget)
    validate_budget_duration(update_key_request.budget_duration)

    if existing_key_row is None:
        existing_key_row = await _get_and_validate_existing_key(
            token=update_key_request.key,
            prisma_client=prisma_client,
        )

    from litellm.proxy.proxy_server import premium_user

    await _validate_update_key_data(
        data=update_key_request,
        existing_key_row=existing_key_row,
        user_api_key_dict=user_api_key_dict,
        llm_router=llm_router,
        premium_user=premium_user,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
    )

    # Custom key update hook
    if user_custom_key_update is not None:
        if inspect.iscoroutinefunction(user_custom_key_update):
            result: Final = await user_custom_key_update(update_key_request)
        else:
            raise ValueError("user_custom_key_update must be a coroutine")
        decision: Final = result.get("decision", True)
        message: Final = result.get("message", "Authentication Failed - Custom Auth Rule")
        if not decision:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=message)

    # Enforce upperbound key params on update (don't fill defaults)
    _enforce_upperbound_key_params(update_key_request, fill_defaults=False, existing_key_row=existing_key_row)

    # Prepare update data
    non_default_values: Final[Mapping[str, object]] = cast(  # cast-ok: prepare_key_update_data returns a bare dict
        "Mapping[str, object]",
        await prepare_key_update_data(
            data=update_key_request,
            existing_key_row=existing_key_row,
            prisma_client=prisma_client,
            llm_router=llm_router,
            user_api_key_dict=user_api_key_dict,
        ),
    )

    await _enforce_custom_key_policy(
        hook=user_custom_key_policy,
        build_policy_request=lambda: _update_policy_request(
            operation="update",
            existing_key_row=existing_key_row,
            non_default_values=non_default_values,
            request=update_key_request,
        ),
    )

    # Update key in database
    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": "Database not connected"},
        )

    object_permission_upsert: Final = await _prepare_key_update_object_permission(
        object_permission_data=non_default_values.get("object_permission"),
        existing_key_row=existing_key_row,
        prisma_client=prisma_client,
    )
    key_update_values: Final = MappingProxyType(
        {field: value for field, value in non_default_values.items() if field != "object_permission"}
    )
    await _check_key_project_team_on_mutation(
        data=update_key_request,
        existing_key_row=existing_key_row,
        prisma_client=prisma_client,
    )
    grant_write: Final = await key_update_grant_write(
        prisma_client, grants, existing_key_row, non_default_values, object_permission_upsert
    )
    update_values, response = await _commit_key_update(
        prisma_client,
        cast("str", update_key_request.key),  # cast-ok: bulk requests contain the key resolved for this row
        key_update_values,
        object_permission_upsert,
        existing_key_row,
        grant_write,
    )

    # Permission row first: a key-object miss between the two evictions would re-cache stale grants
    await invalidate_cached_object_permissions(
        object_permission_ids=(
            existing_key_row.object_permission_id,
            update_values.get("object_permission_id"),
        ),
        user_api_key_cache=user_api_key_cache,
    )
    await delete_cache_key_object(
        hashed_token=hash_token_if_needed(update_key_request.key),
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )

    # After the key's own cache entry is dropped, so a failure here cannot leave the key
    # authenticating against the access groups it just lost.
    await sync_key_update_access_group_membership(
        prisma_client=prisma_client,
        key_token=hash_token_if_needed(
            _resolve_token_to_update(data=update_key_request, existing_key_row=existing_key_row)
        ),
        data=update_key_request,
        existing_key_row=existing_key_row,
    )

    # Trigger async hook
    asyncio.create_task(
        KeyManagementEventHooks.async_key_updated_hook(
            data=update_key_request,
            existing_key_row=existing_key_row,
            response=response,
            user_api_key_dict=user_api_key_dict,
            litellm_changed_by=litellm_changed_by,
        )
    )

    if response is None:
        raise ValueError("Failed to update key got response = None")

    # Extract and format updated key info
    updated_key_info = response.get("data", {})
    if hasattr(updated_key_info, "model_dump"):
        updated_key_info = updated_key_info.model_dump()
    elif hasattr(updated_key_info, "dict"):
        updated_key_info = updated_key_info.dict()

    updated_key_info.pop("token", None)

    return updated_key_info


async def _validate_mcp_servers_for_key_update(
    data: "UpdateKeyRequest",
    team_obj: Optional["LiteLLM_TeamTableCachedObj"],
    existing_key_row: LiteLLM_VerificationToken,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    is_proxy_admin: bool,
) -> ObjectPermissionDict | None:
    """Validate MCP servers in object_permission against the effective team."""
    effective_team_obj = team_obj
    # If team_id isn't being changed, resolve the existing key's team
    if effective_team_obj is None and existing_key_row.team_id:
        effective_team_obj = await get_team_object(
            team_id=existing_key_row.team_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            check_db_only=True,
        )
    object_permission_dict: Final = _object_permission_to_dict(data.object_permission)
    team_unchanged: Final = data.team_id is None or data.team_id == existing_key_row.team_id
    normalized_object_permission: Final = await validate_key_mcp_servers_against_team(
        object_permission=object_permission_dict,
        team_obj=effective_team_obj,
        prisma_client=prisma_client,
        is_proxy_admin=is_proxy_admin,
        existing_key_object_permission=existing_key_row.object_permission if team_unchanged else None,
    )
    await validate_key_search_tools_against_team(
        object_permission=object_permission_dict,
        team_obj=effective_team_obj,
        is_proxy_admin=is_proxy_admin,
    )
    await validate_key_vector_stores_against_team(
        object_permission=object_permission_dict,
        team_obj=effective_team_obj,
        is_proxy_admin=is_proxy_admin,
    )
    return normalized_object_permission


def _require_prisma_client(prisma_client: PrismaClient | None) -> PrismaClient:
    if prisma_client is None:
        raise HTTPException(status_code=500, detail={"error": "Database not connected"})
    return prisma_client


def _requested_end_user_budget_id(data: KeyRequestBase) -> str | None:
    """A ``metadata`` body replaces the stored metadata wholesale, so one without the field clears it."""
    if data.end_user_budget_id is not None:
        return data.end_user_budget_id
    if data.metadata is None:
        return None
    return get_key_end_user_budget_id(data.metadata) or ""


async def _validate_end_user_budget_id_change(
    requested_budget_id: str | None,
    existing_budget_id: str | None,
    user_api_key_dict: UserAPIKeyAuth,
    prisma_client: PrismaClient | None,
) -> None:
    """A key's default end-user budget overrides the proxy-wide one, so only proxy admins
    may change it, and a non-empty value must name an existing budget (empty clears it)."""
    if requested_budget_id is None or requested_budget_id == (existing_budget_id or ""):
        return
    if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN.value:
        forbidden_detail: Final = {"error": "Only proxy admins can set end_user_budget_id on a key."}
        raise HTTPException(status_code=403, detail=forbidden_detail)
    if requested_budget_id == "":
        return
    budget_row: Final = await validate_scalar_budget_attachment(
        _require_prisma_client(prisma_client), requested_budget_id
    )
    if budget_row is None:
        missing_detail: Final = {"error": f"end_user_budget_id={requested_budget_id} does not match any budget."}
        raise HTTPException(status_code=400, detail=missing_detail)


_GENERAL_SETTINGS: Final = TypeAdapter(dict[str, object])


def _general_settings() -> Mapping[str, object]:
    from litellm.proxy.proxy_server import (
        general_settings,  # pyright: ignore[reportUnknownVariableType]  # untyped module-level dict in proxy_server
    )

    return _GENERAL_SETTINGS.validate_python(general_settings)


async def _acting_as_team_admin_for_key_update(
    data: UpdateKeyRequest,
    existing_key_row: LiteLLM_VerificationToken,
    user_api_key_dict: UserAPIKeyAuth,
    checked_prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
    is_proxy_admin: bool,
) -> bool:
    """Whether the caller acts as a team admin on another member's team key.

    Raises 403 when the caller administers the key's team but the request edits fields
    outside the member_key_budgets permission (or that permission is disabled).
    """
    if (
        is_proxy_admin
        or existing_key_row.team_id is None
        or existing_key_row.user_id is None
        or existing_key_row.user_id == user_api_key_dict.user_id
    ):
        return False
    team_for_grant: Final = await get_team_object(
        team_id=existing_key_row.team_id,
        prisma_client=checked_prisma_client,
        user_api_key_cache=user_api_key_cache,
        check_db_only=True,
    )
    if not is_team_admin(user_api_key_dict=user_api_key_dict, team_obj=team_for_grant):
        return False
    team_admin_key_request_or_raise(
        team_admin_key_edit_verdict(
            data=data,
            existing=existing_key_row,
            enabled=team_admin_may_edit_member_key_budgets(_general_settings()),
        )
    )
    return True


def _caller_created_and_owns_key(key_row: LiteLLM_VerificationToken, user_api_key_dict: UserAPIKeyAuth) -> bool:
    """
    Personal-key bypass: the caller both created the key AND still owns it. Checking only created_by would let a
    demoted admin who created a key for another user keep editing it without admin rights after it was reassigned.
    """
    return (
        user_api_key_dict.user_id is not None
        and key_row.created_by == user_api_key_dict.user_id
        and key_row.user_id == user_api_key_dict.user_id
    )


async def _require_regenerate_budget_change_rights(
    update_request: UpdateKeyRequest,
    key_in_db: LiteLLM_VerificationToken,
    user_api_key_dict: UserAPIKeyAuth,
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
) -> None:
    budget_change: Final = classify_key_budget_change(data=update_request, existing=key_in_db)
    if isinstance(budget_change, KeyBudgetUnchanged):
        return
    if _caller_created_and_owns_key(key_in_db, user_api_key_dict) and await _owner_may_change_key_budget(
        budget_change=budget_change,
        data=update_request,
        existing_key_row=key_in_db,
        user_api_key_dict=user_api_key_dict,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
    ):
        return
    await _check_key_admin_access(
        user_api_key_dict=user_api_key_dict,
        hashed_token=key_in_db.token,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        route="/key/regenerate (max_budget/spend)",
    )


async def _owner_may_change_key_budget(
    budget_change: KeyBudgetChange,
    data: UpdateKeyRequest,
    existing_key_row: LiteLLM_VerificationToken,
    user_api_key_dict: UserAPIKeyAuth,
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
) -> bool:
    """
    Whether the key's owner may make this budget change without admin rights, per
    general_settings.self_serve_budget_policy. `ceiling` lets the owner loosen only when they
    could have created the key with the new budget anyway (same generate permissions and
    delegation ceiling as /key/generate). Team and org admins answer False on a loosen so they
    keep the admin path, which has no ceiling.
    """
    policy: Final = resolve_self_serve_budget_policy(_general_settings())
    if policy == "disabled":
        return False
    match budget_change:
        case KeyBudgetUnchanged() | KeyBudgetTightened():
            return True
        case KeyBudgetAdminOnly():
            return False
        case KeyBudgetLoosened():
            if policy == "lower_only":
                return False
            team_id: Final = data.team_id if "team_id" in data.model_fields_set else existing_key_row.team_id
            team_table: Final = (
                None
                if team_id is None
                else await get_team_object(
                    team_id=team_id,
                    prisma_client=prisma_client,
                    user_api_key_cache=user_api_key_cache,
                )
            )
            if team_table is not None and await get_team_access().allows(
                user_api_key_dict, team_table, TEAM_OR_ORG_ADMIN
            ):
                return False
            if not _caller_may_generate_key(team_table=team_table, user_api_key_dict=user_api_key_dict):
                return False
            effective: Final = effective_key_budget(data=data, existing=existing_key_row)
            upperbound: Final = litellm.upperbound_key_generate_params
            if effective.max_budget is None and upperbound is not None and upperbound.max_budget is not None:
                return False
            _enforce_budget_delegation_ceiling(
                requested_max_budget=effective.max_budget,
                requested_team_id=team_id,
                budget_limits=effective.budget_limits,
                team_table=team_table,
                user_api_key_dict=user_api_key_dict,
            )
            return True


def _stored_budget_throttle(key_row: object) -> object:
    metadata: Final[object] = getattr(key_row, "metadata", None)
    return metadata.get(BUDGET_THROTTLE_METADATA_KEY) if isinstance(metadata, dict) else None  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # stored metadata is a bare dict


async def _validate_update_key_data(
    data: UpdateKeyRequest,
    existing_key_row: LiteLLM_VerificationToken,
    user_api_key_dict: UserAPIKeyAuth,
    llm_router: Router | None,
    premium_user: bool,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
) -> None:
    """Validate permissions and constraints for key update."""
    checked_prisma_client: Final = _require_prisma_client(prisma_client)

    # Reject NaN/±inf spend before it can reach the DB / spend counter.
    validate_finite_spend(data.spend)
    validate_budget_duration(data.budget_duration)

    _is_proxy_admin: Final = user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value

    _enforce_allowed_routes_update_permission(
        data=data,
        existing_key_row=existing_key_row,
        user_api_key_dict=user_api_key_dict,
    )
    check_allowed_passthrough_routes_caller_permission(data, user_api_key_dict)
    if not _resends_stored_permissions(data, existing_key_row):
        check_permissions_caller_permission(
            data=data,
            user_api_key_dict=user_api_key_dict,
        )
    check_disable_global_guardrails_caller_permission(
        data.disable_global_guardrails,
        data.metadata,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # request models declare `metadata` as bare dict
        user_api_key_dict,
        existing_metadata=existing_key_row.metadata,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # LiteLLM_VerificationToken.metadata is a bare dict
    )

    _validate_caller_can_change_key_ownership(
        data=data,
        existing_key_row=existing_key_row,
        user_api_key_dict=user_api_key_dict,
    )

    is_project_change: Final = "project_id" in data.model_fields_set and data.project_id != existing_key_row.project_id

    acting_as_team_admin: Final = await _acting_as_team_admin_for_key_update(
        data=data,
        existing_key_row=existing_key_row,
        user_api_key_dict=user_api_key_dict,
        checked_prisma_client=checked_prisma_client,
        user_api_key_cache=user_api_key_cache,
        is_proxy_admin=_is_proxy_admin,
    )

    common_key_access_checks(
        user_api_key_dict=user_api_key_dict,
        data=data,
        user_id=user_api_key_dict.user_id if acting_as_team_admin else existing_key_row.user_id,
        llm_router=llm_router,
        premium_user=premium_user,
    )

    await TeamMemberPermissionChecks.can_team_member_execute_key_management_endpoint(
        user_api_key_dict=user_api_key_dict,
        route=KeyManagementRoutes.KEY_UPDATE,
        prisma_client=checked_prisma_client,
        existing_key_row=existing_key_row,
        user_api_key_cache=user_api_key_cache,
    )

    # Cross-key authorization. Previously only gated on max_budget/spend
    # changes, which let a non-admin blanket-rewrite any OTHER field on
    # any key (models, alias, metadata, tpm_limit, rpm_limit,
    # allowed_routes, guardrails, blocked, duration, permissions, …) as
    # long as they avoided budget/spend.
    #
    # Policy:
    # - Key owner (same user_id): may update non-budget fields on their
    #   own key without the admin check.
    # - Team member with /key/update grant (on a team key): may update
    #   non-budget fields. Team membership + permission is already
    #   enforced by can_team_member_execute_key_management_endpoint
    #   above, which raises 401 for non-members or members without the
    #   grant — so reaching this point on a team key means the caller
    #   was authorized via member_permissions. This preserves the
    #   documented member_permissions feature while still blocking the
    #   cross-org attack (an outside org admin is not a member of the
    #   victim team and gets rejected at the earlier check).
    # - Anyone else (non-PROXY_ADMIN, not the owner, not a team member
    #   on a team key): must pass _check_key_admin_access (PROXY_ADMIN
    #   / key-owner / team-admin / org-admin of the key).
    # - max_budget / budget_limits: admin check unless
    #   general_settings.self_serve_budget_policy lets the key owner make the
    #   change (_owner_may_change_key_budget).
    # - soft_budget: admin check, since it writes the key's budget row,
    #   which can be a shared /budget/new tier.
    # - spend gates on presence alone (not a value diff): the DB spend
    #   lags the live cross-pod counter, so letting an "unchanged" spend
    #   through the non-admin path would let a key owner / team member
    #   overwrite the live counter below real usage and silently weaken
    #   enforcement.
    budget_change: Final = classify_key_budget_change(data=data, existing=existing_key_row)
    _is_budget_change: Final = not isinstance(budget_change, KeyBudgetUnchanged)

    _existing_metadata: Final = getattr(existing_key_row, "metadata", None)
    enforce_budget_throttle_is_admin_only(
        data=data, stored_throttle=_stored_budget_throttle(existing_key_row), user_api_key_dict=user_api_key_dict
    )

    await _validate_end_user_budget_id_change(
        requested_budget_id=_requested_end_user_budget_id(data),
        existing_budget_id=get_key_end_user_budget_id(
            _existing_metadata if isinstance(_existing_metadata, dict) else None
        ),
        user_api_key_dict=user_api_key_dict,
        prisma_client=checked_prisma_client,
    )
    await validate_scalar_budget_attachment(checked_prisma_client, data.budget_id)

    enforce_output_token_estimates_are_admin_only(
        data=data,
        existing_metadata=_existing_metadata if isinstance(_existing_metadata, dict) else None,
        user_api_key_dict=user_api_key_dict,
        entity="key",
    )
    enforce_batch_limits_are_admin_only(
        data=data,
        existing_metadata=_existing_metadata if isinstance(_existing_metadata, dict) else None,
        user_api_key_dict=user_api_key_dict,
        entity="key",
    )
    raise_on_key_config_model_list_change(data.config, existing_key_row.config, user_api_key_dict)
    enforce_vector_store_index_grants_are_admin_only(
        data=data,
        top_level_grants=data.allowed_vector_store_indexes,
        existing_metadata=_existing_metadata if isinstance(_existing_metadata, dict) else None,  # pyright: ignore[reportUnknownArgumentType]  # stored metadata is a bare dict
        user_api_key_dict=user_api_key_dict,
        entity="key",
    )

    caller_is_creator: Final = _caller_created_and_owns_key(existing_key_row, user_api_key_dict)
    # Team keys: can_team_member_execute_key_management_endpoint (called above)
    # already validated team membership + /key/update permission and would have
    # raised if the caller lacked it.  Reaching this point on a team key for a
    # non-budget change means the caller was authorized — skip the redundant
    # _check_key_admin_access that would otherwise require team/org admin status.
    _key_is_team_key: Final = getattr(existing_key_row, "team_id", None) is not None
    budget_change_allowed: Final = not _is_budget_change or (
        caller_is_creator
        and await _owner_may_change_key_budget(
            budget_change=budget_change,
            data=data,
            existing_key_row=existing_key_row,
            user_api_key_dict=user_api_key_dict,
            prisma_client=checked_prisma_client,
            user_api_key_cache=user_api_key_cache,
        )
    )
    can_skip_admin_check: Final = (
        (caller_is_creator or _key_is_team_key) and budget_change_allowed and not is_project_change
    )
    if (not _is_proxy_admin) and not can_skip_admin_check:
        hashed_key: Final = existing_key_row.token
        await _check_key_admin_access(
            user_api_key_dict=user_api_key_dict,
            hashed_token=hashed_key,
            prisma_client=checked_prisma_client,
            user_api_key_cache=user_api_key_cache,
            route=("/key/update (max_budget/spend)" if _is_budget_change else "/key/update"),
        )
    await _validate_project_assignment(
        data=data,
        existing_key_row=existing_key_row,
        prisma_client=checked_prisma_client,
        user_api_key_cache=user_api_key_cache,
    )
    check_denied_passthrough_routes_caller_permission(
        data,
        user_api_key_dict,
        existing_metadata=existing_key_row.metadata,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # LiteLLM_VerificationToken.metadata is a bare dict
    )
    await validate_guardrail_names(
        data.guardrails,
        data.metadata,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # request models declare `metadata` as bare dict
        existing_key_row.metadata,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # LiteLLM_VerificationToken.metadata is a bare dict
        checked_prisma_client,
        license_first=True,
    )

    # Check team limits if key has a team_id (from request or existing key)
    team_obj: LiteLLM_TeamTableCachedObj | None = None
    _team_id_to_check: Final = data.team_id or getattr(existing_key_row, "team_id", None)
    if _team_id_to_check is not None:
        team_obj = await get_team_object(
            team_id=_team_id_to_check,
            prisma_client=checked_prisma_client,
            user_api_key_cache=user_api_key_cache,
            check_db_only=True,
        )

        # Validate team exists when non-admin sets a new team_id (LIT-1884)
        if team_obj is None and data.team_id is not None and not _is_proxy_admin:
            raise HTTPException(
                status_code=400,
                detail=f"Team not found for team_id={data.team_id}. Non-admin users cannot set keys to non-existent teams.",
            )

        if team_obj is not None:
            await _check_team_key_limits(
                team_table=team_obj,
                data=data,
                prisma_client=checked_prisma_client,
            )

    TeamMemberPermissionChecks.enforce_member_can_assign_access_groups(
        user_api_key_dict=user_api_key_dict,
        team_table=team_obj,
        access_group_ids=data.access_group_ids,
    )

    # Validate key against project limits if project_id is being set
    _project_id_to_check: Final = (
        data.project_id if "project_id" in data.model_fields_set else existing_key_row.project_id
    )
    if _project_id_to_check is not None and (data.models is not None or data.max_budget is not None):
        await _check_project_key_limits(
            project_id=_project_id_to_check,
            data=data,
            prisma_client=checked_prisma_client,
            user_api_key_cache=user_api_key_cache,
        )

    # When the caller asks to change the key's organization_id, require that
    # they are a member of (or a proxy admin over) the target organization.
    # Without this gate, any caller could assign their key to an arbitrary
    # organization_id by passing it in the request body — VERIA-55 secondary
    # IDOR. The check mirrors the membership rule already used on the
    # `/key/list` filter path in `validate_key_list_check`.
    _existing_org_id: Final = getattr(existing_key_row, "organization_id", None)
    if data.organization_id is not None and data.organization_id != _existing_org_id and not _is_proxy_admin:
        await _validate_caller_can_assign_key_org(
            user_api_key_dict=user_api_key_dict,
            organization_id=data.organization_id,
            prisma_client=checked_prisma_client,
        )

    # Check org key limits only when throughput-related fields or organization_id change
    _org_id_to_check: Final = data.organization_id or _existing_org_id
    _throughput_fields_changed: Final = (
        data.organization_id is not None
        or data.tpm_limit is not None
        or data.rpm_limit is not None
        or data.tpm_limit_type is not None
        or data.rpm_limit_type is not None
    )
    if _org_id_to_check is not None and _throughput_fields_changed:
        org_table: Final = await get_org_object(
            org_id=_org_id_to_check,
            user_api_key_cache=user_api_key_cache,
            prisma_client=checked_prisma_client,
        )
        if org_table is None:
            raise HTTPException(
                status_code=400,
                detail=f"Organization not found for organization_id={_org_id_to_check}",
            )
        await _check_org_key_limits(
            org_table=org_table,
            data=data,
            prisma_client=checked_prisma_client,
        )

    # if team change - check if this is possible
    if is_different_team(data=data, existing_key_row=existing_key_row):
        if llm_router is None:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "LLM router not found. Please set it up by passing in a valid config.yaml or adding models via the UI."
                },
            )
        if team_obj is None:
            raise HTTPException(
                status_code=500,
                detail={"error": "Team object not found for team change validation"},
            )
        await validate_key_team_change(
            key=existing_key_row,
            team=team_obj,
            change_initiated_by=user_api_key_dict,
            llm_router=llm_router,
        )

    # Validate MCP servers in object_permission against the effective team
    if data.object_permission is not None:
        normalized_object_permission: Final = await _validate_mcp_servers_for_key_update(
            data=data,
            team_obj=team_obj,
            existing_key_row=existing_key_row,
            prisma_client=checked_prisma_client,
            user_api_key_cache=user_api_key_cache,
            is_proxy_admin=_is_proxy_admin,
        )
        if normalized_object_permission is not None:
            data.object_permission = LiteLLM_ObjectPermissionBase.model_validate(
                {**normalized_object_permission, **data.object_permission.auth_profile_grant_fields}
            )


FLEET_KEY_PAGE_SIZE: Final = 500


@router.get("/key/fleet/list", include_in_schema=False, tags=["key management"])
async def fleet_key_list(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    after: str | None = None,
) -> RegionalFleetKeyPage:
    from litellm.proxy.proxy_server import prisma_client

    if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(status_code=403, detail="Only proxy admins can list fleet keys.")
    if prisma_client is None:
        raise HTTPException(status_code=503, detail="Database not connected.")
    rows: Final = await _writer_verification_token_table(prisma_client).find_many(
        where={"key_id": {"not": None, **({"gt": after} if after is not None else {})}},
        order={"key_id": "asc"},
        take=FLEET_KEY_PAGE_SIZE + 1,
    )
    page: Final = tuple(
        RegionalFleetKeyRef(key_id=row.key_id, key_alias=row.key_alias)
        for row in rows[:FLEET_KEY_PAGE_SIZE]
        if row.key_id is not None
    )
    return RegionalFleetKeyPage(
        keys=page, next_after=page[-1].key_id if len(rows) > FLEET_KEY_PAGE_SIZE and page else None
    )


@router.get("/key/fleet/info", include_in_schema=False, tags=["key management"])
async def fleet_key_info(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    key_alias: str | None = None,
    key_id: str | None = None,
) -> RegionalFleetKey:
    from litellm.proxy.proxy_server import prisma_client

    if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(status_code=403, detail="Only proxy admins can read fleet key limits.")
    if (key_alias is None) == (key_id is None):
        raise HTTPException(status_code=400, detail="Specify exactly one regional key selector.")
    if prisma_client is None:
        raise HTTPException(status_code=503, detail="Database not connected.")
    where: Final = {"key_alias": key_alias} if key_alias is not None else {"key_id": key_id}
    rows: Final = await _writer_verification_token_table(prisma_client).find_many(where=where, take=2)
    if not rows:
        raise HTTPException(status_code=404, detail="Regional key not found.")
    row: Final = rows[0]
    if len(rows) != 1 or row.key_id is None:
        raise HTTPException(status_code=409, detail="Regional key requires one exact match with a stable ID.")
    return RegionalFleetKey(
        key_id=row.key_id,
        models=tuple(row.models),
        tpm_limit=row.tpm_limit,
        rpm_limit=row.rpm_limit,
        max_budget=row.max_budget,
    )


@router.post("/key/fleet/delete", include_in_schema=False, tags=["key management"], status_code=204)
async def fleet_key_delete(
    data: RegionalFleetKeySelector,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    litellm_changed_by: Annotated[str | None, Header()] = None,
) -> Response:
    """Delete the key with this stable ID, succeeding when it is already gone."""
    from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

    if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(status_code=403, detail="Only proxy admins can delete fleet keys.")
    if prisma_client is None:
        raise HTTPException(status_code=503, detail="Database not connected.")
    row: Final = await _writer_verification_token_table(prisma_client).find_unique(where={"key_id": data.key_id})
    if row is None:
        return Response(status_code=204)
    deleted, keys_being_deleted = await delete_verification_tokens(
        tokens=[row.token],
        user_api_key_cache=user_api_key_cache,
        user_api_key_dict=user_api_key_dict,
        litellm_changed_by=litellm_changed_by,
    )
    await KeyManagementEventHooks.async_key_deleted_hook(
        data=KeyRequest(keys=[row.token]),
        keys_being_deleted=keys_being_deleted,
        user_api_key_dict=user_api_key_dict,
        litellm_changed_by=litellm_changed_by,
        response=deleted or {},
    )
    return Response(status_code=204)


async def _select_fleet_key(
    key_id: str, data: UpdateKeyRequest, prisma_client: PrismaClient | None, actor: UserAPIKeyAuth
) -> LiteLLM_VerificationToken:
    if actor.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(status_code=403, detail="Only proxy admins can update fleet key limits.")
    managed_fields: Final = data.model_fields_set - {"fleet_key_id"}
    if not managed_fields or not managed_fields <= FleetKeyLimits.model_fields.keys():
        raise HTTPException(status_code=400, detail="Only fleet-managed key limits may be updated.")
    if "models" in managed_fields and data.models is None:
        raise HTTPException(status_code=400, detail="Only fleet-managed key limits may be updated.")
    if prisma_client is None:
        raise HTTPException(status_code=503, detail="Database not connected.")
    row: Final = await _writer_verification_token_table(prisma_client).find_unique(
        where={"key_id": key_id}, include={"object_permission": True}
    )
    if row is None:
        raise HTTPException(status_code=404, detail="Regional key not found.")
    return LiteLLM_VerificationToken.model_validate(row, from_attributes=True)


@router.post("/key/update", tags=["key management"], dependencies=[Depends(user_api_key_auth)])
@management_endpoint_wrapper
async def update_key_fn(
    request: Request,
    data: UpdateKeyRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    litellm_changed_by: str | None = Header(
        None,
        description="The litellm-changed-by header enables tracking of actions performed by authorized users on behalf of other users, providing an audit trail for accountability",
    ),
):
    """
    Update an existing API key's parameters.

    The body is a merge patch: a field left out keeps its stored value, and on the key's own columns
    an explicit null clears it. The metadata-backed fields below are the exception, merging into the
    stored metadata instead: passing one as null leaves it unchanged, while `metadata` itself
    replaces the stored metadata wholesale.

    Parameters:
    - key: Optional[str] - The key to update. Either key or key_alias must be provided.
    - key_alias: Optional[str] - User-friendly key alias. If key is omitted, also identifies the key to update (must match exactly one key, same as /key/delete's key_aliases)
    - fleet_key_id: str | None - Proxy-admin-only regional ID selector for fleet limit updates.
      Do not combine it with key or key_alias.
    - user_id: Optional[str] - User ID associated with key
    - team_id: Optional[str] - Team ID associated with key
    - agent_id: Optional[str] - The agent id associated with the key.
    - project_id: Optional[str] - Omit to retain the project, send null to detach, or send a project id to assign an unassigned key to a project on the key's team. Moving a key between projects is rejected.
    - organization_id: Optional[str] - The organization id of the key.
    - budget_id: Optional[str] - The budget id associated with the key. Created by calling `/budget/new`.
    - end_user_budget_id: Optional[str] - Proxy admin only. Budget id applied to end users first seen through this key that carry no budget of their own. Omit to keep the current value, pass an empty string to clear it.
    - models: Optional[list] - Model_name's a user is allowed to call
    - tags: Optional[List[str]] - Tags for organizing keys (Enterprise only)
    - prompts: Optional[List[str]] - List of prompts that the key is allowed to use.
    - enforced_params: Optional[List[str]] - List of enforced params for the key (Enterprise only). [Docs](https://docs.litellm.ai/docs/enterprise#governance-and-cost)
    - spend: Optional[float] - Amount spent by key
    - max_budget: Optional[float] - Max budget for key
    - model_max_budget: Optional[Dict[str, BudgetConfig]] - Model-specific budgets keyed by model name, `*` pattern like "claude-opus*", or model access group, e.g. {"gpt-4": {"budget_limit": 0.0005, "time_period": "30d"}}
    - budget_fallbacks: Optional[Dict[str, List[str]]] - Per-model fallback chain tried in order when that model's own `model_max_budget` is exceeded, e.g. {"gpt-4o": ["gpt-4o-mini"]}.
    - budget_duration: Optional[str] - Budget reset period ("30d", "1h", etc.)
    - soft_budget: Optional[float] - Soft budget limit (warning vs. hard stop). Will trigger a slack alert when this soft budget is reached. Set to null to remove the soft budget.
    - max_parallel_requests: Optional[int] - Rate limit for parallel requests
    - metadata: Optional[dict] - Metadata for key. Example {"team": "core-infra", "app": "app2"}
    - tpm_limit: Optional[int] - Tokens per minute limit
    - rpm_limit: Optional[int] - Requests per minute limit
    - tpd_limit: Optional[int] - Tokens per day limit, charged by batch submissions instead of tpm_limit/rpm_limit
    - model_rpm_limit: Optional[dict] - Model-specific RPM limits {"gpt-4": 100, "claude-v1": 200}
    - mcp_rpm_limit: Optional[dict] - Per-MCP-server RPM limits, keyed by MCP server name {"github": 100, "slack": 200}
    - tag_rpm_limit: Optional[dict] - Per-request-tag RPM limits, keyed by request tag {"cell-1": 1000, "cell-2": 500}. Each tag gets an independent counter; absent tags fall back to the key-level rpm limit.
    - model_tpm_limit: Optional[dict] - Model-specific TPM limits {"gpt-4": 100000, "claude-v1": 200000}
    - default_estimated_output_tokens: Optional[int] - Proxy admin only. Expected output tokens reserved for TPM limiting when a request omits max_tokens. Positive integer.
    - default_estimated_output_tokens_per_model: Optional[dict] - Proxy admin only. Per-model override of the above {"gpt-4": 4096, "gpt-3.5-turbo": 1024}
    - tpm_limit_type: Optional[str] - TPM rate limit type - "best_effort_throughput", "guaranteed_throughput", or "dynamic"
    - rpm_limit_type: Optional[str] - RPM rate limit type - "best_effort_throughput", "guaranteed_throughput", or "dynamic"
    - allowed_cache_controls: Optional[list] - List of allowed cache control values
    - duration: Optional[str] - Key validity duration ("30d", "1h", etc.), null to never expire, or "-1" to never expire (deprecated, use null)
    - permissions: Optional[dict] - Key-specific permissions
    - send_invite_email: Optional[bool] - Send invite email to user_id
    - guardrails: Optional[List[str]] - List of active guardrails for the key
    - policies: Optional[List[str]] - List of policy names to apply to the key. Policies define guardrails, conditions, and inheritance rules.
    - disable_global_guardrails: Optional[bool] - Whether to disable global guardrails for the key. Proxy admin only.
    - throttle_on_budget_exceeded: Optional[bool] - When the key exceeds its max_budget, throttle its tpm/rpm to the global budget_exceeded_throttle_percentage instead of blocking the key entirely.
    - enable_prompt_caching: Optional[bool] - Auto-inject prompt caching breakpoints (Anthropic cache_control markers) on requests made with this key. Supported Claude models on Anthropic, Bedrock, Vertex AI, and Azure AI only.
    - prompts: Optional[List[str]] - List of prompts that the key is allowed to use.
    - blocked: Optional[bool] - Whether the key is blocked
    - aliases: Optional[dict] - Model aliases for the key - [Docs](https://litellm.vercel.app/docs/proxy/virtual_keys#model-aliases)
    - config: Optional[dict] - [DEPRECATED PARAM] Key-specific config.
    - temp_budget_increase: Optional[float] - Temporary budget increase for the key (Enterprise only).
    - temp_budget_expiry: Optional[str] - Expiry time for the temporary budget increase (Enterprise only).
    - allowed_ips: Optional[list[str]] - Omit or pass null to keep the list. Only proxy admins may clear it.
      Restricted non-admin callers may set a list within their own.
    - allowed_routes: Optional[list] - List of allowed routes for the key. Store the actual route or store a wildcard pattern for a set of routes. Example - ["/chat/completions", "/embeddings", "/keys/*"]
    - allowed_passthrough_routes: Optional[list] - List of allowed pass through routes for the key. Store the actual route or store a wildcard pattern for a set of routes. Example - ["/my-custom-endpoint"]. Use this instead of allowed_routes, if you just want to specify which pass through routes the key can access, without specifying the routes. If allowed_routes is specified, allowed_passthrough_routes is ignored.
    - denied_passthrough_routes: Optional[list] - List of pass through routes the key may not call, even if allowed by `allowed_passthrough_routes` or `allowed_routes`. Matches exact paths, path prefixes, and trailing `*` wildcards. Applies together with the team's `denied_passthrough_routes`. Example - ["/my-custom-endpoint/admin"].
    - prompts: Optional[List[str]] - List of allowed prompts for the key. If specified, the key will only be able to use these specific prompts.
    - object_permission: Optional[LiteLLM_ObjectPermissionBase] - key-specific object permission. Example - {"vector_stores": ["vector_store_1", "vector_store_2"], "agents": ["agent_1", "agent_2"], "agent_access_groups": ["dev_group"]}. IF null or {} then no object permission.
    - auto_rotate: Optional[bool] - Whether this key should be automatically rotated
    - rotation_interval: Optional[str] - How often to rotate this key (e.g., '30d', '90d'). Required if auto_rotate=True
    - allowed_vector_store_indexes: Optional[List[dict]] - List of allowed vector store indexes for the key. Example - [{"index_name": "my-index", "index_permissions": ["write", "read"]}]. If specified, the key will only be able to use these specific vector store indexes. Only a proxy admin can set or change it. Create index, using `/v1/indexes` endpoint.
    - router_settings: Optional[UpdateRouterConfig] - key-specific router settings. Example - {"model_group_retry_policy": {"gpt-4": {"RateLimitErrorRetries": 5}}}. IF null or {} then no router settings.
    - access_group_ids: Optional[List[str]] - List of access group IDs to associate with the key. Access groups define which models a key can access. Example - ["access_group_1", "access_group_2"].
    - budget_limits: Optional[list] - List of concurrent budget windows for the key. Each window specifies a budget_limit, time_period, and optional budget_duration. Example - [{"budget_limit": 10.0, "time_period": "1d"}, {"budget_limit": 50.0, "time_period": "7d"}].
    - lens_enabled: Optional[bool] - Whether this key's requests are sent to Lens. `null` inherits the team default, which is on when unset.

    Example:
    ```bash
    curl --location 'http://0.0.0.0:4000/key/update' \
    --header "Authorization: Bearer $LITELLM_MASTER_KEY" \
    --header 'Content-Type: application/json' \
    --data '{
        "key": "sk-<your-virtual-key>",
        "key_alias": "my-key",
        "user_id": "user-1234",
        "team_id": "team-1234",
        "max_budget": 100,
        "metadata": {"any_key": "any-val"},
    }'
    ```
    """
    from litellm.proxy import proxy_server
    from litellm.proxy.proxy_server import (
        litellm_proxy_admin_name,
        llm_router,
        premium_user,
        prisma_client,
        proxy_logging_obj,
        user_api_key_cache,
    )

    fleet_key_id: Final = data.fleet_key_id
    try:
        grants: Final = requested_key_update_grants(data, user_api_key_dict)
        # Validate budget values are not negative and are finite numbers
        if data.max_budget is not None and (not math.isfinite(data.max_budget) or data.max_budget < 0):
            raise HTTPException(
                status_code=400,
                detail={"error": f"max_budget must be a non-negative finite number. Received: {data.max_budget}"},
            )

        _validate_soft_budget_value(data.soft_budget)

        # get the row from db
        existing_key_row: Final = (
            await _get_and_validate_existing_key(token=data.key, prisma_client=prisma_client, key_alias=data.key_alias)
            if fleet_key_id is None
            else await _select_fleet_key(fleet_key_id, data, prisma_client, user_api_key_dict)
        )
        key: Final = _resolve_token_to_update(data=data, existing_key_row=existing_key_row)
        if fleet_key_id is None:
            data.key = key

        await _validate_update_key_data(
            data=data,
            existing_key_row=existing_key_row,
            user_api_key_dict=user_api_key_dict,
            llm_router=llm_router,
            premium_user=premium_user,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
        )

        await _enforce_custom_key_update_policy(hook=_custom_key_update_hook(proxy_server), data=data)

        # Enforce upperbound key params on update (don't fill defaults)
        _enforce_upperbound_key_params(data, fill_defaults=False, existing_key_row=existing_key_row)
        non_default_values: Final = await prepare_key_update_data(
            data=data,
            existing_key_row=existing_key_row,
            prisma_client=prisma_client,
            llm_router=llm_router,
            user_api_key_dict=user_api_key_dict,
        )

        # Only validate key_alias format if it's actually being changed
        new_key_alias: Final = non_default_values.get("key_alias", None)
        if new_key_alias != existing_key_row.key_alias:
            _validate_key_alias_format(key_alias=new_key_alias)

        await _enforce_unique_key_alias(
            key_alias=non_default_values.get("key_alias", None),
            prisma_client=prisma_client,
            existing_key_token=existing_key_row.token,
        )

        # Handle rotation fields if auto_rotate is being enabled
        _set_key_rotation_fields(
            non_default_values,
            non_default_values.get("auto_rotate", False),
            non_default_values.get("rotation_interval"),
            existing_key_alias=existing_key_row.key_alias,
        )

        await _enforce_custom_key_policy(
            hook=_custom_key_policy_hook(proxy_server),
            build_policy_request=lambda: _update_policy_request(
                operation="update",
                existing_key_row=existing_key_row,
                non_default_values=non_default_values,
                request=data,
            ),
        )

        if prisma_client is None:
            raise Exception("Not connected to DB!")

        is_project_assignment: Final = data.project_id is not None and existing_key_row.project_id is None
        update_fields: Final[Mapping[str, object]] = cast(  # cast-ok: prepare_key_update_data returns a bare dict
            "Mapping[str, object]", non_default_values
        )
        object_permission_upsert: Final = await _prepare_key_update_object_permission(
            object_permission_data=update_fields.get("object_permission"),
            existing_key_row=existing_key_row,
            prisma_client=prisma_client,
        )
        key_update_values: Final = (
            update_fields
            if is_project_assignment
            else MappingProxyType(
                {field: value for field, value in update_fields.items() if field != "object_permission"}
            )
        )
        await _check_key_project_team_on_mutation(
            data=data,
            existing_key_row=existing_key_row,
            prisma_client=prisma_client,
        )
        changed_by: Final = user_api_key_dict.user_id or litellm_proxy_admin_name
        if fleet_key_id is not None:
            managed_values: Final = {
                field: value for field, value in key_update_values.items() if field in FleetKeyLimits.model_fields
            }
            updated: Final = await _writer_verification_token_table(prisma_client).update_many(
                where={"key_id": fleet_key_id, "token": key},
                data=with_settings_updated_at(managed_values),
            )
            if updated != 1:
                raise HTTPException(status_code=409, detail="Regional key changed during the update.")
            await delete_cache_key_object(
                hashed_token=key, user_api_key_cache=user_api_key_cache, proxy_logging_obj=proxy_logging_obj
            )
            track_audit_task(
                asyncio.create_task(
                    create_object_audit_log(
                        object_id=key,
                        action="updated",
                        litellm_changed_by=litellm_changed_by,
                        user_api_key_dict=user_api_key_dict,
                        litellm_proxy_admin_name=litellm_proxy_admin_name,
                        table_name=LitellmTableNames.KEY_TABLE_NAME,
                        before_value=existing_key_row.model_dump_json(include=set(managed_values)),
                        after_value=json.dumps(managed_values, default=str),
                    )
                )
            )
            return Response(status_code=204)
        grant_write: Final = await key_update_grant_write(
            prisma_client, grants, existing_key_row, update_fields, object_permission_upsert
        )
        project_or_budget: Final = is_project_assignment or "soft_budget" in data.model_fields_set
        if isinstance(grant_write, KeyGrantUpdate) and project_or_budget:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail={"error": REACH_CHANGE_NOT_YET})
        update_values, response = (
            await _commit_project_or_budget_update(
                prisma_client=prisma_client,
                key=key,
                data=data,
                update_fields=key_update_values,
                upsert=object_permission_upsert,
                existing_key_row=existing_key_row,
                changed_by=changed_by,
                is_project_assignment=is_project_assignment,
                guard=grant_write if isinstance(grant_write, KeyUpdateGuard) else None,
            )
            if project_or_budget
            else await _commit_key_update(
                prisma_client, key, key_update_values, object_permission_upsert, existing_key_row, grant_write
            )
        )

        # Delete - key from cache, since it's been updated!
        # key updated - a new model could have been added to this key. it should not block requests after this is done
        await invalidate_cached_object_permissions(
            object_permission_ids=(
                existing_key_row.object_permission_id,
                update_values.get("object_permission_id"),
            ),
            user_api_key_cache=user_api_key_cache,
        )
        await delete_cache_key_object(
            hashed_token=hash_token_if_needed(key),
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )

        # After the key's own cache entry is dropped, so a failure here cannot leave the key
        # authenticating against the access groups it just lost.
        await sync_key_update_access_group_membership(
            prisma_client=prisma_client,
            key_token=hash_token_if_needed(key),
            data=data,
            existing_key_row=existing_key_row,
        )

        if data.spend is not None:
            from litellm.proxy.proxy_server import invalidate_spend_counter, spend_counter_store

            counter_key: Final = key_counter(hash_token_if_needed(key))
            try:
                await spend_counter_store.set(counter_key, data.spend, ttl=60)
            except Exception as redis_err:
                verbose_proxy_logger.warning(
                    "Failed to update spend counter %s in Redis after key spend update: %s. "
                    "Budget checks may use stale value until counter expires.",
                    counter_key,
                    redis_err,
                )
            await invalidate_spend_counter(counter_key=committed_spend_key(counter_key))

        asyncio.create_task(
            KeyManagementEventHooks.async_key_updated_hook(
                data=data,
                existing_key_row=existing_key_row,
                response=response,
                user_api_key_dict=user_api_key_dict,
                litellm_changed_by=litellm_changed_by,
            )
        )

        if response is None:
            raise ValueError("Failed to update key got response = None")
        return {"key": key, **response["data"]}
        # update based on remaining passed in values
    except Exception as e:
        if fleet_key_id is not None:
            if isinstance(e, (HTTPException, ProxyException)):
                raise
            raise HTTPException(status_code=500, detail="Regional key update failed.") from None
        verbose_proxy_logger.exception("litellm.proxy.proxy_server.update_key_fn(): Exception occured - %s", e)
        if isinstance(e, ProxyException):
            raise
        raise proxy_exception_for(e, default_status_code=status.HTTP_400_BAD_REQUEST) from e


@router.post(
    "/key/bulk_update",
    tags=["key management"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=BulkUpdateKeyResponse,
)
@management_endpoint_wrapper
async def bulk_update_keys(
    data: BulkUpdateKeyRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    litellm_changed_by: str | None = Header(
        None,
        description="The litellm-changed-by header enables tracking of actions performed by authorized users on behalf of other users, providing an audit trail for accountability",
    ),
):
    """
    Bulk update multiple keys at once.
    
    This endpoint allows updating multiple keys in a single request. Each key update
    is processed independently - if some updates fail, others will still succeed.
    
    Parameters:
    - keys: List[BulkUpdateKeyRequestItem] - List of key update requests, each containing:
        - key: str - The key identifier (token) to update
        - budget_id: Optional[str] - Budget ID associated with the key
        - max_budget: Optional[float] - Max budget for key
        - budget_duration: Optional[str] - Budget reset period, or null to stop resetting
        - user_id: Optional[str] - Owner user ID, or null to remove the owner
        - team_id: Optional[str] - Team ID associated with key
        - tags: Optional[List[str]] - Tags for organizing keys
        - object_permission: Optional[LiteLLM_ObjectPermissionBase] - key-specific object permission, as on /key/update

    Only the fields an item carries are written: a field left out keeps its current value, and a field
    sent explicitly, null included, is applied exactly as /key/update applies it.

    Returns:
    - total_requested: int - Total number of keys requested for update
    - successful_updates: List[SuccessfulKeyUpdate] - List of successfully updated keys with their updated info
    - failed_updates: List[FailedKeyUpdate] - List of failed updates with key_info and failed_reason
    
    Example request:
    ```bash
    curl --location 'http://0.0.0.0:4000/key/bulk_update' \
    --header "Authorization: Bearer $LITELLM_MASTER_KEY" \
    --header 'Content-Type: application/json' \
    --data '{
        "keys": [
            {
                "key": "sk-<your-virtual-key>",
                "max_budget": 100.0,
                "team_id": "team-123",
                "tags": ["production", "api"]
            },
            {
                "key": "sk-5678",
                "budget_id": "budget-456",
                "tags": ["staging"]
            }
        ]
    }'
    ```
    """
    from litellm.proxy import proxy_server
    from litellm.proxy.proxy_server import (
        llm_router,
        prisma_client,
        proxy_logging_obj,
        user_api_key_cache,
    )

    custom_key_update_hook: Final = _custom_key_update_hook(proxy_server)
    custom_key_policy_hook: Final = _custom_key_policy_hook(proxy_server)

    if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN.value:
        raise HTTPException(
            status_code=403,
            detail={"error": "Only proxy admins can perform bulk key updates"},
        )

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": "Database not connected"},
        )

    if not data.keys:
        raise HTTPException(
            status_code=400,
            detail={"error": "No keys provided for update"},
        )

    MAX_BATCH_SIZE: Final = 500
    if len(data.keys) > MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=400,
            detail={"error": f"Maximum {MAX_BATCH_SIZE} keys can be updated at once. Found {len(data.keys)} keys."},
        )

    successful_updates: Final[list[SuccessfulKeyUpdate]] = []
    failed_updates: Final[list[FailedKeyUpdate]] = []

    for key_update_item in data.keys:
        try:
            updated_key_info = await _process_single_key_update(
                update_key_request=UpdateKeyRequest.model_validate(
                    {
                        **key_update_item.model_dump(exclude_unset=True),
                        "object_permission": key_update_item.object_permission,
                    }
                    if "object_permission" in key_update_item.model_fields_set
                    else key_update_item.model_dump(exclude_unset=True)
                ),
                user_api_key_dict=user_api_key_dict,
                litellm_changed_by=litellm_changed_by,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                proxy_logging_obj=proxy_logging_obj,
                llm_router=llm_router,
                user_custom_key_update=custom_key_update_hook,
                user_custom_key_policy=custom_key_policy_hook,
            )

            successful_updates.append(
                SuccessfulKeyUpdate(
                    key=key_update_item.key,
                    key_info=updated_key_info,
                )
            )

        except Exception as e:
            verbose_proxy_logger.exception("Failed to update key %s: %s", key_update_item.key, e)

            if isinstance(e, HTTPException):
                error_detail = e.detail
                if isinstance(error_detail, dict):
                    error_message = error_detail.get("error", str(e))
                else:
                    error_message = str(error_detail)
            elif isinstance(e, ProxyException):
                error_message = e.message
            else:
                error_message = str(e)

            key_info = None
            try:
                existing_key_row: object = await prisma_client.get_data(
                    token=key_update_item.key,
                    table_name="key",
                    query_type="find_unique",
                )
                if has_attributes(existing_key_row, SupportsModelDump, "model_dump"):
                    key_info = existing_key_row.model_dump()
                elif has_attributes(existing_key_row, SupportsDict, "dict"):
                    key_info = existing_key_row.dict()
                if key_info:
                    key_info.pop("token", None)
            except Exception:
                pass

            failed_updates.append(
                FailedKeyUpdate(
                    key=key_update_item.key,
                    key_info=key_info,
                    failed_reason=error_message,
                )
            )

    return BulkUpdateKeyResponse(
        total_requested=len(data.keys),
        successful_updates=successful_updates,
        failed_updates=failed_updates,
    )


def _build_failed_team_key_update(
    token: str,
    exception: Exception,
    existing_key_row: LiteLLM_VerificationToken | None,
) -> FailedKeyUpdate:
    """Normalize an exception from the per-key update loop into a FailedKeyUpdate."""
    if isinstance(exception, HTTPException):
        detail: Final = exception.detail
        if isinstance(detail, dict):
            error_message = detail.get("error", str(exception))
        else:
            error_message = str(detail)
    elif isinstance(exception, ProxyException):
        error_message = exception.message
    else:
        error_message = str(exception)

    key_info: dict[str, object] | None = None
    if existing_key_row is not None:
        if hasattr(existing_key_row, "model_dump"):
            key_info = existing_key_row.model_dump()
        elif hasattr(existing_key_row, "dict"):
            key_info = dict[str, object](_legacy_model_dict(existing_key_row))
        if key_info:
            key_info.pop("token", None)

    return FailedKeyUpdate(key=token, key_info=key_info, failed_reason=error_message)


BULK_GENERATE_MAX_BATCH_SIZE: Final = 500


async def _key_created_email_status(
    response: GenerateKeyResponse,
) -> tuple[Literal["sent", "not_sent"], str | None]:
    try:
        handed_off: Final = await KeyManagementEventHooks.send_key_created_email(response, await_delivery=True)
    except Exception as e:  # noqa: BLE001  # any sender failure is reported as not_sent, the key already exists
        verbose_proxy_logger.warning("Failed to send key created email to user_id=%s: %s", response.user_id, e)
        return "not_sent", f"Sending the email failed: {e}"
    if not handed_off:
        return "not_sent", "Email is not configured on this proxy"
    return "sent", None


async def _release_alias_from_inactive_keys(
    prisma_client: PrismaClient, team_id: str, user_id: str, key_alias: str
) -> int:
    return await _writer_verification_token_table(prisma_client).update_many(
        where={
            "key_alias": key_alias,
            "team_id": team_id,
            "user_id": user_id,
            "OR": [{"blocked": True}, {"expires": {"lte": datetime.now(timezone.utc)}}],
        },
        data={"key_alias": None},
    )


async def _generate_team_member_key(
    data: BulkGenerateTeamKeysRequest,
    user_id: str,
    user_api_key_dict: UserAPIKeyAuth,
    litellm_changed_by: str | None,
    prisma_client: PrismaClient,
) -> BulkGeneratedTeamKey | FailedTeamKeyMember:
    key_alias: Final = (
        None
        if data.key_alias_template is None
        else data.key_alias_template.replace(BULK_GENERATE_USER_ID_PLACEHOLDER, user_id).replace(
            BULK_GENERATE_TEAM_ID_PLACEHOLDER, data.team_id
        )
    )
    request: Final = GenerateKeyRequest.model_validate(
        {
            **data.key_fields.model_dump(exclude_unset=True),
            "team_id": data.team_id,
            "user_id": user_id,
            "key_alias": key_alias,
        }
    )

    async def generate() -> GenerateKeyResponse:
        return await generate_key_fn(
            data=request.model_copy(deep=True),
            user_api_key_dict=user_api_key_dict,
            litellm_changed_by=litellm_changed_by,
            key_writer=None,
        )

    async def generate_after_freeing_alias() -> GenerateKeyResponse:
        try:
            return await generate()
        except KeyAliasConflictError:
            # the conflict is raised after every permission check, so only an allowed caller frees the alias
            if key_alias is None or not await _release_alias_from_inactive_keys(
                prisma_client, data.team_id, user_id, key_alias
            ):
                raise
            return await generate()

    try:
        response: Final = await generate_after_freeing_alias()
    except Exception as e:  # noqa: BLE001  # one member failing must not stop the rest of the batch
        return FailedTeamKeyMember(
            user_id=user_id,
            failed_reason=e.message if isinstance(e, ProxyException) else str(e),
        )
    email_status, email_not_sent_reason = (
        await _key_created_email_status(response) if data.send_invite_email else ("not_requested", None)
    )
    return BulkGeneratedTeamKey(
        user_id=user_id,
        key=response.key,
        token_id=response.token_id,
        key_alias=response.key_alias,
        expires=response.expires,
        email_status=email_status,
        email_not_sent_reason=email_not_sent_reason,
    )


@router.post(
    "/team/key/bulk_generate",
    tags=["key management"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=BulkGenerateTeamKeysResponse,
)
@management_endpoint_wrapper
async def bulk_generate_team_keys(
    data: BulkGenerateTeamKeysRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    litellm_changed_by: Annotated[
        str | None,
        Header(
            description="The litellm-changed-by header enables tracking of actions performed by authorized users on behalf of other users, providing an audit trail for accountability"
        ),
    ] = None,
) -> BulkGenerateTeamKeysResponse:
    """
    Create one key for each member of a team, each owned by that member.

    Pass `team_id` plus either `user_ids` or `all_members_without_key=True`. `key_fields` is applied to every key, and
    `key_alias_template` names them, e.g. `"eng-{user_id}"`. Every member goes through the same checks as
    `/key/generate`, and one member failing does not stop the others.

    `all_members_without_key=True` leaves out `default_user_id`, the member the master key adds when it creates a
    team, and reports a member who has an email but no `user_id` as failed. A member who already owns a key in the
    team that is neither blocked nor expired is skipped, so the call can be repeated once the previous call has
    finished. Two calls that overlap can each create a key for the same member. A blocked or expired key
    of that member gives up its alias when the new key needs it. At most 500 members are handled per call. With
    `all_members_without_key=True` on a larger team, `members_remaining` says how many are left, and calling again
    continues with them.

    With `send_invite_email=True` each member is emailed their own key, and `email_status` reports the outcome per
    member. The key is created and returned even when the email cannot be sent.

    Callable by proxy admins, or by team admins when a proxy admin has added `create_member_keys` to
    `team_admin_editable_team_fields`.

    Example:
    ```bash
    curl --location 'http://0.0.0.0:4000/team/key/bulk_generate' \
    --header "Authorization: Bearer $LITELLM_MASTER_KEY" \
    --header 'Content-Type: application/json' \
    --data '{
        "team_id": "my-team",
        "all_members_without_key": true,
        "key_fields": {"duration": "90d", "rpm_limit": 100},
        "key_alias_template": "my-team-{user_id}",
        "send_invite_email": true
    }'
    ```
    """
    from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

    if prisma_client is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )
    if data.user_ids is not None and len(data.user_ids) > BULK_GENERATE_MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=400,
            detail={
                "error": f"Maximum {BULK_GENERATE_MAX_BATCH_SIZE} members can be given keys at once. Found {len(data.user_ids)} user_ids."
            },
        )

    try:
        team_table: Final = await get_team_object(
            team_id=data.team_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            parent_otel_span=user_api_key_dict.parent_otel_span,
            check_db_only=True,
        )
    except Exception as e:
        verbose_proxy_logger.debug("Error getting team object in `/team/key/bulk_generate`: %s", e)
        if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN.value:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={"error": "Only proxy admins and admins of this team can create keys for its members."},
            ) from e
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail={"error": f"Team not found for team_id={data.team_id}"}
        ) from e

    if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN.value and not is_team_admin(
        user_api_key_dict=user_api_key_dict, team_obj=team_table
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"error": "Only proxy admins and admins of this team can create keys for its members."},
        )

    member_ids: Final = tuple(
        dict.fromkeys(member.user_id for member in team_table.members_with_roles if member.user_id is not None)
    )
    requested_ids: Final = (
        tuple(user_id for user_id in member_ids if user_id != SpecialProxyStrings.default_user_id.value)
        if data.all_members_without_key
        else tuple(dict.fromkeys(data.user_ids or ()))
    )
    emails_without_user_id: Final = (
        tuple(
            dict.fromkeys(
                member.user_email
                for member in team_table.members_with_roles
                if member.user_id is None and member.user_email is not None
            )
        )
        if data.all_members_without_key
        else ()
    )
    non_members: Final = frozenset(requested_ids) - frozenset(member_ids)

    now: Final = datetime.now(timezone.utc)
    active_keys: Final = await find_many_in(
        _writer_verification_token_table(prisma_client),
        "user_id",
        (user_id for user_id in requested_ids if user_id not in non_members),
        where={
            "team_id": data.team_id,
            "AND": [
                {"OR": [{"blocked": False}, {"blocked": None}]},
                {"OR": [{"expires": None}, {"expires": {"gt": now}}]},
            ],
        },
    )
    members_with_key: Final = frozenset(row.user_id for row in active_keys)

    without_key: Final = tuple(
        user_id for user_id in requested_ids if user_id not in non_members and user_id not in members_with_key
    )
    results: Final = [
        await _generate_team_member_key(
            data=data,
            user_id=user_id,
            user_api_key_dict=user_api_key_dict,
            litellm_changed_by=litellm_changed_by,
            prisma_client=prisma_client,
        )
        for user_id in without_key[:BULK_GENERATE_MAX_BATCH_SIZE]
    ]

    return BulkGenerateTeamKeysResponse(
        total_requested=len(requested_ids) + len(emails_without_user_id),
        created_keys=tuple(result for result in results if isinstance(result, BulkGeneratedTeamKey)),
        skipped_members=tuple(
            SkippedTeamKeyMember(user_id=user_id, reason="Member already has an active key in this team")
            for user_id in requested_ids
            if user_id in members_with_key
        ),
        failed_members=(
            *(
                FailedTeamKeyMember(user_id=user_id, failed_reason=f"User is not a member of team {data.team_id}")
                for user_id in requested_ids
                if user_id in non_members
            ),
            *(
                FailedTeamKeyMember(
                    user_id=None,
                    user_email=user_email,
                    failed_reason="Member has no user_id on this team, so a key cannot be owned by them",
                )
                for user_email in emails_without_user_id
            ),
            *(result for result in results if isinstance(result, FailedTeamKeyMember)),
        ),
        members_remaining=max(len(without_key) - BULK_GENERATE_MAX_BATCH_SIZE, 0),
    )


@router.post(
    "/team/key/bulk_update",
    tags=["key management"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=BulkUpdateKeyResponse,
)
@management_endpoint_wrapper
async def bulk_update_team_keys(
    data: BulkUpdateTeamKeysRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    litellm_changed_by: str | None = Header(
        None,
        description="The litellm-changed-by header enables tracking of actions performed by authorized users on behalf of other users, providing an audit trail for accountability",
    ),
):
    """
    Apply one update payload to many keys inside a single team.

    Pass `team_id` plus either `key_ids` or `all_keys_in_team=True`. The
    `update_fields` payload is broadcast to every selected key. Per-key
    failures are returned in `failed_updates` rather than aborting the batch.

    Callable by proxy admins, or by team admins with `KEY_UPDATE` permission.
    """
    from litellm.proxy import proxy_server
    from litellm.proxy.proxy_server import (
        llm_router,
        prisma_client,
        proxy_logging_obj,
        user_api_key_cache,
    )

    custom_key_update_hook: Final = _custom_key_update_hook(proxy_server)
    custom_key_policy_hook: Final = _custom_key_policy_hook(proxy_server)

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": "Database not connected"},
        )

    if not data.team_id:
        raise HTTPException(
            status_code=400,
            detail={"error": "team_id is required"},
        )

    MAX_BATCH_SIZE: Final = 500
    if data.key_ids is not None and len(data.key_ids) > MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=400,
            detail={
                "error": f"Maximum {MAX_BATCH_SIZE} keys can be updated at once. Found {len(data.key_ids)} key_ids."
            },
        )

    if data.all_keys_in_team:
        # "all" excludes blocked/expired — bulk refresh shouldn't revive a key an admin disabled.
        # `blocked` is Boolean? with no default; `/key/generate` writes NULL. Prisma's `NOT`
        # excludes NULLs, so explicitly OR `false` with `null` to include them.
        now: Final = datetime.now(timezone.utc)
        existing_keys = await _prisma_table(VerificationTokenRepository(prisma_client)).find_many(
            where={
                "team_id": data.team_id,
                "AND": [
                    {"OR": [{"blocked": False}, {"blocked": None}]},
                    {"OR": [{"expires": None}, {"expires": {"gt": now}}]},
                ],
            },
            order={"token": "asc"},
            take=MAX_BATCH_SIZE + 1,
        )
        if len(existing_keys) > MAX_BATCH_SIZE:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": f"Team {data.team_id} has more than {MAX_BATCH_SIZE} keys. Use `key_ids` to update in batches of {MAX_BATCH_SIZE}."
                },
            )
        requested_tokens = cast(  # cast-ok: token is the table's primary key, so a row read back always carries one
            "list[str]", [row.token for row in existing_keys]
        )
    else:
        if data.key_ids is None or len(data.key_ids) == 0:
            raise HTTPException(
                status_code=400,
                detail={"error": "key_ids must be provided when all_keys_in_team is False"},
            )
        # Dedupe by hashed form — duplicates collapse to one update.
        requested_tokens = []
        hashed_key_ids: Final = []
        seen_hashes: Final = set()
        for k in data.key_ids:
            h = hash_token_if_needed(k)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            requested_tokens.append(k)
            hashed_key_ids.append(h)
        existing_keys = await _prisma_table(VerificationTokenRepository(prisma_client)).find_many(
            where={"team_id": data.team_id, "token": {"in": hashed_key_ids}}
        )

    # Anchor membership check on data.team_id (not existing_keys[0]); empty result must still gate non-admins.
    if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN.value:
        auth_anchor: Final = (
            existing_keys[0]
            if existing_keys
            else LiteLLM_VerificationToken(
                token="__team_scope_auth_check__",
                team_id=data.team_id,
                models=[],
            )
        )
        await TeamMemberPermissionChecks.can_team_member_execute_key_management_endpoint(
            user_api_key_dict=user_api_key_dict,
            route=KeyManagementRoutes.KEY_UPDATE,
            prisma_client=prisma_client,
            existing_key_row=auth_anchor,
            user_api_key_cache=user_api_key_cache,
        )

    # Block metadata.allowed_passthrough_routes for non-admins — the runtime
    # route checker reads it from key/team metadata to grant passthrough.
    check_allowed_passthrough_routes_caller_permission(data.update_fields, user_api_key_dict)

    if not requested_tokens:
        raise HTTPException(
            status_code=404,
            detail={"error": f"No keys found for team {data.team_id}"},
        )

    existing_by_token: Final = {row.token: row for row in existing_keys}
    update_field_dict: Final = data.update_fields.model_dump(exclude_unset=True)

    successful_updates: Final[list[SuccessfulKeyUpdate]] = []
    failed_updates: Final[list[FailedKeyUpdate]] = []

    for token in requested_tokens:
        db_token = hash_token_if_needed(token)
        try:
            if db_token not in existing_by_token:
                raise HTTPException(
                    status_code=404,
                    detail={"error": f"Key not found in team {data.team_id}"},
                )

            # team_id from validated scope, never user payload — drives _check_team_key_limits.
            update_key_request = UpdateKeyRequest.model_validate(
                {
                    "key": token,
                    "team_id": data.team_id,
                    **update_field_dict,
                }
            )
            updated_key_info = await _process_single_key_update(
                update_key_request=update_key_request,
                user_api_key_dict=user_api_key_dict,
                litellm_changed_by=litellm_changed_by,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                proxy_logging_obj=proxy_logging_obj,
                llm_router=llm_router,
                user_custom_key_update=custom_key_update_hook,
                user_custom_key_policy=custom_key_policy_hook,
                existing_key_row=existing_by_token[db_token],
            )

            successful_updates.append(SuccessfulKeyUpdate(key=token, key_info=updated_key_info))

        except Exception as e:
            # Log the hashed prefix — `token` may be a raw sk-... and ERROR logs persist.
            verbose_proxy_logger.exception("Failed to update key %s... in team %s: %s", db_token[:12], data.team_id, e)
            failed_updates.append(
                _build_failed_team_key_update(
                    token=token,
                    exception=e,
                    existing_key_row=existing_by_token.get(db_token),
                )
            )

    return BulkUpdateKeyResponse(
        total_requested=len(requested_tokens),
        successful_updates=successful_updates,
        failed_updates=failed_updates,
    )


async def validate_key_team_change(
    key: LiteLLM_VerificationToken,
    team: LiteLLM_TeamTable,
    change_initiated_by: UserAPIKeyAuth,
    llm_router: Router,
):
    """
    Validate that a key can be moved to a new team.

    - The team must have access to the key's models
    - The key's user_id must be a member of the team
    - The key's tpm/rpm limit must be less than the team's tpm/rpm limit
    - The person initiating the change must be either Proxy Admin or Team Admin
    """
    # Check if the team has access to the key's models
    if len(key.models) > 0:
        for model in key.models:
            # Skip special sentinel values — "all-team-models" means
            # "use whatever the team allows", so it's always valid.
            if model == SpecialModelNames.all_team_models.value:
                continue
            await can_team_access_model(
                model=model,
                team_object=team,
                llm_router=llm_router,
            )

    # Check if the key's tpm/rpm limit is less than the team's tpm/rpm limit
    if key.tpm_limit is not None:
        if team.tpm_limit and key.tpm_limit > team.tpm_limit:
            raise HTTPException(
                status_code=403,
                detail=f"Key={key.token} has a tpm_limit={key.tpm_limit} which is greater than the team's tpm_limit={team.tpm_limit}.",
            )
        if team.rpm_limit and key.rpm_limit and key.rpm_limit > team.rpm_limit:
            raise HTTPException(
                status_code=403,
                detail=f"Key={key.token} has a rpm_limit={key.rpm_limit} which is greater than the team's rpm_limit={team.rpm_limit}.",
            )

    team_table: Final = cast(LiteLLM_TeamTableCachedObj, team)

    # Check if the key's user_id is a member of the team
    member_object: Final = _get_user_in_team(team_table=team_table, user_id=key.user_id)
    if key.user_id is not None:
        if not member_object:
            raise HTTPException(
                status_code=403,
                detail=f"User={key.user_id} is not a member of the team={team.team_id}. Check team members via `/team/info`.",
            )

    # Check if the person initiating the change is a Proxy Admin or Team Admin
    initiator_is_admin: Final = await get_team_access().allows(change_initiated_by, team, TEAM_ADMIN_ONLY)
    if initiator_is_admin or TeamMemberPermissionChecks.does_team_member_have_permissions_for_endpoint(
        team_member_role=None if member_object is None else member_object.role,
        team_table=team_table,
        route=KeyManagementRoutes.KEY_UPDATE.value,
    ):
        return
    else:
        raise HTTPException(
            status_code=403,
            detail=f"User={change_initiated_by.user_id} is not a Proxy Admin or Team Admin for team={team.team_id}. Please ask your Proxy Admin to allow this action under 'Member Permissions' for this team.",
        )


@router.post("/key/delete", tags=["key management"], dependencies=[Depends(user_api_key_auth)])
@management_endpoint_wrapper
async def delete_key_fn(
    data: KeyRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    litellm_changed_by: str | None = Header(
        None,
        description="The litellm-changed-by header enables tracking of actions performed by authorized users on behalf of other users, providing an audit trail for accountability",
    ),
):
    """
    Delete a key from the key management system.

    Parameters::
    - keys (List[str]): A list of keys or hashed keys to delete. Example {"keys": ["sk-your-key", "837e17519f44683334df5291321d97b8bf1098cd490e49e215f6fea935aa28be"]}
    - key_aliases (List[str]): A list of key aliases to delete. Can be passed instead of `keys`.Example {"key_aliases": ["alias1", "alias2"]}

    Returns:
    - deleted_keys (List[str]): A list of deleted keys. Example {"deleted_keys": ["sk-your-key", "837e17519f44683334df5291321d97b8bf1098cd490e49e215f6fea935aa28be"]}

    Example:
    ```bash
    curl --location 'http://0.0.0.0:4000/key/delete' \
    --header "Authorization: Bearer $LITELLM_MASTER_KEY" \
    --header 'Content-Type: application/json' \
    --data '{
        "keys": ["sk-your-key"]
    }'
    ```

    Raises:
        HTTPException: If an error occurs during key deletion.
    """
    try:
        from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

        if prisma_client is None:
            raise Exception("Not connected to DB!")

        # Normalize litellm_changed_by: if it's a Header object or not a string, convert to None
        if litellm_changed_by is not None and not isinstance(litellm_changed_by, str):
            litellm_changed_by = None

        ## only allow user to delete keys they own
        verbose_proxy_logger.debug("user_api_key_dict.user_role: %s", user_api_key_dict.user_role)

        num_keys_to_be_deleted = 0
        deleted_keys = []
        if data.keys:
            number_deleted_keys, _keys_being_deleted = await delete_verification_tokens(
                tokens=data.keys,
                user_api_key_cache=user_api_key_cache,
                user_api_key_dict=user_api_key_dict,
                litellm_changed_by=litellm_changed_by,
            )
            num_keys_to_be_deleted = len(data.keys)
            deleted_keys = data.keys
        elif data.key_aliases:
            number_deleted_keys, _keys_being_deleted = await delete_key_aliases(
                key_aliases=data.key_aliases,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                user_api_key_dict=user_api_key_dict,
                litellm_changed_by=litellm_changed_by,
            )
            num_keys_to_be_deleted = len(data.key_aliases)
            deleted_keys = data.key_aliases
        else:
            raise ValueError("Invalid request type")

        if number_deleted_keys is None:
            raise ProxyException(
                message="Failed to delete keys got None response from delete_verification_token",
                type=ProxyErrorTypes.internal_server_error,
                param="keys",
                code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )
        verbose_proxy_logger.debug("/key/delete - deleted_keys=%s", number_deleted_keys)

        try:
            assert num_keys_to_be_deleted == len(deleted_keys)
        except Exception:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": f"Not all keys passed in were deleted. This probably means you don't have access to delete all the keys passed in. Keys passed in={num_keys_to_be_deleted}, Deleted keys ={number_deleted_keys}"
                },
            )

        asyncio.create_task(
            KeyManagementEventHooks.async_key_deleted_hook(
                data=data,
                keys_being_deleted=_keys_being_deleted,
                user_api_key_dict=user_api_key_dict,
                litellm_changed_by=litellm_changed_by,
                response=number_deleted_keys,
            )
        )

        return {"deleted_keys": deleted_keys}
    except Exception as e:
        verbose_proxy_logger.exception("litellm.proxy.proxy_server.delete_key_fn(): Exception occured - %s", e)
        raise handle_exception_on_proxy(e)


class _QueriedKeyOwner(Protocol):
    @property
    def user_id(self) -> str | None: ...

    @property
    def team_id(self) -> str | None: ...


class _ListedKeyRow(_QueriedKeyOwner, Protocol):
    @property
    def token(self) -> str | None: ...


def _dict_or_none(value: object) -> Mapping[str, object] | None:
    return value if isinstance(value, dict) else None


def _listed_key_model_max_budget(key_dump: Mapping[str, object]) -> object:
    own_budget: Final = key_dump.get("model_max_budget")
    if own_budget:
        return own_budget
    budget_table: Final = _dict_or_none(key_dump.get("litellm_budget_table"))
    return budget_table.get("model_max_budget") if budget_table is not None else None


async def _build_model_max_budget_usage(
    api_key_hash: str,
    model_max_budget: object,
    user_api_key_cache: DualCache | None,
) -> dict[str, dict[str, object]]:
    return await build_model_max_budget_usage(
        entity_type=Litellm_EntityType.KEY,
        entity_id=api_key_hash,
        model_max_budget=model_max_budget,
        cache=user_api_key_cache,
    )


async def _build_budget_limits_usage(
    budget_limits: object, api_key_hash: str
) -> Mapping[str, Mapping[str, object]] | None:
    return await build_budget_limits_usage(
        budget_limits=budget_limits,
        counter_key=lambda duration: key_window_counter(api_key_hash, duration),
        entity_type="Key",
        entity_id=api_key_hash,
    )


@router.post(
    "/v2/key/info",
    tags=["key management"],
    dependencies=[Depends(user_api_key_auth)],
    include_in_schema=False,
)
async def info_key_fn_v2(
    data: KeyRequest | None = None,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Retrieve information about a list of keys.

    **New endpoint**. Currently admin only.
    Parameters:
        keys: Optional[list] = body parameter representing the key(s) in the request
        user_api_key_dict: UserAPIKeyAuth = Dependency representing the user's API key
    Returns:
        Dict containing the key and its associated information

    Example Curl:
    ```
    curl -X GET "http://0.0.0.0:4000/key/info" \
    -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
    -d {"keys": ["sk-1", "sk-2", "sk-3"]}
    ```
    """
    from litellm.proxy.proxy_server import (
        model_max_budget_limiter,
        prisma_client,
    )

    try:
        if prisma_client is None:
            raise Exception(
                "Database not connected. Connect a database to your proxy - https://docs.litellm.ai/docs/simple_proxy#managing-auth---virtual-keys"
            )
        if data is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={"message": "Malformed request. No keys passed in."},
            )
        # Resolve key_aliases to tokens so we never pass token=None (unbounded query)
        tokens_to_query: Final = list(data.keys) if data.keys else []
        if data.key_aliases:
            alias_rows: Final = await _prisma_table(VerificationTokenRepository(prisma_client)).find_many(
                where={"key_alias": {"in": data.key_aliases}},
                include={"litellm_budget_table": True},
            )
            alias_tokens: Final = [row.token for row in alias_rows if row.token]
            tokens_to_query.extend(alias_tokens)

        if not tokens_to_query:
            return {"key": data.keys, "info": []}

        key_rows: Final = _DECODED_JSON.validate_python(
            await prisma_client.get_data(token=tokens_to_query, table_name="key", query_type="find_all")
        )
        if not key_rows:
            return {"key": data.keys, "info": []}

        filtered_key_info: Final = []
        for key_row in iter_items(key_rows):
            k = require_attributes(key_row, _ListedKeyRow, "token", "user_id", "team_id")
            if not await _can_user_query_key_info(
                user_api_key_dict=user_api_key_dict,
                key=k.token,
                key_info=k,
            ):
                continue
            try:
                k_dump = require_attributes(k, _KeyRowDumpable, "model_dump").model_dump()
            except Exception:
                k_dump = _legacy_model_dict(require_attributes(k, _LegacyDumpable, "dict"))
            k_dict = without(k_dump, "token")
            dumped_token = k_dump.get("token")
            k_token_hash = dumped_token if isinstance(dumped_token, str) else None

            model_max_budget = _listed_key_model_max_budget(k_dump)
            if model_max_budget and k_token_hash:
                k_dict["model_max_budget_usage"] = await _build_model_max_budget_usage(
                    api_key_hash=k_token_hash,
                    model_max_budget=model_max_budget,
                    user_api_key_cache=model_max_budget_limiter.dual_cache,
                )
            if k_token_hash:
                budget_limits_usage = await _build_budget_limits_usage(
                    budget_limits=k_dump.get("budget_limits"),
                    api_key_hash=k_token_hash,
                )
                if budget_limits_usage is not None:
                    k_dict["budget_limits_usage"] = budget_limits_usage

            filtered_key_info.append(k_dict)
        return {"key": data.keys, "info": filtered_key_info}

    except Exception as e:
        raise handle_exception_on_proxy(e)


@router.get("/key/info", tags=["key management"], dependencies=[Depends(user_api_key_auth)])
@management_endpoint_wrapper
async def info_key_fn(
    key: str | None = fastapi.Query(
        default=None,
        description=(
            "Key to look up. Pass the key's sha256 hash so the raw key stays out of URLs and access "
            "logs. Example key='d5345c0ecc68ae6295c69f91926b2bd379e25481a40c34b5884d157a9f65d8fa'"
        ),
    ),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Retrieve information about a key.

    Parameters:
    - key: str | None (query parameter) - The key to look up. Accepts the plaintext key or its hash;
      prefer the hash, since a query parameter is recorded verbatim by any HTTP access log in front
      of the proxy. Defaults to the key in the Authorization header.

    Returns:
    - key: str - The key that was looked up, echoed back as it was passed in
    - info: dict - The key's row, minus the hashed token. Deleted keys are served from the
      LiteLLM_DeletedVerificationToken archive and carry deleted_at / deleted_by
        - status: "active" | "expired" | "revoked" | "deleted" - Derived from blocked, expires and
          whether the row came from the archive
        - key_alias: str | None - User-friendly key alias
        - spend: float - Amount spent by the key. When budget_duration is set this covers only the
          current budget window, not the key's lifetime
        - max_budget: float | None - Max budget for the key, enforced against spend
        - budget_duration: str | None - Budget reset period ("30d", "1h", etc.)
        - budget_reset_at: datetime | None - When the current budget window ends and spend is next
          reset to 0, not when it was last reset. Reset times snap to standard boundaries in the
          configured timezone (30d and 1mo land on the 1st of the month, 7d on Monday, 1h on the
          hour), so subtracting budget_duration from it does not give the window's start
        - model_max_budget: dict - Per-model budgets, e.g. {"gpt-4": {"budget_limit": 0.0005, "time_period": "30d"}}
        - model_max_budget_usage: dict | None - Current-window spend per model, present only when
          the key has per-model budgets. Each entry's budget_reset_at is when that model's open
          window ends and its spend resets, or None when no window is open or it ends after year 9999
        - budget_limits: list | None - Concurrent budget windows, exactly as stored
        - budget_limits_usage: dict | None - Current-window spend per budget window, e.g.
          {"1h": {"current_spend": 0.0009}}, present only when the key has budget windows
          (read from the same cross-pod spend counter the budget enforcement uses)
        - models: list - Model_name's the key is allowed to call
        - tpm_limit / rpm_limit: int | None - Tokens and requests per minute limits
        - metadata: dict - Metadata for the key, e.g. {"team": "core-infra"}
        - blocked: bool | None - Whether the key is blocked
        - expires: datetime | None - When the key stops authenticating requests
        - last_active: datetime | None - When the key was last used
        - object_permission: dict | None - Resolved vector store / MCP permissions when the key has
          an object_permission_id
        - mcp_auth_profiles: dict | "unreadable" | absent - Maps server IDs to the profile IDs stored on a live key.
          The response omits this field for archived keys and keys without grants. A value of "unreadable" means
          the stored grants are malformed or the database lacks the grant column.
          Set grants through object_permission.mcp_auth_profiles on /key/update.

    Example Curl:
    ```
    curl -X GET "http://0.0.0.0:4000/key/info?key=d5345c0ecc68ae6295c69f91926b2bd379e25481a40c34b5884d157a9f65d8fa" \
-H "Authorization: Bearer $LITELLM_MASTER_KEY"
    ```

    Example Curl - if no key is passed, it will use the Key Passed in Authorization Header
    ```
    curl -X GET "http://0.0.0.0:4000/key/info" \
-H "Authorization: Bearer sk-test-example-key-123"
    ```
    """
    from litellm.proxy.proxy_server import (
        model_max_budget_limiter,
        prisma_client,
    )

    try:
        if user_api_key_dict.impersonated_by is not None and key is None:
            raise HTTPException(status_code=400, detail="A key must be specified when impersonating a user.")
        if prisma_client is None:
            raise Exception(
                "Database not connected. Connect a database to your proxy - https://docs.litellm.ai/docs/simple_proxy#managing-auth---virtual-keys"
            )

        key = key or user_api_key_dict.api_key
        if not key:
            raise ProxyException(
                message="No key passed in. Pass ?key= or authenticate with a virtual key.",
                type=ProxyErrorTypes.bad_request_error,
                param="key",
                code=status.HTTP_400_BAD_REQUEST,
            )
        hashed_key: str | None = hash_token_if_needed(token=key)
        live_key_info: Final = await _prisma_table(VerificationTokenRepository(prisma_client)).find_unique(
            where={"token": hashed_key},
            include={"litellm_budget_table": True},
        )
        key_info: Final = (
            live_key_info
            if live_key_info is not None
            else await _find_deleted_key_info(prisma_client=prisma_client, hashed_key=hashed_key)
        )
        if key_info is None:
            raise ProxyException(
                message="Key not found in database",
                type=ProxyErrorTypes.not_found_error,
                param="key",
                code=status.HTTP_404_NOT_FOUND,
            )
        if (
            await _can_user_query_key_info(
                user_api_key_dict=user_api_key_dict,
                key=hashed_key,
                key_info=key_info,
            )
            is not True
        ):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"You are not allowed to access this key's info. Your role={user_api_key_dict.user_role}",
            )
        ## REMOVE HASHED TOKEN INFO BEFORE RETURNING ##
        key_info_dict: Final = key_info.model_dump()
        popped_token: Final = _DECODED_JSON.validate_python(key_info_dict.pop("token"))
        key_token_hash: Final = popped_token if isinstance(popped_token, str) else None
        key_info_dict["status"] = (
            "deleted" if live_key_info is None else _derive_key_status(key_info_dict, now=datetime.now(timezone.utc))
        )

        model_max_budget = key_info_dict.get("model_max_budget") or {}
        budget_table: Final = key_info_dict.get("litellm_budget_table") or {}
        if not model_max_budget and isinstance(budget_table, dict):
            model_max_budget = budget_table.get("model_max_budget") or {}
        if model_max_budget and key_token_hash:
            key_info_dict["model_max_budget_usage"] = await _build_model_max_budget_usage(
                api_key_hash=key_token_hash,
                model_max_budget=model_max_budget,
                user_api_key_cache=model_max_budget_limiter.dual_cache,
            )
        budget_limits_usage: Final = await _build_budget_limits_usage(
            budget_limits=key_info_dict.get("budget_limits"),
            api_key_hash=key_token_hash,
        )
        if budget_limits_usage is not None:
            key_info_dict["budget_limits_usage"] = budget_limits_usage

        if live_key_info is None:
            await attach_object_permission_to_dict(key_info_dict, prisma_client)
        elif permission_id := optional_str(key_info_dict.get("object_permission_id")):
            permissions: Final = await key_permissions(prisma_client.db, [permission_id])
            key_info_dict.update(permissions.get(permission_id, {}))
    except (ProxyException, HTTPException) as e:
        raise handle_exception_on_proxy(e)
    except Exception as e:
        verbose_proxy_logger.exception("Unhandled error in /key/info")
        raise ProxyException(
            message="Internal server error from /key/info. Details are in the proxy server logs.",
            type="internal_error",
            param=openai_error_param(e),
            code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )
    return {"key": key, "info": key_info_dict}


async def _find_deleted_key_info(
    prisma_client: PrismaClient, hashed_key: str | None
) -> LiteLLM_DeletedVerificationToken | None:
    archived_row: Final = await _deleted_verification_token_table(prisma_client).find_first(
        where={"token": hashed_key},
        order={"deleted_at": "desc"},
    )
    if archived_row is None:
        return None
    return LiteLLM_DeletedVerificationToken.model_validate(archived_row.model_dump())


def _check_model_access_group(models: list[str] | None, llm_router: Router | None, premium_user: bool) -> Literal[True]:
    """
    if is_model_access_group is True + is_wildcard_route is True, check if user is a premium user

    Return True if user is a premium user, False otherwise
    """
    if models is None or llm_router is None:
        return True

    for model in models:
        if llm_router.registry().resolve(model, kind="wildcard_access_group"):
            if not premium_user:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail={
                        "error": f"Setting a model access group on a wildcard model is only available for LiteLLM Enterprise users.{CommonProxyErrors.not_premium_user.value}"
                    },
                )

    return True


_NO_METADATA: Final[Mapping[str, object]] = MappingProxyType({})


def metadata_json_with_limits(
    metadata: Mapping[str, object] | None,
    *,
    model_rpm_limit: Mapping[str, object] | None,
    model_tpm_limit: Mapping[str, object] | None,
    mcp_rpm_limit: Mapping[str, int] | None,
    tag_rpm_limit: Mapping[str, int] | None,
    guardrails: Sequence[str] | None,
    policies: Sequence[str] | None,
    prompts: Sequence[str] | None,
    logging_references_approved: bool = False,
) -> str:
    """Serialize the stored metadata blob with the per-model, MCP, tag, guardrail, policy and prompt settings folded in."""
    limits: Final = tuple(
        (name, value)
        for name, value in (
            ("model_rpm_limit", model_rpm_limit),
            ("model_tpm_limit", model_tpm_limit),
            ("mcp_rpm_limit", mcp_rpm_limit),
            ("tag_rpm_limit", tag_rpm_limit),
            ("guardrails", guardrails),
            ("policies", policies),
            ("prompts", prompts),
        )
        if value is not None
    )
    if metadata is None and not limits:
        return json.dumps(None)
    merged: Final = {**(metadata or _NO_METADATA), **dict(limits)}
    return json.dumps(encrypt_callback_vars(merged, logging_references_approved=logging_references_approved))


async def generate_key_helper_fn(
    request_type: Literal["user", "key"],  # identifies if this request is from /user/new or /key/generate
    duration: str | datetime | None = None,
    models: list = [],
    aliases: Mapping[str, object] = {},
    config: Mapping[str, object] = {},
    spend: float = 0.0,
    key_max_budget: float | None = None,  # key_max_budget is used to Budget Per key
    key_budget_duration: str | None = None,
    budget_id: float | None = None,  # budget id <-> LiteLLM_BudgetTable
    soft_budget: float | None = None,  # soft_budget is used to set soft Budgets Per user
    max_budget: float | None = None,  # max_budget is used to Budget Per user
    blocked: bool | None = None,
    budget_duration: str | None = None,  # max_budget is used to Budget Per user
    token: str | None = None,
    key: str
    | None = None,  # dev-friendly alt param for 'token'. Exposed on `/key/generate` for setting key value yourself.
    user_id: str | None = None,
    user_alias: str | None = None,
    team_id: str | None = None,
    agent_id: str | None = None,
    user_email: str | None = None,
    user_role: str | None = None,
    max_parallel_requests: int | None = None,
    metadata: Mapping[str, object] | None = {},
    tpm_limit: int | None = None,
    rpm_limit: int | None = None,
    tpd_limit: int | None = None,
    query_type: Literal["insert_data", "update_data"] = "insert_data",
    update_key_values: Mapping[str, object] | None = None,
    key_alias: str | None = None,
    allowed_cache_controls: list | None = [],
    permissions: Mapping[str, object] | None = {},
    model_max_budget: dict[str, object] | None = {},
    budget_fallbacks: Mapping[str, object] | None = None,
    model_rpm_limit: Mapping[str, object] | None = None,
    model_tpm_limit: Mapping[str, object] | None = None,
    mcp_rpm_limit: Mapping[str, int] | None = None,
    tag_rpm_limit: Mapping[str, int] | None = None,
    guardrails: Sequence[str] | None = None,
    policies: Sequence[str] | None = None,
    prompts: Sequence[str] | None = None,
    teams: list | None = None,
    organization_id: str | None = None,
    project_id: str | None = None,
    table_name: Literal["key", "user"] | None = None,
    send_invite_email: bool | None = None,
    created_by: str | None = None,
    updated_by: str | None = None,
    allowed_routes: list | None = None,
    allowed_ips: list[str] | None = None,  # mutable-ok: this JSON list passes through to Prisma
    key_type: str | None = None,
    sso_user_id: str | None = None,
    object_permission_id: str | None = None,  # object_permission_id <-> LiteLLM_ObjectPermissionTable
    object_permission: LiteLLM_ObjectPermissionBase | None = None,
    auto_rotate: bool | None = None,
    rotation_interval: str | None = None,
    router_settings: dict[str, object] | None = None,
    access_group_ids: list[str] | None = None,
    budget_limits: list | None = None,  # multiple concurrent budget windows
    *,
    llm_router: Router | None = None,
    actor: UserAPIKeyAuth | None = None,
    rollover_max_budget: object = None,
    key_writer: KeyWriter | None = None,
):
    customer_metadata: Final = validated_customer_key_metadata(_DECODED_JSON.validate_python(metadata), None, actor)
    from litellm.proxy.proxy_server import premium_user, prisma_client

    if prisma_client is None:
        raise Exception("Connect Proxy to database to generate keys - https://docs.litellm.ai/docs/proxy/virtual_keys ")

    await validate_router_settings_weights(
        router_settings,
        team_id=team_id,
        prisma_client=prisma_client,
        llm_router=llm_router,
    )

    if token is None:
        if key is not None:
            token = key
        else:
            token = f"sk-{secrets.token_urlsafe(LENGTH_OF_LITELLM_GENERATED_KEY)}"

    if isinstance(duration, str):
        duration_seconds: Final = duration_in_seconds(duration)
        expires = datetime.now(timezone.utc) + timedelta(seconds=duration_seconds)
    else:
        expires = duration

    if key_budget_duration is None:  # one-time budget
        key_reset_at = None
    else:
        key_reset_at = get_budget_reset_time(budget_duration=key_budget_duration)

    if budget_duration is None:  # one-time budget
        reset_at = None
    else:
        reset_at = get_budget_reset_time(budget_duration=budget_duration)

    # Initialize reset_at for each budget window
    budget_limits_json: str | None = None
    if budget_limits:
        initialized_windows: Final = []
        for window in budget_limits:
            w = dict(window) if not isinstance(window, dict) else {**window}
            initialized_windows.append({**w, **get_budget_window_reset_fields(str(w["budget_duration"]))})
        budget_limits_json = json.dumps(initialized_windows)

    aliases_json: Final = json.dumps(aliases)
    config_json: Final = json.dumps(config)
    permissions_json: Final = json.dumps(permissions)
    router_settings_json: Final = safe_dumps(router_settings) if router_settings is not None else safe_dumps({})

    metadata_json: Final = metadata_json_with_limits(
        customer_metadata,
        model_rpm_limit=model_rpm_limit,
        model_tpm_limit=model_tpm_limit,
        mcp_rpm_limit=mcp_rpm_limit,
        tag_rpm_limit=tag_rpm_limit,
        guardrails=guardrails,
        policies=policies,
        prompts=prompts,
        logging_references_approved=actor is not None and actor.user_role == LitellmUserRoles.PROXY_ADMIN,
    )
    validate_model_max_budget(model_max_budget)
    model_max_budget_json: Final = json.dumps(model_max_budget)
    budget_fallbacks_json: Final = json.dumps(budget_fallbacks or {})
    user_role = user_role
    tpm_limit = tpm_limit
    rpm_limit = rpm_limit
    allowed_cache_controls = allowed_cache_controls

    try:
        # Create a new verification token (you may want to enhance this logic based on your needs)

        user_data: Final = {
            "max_budget": max_budget,
            "user_email": user_email,
            "user_id": user_id,
            "user_alias": user_alias,
            "team_id": team_id,
            "organization_id": organization_id,
            "user_role": user_role,
            "spend": spend,
            "models": models,
            "metadata": metadata_json,
            "max_parallel_requests": max_parallel_requests,
            "tpm_limit": tpm_limit,
            "rpm_limit": rpm_limit,
            "budget_duration": budget_duration,
            "budget_reset_at": reset_at,
            "allowed_cache_controls": allowed_cache_controls,
            "sso_user_id": sso_user_id,
            "object_permission_id": object_permission_id,
        }
        if teams is not None:
            user_data["teams"] = teams
        if request_type == "user" and rollover_max_budget is not None:
            user_data["rollover_max_budget"] = _ROLLOVER_CAP_VALUE.validate_python(rollover_max_budget)
        if request_type == "user" and budget_limits_json is not None:
            user_data["budget_limits"] = budget_limits_json
        if model_max_budget:
            # Only when supplied: the SSO and default-key callers reach this with the
            # empty default, and writing that would clear an existing user's budgets.
            user_data["model_max_budget"] = model_max_budget_json
        key_data: Final = {
            "token": token,
            "key_alias": key_alias,
            "expires": expires,
            "models": models,
            "aliases": aliases_json,
            "config": config_json,
            "spend": spend,
            "max_budget": key_max_budget,
            "user_id": user_id,
            "team_id": team_id,
            "agent_id": agent_id,
            "project_id": project_id,
            "max_parallel_requests": max_parallel_requests,
            "metadata": metadata_json,
            "tpm_limit": tpm_limit,
            "rpm_limit": rpm_limit,
            "tpd_limit": tpd_limit,
            "budget_duration": key_budget_duration,
            "budget_reset_at": key_reset_at,
            "allowed_cache_controls": allowed_cache_controls,
            "permissions": permissions_json,
            "model_max_budget": model_max_budget_json,
            "budget_fallbacks": budget_fallbacks_json,
            "organization_id": organization_id,
            "budget_id": budget_id,
            "blocked": blocked,
            "budget_limits": None if request_type == "user" and team_id is None else budget_limits_json,
            "created_by": created_by,
            "updated_by": updated_by,
            "allowed_routes": allowed_routes or [],
            "allowed_ips": allowed_ips or [],
            "key_type": key_type,
            "object_permission_id": object_permission_id,
            "router_settings": router_settings_json,
            "access_group_ids": access_group_ids or [],
        }

        # Add rotation fields if auto_rotate is enabled
        _set_key_rotation_fields(
            data=key_data,
            auto_rotate=auto_rotate or False,
            rotation_interval=rotation_interval,
        )

        if (
            get_secret("DISABLE_KEY_NAME", False) is True
        ):  # allow user to disable storing abbreviated key name (shown in UI, to help figure out which key spent how much)
            pass
        else:
            key_data["key_name"] = abbreviate_api_key(api_key=token)
        saved_token: Final = copy.deepcopy(key_data)
        if isinstance(saved_token["aliases"], str):
            saved_token["aliases"] = json.loads(saved_token["aliases"])
        if isinstance(saved_token["config"], str):
            saved_token["config"] = json.loads(saved_token["config"])
        if isinstance(saved_token["metadata"], str):
            saved_token["metadata"] = json.loads(saved_token["metadata"])
        if isinstance(saved_token["permissions"], str):
            saved_token["permissions"] = json.loads(saved_token["permissions"])
        if (
            isinstance(saved_token["permissions"], dict)
            and "get_spend_routes" in saved_token["permissions"]
            and premium_user is not True
        ):
            require_enterprise_license("get_spend_routes")
        if isinstance(saved_token["model_max_budget"], str):
            saved_token["model_max_budget"] = json.loads(saved_token["model_max_budget"])
        router_settings = cast(dict | None, saved_token.get("router_settings"))
        if router_settings is not None and isinstance(router_settings, str):
            try:
                saved_token["router_settings"] = yaml.safe_load(router_settings)
            except yaml.YAMLError:
                # If it's not valid JSON/YAML, keep as is or set to empty dict
                saved_token["router_settings"] = {}

        if saved_token.get("expires", None) is not None and isinstance(saved_token["expires"], datetime):
            saved_token["expires"] = saved_token["expires"].isoformat()
        if prisma_client is not None:
            if table_name is None or table_name == "user":  # do not auto-create users for `/key/generate`
                ## CREATE USER (If necessary)
                if query_type == "insert_data":
                    user_row = cast(  # cast-ok: table_name="user" is the insert_data branch returning the user row
                        "prisma_models.LiteLLM_UserTable | None",
                        await prisma_client.insert_data(
                            data=user_data, table_name="user", allow_existing_user=request_type != "user"
                        ),
                    )

                    if user_row is None:
                        raise Exception("Failed to create user")
                    ## use default user model list if no key-specific model list provided
                    if len(user_row.models) > 0 and len(key_data["models"]) == 0:
                        key_data["models"] = user_row.models
                elif query_type == "update_data":
                    user_row = await prisma_client.update_data(
                        data=user_data,
                        table_name="user",
                        update_key_values=update_key_values,
                    )
            if table_name is not None and table_name == "user":
                # do not create a key if table name is set to just 'user'
                # we only need to ensure this exists in the user table
                # the LiteLLM_VerificationToken table will increase in size if we don't do this check
                return user_data

            if project_id is not None:
                await _check_key_project_team(
                    project_id=project_id,
                    key_team_id=team_id,
                    prisma_client=prisma_client,
                )

            ## CREATE KEY
            verbose_proxy_logger.debug(
                "prisma_client: Creating Key= %s",
                {**key_data, "token": hash_token(token=token)},
            )
            insert_key: Final = (
                prisma_client.insert_data
                if key_writer is None
                else partial(prisma_client.insert_data, key_writer=key_writer)
            )
            insert_data: Final = cast(  # cast-ok: key_data is constructed locally with string keys
                Mapping[str, object], key_data
            )
            create_key_response: Final = await insert_key(data=insert_data, table_name="key")

            key_data["token_id"] = getattr(create_key_response, "token", None)
            created_token_hash: Final = getattr(create_key_response, "token", None)
            if isinstance(key_writer, GrantedKeyWriter):
                try:
                    await invalidate_access_group_caches(sorted(set(access_group_ids or ())))
                except Exception as error:  # noqa: BLE001  # the key has committed and its secret is returned only once
                    verbose_proxy_logger.warning(
                        "Created key but group cache eviction failed: %s", type(error).__name__
                    )
            elif isinstance(created_token_hash, str):
                await sync_key_access_group_membership(
                    prisma_client=prisma_client,
                    key_token=created_token_hash,
                    previous_access_group_ids=None,
                    updated_access_group_ids=access_group_ids,
                )
            key_data["litellm_budget_table"] = getattr(create_key_response, "litellm_budget_table", None)
            key_data["created_at"] = getattr(create_key_response, "created_at", None)
            key_data["updated_at"] = getattr(create_key_response, "updated_at", None)

            # Deserialize router_settings from JSON string to dict for response
            router_settings_value: Final = key_data.get("router_settings")
            if router_settings_value is not None and isinstance(router_settings_value, str):
                try:
                    key_data["router_settings"] = yaml.safe_load(router_settings_value)
                except yaml.YAMLError:
                    # If it's not valid JSON/YAML, keep as is or set to empty dict
                    key_data["router_settings"] = {}
    except Exception as e:
        verbose_proxy_logger.error("litellm.proxy.proxy_server.generate_key_helper_fn(): Exception occured - %s", e)
        verbose_proxy_logger.debug(traceback.format_exc())
        if isinstance(e, HTTPException):
            raise e
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": "Internal Server Error."},
        )

    # Add budget related info in key_data - this ensures it's returned
    key_data["budget_id"] = budget_id

    if request_type == "user":
        # if this is a /user/new request update the key_date with user_data fields
        key_data.update(user_data)

    return key_data


async def can_modify_verification_token(
    key_info: LiteLLM_VerificationToken,
    user_api_key_cache: UserApiKeyCache,
    user_api_key_dict: UserAPIKeyAuth,
    prisma_client: PrismaClient,
) -> bool:
    """
    Check if user has permission to modify (delete/regenerate) a verification token.

    Rules:
    - Proxy admin can modify any key
    - Internal jobs service account can modify any key (for auto-rotation)
    - For team keys: only team admin or key owner can modify
    - For personal keys: only key owner can modify

    Args:
        key_info: The verification token to check
        user_api_key_cache: Cache for user API keys
        user_api_key_dict: The user making the request
        prisma_client: Prisma client for database access

    Returns:
        True if user can modify the key, False otherwise
    """
    from litellm.constants import LITELLM_INTERNAL_JOBS_SERVICE_ACCOUNT_NAME

    is_team_key: Final = _is_team_key(data=key_info)

    # 1. Proxy admin can modify any key
    if user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value:
        return True

    # 2. Internal jobs service account can modify any key (for auto-rotation)
    if user_api_key_dict.api_key == LITELLM_INTERNAL_JOBS_SERVICE_ACCOUNT_NAME:
        return True

    # 3. For team keys: only team admin or key owner can modify
    if is_team_key and key_info.team_id is not None:
        # Get team object to check if user is team admin
        team_table: Final = await get_team_object(
            team_id=key_info.team_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            check_db_only=True,
        )

        if team_table is None:
            return False

        # Check if user is team admin
        if is_team_admin(
            user_api_key_dict=user_api_key_dict,
            team_obj=team_table,
        ):
            return True

        # Check if the key belongs to the user (they own it)
        if key_info.user_id is not None and key_info.user_id == user_api_key_dict.user_id:
            return True

        # Not team admin and doesn't own the key
        return False

    # 4. For personal keys: only key owner can modify
    if key_info.user_id is not None and key_info.user_id == user_api_key_dict.user_id:
        return True

    # Default: deny
    return False


@with_service_target(AUTH_OBJECTS_TARGET)
async def delete_verification_tokens(
    tokens: list,
    user_api_key_cache: UserApiKeyCache,
    user_api_key_dict: UserAPIKeyAuth,
    litellm_changed_by: str | None = None,
) -> tuple[dict[str, object] | None, list[LiteLLM_VerificationToken]]:
    """
    Helper that deletes the list of tokens from the database

    - check if user is proxy admin
    - check if user is team admin and key is a team key

    Args:
        tokens: List of tokens to delete
        user_id: Optional user_id to filter by

    Returns:
        Tuple[Optional[Dict], List[LiteLLM_VerificationToken]]:
            Optional[Dict]:
                - Number of deleted tokens
            List[LiteLLM_VerificationToken]:
                - List of keys being deleted, this contains information about the key_alias, token, and user_id being deleted,
                this is passed down to the KeyManagementEventHooks to delete the keys from the secret manager and handle audit logs
    """
    from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj

    failed_tokens: list[object] = []
    try:
        if prisma_client:
            hashed_tokens: Final[list[str]] = [hash_token_if_needed(token=key) for key in tokens]
            tokens = hashed_tokens
            _keys_being_deleted: Final[list[LiteLLM_VerificationToken]] = cast(  # cast-ok: find_many returns a list
                "list[LiteLLM_VerificationToken]",
                await _prisma_table(VerificationTokenRepository(prisma_client)).find_many(
                    where={"token": {"in": hashed_tokens}}
                ),
            )

            if len(_keys_being_deleted) == 0:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail={"error": "No keys found"},
                )

            if user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value:
                authorized_keys = _keys_being_deleted
            else:
                authorized_keys = []
                for key in _keys_being_deleted:
                    if await can_modify_verification_token(
                        key_info=key,
                        user_api_key_cache=user_api_key_cache,
                        user_api_key_dict=user_api_key_dict,
                        prisma_client=prisma_client,
                    ):
                        authorized_keys.append(key)
                    else:
                        raise HTTPException(
                            status_code=status.HTTP_403_FORBIDDEN,
                            detail={"error": "You are not authorized to delete this key"},
                        )
            await persist_deleted_verification_tokens(
                keys=authorized_keys,
                prisma_client=prisma_client,
                user_api_key_dict=user_api_key_dict,
                litellm_changed_by=litellm_changed_by,
            )

            # Snapshot before the delete: the FK cascade drops the mapping rows, but their
            # cached jwt_key_mapping entries still resolve to the now-dead token (LIT-5380).
            jwt_mapping_cache_keys: Final[tuple[str, ...]] = tuple(
                cache_key
                for keys_for_token in await asyncio.gather(
                    *(
                        get_jwt_key_mapping_cache_keys_for_token(
                            hashed_token=key.token,
                            prisma_client=prisma_client,
                        )
                        for key in authorized_keys
                        if key.token is not None
                    )
                )
                for cache_key in keys_for_token
            )

            if user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value:
                deleted_tokens = await prisma_client.delete_data(tokens=tokens)
                if deleted_tokens is not None and len(deleted_tokens) != len(tokens):
                    failed_tokens = [token for token in tokens if token not in deleted_tokens]
            else:
                deletion_tasks: Final = [prisma_client.delete_data(tokens=[key.token]) for key in authorized_keys]
                await asyncio.gather(*deletion_tasks)

                deleted_tokens = [key.token for key in authorized_keys]
                if len(deleted_tokens) != len(tokens):
                    failed_tokens = [token for token in tokens if token not in deleted_tokens]

            await evict_and_broadcast(cache_keys=jwt_mapping_cache_keys, user_api_key_cache=user_api_key_cache)

        else:
            raise Exception("DB not connected. prisma_client is None")
    except Exception as e:
        verbose_proxy_logger.exception(
            "litellm.proxy.proxy_server.delete_verification_tokens(): Exception occured - %s", e
        )
        verbose_proxy_logger.debug(traceback.format_exc())
        raise e

    await delete_cache_key_objects(
        hashed_tokens=tuple(token for token in hashed_tokens if _HASHED_TOKEN.fullmatch(token) is not None),
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )
    await PrismaChatStore(prisma_client).delete_for_principals(
        key_hashes=tuple(token for key in authorized_keys if (token := key.token) is not None)
    )

    # After credential invalidation, so a failure here can never keep a deleted key alive.
    for deleted_key in authorized_keys:
        if deleted_key.token is not None:
            await sync_key_access_group_membership(
                prisma_client=prisma_client,
                key_token=deleted_key.token,
                previous_access_group_ids=deleted_key.access_group_ids,
                updated_access_group_ids=None,
            )

    return {
        "deleted_keys": deleted_tokens,
        "failed_tokens": failed_tokens,
    }, _keys_being_deleted


def _transform_verification_tokens_to_deleted_records(
    keys: Sequence[LiteLLM_VerificationToken],
    user_api_key_dict: UserAPIKeyAuth,
    litellm_changed_by: str | None = None,
) -> list[dict[str, object]]:
    """Transform verification tokens into deleted token records ready for persistence."""
    if not keys:
        return []

    deleted_at: Final = datetime.now(timezone.utc)
    records: Final = []
    for key in keys:
        key_payload = key.model_dump()
        deleted_record = LiteLLM_DeletedVerificationToken.model_validate(
            {
                **key_payload,
                "deleted_at": deleted_at,
                "deleted_by": user_api_key_dict.user_id,
                "deleted_by_api_key": user_api_key_dict.api_key,
                "litellm_changed_by": litellm_changed_by,
            }
        )
        record = dict[str, object](_as_object_dict(deleted_record.model_dump()))

        # Map org_id to organization_id (model uses org_id, but schema expects organization_id)
        org_id_value: object = record.pop("org_id", None)
        if org_id_value is not None:
            record["organization_id"] = org_id_value

        for json_field in [
            "aliases",
            "config",
            "permissions",
            "metadata",
            "model_spend",
            "model_max_budget",
            "budget_fallbacks",
            "router_settings",
        ]:
            if json_field in record and record[json_field] is not None:
                record[json_field] = json.dumps(record[json_field])

        for rel_key in (
            "litellm_budget_table",
            "litellm_organization_table",
            "object_permission",
            "id",
            "budget_limits",
        ):
            record.pop(rel_key, None)

        records.append(record)

    return records


async def _save_deleted_verification_token_records(
    records: Sequence[Mapping[str, object]],
    prisma_client: PrismaClient,
    tx: "Prisma | None" = None,
) -> None:
    """Save deleted verification token records to the database.

    ``tx`` runs the write on that transaction's connection instead of a fresh
    one, so a caller batching this with other writes gets one all-or-nothing
    commit.
    """
    if not records:
        return
    if tx is not None:
        await tx.litellm_deletedverificationtoken.create_many(data=records)
        return
    await _deleted_verification_token_table(prisma_client).create_many(data=records)


async def persist_deleted_verification_tokens(
    keys: Sequence[LiteLLM_VerificationToken],
    prisma_client: PrismaClient,
    user_api_key_dict: UserAPIKeyAuth,
    litellm_changed_by: str | None = None,
    tx: "Prisma | None" = None,
) -> None:
    """Persist deleted verification token records by transforming and saving them."""
    records: Final = _transform_verification_tokens_to_deleted_records(
        keys=keys,
        user_api_key_dict=user_api_key_dict,
        litellm_changed_by=litellm_changed_by,
    )
    await _save_deleted_verification_token_records(
        records=records,
        prisma_client=prisma_client,
        tx=tx,
    )


_persist_deleted_verification_tokens: Final = persist_deleted_verification_tokens


async def delete_key_aliases(
    key_aliases: list[str],
    user_api_key_cache: UserApiKeyCache,
    prisma_client: PrismaClient,
    user_api_key_dict: UserAPIKeyAuth,
    litellm_changed_by: str | None = None,
) -> tuple[dict[str, object] | None, list[LiteLLM_VerificationToken]]:
    _keys_being_deleted: Final = await _prisma_table(VerificationTokenRepository(prisma_client)).find_many(
        where={"key_alias": {"in": key_aliases}}
    )

    tokens: Final = [key.token for key in _keys_being_deleted]
    return await delete_verification_tokens(
        tokens=tokens,
        user_api_key_cache=user_api_key_cache,
        user_api_key_dict=user_api_key_dict,
        litellm_changed_by=litellm_changed_by,
    )


async def reencrypt_credentials_for_aes_migration(
    prisma_client: PrismaClient,
    user_api_key_dict: UserAPIKeyAuth,
    current_master_key: str,
    new_master_key: str,
) -> None:
    """
    Rotate the master key

    1. Get the values from the DB
        - Get models from DB
        - Get config from DB
    2. Decrypt the values
        - ModelTable
            - [{"model_name": "str", "litellm_params": {}}]
        - ConfigTable
    3. Encrypt the values with LITELLM_SALT_KEY when set, otherwise the new master key
    4. Update the values in the DB
    """
    import prisma

    from litellm.proxy.proxy_server import proxy_config

    encryption_key: Final = os.environ.get(SALT_KEY_ENV_VAR, new_master_key)
    stored_key: Final = os.environ.get(SALT_KEY_ENV_VAR, current_master_key)
    try:
        models: list[object] | None = (
            cast(  # cast-ok: find_many returns a real list, which TableActions widens to Sequence
                "list[object]", await _prisma_table(ModelRepository(prisma_client)).find_many()
            )
        )
    except Exception:
        models = None
    # 2. process model table
    if models:
        decrypted_models: Final = proxy_config.decrypt_model_list_from_db(new_models=models)
        verbose_proxy_logger.debug("ABLE TO DECRYPT MODELS - len(decrypted_models): %s", len(decrypted_models))
        reencrypted_models: Final = tuple(
            [
                reencrypted
                for model in decrypted_models
                if (
                    reencrypted := await add_model_to_db(
                        model_params=Deployment(**model),
                        user_api_key_dict=user_api_key_dict,
                        prisma_client=prisma_client,
                        new_encryption_key=encryption_key,
                        should_create_model_in_db=False,
                    )
                )
            ]
        )
        verbose_proxy_logger.debug("Re-encrypting litellm_params on %s model rows", len(reencrypted_models))
        async with _model_reencrypt_transaction(prisma_client) as tx:
            for reencrypted_model in reencrypted_models:
                await tx.litellm_proxymodeltable.update_many(
                    data=_ModelParamsUpdate(litellm_params=prisma.Json(reencrypted_model.litellm_params)),
                    where=_ModelRowWhere(model_id=reencrypted_model.model_id),
                )
        await publish_config_change(redis_cache=coordination_redis_cache(), object_type="litellm_proxymodeltable")
    # 3. process config table
    try:
        config = await _config_table(prisma_client, use_writer=True).find_many()
    except Exception:
        config = None

    if config:
        """If environment_variables is found, decrypt it and encrypt it with the new master key"""
        environment_variables_dict: Mapping[str, str] | None = {}
        for c in config:
            if c.param_name == "environment_variables":
                environment_variables_dict = _env_vars_param_value(c)

        if environment_variables_dict:
            decrypted_env_vars: Final = proxy_config.decrypt_and_set_db_env_variables(
                environment_variables=dict[str, str](environment_variables_dict)
            )
            encrypted_env_vars: Final = proxy_config.encrypt_env_variables(
                environment_variables=decrypted_env_vars,
                new_encryption_key=encryption_key,
            )

            if encrypted_env_vars:
                await _config_table(prisma_client).update(
                    where={"param_name": "environment_variables"},
                    data={"param_value": prisma.Json({**environment_variables_dict, **encrypted_env_vars})},
                )

    try:
        from litellm.proxy.guardrails.guardrail_registry import GuardrailRegistry

        await GuardrailRegistry.rotate_guardrail_params_master_key(
            prisma_client=prisma_client, new_master_key=encryption_key
        )
    except Exception as e:  # noqa: BLE001  # one store's failure must not abort the master-key rotation
        verbose_proxy_logger.warning("Failed to rotate guardrail params: %s", str(e))

    # 4. process MCP server table
    try:
        await rotate_mcp_server_credentials_master_key(
            prisma_client=prisma_client,
            touched_by=user_api_key_dict.user_id or LITELLM_PROXY_ADMIN_NAME,
            new_master_key=encryption_key,
        )
    except Exception as e:
        verbose_proxy_logger.warning("Failed to rotate MCP server credentials: %s", str(e))

    try:
        async with prisma_client.writer_db.tx(timeout=timedelta(minutes=2)) as tx:
            rotation: Final = await reencrypt_auth_profile_secrets(tx, from_key=stored_key, to_key=encryption_key)
        verbose_proxy_logger.info("Re-encrypted %s MCP auth profile secrets", rotation.rotated)
        if rotation.conflicts:
            verbose_proxy_logger.warning(
                "Skipped %s MCP servers whose auth profiles were edited during re-encryption", rotation.conflicts
            )
    except Exception as e:  # noqa: BLE001  # one store's failure must not abort the re-encryption
        verbose_proxy_logger.warning("Failed to rotate MCP auth profile credentials: %s", str(e))

    # 4b. process MCP user-scoped credentials table (BYOK + OAuth2 tokens)
    try:
        await rotate_mcp_user_credentials_master_key(
            prisma_client=prisma_client,
            new_master_key=encryption_key,
        )
    except Exception as e:
        verbose_proxy_logger.warning("Failed to rotate MCP user credentials: %s", str(e))

    # 4c. process MCP per-user environment variables table
    try:
        await rotate_mcp_user_env_vars_master_key(
            prisma_client=prisma_client,
            new_master_key=encryption_key,
        )
    except Exception as e:
        verbose_proxy_logger.warning("Failed to rotate MCP user env vars: %s", str(e))

    # 4d. process SSO identity assertion table (EMA subject tokens)
    try:
        await rotate_sso_identity_assertions_master_key(
            prisma_client=prisma_client,
            new_master_key=encryption_key,
        )
    except Exception as e:  # noqa: BLE001  # one store's failure must not abort the master-key rotation
        verbose_proxy_logger.warning("Failed to rotate SSO identity assertions: %s", str(e))

    try:
        await rotate_search_tools_master_key(prisma_client=prisma_client, new_master_key=encryption_key)
    except Exception as e:  # noqa: BLE001  # one store's failure must not abort the master-key rotation
        verbose_proxy_logger.warning("Failed to rotate search tool credentials: %s", str(e))

    # 5. process credentials table
    try:
        credentials = await _credentials_table(prisma_client).find_many()
    except Exception:
        credentials = None
    if credentials:
        from litellm.proxy.credential_endpoints.endpoints import update_db_credential

        for cred in credentials:
            try:
                decrypted_cred = proxy_config.decrypt_credentials(cred)
                encrypted_cred = update_db_credential(
                    db_credential=cred,
                    updated_patch=decrypted_cred,
                    new_encryption_key=encryption_key,
                )
                _cred_data = dict[str, object](_as_object_dict(encrypted_cred.model_dump(exclude_none=True)))
                if "credential_values" in _cred_data:
                    _cred_data["credential_values"] = prisma.Json(_cred_data["credential_values"])
                if "credential_info" in _cred_data:
                    _cred_data["credential_info"] = prisma.Json(_cred_data["credential_info"])
                await _credentials_table(prisma_client).update(
                    where={"credential_name": cred.credential_name},
                    data={
                        **_cred_data,
                        "updated_by": user_api_key_dict.user_id,
                    },
                )
            except Exception as e:
                verbose_proxy_logger.error("Failed to re-encrypt credential %s: %s", cred.credential_name, e)
                # Continue with next credential instead of failing entire rotation
                continue
        verbose_proxy_logger.debug("Successfully re-encrypted %s credentials with new master key", len(credentials))


async def rotate_master_key(prisma_client: PrismaClient, current_master_key: str, new_master_key: str) -> None:
    if SALT_KEY_ENV_VAR in os.environ or current_master_key == new_master_key:
        return
    async with prisma_client.writer_db.tx(timeout=timedelta(minutes=2)) as tx:
        result: Final = await reencrypt_stored_values(
            tx, from_key=current_master_key, to_key=new_master_key, require_unchanged=True, upgrade_legacy_mcp=True
        )
        if result is None:
            raise RuntimeError("Stored secrets changed during master key rotation. Retry with writes paused.")


_rotate_master_key: Final = rotate_master_key


def _require_proxy_admin(user_api_key_dict: UserAPIKeyAuth) -> None:
    from litellm.proxy._types import CommonProxyErrors

    if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN.value:
        raise HTTPException(
            status_code=403,
            detail={"error": CommonProxyErrors.not_allowed_access.value},
        )


@router.post(
    "/credentials/migrate-encryption",
    tags=["credential management"],
    dependencies=[Depends(user_api_key_auth)],
)
async def migrate_encryption_endpoint(
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    dry_run: bool = Query(
        False,
        description="If true, scan and report without writing any changes.",
    ),
):
    """
    Re-encrypt all at-rest credentials into the AES-256-GCM (``v2:gcm:``) format.

    Admin only. Requires ``general_settings.encryption_algorithm: aes-256-gcm``.
    Idempotent and resumable — re-running skips already-migrated values. Pass
    ``dry_run=true`` for a non-mutating scan (equivalent to ``--check``).
    """
    from litellm.proxy._types import CommonProxyErrors
    from litellm.proxy.management_endpoints.credential_migration import (
        migrate_encryption,
    )
    from litellm.proxy.proxy_server import prisma_client

    _require_proxy_admin(user_api_key_dict)
    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )

    report: Final = await migrate_encryption(
        prisma_client=prisma_client,
        user_api_key_dict=user_api_key_dict,
        dry_run=dry_run,
    )
    return {"status": "success", "dry_run": dry_run, "report": report.as_dict()}


@router.get(
    "/credentials/migrate-encryption/check",
    tags=["credential management"],
    dependencies=[Depends(user_api_key_auth)],
)
async def check_encryption_endpoint(
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Read-only residual scan for compliance attestation. Reports how many at-rest
    values are still in the legacy format. ``residual_legacy == 0`` attests no
    legacy ciphertext remains. Admin only; performs no writes.
    """
    from litellm.proxy._types import CommonProxyErrors
    from litellm.proxy.management_endpoints.credential_migration import (
        check_encryption,
    )
    from litellm.proxy.proxy_server import prisma_client

    _require_proxy_admin(user_api_key_dict)
    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )

    report: Final = await check_encryption(prisma_client=prisma_client)
    return {"status": "success", "report": report.as_dict()}


async def get_new_token(data: RegenerateKeyRequest | None) -> str:
    if data and data.new_key is not None:
        # Reject custom key values if disabled by admin
        await _check_custom_key_allowed(data.new_key)
        if not data.new_key.startswith("sk-"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error": "New key must start with 'sk-'. This is to distinguish a key hash (used by litellm for logging / internal logic) from the actual key."
                },
            )
        if len(data.new_key) < MINIMUM_CUSTOM_KEY_LENGTH:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"error": f"New key must be at least {MINIMUM_CUSTOM_KEY_LENGTH} characters long."},
            )
        new_token = data.new_key
    else:
        new_token = f"sk-{secrets.token_urlsafe(LENGTH_OF_LITELLM_GENERATED_KEY)}"
    return new_token


async def _insert_deprecated_key(
    prisma_client: "PrismaClient",
    old_token_hash: str,
    new_token_hash: str,
    grace_period: str | None,
    tx: "Prisma | None" = None,
) -> None:
    """
    Insert old key into deprecated table so it remains valid during grace period.

    Uses upsert to handle concurrent rotations gracefully.

    Parameters:
        prisma_client: DB client
        old_token_hash: Hash of the old key being rotated out
        new_token_hash: Hash of the new replacement key
        grace_period: Duration string (e.g. "24h", "2d") or None/empty for immediate revoke
    """
    grace_period_value: Final = grace_period or os.getenv("LITELLM_KEY_ROTATION_GRACE_PERIOD", "")
    if not grace_period_value:
        return

    try:
        grace_seconds: Final = duration_in_seconds(grace_period_value)
    except ValueError:
        verbose_proxy_logger.warning(
            "Invalid grace_period format: %s. Expected format like '24h', '2d'.",
            grace_period_value,
        )
        return

    if grace_seconds <= 0:
        return

    try:
        revoke_at: Final = datetime.now(timezone.utc) + timedelta(seconds=grace_seconds)
        async with db_span("upsert", "LiteLLM_DeprecatedVerificationToken", operation="upsert"):
            if tx is not None:
                await tx.execute_raw("SAVEPOINT rotation_grace")
            try:
                await _deprecated_verification_token_table(prisma_client, tx).upsert(
                    where={"token": old_token_hash},
                    data={
                        "create": {
                            "token": old_token_hash,
                            "active_token_id": new_token_hash,
                            "revoke_at": revoke_at,
                        },
                        "update": {
                            "active_token_id": new_token_hash,
                            "revoke_at": revoke_at,
                        },
                    },
                )
            except Exception:
                if tx is not None:
                    await tx.execute_raw("ROLLBACK TO SAVEPOINT rotation_grace")
                raise
        verbose_proxy_logger.debug(
            "Deprecated key retained for %s (revoke_at: %s)",
            grace_period_value,
            revoke_at,
        )
    except Exception as deprecated_err:
        verbose_proxy_logger.warning(
            "Failed to insert deprecated key for grace period: %s",
            deprecated_err,
        )


async def _execute_virtual_key_regeneration(
    *,
    prisma_client: PrismaClient,
    llm_router: Router | None = None,
    key_in_db: LiteLLM_VerificationToken,
    hashed_api_key: str,
    key: str,
    data: RegenerateKeyRequest | None,
    user_api_key_dict: UserAPIKeyAuth,
    litellm_changed_by: str | None,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
) -> GenerateKeyResponse:
    """Generate new token, update DB, invalidate cache, and return response."""
    from litellm.proxy import proxy_server
    from litellm.proxy.proxy_server import hash_token

    if user_api_key_dict.allowed_ips and (data is None or data.allowed_ips is None):
        resolve_key_allowed_ips(key_in_db.allowed_ips or [], user_api_key_dict)

    # Mirror the /key/update ownership rebind guard. See helper docstring.
    _validate_caller_can_change_key_ownership(
        data=data,
        existing_key_row=key_in_db,
        user_api_key_dict=user_api_key_dict,
    )

    # Apply the same membership rule used on /key/update: when the caller
    # asks to point the regenerated key at a different organization_id,
    # require they are a member of (or proxy admin over) the target org.
    if data is not None and data.organization_id is not None:
        _existing_org_id: Final = getattr(key_in_db, "organization_id", None)
        _is_proxy_admin: Final = (
            user_api_key_dict.user_role is not None
            and user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value
        )
        if data.organization_id != _existing_org_id and not _is_proxy_admin:
            await _validate_caller_can_assign_key_org(
                user_api_key_dict=user_api_key_dict,
                organization_id=data.organization_id,
                prisma_client=prisma_client,
            )

    if data is not None:
        _existing_key_metadata: Final = getattr(key_in_db, "metadata", None)
        enforce_budget_throttle_is_admin_only(
            data=data, stored_throttle=_stored_budget_throttle(key_in_db), user_api_key_dict=user_api_key_dict
        )
        enforce_output_token_estimates_are_admin_only(
            data=data,
            existing_metadata=_existing_key_metadata if isinstance(_existing_key_metadata, dict) else None,
            user_api_key_dict=user_api_key_dict,
            entity="key",
        )
        enforce_batch_limits_are_admin_only(
            data=data,
            existing_metadata=_existing_key_metadata if isinstance(_existing_key_metadata, dict) else None,
            user_api_key_dict=user_api_key_dict,
            entity="key",
        )
        raise_on_key_config_model_list_change(data.config, key_in_db.config, user_api_key_dict)
        enforce_vector_store_index_grants_are_admin_only(
            data=data,
            top_level_grants=data.allowed_vector_store_indexes,
            existing_metadata=_existing_key_metadata if isinstance(_existing_key_metadata, dict) else None,  # pyright: ignore[reportUnknownArgumentType]  # stored metadata is a bare dict
            user_api_key_dict=user_api_key_dict,
            entity="key",
        )
        await _validate_end_user_budget_id_change(
            requested_budget_id=_requested_end_user_budget_id(data),
            existing_budget_id=get_key_end_user_budget_id(
                _existing_key_metadata if isinstance(_existing_key_metadata, dict) else None
            ),
            user_api_key_dict=user_api_key_dict,
            prisma_client=prisma_client,
        )

    new_token: Final = await get_new_token(data=data)
    new_token_hash: Final = hash_token(new_token)
    new_token_key_name: Final = abbreviate_api_key(api_key=new_token)

    non_default_values = {}
    if data is not None:
        update_request: Final = _regenerate_request_as_update_request(key=hashed_api_key, data=data)
        if update_request is not None:
            await _enforce_custom_key_update_policy(hook=_custom_key_update_hook(proxy_server), data=update_request)
            await _require_regenerate_budget_change_rights(
                update_request=update_request,
                key_in_db=key_in_db,
                user_api_key_dict=user_api_key_dict,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
            )
        # Enforce upperbound key params on regenerate (don't fill defaults)
        _enforce_upperbound_key_params(data, fill_defaults=False, existing_key_row=key_in_db)
        non_default_values = await prepare_key_update_data(
            data=data,
            existing_key_row=key_in_db,
            prisma_client=prisma_client,
            llm_router=llm_router,
            user_api_key_dict=user_api_key_dict,
        )
        # Only validate key_alias format if it's actually being changed
        new_key_alias: Final = non_default_values.get("key_alias")
        if new_key_alias != key_in_db.key_alias:
            _validate_key_alias_format(key_alias=new_key_alias)
        verbose_proxy_logger.debug("non_default_values: %s", non_default_values)
    await _enforce_custom_key_policy(
        hook=_custom_key_policy_hook(proxy_server),
        build_policy_request=lambda: _update_policy_request(
            operation="regenerate",
            existing_key_row=key_in_db,
            non_default_values=non_default_values,
            request=data if data is not None else RegenerateKeyRequest(),
        ),
    )
    object_permission_upsert: Final = await _prepare_key_update_object_permission(
        object_permission_data=non_default_values.get("object_permission"),
        existing_key_row=key_in_db,
        prisma_client=prisma_client,
    )
    key_update_values: Final = MappingProxyType(
        {field: value for field, value in non_default_values.items() if field != "object_permission"}
    )
    if data is not None:
        project_team_id: Final = await _check_key_project_team_on_mutation(
            data=data,
            existing_key_row=key_in_db,
            prisma_client=prisma_client,
        )
        if project_team_id is not None:
            await _check_caller_in_project_team(
                project_team_id=project_team_id,
                user_api_key_dict=user_api_key_dict,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
            )
    guard: Final = await regenerate_reach_guard(
        prisma_client,
        key_in_db,
        cast("Mapping[str, object]", non_default_values),  # cast-ok: prepare_key_update_data returns a bare dict
        object_permission_upsert,
    )
    update_values: Final = await _write_prepared_key_update_object_permission(
        data_json=key_update_values,
        upsert=object_permission_upsert,
        prisma_client=prisma_client,
        guard=guard,
    )
    aliasless_key_id: Final = (
        str(uuid.uuid4())
        if key_in_db.key_id is None
        and not key_in_db.key_alias
        and KeyManagementEventHooks.stored_virtual_key_secret_manager() is not None
        else None
    )
    update_data: Final = MappingProxyType(
        {
            "token": new_token_hash,
            "key_name": new_token_key_name,
            **update_values,
            **({"key_id": aliasless_key_id} if aliasless_key_id is not None else {}),
        }
    )

    jsonified_update_data: Final[Mapping[str, object]] = prisma_client.jsonify_object(data=update_data)

    # Snapshot before the token update: the FK cascade rewrites mapping rows to the new hash,
    # but their cached jwt_key_mapping entries still point at the old token (LIT-5379).
    jwt_mapping_cache_keys: Final = await get_jwt_key_mapping_cache_keys_for_token(
        hashed_token=hashed_api_key,
        prisma_client=prisma_client,
    )

    async def persist_rotation(tx: "Prisma | None") -> None:
        archived: Final = key_in_db.model_copy(update={"key_id": aliasless_key_id}) if aliasless_key_id else key_in_db
        await persist_deleted_verification_tokens(
            keys=[archived],
            prisma_client=prisma_client,
            user_api_key_dict=user_api_key_dict,
            litellm_changed_by=litellm_changed_by,
            tx=tx,
        )
        await _insert_deprecated_key(
            prisma_client=prisma_client,
            old_token_hash=hashed_api_key,
            new_token_hash=new_token_hash,
            grace_period=data.grace_period if data else None,
            tx=tx,
        )

    updated_token: Final = await _write_key_update(
        prisma_client=prisma_client,
        hashed_token=hashed_api_key,
        data=with_settings_updated_at(jsonified_update_data),
        existing_key_row=key_in_db,
        guard=guard,
        persist_rotation=persist_rotation,
    )
    updated_token_dict: Final[dict[str, object]] = dict(updated_token) if updated_token is not None else {}
    updated_token_dict["key"] = new_token
    updated_token_dict["token_id"] = updated_token_dict.pop("token")

    await invalidate_cached_object_permissions(
        object_permission_ids=(
            key_in_db.object_permission_id,
            update_values.get("object_permission_id"),
        ),
        user_api_key_cache=user_api_key_cache,
    )
    if hashed_api_key or key:
        await delete_cache_key_object(
            hashed_token=hash_token_if_needed(key),
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )

    await evict_and_broadcast(cache_keys=jwt_mapping_cache_keys, user_api_key_cache=user_api_key_cache)

    await repoint_key_owned_managed_resources(
        prisma_client=prisma_client,
        existing_key_row=key_in_db,
        previous_key_token=hashed_api_key,
        new_key_token=new_token_hash,
    )

    # After credential invalidation, so a failure here can never keep the old key alive.
    await sync_key_regeneration_access_group_membership(
        prisma_client=prisma_client,
        previous_key_token=hashed_api_key,
        new_key_token=new_token_hash,
        data=data,
        existing_key_row=key_in_db,
    )

    response: Final = GenerateKeyResponse.model_validate(updated_token_dict)
    asyncio.create_task(
        KeyManagementEventHooks.async_key_rotated_hook(
            data=data,
            existing_key_row=key_in_db,
            response=response,
            user_api_key_dict=user_api_key_dict,
            litellm_changed_by=litellm_changed_by,
        )
    )
    return response


def _check_regenerate_guardrail_opt_out(
    data: RegenerateKeyRequest | None,
    existing_metadata: Mapping[str, object] | None,
    user_api_key_dict: UserAPIKeyAuth,
) -> None:
    if data is None:
        return
    check_disable_global_guardrails_caller_permission(
        data.disable_global_guardrails,
        data.metadata,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # request models declare `metadata` as bare dict
        user_api_key_dict,
        existing_metadata=existing_metadata,
    )


@router.post(
    "/key/{key:path}/regenerate",
    tags=["key management"],
    dependencies=[Depends(user_api_key_auth)],
)
@router.post(
    "/key/regenerate",
    tags=["key management"],
    dependencies=[Depends(user_api_key_auth)],
)
@management_endpoint_wrapper
async def regenerate_key_fn(
    key: str | None = None,
    data: RegenerateKeyRequest | None = None,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    litellm_changed_by: str | None = Header(
        None,
        description="The litellm-changed-by header enables tracking of actions performed by authorized users on behalf of other users, providing an audit trail for accountability",
    ),
) -> GenerateKeyResponse | None:
    """
    Regenerate an existing API key while optionally updating its parameters.

    Parameters:
    - key: str (path parameter) - The key to regenerate
    - data: Optional[RegenerateKeyRequest] - Request body containing optional parameters to update
        - key: Optional[str] - The key to regenerate.
        - new_master_key: Optional[str] - The new master key to use, if key is the master key.
        - new_key: Optional[str] - The new key to use, if key is not the master key. Must start with 'sk-' and be at least 16 characters long. If both set, new_master_key will be used.
        - allowed_ips: Optional[list[str]] - Omit or pass null to keep the list. Only proxy admins may clear it.
          The regenerated key must stay within a restricted non-admin caller's list.
        - key_alias: Optional[str] - User-friendly key alias
        - user_id: Optional[str] - User ID associated with key
        - team_id: Optional[str] - Team ID associated with key
        - models: Optional[list] - Model_name's a user is allowed to call
        - tags: Optional[List[str]] - Tags for organizing keys (Enterprise only)
        - spend: Optional[float] - Amount spent by key
        - max_budget: Optional[float] - Max budget for key
        - model_max_budget: Optional[Dict[str, BudgetConfig]] - Model-specific budgets keyed by model name, `*` pattern like "claude-opus*", or model access group, e.g. {"gpt-4": {"budget_limit": 0.0005, "time_period": "30d"}}
        - budget_fallbacks: Optional[Dict[str, List[str]]] - Per-model fallback chain tried in order when that model's own `model_max_budget` is exceeded, e.g. {"gpt-4o": ["gpt-4o-mini"]}.
        - budget_duration: Optional[str] - Budget reset period ("30d", "1h", etc.)
        - soft_budget: Optional[float] - Soft budget limit (warning vs. hard stop). Will trigger a slack alert when this soft budget is reached.
        - max_parallel_requests: Optional[int] - Rate limit for parallel requests
        - metadata: Optional[dict] - Metadata for key. Example {"team": "core-infra", "app": "app2"}
        - tpm_limit: Optional[int] - Tokens per minute limit
        - rpm_limit: Optional[int] - Requests per minute limit
        - model_rpm_limit: Optional[dict] - Model-specific RPM limits {"gpt-4": 100, "claude-v1": 200}
        - model_tpm_limit: Optional[dict] - Model-specific TPM limits {"gpt-4": 100000, "claude-v1": 200000}
        - allowed_cache_controls: Optional[list] - List of allowed cache control values
        - duration: Optional[str] - Key validity duration ("30d", "1h", etc.)
        - permissions: Optional[dict] - Key-specific permissions
        - guardrails: Optional[List[str]] - List of active guardrails for the key
        - blocked: Optional[bool] - Whether the key is blocked
        - grace_period: Optional[str] - Duration to keep old key valid after rotation (e.g. "24h", "2d"). Omitted = immediate revoke. Env: LITELLM_KEY_ROTATION_GRACE_PERIOD


    Returns:
    - GenerateKeyResponse containing the new key and its updated parameters

    Example:
    ```bash
    curl --location --request POST "http://localhost:4000/key/$LITELLM_API_KEY/regenerate" \
    --header "Authorization: Bearer $LITELLM_MASTER_KEY" \
    --header 'Content-Type: application/json' \
    --data-raw '{
        "max_budget": 100,
        "metadata": {"team": "core-infra"},
        "models": ["gpt-4", "gpt-3.5-turbo"]
    }'
    ```

    Note: This is an Enterprise feature. It requires a premium license to use.
    """
    try:
        refuse_unwritten_grants(None if data is None else data.object_permission)
        from litellm.proxy.proxy_server import (
            hash_token,
            llm_router,
            master_key,
            premium_user,
            prisma_client,
            proxy_logging_obj,
            user_api_key_cache,
        )

        if data is not None:
            _check_allowed_routes_caller_permission(
                allowed_routes=data.allowed_routes,
                user_api_key_dict=user_api_key_dict,
                allowed_routes_was_provided="allowed_routes" in data.model_fields_set,
            )
            check_allowed_passthrough_routes_caller_permission(data, user_api_key_dict)
            check_permissions_caller_permission(
                data=data,
                user_api_key_dict=user_api_key_dict,
            )
            # Mirror /key/generate's post-handle_key_type recheck so a
            # non-admin can't elevate via a key_type preset that the
            # regenerate flow would otherwise carry through unchecked.
            # The empty dict is intentional — `handle_key_type` is reused
            # purely as a side-effect-free lookup of the preset bucket, not
            # to mutate an existing `data_json`. Do not pass a real
            # `data_json` here; that path would write the derived routes
            # into the DB update payload and is owned by
            # `_common_key_generation_helper`.
            _check_allowed_routes_caller_permission(
                allowed_routes=handle_key_type(data, {}).get("allowed_routes"),
                user_api_key_dict=user_api_key_dict,
                allow_safe_presets=True,
            )

        # Premium-gate bypass for master-key rotation must verify the
        # caller actually holds the master key, not just that the request
        # body has a ``new_master_key`` field. A presence-only check let
        # any non-premium caller skip the enterprise gate by sending any
        # value in that field.
        regenerate_target_key: Final = data.key if data and data.key else key
        is_master_key_regeneration: Final = (
            data is not None
            and data.new_master_key is not None
            and is_master_key(api_key=regenerate_target_key, _master_key=master_key)
        )

        if (
            premium_user is not True and not is_master_key_regeneration
        ):  # allow master key regeneration for non-premium users
            raise ValueError(
                f"Regenerating Virtual Keys is an Enterprise feature, {CommonProxyErrors.not_premium_user.value}"
            )

        # Check if key exists, raise exception if key is not in the DB
        key = data.key if data and data.key else key
        if not key:
            raise HTTPException(status_code=400, detail={"error": "No key passed in."})
        ### 1. Create New copy that is duplicate of existing key
        ######################################################################

        # create duplicate of existing key
        # set token = new token generated
        # insert new token in DB

        # create hash of token
        if prisma_client is None:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={"error": "DB not connected. prisma_client is None"},
            )

        _is_master_key_valid: Final = is_master_key(api_key=key, _master_key=master_key)

        if master_key is not None and data and _is_master_key_valid:
            if not data.new_master_key or not data.new_master_key.strip():
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={"error": "New master key is required."},
                )
            await rotate_master_key(
                prisma_client=prisma_client,
                current_master_key=master_key,
                new_master_key=data.new_master_key,
            )
            return GenerateKeyResponse(
                key=data.new_master_key,
                token=data.new_master_key,
                key_name=data.new_master_key,
                expires=None,
            )

        if "sk" not in key:
            hashed_api_key = key
        else:
            hashed_api_key = hash_token(key)

        _key_in_db: Final = await _prisma_table(VerificationTokenRepository(prisma_client)).find_unique(
            where={"token": hashed_api_key},
        )
        if _key_in_db is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"error": f"Key {key} not found."},
            )

        _check_regenerate_guardrail_opt_out(
            data,
            _key_in_db.metadata,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # LiteLLM_VerificationToken.metadata is a bare dict
            user_api_key_dict,
        )

        # check if user has permission to regenerate key
        await TeamMemberPermissionChecks.can_team_member_execute_key_management_endpoint(
            user_api_key_dict=user_api_key_dict,
            route=KeyManagementRoutes.KEY_REGENERATE,
            prisma_client=prisma_client,
            existing_key_row=_key_in_db,
            user_api_key_cache=user_api_key_cache,
        )

        # check if user has ownership permission to regenerate key
        if not await can_modify_verification_token(
            key_info=_key_in_db,
            user_api_key_cache=user_api_key_cache,
            user_api_key_dict=user_api_key_dict,
            prisma_client=prisma_client,
        ):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={"error": "You are not authorized to regenerate this key"},
            )
        check_denied_passthrough_routes_caller_permission(
            data,
            user_api_key_dict,
            existing_metadata=_key_in_db.metadata,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # LiteLLM_VerificationToken.metadata is a bare dict
        )
        await validate_guardrail_names(
            data.guardrails if data is not None else None,
            data.metadata if data is not None else None,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # request models declare `metadata` as bare dict
            _key_in_db.metadata,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # LiteLLM_VerificationToken.metadata is a bare dict
            prisma_client,
            license_first=True,
        )

        if data is not None and (data.access_group_ids or data.object_permission is not None):
            regenerate_team_table: LiteLLM_TeamTableCachedObj | None = None
            if _key_in_db.team_id is not None:
                regenerate_team_table = await get_team_object(
                    team_id=_key_in_db.team_id,
                    prisma_client=prisma_client,
                    user_api_key_cache=user_api_key_cache,
                    check_db_only=True,
                )
            _regen_is_proxy_admin: Final = user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value
            TeamMemberPermissionChecks.enforce_member_can_assign_access_groups(
                user_api_key_dict=user_api_key_dict,
                team_table=regenerate_team_table,
                access_group_ids=data.access_group_ids,
            )
            _regen_object_permission_dict = _object_permission_to_dict(data.object_permission)
            normalized_object_permission: Final = await validate_key_mcp_servers_against_team(
                object_permission=_regen_object_permission_dict,
                team_obj=regenerate_team_table,
                prisma_client=prisma_client,
                is_proxy_admin=_regen_is_proxy_admin,
            )
            if normalized_object_permission is not None:
                data.object_permission = LiteLLM_ObjectPermissionBase(**normalized_object_permission)
                _regen_object_permission_dict = normalized_object_permission
            await validate_key_search_tools_against_team(
                object_permission=_regen_object_permission_dict,
                team_obj=regenerate_team_table,
                is_proxy_admin=_regen_is_proxy_admin,
            )
            await validate_key_vector_stores_against_team(
                object_permission=_regen_object_permission_dict,
                team_obj=regenerate_team_table,
                is_proxy_admin=_regen_is_proxy_admin,
            )

        verbose_proxy_logger.info(
            "Key regeneration requested: key_alias=%s",
            getattr(_key_in_db, "key_alias", None),
        )
        verbose_proxy_logger.debug("key_in_db: %s", _key_in_db)

        # Normalize litellm_changed_by: if it's a Header object or not a string, convert to None
        if litellm_changed_by is not None and not isinstance(litellm_changed_by, str):
            litellm_changed_by = None

        return await _execute_virtual_key_regeneration(
            prisma_client=prisma_client,
            llm_router=llm_router,
            key_in_db=_key_in_db,
            hashed_api_key=hashed_api_key,
            key=key,
            data=data,
            user_api_key_dict=user_api_key_dict,
            litellm_changed_by=litellm_changed_by,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )
    except Exception as e:
        verbose_proxy_logger.exception("Error regenerating key: %s", e)
        raise handle_exception_on_proxy(e)


async def _check_proxy_or_team_admin_for_key(
    key_in_db: LiteLLM_VerificationToken,
    user_api_key_dict: UserAPIKeyAuth,
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
) -> None:
    if user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value:
        return

    if key_in_db.team_id is not None:
        team_table: Final = await get_team_object(
            team_id=key_in_db.team_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            check_db_only=True,
        )
        if team_table is not None:
            if is_team_admin(
                user_api_key_dict=user_api_key_dict,
                team_obj=team_table,
            ):
                return

    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail={"error": "You must be a proxy admin or team admin to reset key spend"},
    )


def _validate_reset_spend_value(reset_to: object, key_in_db: LiteLLM_VerificationToken) -> float:
    if not isinstance(reset_to, (int, float)):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "reset_to must be a float"},
        )

    reset_to = float(reset_to)

    if reset_to < 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "reset_to must be >= 0"},
        )

    current_spend: Final = key_in_db.spend or 0.0
    if reset_to > current_spend:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": f"reset_to ({reset_to}) must be <= current spend ({current_spend})"},
        )

    max_budget = key_in_db.max_budget
    if key_in_db.litellm_budget_table is not None:
        budget_max_budget: Final[float | None] = getattr(key_in_db.litellm_budget_table, "max_budget", None)
        if budget_max_budget is not None:
            if max_budget is None or budget_max_budget < max_budget:
                max_budget = budget_max_budget

    if max_budget is not None and reset_to > max_budget:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": f"reset_to ({reset_to}) must be <= budget ({max_budget})"},
        )

    return reset_to


def _window_with_reset_at(
    window: Mapping[str, object], stored_windows: Sequence[BudgetLimitEntry]
) -> Mapping[str, object]:
    """A resubmitted window keeps its running period, so editing one window never restarts the others."""
    duration: Final = str(window["budget_duration"])
    stored: Final = next(
        (w for w in stored_windows if w.budget_duration == duration and w.reset_at is not None),
        None,
    )
    fields: Final = {key: value for key, value in window.items() if key not in ("window_start", "reset_at")}
    if stored is None or stored.reset_at is None:
        return {**fields, **get_budget_window_reset_fields(duration)}
    return {
        **fields,
        "reset_at": stored.reset_at.isoformat(),
        **({"window_start": stored.window_start.isoformat()} if stored.window_start is not None else {}),
    }


def _advance_one_key_budget_window(window: Mapping[str, object], now: datetime) -> Mapping[str, object]:
    """Persist the manual reset's start so calendar arithmetic cannot restore cleared spend."""
    duration: Final = window.get("budget_duration")
    if not isinstance(duration, str) or not duration:
        return window
    start: Final = normalize_budget_window_start(now.astimezone(timezone.utc))
    new_reset_at: Final = start + timedelta(seconds=duration_in_seconds_from(start, duration))
    return {
        **window,
        "window_start": start.isoformat(),
        "reset_at": new_reset_at.isoformat(),
    }


async def _reset_key_budget_windows(
    prisma_client: PrismaClient,
    hashed_api_key: str,
) -> None:
    """Force-expire every one of a key's own `budget_limits` windows (extra
    time-windowed caps layered on top of the lifetime max_budget, e.g. a daily
    limit) so a manual spend reset also clears them, not just the lifetime
    counter.

    Persists the advanced `reset_at` boundaries BEFORE zeroing any window's
    Redis counter, not after: a window counter reading zero is only durable
    once every reader recomputing its floor from the DB sees the new
    boundary too (`get_current_spend` re-derives a window counter from real
    `LiteLLM_SpendLogs` rows inside `[window_start, now)` on every read below
    max_budget, see its `is_window` branch). Zeroing first would let a
    request racing the DB write compute `window_start` from the stale
    pre-reset boundary, re-sum the unchanged historical spend, and put the
    counter right back where it was before the write ever landed.
    """
    from litellm.proxy.proxy_server import set_spend_counter_with_floor_and_broadcast

    async with prisma_client.tx() as tx_ctx:
        tx: Final = cast("_KeyUpdateTx", tx_ctx)  # cast-ok: transaction exposes the same table actions
        windows: Final = await lock_budget_limits(tx, "LiteLLM_VerificationToken", hashed_api_key)
        if not windows:
            return
        now: Final = datetime.now(timezone.utc)
        reset_windows: Final = tuple(_advance_one_key_budget_window(w, now) for w in windows)
        await tx.litellm_verificationtoken.update(
            where={"token": hashed_api_key},
            data={"budget_limits": json.dumps(reset_windows, default=str)},
        )

    for window in reset_windows:
        duration = window.get("budget_duration")
        if isinstance(duration, str) and duration:
            counter_key = key_window_counter(hashed_api_key, duration)
            await set_spend_counter_with_floor_and_broadcast(counter_key=counter_key, value=0.0)


@router.post(
    "/key/{key:path}/reset_spend",
    tags=["key management"],
    dependencies=[Depends(user_api_key_auth)],
)
@management_endpoint_wrapper
async def reset_key_spend_fn(
    key: str,
    data: ResetSpendRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    litellm_changed_by: str | None = Header(
        None,
        description="The litellm-changed-by header enables tracking of actions performed by authorized users on behalf of other users, providing an audit trail for accountability",
    ),
) -> dict[str, object]:
    try:
        from litellm.proxy.proxy_server import (
            hash_token,
            invalidate_spend_counter,
            prisma_client,
            proxy_logging_obj,
            set_spend_counter_with_floor_and_broadcast,
            user_api_key_cache,
        )

        if prisma_client is None:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={"error": "DB not connected. prisma_client is None"},
            )

        if "sk" not in key:
            hashed_api_key = key
        else:
            hashed_api_key = hash_token(key)

        _key_in_db: Final = await _prisma_table(VerificationTokenRepository(prisma_client)).find_unique(
            where={"token": hashed_api_key},
            include={"litellm_budget_table": True},
        )
        if _key_in_db is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"error": f"Key {key} not found."},
            )

        current_spend: Final = _key_in_db.spend or 0.0
        reset_to: Final = _validate_reset_spend_value(data.reset_to, _key_in_db)

        await _check_proxy_or_team_admin_for_key(
            key_in_db=_key_in_db,
            user_api_key_dict=user_api_key_dict,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
        )

        updated_key: Final = await _prisma_table(VerificationTokenRepository(prisma_client)).update(
            where={"token": hashed_api_key},
            data={"spend": reset_to},
        )

        if updated_key is None:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={"error": "Failed to update key spend"},
            )

        # Reset the lifetime spend counter to the new value (not 0.0, so partial
        # resets are reflected correctly), and force-expire any of the key's own
        # budget_limits windows, so get_current_spend() returns the correct
        # amount for every enforcement check immediately instead of the stale
        # pre-reset value.
        _counter_key: Final = key_counter(hashed_api_key)
        await set_spend_counter_with_floor_and_broadcast(counter_key=_counter_key, value=reset_to)
        await invalidate_spend_counter(counter_key=committed_spend_key(_counter_key))
        await _reset_key_budget_windows(
            prisma_client=prisma_client,
            hashed_api_key=hashed_api_key,
        )

        # Evicting the cached key object LAST (after every DB write above has
        # committed) matters: a request landing between an earlier eviction and
        # a later write would re-fetch and re-cache the pre-write row, pinning
        # that pod to the stale budget_limits/spend for the rest of its own
        # cache TTL even though the DB is already correct.
        await delete_cache_key_object(
            hashed_token=hashed_api_key,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )

        max_budget: Final = updated_key.max_budget
        budget_reset_at: Final = updated_key.budget_reset_at

        return {
            "key_hash": hashed_api_key,
            "spend": reset_to,
            "previous_spend": current_spend,
            "max_budget": max_budget,
            "budget_reset_at": budget_reset_at,
        }
    except HTTPException:
        raise
    except Exception as e:
        verbose_proxy_logger.exception("Error resetting key spend: %s", e)
        raise handle_exception_on_proxy(e)


async def validate_key_list_check(
    user_api_key_dict: UserAPIKeyAuth,
    user_id: str | None,
    team_id: str | None,
    organization_id: str | None,
    key_alias: str | None,
    key_hash: str | None,
    prisma_client: PrismaClient,
) -> LiteLLM_UserTable | None:
    if user_api_key_has_admin_view(user_api_key_dict):
        return None

    if user_api_key_dict.user_id is None:
        raise ProxyException(
            message="You are not authorized to access this endpoint. No 'user_id' is associated with your API key.",
            type=ProxyErrorTypes.bad_request_error,
            param="user_id",
            code=status.HTTP_403_FORBIDDEN,
        )
    complete_user_info_db_obj: Final[BaseModel | None] = await _prisma_table(UserRepository(prisma_client)).find_unique(
        where={"user_id": user_api_key_dict.user_id},
        include={"organization_memberships": True},
    )

    if complete_user_info_db_obj is None:
        raise ProxyException(
            message="You are not authorized to access this endpoint. No 'user_id' is associated with your API key.",
            type=ProxyErrorTypes.bad_request_error,
            param="user_id",
            code=status.HTTP_403_FORBIDDEN,
        )

    complete_user_info: Final = LiteLLM_UserTable.model_validate(complete_user_info_db_obj.model_dump())

    # internal user can only see their own keys
    if user_id:
        if complete_user_info.user_id != user_id:
            raise ProxyException(
                message="You are not authorized to check another user's keys",
                type=ProxyErrorTypes.bad_request_error,
                param="user_id",
                code=status.HTTP_403_FORBIDDEN,
            )

    if team_id:
        if team_id not in complete_user_info.teams:
            raise ProxyException(
                message="You are not authorized to check this team's keys",
                type=ProxyErrorTypes.bad_request_error,
                param="team_id",
                code=status.HTTP_403_FORBIDDEN,
            )

    if organization_id:
        if complete_user_info.organization_memberships is None or organization_id not in [
            membership.organization_id for membership in complete_user_info.organization_memberships
        ]:
            raise ProxyException(
                message="You are not authorized to check this organization's keys",
                type=ProxyErrorTypes.bad_request_error,
                param="organization_id",
                code=status.HTTP_403_FORBIDDEN,
            )

    if key_hash:
        try:
            key_info: Final[LiteLLM_VerificationToken | None] = await _prisma_table(
                VerificationTokenRepository(prisma_client)
            ).find_unique(
                where={"token": key_hash},
            )
        except Exception:
            raise ProxyException(
                message="Key Hash not found.",
                type=ProxyErrorTypes.bad_request_error,
                param="key_hash",
                code=status.HTTP_403_FORBIDDEN,
            )
        if key_info is None:
            raise ProxyException(
                message="Key Hash not found.",
                type=ProxyErrorTypes.bad_request_error,
                param="key_hash",
                code=status.HTTP_403_FORBIDDEN,
            )
        can_user_query_key_info: Final = await _can_user_query_key_info(
            user_api_key_dict=user_api_key_dict,
            key=key_hash,
            key_info=key_info,
        )
        if not can_user_query_key_info:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"You are not allowed to access this key's info. Your role={user_api_key_dict.user_role}",
            )
    return complete_user_info


async def _fetch_user_team_objects(
    complete_user_info: LiteLLM_UserTable | None,
    prisma_client: PrismaClient,
) -> list[LiteLLM_TeamTable]:
    """Fetch team objects for all teams a user belongs to (single DB query)."""
    if complete_user_info is None or not complete_user_info.teams:
        return []

    teams: Final[Sequence[BaseModel] | None] = cast(  # cast-ok: the None guard below predates the non-optional seam
        "Sequence[BaseModel] | None",
        await TeamRepository(prisma_client).table.find_many(where={"team_id": {"in": complete_user_info.teams}}),
    )
    if teams is None:
        return []

    return [LiteLLM_TeamTable.model_validate(team.model_dump()) for team in teams]


def _get_admin_team_ids_from_objects(
    user_api_key_dict: UserAPIKeyAuth,
    team_objects: list[LiteLLM_TeamTable],
) -> list[str]:
    """Filter team objects to those where the user is an admin."""
    return [team.team_id for team in team_objects if is_team_admin(user_api_key_dict=user_api_key_dict, team_obj=team)]


def _get_team_ids_with_key_list_permission_from_objects(
    user_api_key_dict: UserAPIKeyAuth,
    team_objects: list[LiteLLM_TeamTable],
) -> list[str]:
    """Filter team objects to non-admin teams where the caller has /key/list
    permission via team_member_permissions. These teams should grant the
    caller full key visibility (same as a team admin), so other members'
    keys and service account keys (user_id=NULL) are returned."""
    return [
        team.team_id
        for team in team_objects
        if not is_team_admin(user_api_key_dict=user_api_key_dict, team_obj=team)
        and team_member_has_permission(
            user_api_key_dict=user_api_key_dict,
            team_obj=team,
            permission=KeyManagementRoutes.KEY_LIST.value,
        )
    ]


def _get_member_team_ids_from_objects(
    user_api_key_dict: UserAPIKeyAuth,
    team_objects: list[LiteLLM_TeamTable],
) -> list[str]:
    """Filter team objects to those where the user is a member (any role)."""
    return [
        team.team_id
        for team in team_objects
        if any(
            member.user_id is not None and member.user_id == user_api_key_dict.user_id
            for member in team.members_with_roles
        )
    ]


async def get_admin_team_ids(
    complete_user_info: LiteLLM_UserTable | None,
    user_api_key_dict: UserAPIKeyAuth,
    prisma_client: PrismaClient,
) -> list[str]:
    """Get all team IDs where the user is an admin."""
    team_objects: Final = await _fetch_user_team_objects(complete_user_info, prisma_client)
    return _get_admin_team_ids_from_objects(user_api_key_dict, team_objects)


async def get_member_team_ids(
    complete_user_info: LiteLLM_UserTable | None,
    user_api_key_dict: UserAPIKeyAuth,
    prisma_client: PrismaClient,
) -> list[str]:
    """
    Get all team IDs where the user is a member (any role, including admin).

    Used to determine which teams' service accounts (keys with user_id=NULL)
    a regular team member can see.
    """
    team_objects: Final = await _fetch_user_team_objects(complete_user_info, prisma_client)
    return _get_member_team_ids_from_objects(user_api_key_dict, team_objects)


VALID_EXPIRES_FILTER_VALUES: Final = frozenset({"active", "expired"})

KeyStatus = Literal["active", "expired", "revoked", "deleted"]
VALID_STATUS_FILTER_VALUES: Final[frozenset[KeyStatus]] = frozenset({"active", "expired", "revoked", "deleted"})


class _KeyStatusSource(LiteLLMBaseModel):
    blocked: bool | None = None
    expires: datetime | None = None


def _derive_key_status(row: Mapping[str, object], now: datetime) -> KeyStatus:
    source: Final = _KeyStatusSource.model_validate(row)
    if source.blocked is True:
        return "revoked"
    if source.expires is None:
        return "active"
    expires_utc: Final = source.expires if source.expires.tzinfo else source.expires.replace(tzinfo=timezone.utc)
    return "expired" if expires_utc < now else "active"


@router.get(
    "/key/list",
    tags=["key management"],
    dependencies=[Depends(user_api_key_auth)],
)
@management_endpoint_wrapper
async def list_keys(
    request: Request,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    page: int = Query(1, description="Page number", ge=1),
    size: int = Query(10, description="Page size", ge=1, le=100),
    user_id: str | None = Query(
        None,
        description="Filter keys by user ID. Exact match by default; set substring_matching=true (admin only) for case-insensitive substring matching.",
    ),
    team_id: str | None = Query(None, description="Filter keys by team ID"),
    organization_id: str | None = Query(None, description="Filter keys by organization ID"),
    key_hash: str | None = Query(None, description="Filter keys by key hash"),
    key_alias: str | None = Query(
        None,
        description="Filter keys by key alias. Exact match by default; set substring_matching=true for case-insensitive substring matching.",
    ),
    search: str | None = Query(
        None,
        description="Combined search: matches keys whose token (key hash) equals the value OR whose key_alias contains it (case-insensitive).",
    ),
    return_full_object: bool = Query(False, description="Return full key object"),
    include_team_keys: bool = Query(False, description="Include all keys for teams that user is an admin of."),
    include_created_by_keys: bool = Query(False, description="Include keys created by the user"),
    sort_by: str | None = Query(
        default=None,
        description="Column to sort by (e.g. 'user_id', 'created_at', 'spend')",
    ),
    sort_order: str = Query(default="desc", description="Sort order ('asc' or 'desc')"),
    expand: list[str] | None = Query(None, description="Expand related objects (e.g. 'user')"),
    status: str | None = Query(
        None,
        description="Filter by status: 'active' (not blocked, not expired), 'expired' (not blocked, past expiry), 'revoked' (blocked) or 'deleted' (archived keys). Omit to return live keys regardless of status.",
    ),
    project_id: str | None = Query(None, description="Filter keys by project ID"),
    access_group_id: str | None = Query(None, description="Filter keys by access group ID"),
    agent_id: str | None = Query(None, description="Filter keys by agent ID"),
    substring_matching: bool = Query(
        False,
        description="If true, match key_alias (any caller) and user_id (proxy admins only) as case-insensitive substrings instead of exact values. Defaults to false: /key/list matched these exactly before substring search was added, and an exact user_id filter must never return another user's keys.",
    ),
    expires: str | None = Query(
        None,
        description="Filter keys by expiration. 'expired' returns keys whose expires is in the past; 'active' returns keys that never expire or expire in the future. Omit to return keys regardless of expiration.",
    ),
) -> KeyListResponseObject:
    """
    List all keys for a given user / team / organization.

    Parameters:
        expand: Optional[List[str]] - Expand related objects (e.g. 'user' to include user information)
        status: Optional[str] - Filter by status: "active", "expired", "revoked" (blocked) or "deleted".
        "deleted" reads the LiteLLM_DeletedVerificationToken archive; the other values partition the
        live key table, so every live key matches exactly one of them.

    Returns:
        {
            "keys": List[str] or List[UserAPIKeyAuth],
            "total_count": int,
            "current_page": int,
            "total_pages": int,
        }

    When expand includes "user", each key object will include a "user" field with the associated user object.
    Note: When expand=user is specified, full key objects are returned regardless of the return_full_object parameter.
    """
    try:
        from litellm.proxy.proxy_server import prisma_client

        verbose_proxy_logger.debug("Entering list_keys function")

        if prisma_client is None:
            verbose_proxy_logger.error("Database not connected")
            raise Exception("Database not connected")

        if status is not None and status not in VALID_STATUS_FILTER_VALUES:
            raise HTTPException(
                status_code=400,
                detail={"error": "Invalid status value. Supported: 'active', 'expired', 'revoked', 'deleted'."},
            )

        if isinstance(expires, str) and expires not in VALID_EXPIRES_FILTER_VALUES:
            raise HTTPException(
                status_code=400,
                detail={"error": "Invalid expires value. Supported: 'active', 'expired'."},
            )

        complete_user_info: Final = await validate_key_list_check(
            user_api_key_dict=user_api_key_dict,
            user_id=user_id,
            team_id=team_id,
            organization_id=organization_id,
            key_alias=key_alias,
            key_hash=key_hash,
            prisma_client=prisma_client,
        )

        # Fetch team objects once when needed for either admin or member filtering.
        # This avoids duplicate DB queries for the same team data.
        if include_team_keys or include_created_by_keys:
            team_objects = await _fetch_user_team_objects(
                complete_user_info=complete_user_info,
                prisma_client=prisma_client,
            )
            member_team_ids = _get_member_team_ids_from_objects(
                user_api_key_dict=user_api_key_dict,
                team_objects=team_objects,
            )
        else:
            team_objects = []
            member_team_ids = None

        if include_team_keys:
            admin_team_ids = _get_admin_team_ids_from_objects(
                user_api_key_dict=user_api_key_dict,
                team_objects=team_objects,
            )
            # Non-admin members with /key/list permission get full team-key
            # visibility for that team — matching the UI contract that
            # granting this permission lets them see all keys within the team.
            list_permission_team_ids: Final = _get_team_ids_with_key_list_permission_from_objects(
                user_api_key_dict=user_api_key_dict,
                team_objects=team_objects,
            )
            if list_permission_team_ids:
                admin_team_ids = list({*admin_team_ids, *list_permission_team_ids})
        else:
            admin_team_ids = None

        is_proxy_admin: Final = user_api_key_dict.user_role in [
            LitellmUserRoles.PROXY_ADMIN.value,
            LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
        ]

        # Substring matching is opt-in. /key/list matched user_id and key_alias
        # exactly before substring search was added; auto-applying a substring
        # match to every admin call broke that contract and let a caller passing
        # an exact user_id (e.g. an integration scoping to one user with an admin
        # key) receive other users' keys (user_id="alice" -> "alice2"). Exact by
        # default restores the prior behavior; the dashboard opts in explicitly.
        use_substring_matching: Final = substring_matching and is_proxy_admin
        use_key_alias_substring_matching: Final = substring_matching

        # Admins may omit user_id to list all keys; non-admins are scoped to self.
        if not user_id and not is_proxy_admin:
            user_id = user_api_key_dict.user_id

        response: Final = await list_key_helper(
            prisma_client=prisma_client,
            page=page,
            size=size,
            user_id=user_id,
            team_id=team_id,
            key_alias=key_alias,
            key_hash=key_hash,
            return_full_object=return_full_object,
            organization_id=organization_id,
            admin_team_ids=admin_team_ids,
            member_team_ids=member_team_ids,
            include_created_by_keys=include_created_by_keys,
            sort_by=sort_by,
            sort_order=sort_order,
            expand=expand,
            status=status,
            project_id=project_id,
            access_group_id=access_group_id,
            agent_id=agent_id,
            use_substring_matching=use_substring_matching,
            use_key_alias_substring_matching=use_key_alias_substring_matching,
            expires_filter=expires if isinstance(expires, str) else None,
            search=search,
            include_mcp_auth_profiles=True,
        )

        verbose_proxy_logger.debug("Successfully prepared response")

        return response

    except Exception as e:
        verbose_proxy_logger.exception("Error in list_keys: %s", e)
        if isinstance(e, ProxyException):
            raise
        raise proxy_exception_for(e, default_status_code=fastapi.status.HTTP_500_INTERNAL_SERVER_ERROR) from e


async def _apply_non_admin_alias_scope(
    user_api_key_dict: UserAPIKeyAuth,
    prisma_client: PrismaClient,
    query_params: list[object],
    where_parts: list[str],
) -> None:
    """Append SQL scope conditions so non-admin users only see aliases for
    keys they own or keys belonging to teams they are members of."""
    scope_conditions: Final[list[str]] = []
    if user_api_key_dict.user_id:
        query_params.append(user_api_key_dict.user_id)
        scope_conditions.append(f"user_id = ${len(query_params)}")

    # Look up the user's teams from the user table
    user_teams: list[str] = []
    if user_api_key_dict.user_id:
        user_row: Final = await _prisma_table(UserRepository(prisma_client)).find_unique(
            where={"user_id": user_api_key_dict.user_id}
        )
        if user_row is not None:
            user_teams = getattr(user_row, "teams", []) or []

    if user_teams:
        team_placeholders: Final = ", ".join(f"${len(query_params) + i + 1}" for i in range(len(user_teams)))
        query_params.extend(user_teams)
        scope_conditions.append(f"team_id IN ({team_placeholders})")

    if scope_conditions:
        where_parts.append(f"({' OR '.join(scope_conditions)})")
    else:
        # No user_id and no teams — return nothing
        where_parts.append("FALSE")


@router.get(
    "/key/aliases",
    tags=["key management"],
    dependencies=[Depends(user_api_key_auth)],
)
@management_endpoint_wrapper
async def key_aliases(
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    page: int = Query(1, ge=1, description="Page number"),
    size: int = Query(50, ge=1, le=100, description="Page size"),
    search: str | None = Query(None, description="Search key aliases (case-insensitive partial match)"),
    team_id: str | None = Query(None, description="Filter aliases to keys belonging to this team"),
) -> dict[str, object]:
    """
    Lists key aliases with pagination and optional search.

    Non-admin users only see aliases for keys they own or keys belonging to
    their teams.

    Returns:
        {
            "aliases": List[str],
            "total_count": int,
            "current_page": int,
            "total_pages": int,
            "size": int,
        }
    """
    try:
        from litellm.proxy.proxy_server import prisma_client

        verbose_proxy_logger.debug("Entering key_aliases function")

        if prisma_client is None:
            verbose_proxy_logger.error("Database not connected")
            raise Exception("Database not connected")

        # Build a parameterized WHERE clause to avoid loading full rows into
        # memory. Raw SQL is used because the Prisma client wrapper does not
        # support column-level SELECT projection on find_many.
        #
        # $1 is always UI_SESSION_TOKEN_TEAM_ID (filters out UI session tokens).
        query_params: Final[list[object]] = [UI_SESSION_TOKEN_TEAM_ID]
        where_parts: Final = [
            "key_alias IS NOT NULL",
            "key_alias != ''",
            "(team_id IS NULL OR team_id != $1)",
        ]

        # Scope results for non-admin users: only show aliases for keys the
        # user owns or keys belonging to teams they are a member of.
        is_proxy_admin: Final = user_api_key_dict.user_role in [
            LitellmUserRoles.PROXY_ADMIN.value,
            LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
        ]
        if not is_proxy_admin:
            await _apply_non_admin_alias_scope(user_api_key_dict, prisma_client, query_params, where_parts)

        if search:
            query_params.append(f"%{search}%")
            where_parts.append(f"key_alias ILIKE ${len(query_params)}")

        if team_id:
            query_params.append(team_id)
            where_parts.append(f"team_id = ${len(query_params)}")

        where_sql: Final = " AND ".join(where_parts)

        count_sql: Final = f'SELECT COUNT(*) AS count FROM "LiteLLM_VerificationToken" WHERE {where_sql}'
        count_rows: Final = await query_raw_rows(prisma_client.db, count_sql, *query_params)
        total_count: Final = int_of(count_rows[0]["count"]) if count_rows else 0

        aliases_params: Final = query_params + [size, (page - 1) * size]
        limit_idx: Final = len(aliases_params) - 1
        offset_idx: Final = len(aliases_params)
        aliases_sql: Final = (
            f"SELECT key_alias"
            f' FROM "LiteLLM_VerificationToken"'
            f" WHERE {where_sql}"
            f" ORDER BY key_alias ASC"
            f" LIMIT ${limit_idx} OFFSET ${offset_idx}"
        )
        alias_rows: Final = await query_raw_rows(prisma_client.db, aliases_sql, *aliases_params)
        aliases: Final = [row["key_alias"] for row in alias_rows if row.get("key_alias")]

        total_pages: Final = -(-total_count // size) if total_count > 0 else 0
        verbose_proxy_logger.debug(
            "key_aliases: page=%s, size=%s, search=%r, total_count=%s, total_pages=%s",
            page,
            size,
            search,
            total_count,
            total_pages,
        )

        return {
            "aliases": aliases,
            "total_count": total_count,
            "current_page": page,
            "total_pages": total_pages,
            "size": size,
        }

    except Exception as e:
        verbose_proxy_logger.exception("Error in key_aliases: %s", e)
        if isinstance(e, ProxyException):
            raise
        raise proxy_exception_for(e, default_status_code=status.HTTP_500_INTERNAL_SERVER_ERROR) from e


def _validate_sort_params(
    sort_by: str | None, sort_order: str
) -> Mapping[str, object] | Sequence[Mapping[str, object]] | None:
    if sort_by is None:
        return None
    # Validate sort_by is a valid column
    valid_columns: Final = (
        "spend",
        "max_budget",
        "created_at",
        "updated_at",
        "token",
        "key_alias",
        "expires",
        "last_active",
        "budget_reset_at",
        "total_spend",
        "tpm_limit",
        "rpm_limit",
    )
    if sort_by not in valid_columns:
        raise HTTPException(
            status_code=400,
            detail={"error": f"Invalid sort column. Must be one of: {', '.join(valid_columns)}"},
        )

    # Validate sort_order
    if sort_order.lower() not in ["asc", "desc"]:
        raise HTTPException(
            status_code=400,
            detail={"error": "Invalid sort order. Must be 'asc' or 'desc'"},
        )

    direction: Final = sort_order.lower()
    nullable_sort_columns: Final = ("expires", "last_active", "budget_reset_at", "tpm_limit", "rpm_limit")
    if sort_by not in (*nullable_sort_columns, "total_spend"):
        return {sort_by: direction}
    return [
        {sort_by: {"sort": direction, "nulls": "last"}} if sort_by in nullable_sort_columns else {sort_by: direction},
        {"token": "asc"},
    ]


def _build_expires_where_clause(expires_filter: str, now: datetime) -> dict[str, object]:
    if expires_filter == "expired":
        return {"AND": [{"expires": {"not": None}}, {"expires": {"lt": now}}]}
    return {"OR": [{"expires": None}, {"expires": {"gte": now}}]}


def _not_blocked_where_clause() -> dict[str, object]:
    return {"OR": [{"blocked": None}, {"blocked": False}]}


def _build_status_where_clause(status_filter: str | None, now: datetime) -> dict[str, object] | None:
    if status_filter == "revoked":
        return {"blocked": True}
    if status_filter in ("expired", "active"):
        return {"AND": [_not_blocked_where_clause(), _build_expires_where_clause(status_filter, now)]}
    return None


def _build_key_search_where(search: str) -> KeySearchWhere:
    search_where: Final[KeySearchWhere] = {
        "OR": (
            {"token": search},
            {"key_alias": {"contains": search, "mode": "insensitive"}},
        )
    }
    return search_where


def _build_key_filter_conditions(
    user_id: str | None,
    team_id: str | None,
    organization_id: str | None,
    key_alias: str | None,
    key_hash: str | None,
    exclude_team_id: str | None,
    admin_team_ids: list[str] | None,
    member_team_ids: list[str] | None = None,
    include_created_by_keys: bool = False,
    project_id: str | None = None,
    access_group_id: str | None = None,
    agent_id: str | None = None,
    use_substring_matching: bool = False,
    use_key_alias_substring_matching: bool = False,
    expires_filter: str | None = None,
    search: str | None = None,
    status_filter: str | None = None,
) -> Mapping[str, object]:
    """Build filter conditions for key listing.

    Visibility rules:
    - Users always see their own keys (user_id match)
    - Team admins see ALL keys for their admin teams (via admin_team_ids)
    - Regular team members see only service accounts (user_id=NULL) for their
      teams (via member_team_ids). This prevents leaking other members' spend data.
    - created_by visibility is scoped to teams the user currently belongs to,
      so former members cannot see service accounts they created after leaving.
    """
    # Prepare filter conditions
    where: dict[str, object] = {}
    where.update(_get_condition_to_filter_out_ui_session_tokens())

    # Build the OR conditions for user's keys and admin team keys
    or_conditions: Final[list[dict[str, object]]] = []

    # Base conditions for user's own keys
    user_condition: Final[dict[str, object]] = {}
    if user_id and isinstance(user_id, str):
        if use_substring_matching:
            user_condition["user_id"] = {
                "contains": user_id,
                "mode": "insensitive",
            }
        else:
            user_condition["user_id"] = user_id
    if exclude_team_id and isinstance(exclude_team_id, str):
        user_condition["team_id"] = {"not": exclude_team_id}
    if organization_id and isinstance(organization_id, str):
        user_condition["organization_id"] = organization_id

    if user_condition:
        or_conditions.append(user_condition)

    # Add condition for created_by keys, scoped to user's current teams
    if include_created_by_keys and user_id:
        if member_team_ids is not None:
            if member_team_ids:
                # Scope created_by keys to teams user is still a member of,
                # or keys that have no team (personal keys)
                or_conditions.append(
                    {
                        "AND": [
                            {"created_by": user_id},
                            {
                                "OR": [
                                    {"team_id": {"in": member_team_ids}},
                                    {"team_id": None},
                                ]
                            },
                        ]
                    }
                )
            else:
                # User is not a member of any team, only show non-team created_by keys
                or_conditions.append({"AND": [{"created_by": user_id}, {"team_id": None}]})
        else:
            # No team membership info provided (backward compatibility for
            # direct _list_key_helper callers like Prometheus)
            or_conditions.append({"created_by": user_id})

    # Add condition for admin team keys (admins see ALL team keys)
    if admin_team_ids:
        or_conditions.append({"team_id": {"in": admin_team_ids}})

    # Add condition for member team service accounts (members only see keys with user_id=NULL)
    if member_team_ids:
        # Exclude teams where user is already admin (those are covered above with full visibility)
        member_only_team_ids: Final = [tid for tid in member_team_ids if tid not in (admin_team_ids or [])]
        if member_only_team_ids:
            or_conditions.append(
                {
                    "AND": [
                        {"team_id": {"in": member_only_team_ids}},
                        {"user_id": None},
                    ]
                }
            )

    # Combine conditions with OR if we have multiple conditions
    if len(or_conditions) > 1:
        where = {"AND": [where, {"OR": or_conditions}]}
    elif len(or_conditions) == 1:
        where.update(or_conditions[0])

    # Apply team_id, project_id and access_group_id as global AND filters so they
    # narrow results across all visibility conditions (own keys, team keys, etc.)
    now: Final = datetime.now(timezone.utc)
    status_where: Final = _build_status_where_clause(status_filter, now)
    global_filters: Final[tuple[Mapping[str, object], ...]] = (
        *(
            (
                {"key_alias": {"contains": key_alias, "mode": "insensitive"}}
                if use_key_alias_substring_matching
                else {"key_alias": key_alias},
            )
            if key_alias and isinstance(key_alias, str)
            else ()
        ),
        *(({"token": key_hash},) if key_hash and isinstance(key_hash, str) else ()),
        *((_build_key_search_where(search),) if isinstance(search, str) and search else ()),
        *(({"team_id": team_id},) if team_id and isinstance(team_id, str) else ()),
        *(({"project_id": project_id},) if project_id else ()),
        *(({"access_group_ids": {"hasSome": [access_group_id]}},) if access_group_id else ()),
        *(({"agent_id": agent_id},) if agent_id and isinstance(agent_id, str) else ()),
        *(
            (_build_expires_where_clause(expires_filter, now),)
            if expires_filter is not None and expires_filter in VALID_EXPIRES_FILTER_VALUES
            else ()
        ),
        *((status_where,) if status_where is not None else ()),
    )
    combined_where: Final[Mapping[str, object]] = {"AND": [where, *global_filters]} if global_filters else where
    verbose_proxy_logger.debug("Filter conditions: %s", combined_where)
    return combined_where


async def list_key_helper(
    prisma_client: PrismaClient,
    page: int,
    size: int,
    user_id: str | None,
    team_id: str | None,
    organization_id: str | None,
    key_alias: str | None,
    key_hash: str | None,
    exclude_team_id: str | None = None,
    return_full_object: bool = False,
    admin_team_ids: list[str] | None = None,  # New parameter for teams where user is admin
    member_team_ids: list[str]
    | None = None,  # Team IDs where user is a member (any role) - for service account visibility
    include_created_by_keys: bool = False,
    sort_by: str | None = None,
    sort_order: str = "desc",
    expand: list[str] | None = None,
    status: str | None = None,
    project_id: str | None = None,
    access_group_id: str | None = None,
    agent_id: str | None = None,
    use_substring_matching: bool = False,
    use_key_alias_substring_matching: bool = False,
    expires_filter: str | None = None,
    search: str | None = None,
    *,
    include_mcp_auth_profiles: bool = False,
) -> KeyListResponseObject:
    """
    Helper function to list keys
    Args:
        page: int
        size: int
        user_id: Optional[str]
        team_id: Optional[str]
        key_alias: Optional[str]
        exclude_team_id: Optional[str] # exclude a specific team_id
        return_full_object: bool # when true, will return UserAPIKeyAuth objects instead of just the token
        include_mcp_auth_profiles: Read stored grants for API responses. Budget metrics only need the key fields.
        admin_team_ids: Optional[List[str]] # list of team IDs where the user is an admin
        member_team_ids: Optional[List[str]] # list of team IDs where user is a member (for service account visibility)

    Returns:
        KeyListResponseObject
        {
            "keys": List[str] or List[UserAPIKeyAuth],  # Updated to reflect possible return types
            "total_count": int,
            "current_page": int,
            "total_pages": int,
        }
    """
    where: Final = _build_key_filter_conditions(
        user_id=user_id,
        team_id=team_id,
        organization_id=organization_id,
        key_alias=key_alias,
        key_hash=key_hash,
        exclude_team_id=exclude_team_id,
        admin_team_ids=admin_team_ids,
        member_team_ids=member_team_ids,
        include_created_by_keys=include_created_by_keys,
        project_id=project_id,
        access_group_id=access_group_id,
        agent_id=agent_id,
        use_substring_matching=use_substring_matching,
        use_key_alias_substring_matching=use_key_alias_substring_matching,
        expires_filter=expires_filter,
        search=search,
        status_filter=status,
    )

    # Calculate skip for pagination
    skip: Final = (page - 1) * size

    verbose_proxy_logger.debug("Pagination: skip=%s, take=%s", skip, size)

    order_by: Final = (
        _validate_sort_params(sort_by, sort_order) if sort_by is not None and isinstance(sort_by, str) else None
    )

    # Determine which table to query based on status
    use_deleted_table: Final = status == "deleted"

    # Fetch keys with pagination
    if use_deleted_table:
        keys = await DeletedVerificationTokenRepository(prisma_client).table.find_many(
            where=where,
            skip=skip,
            take=size,
            order=(
                order_by
                if order_by
                else [
                    {"created_at": "desc"},
                    {"token": "desc"},  # fallback sort
                ]
            ),
        )
    else:
        keys = await VerificationTokenRepository(prisma_client).table.find_many(
            where=where,
            skip=skip,
            take=size,
            order=(
                order_by
                if order_by
                else [
                    {"created_at": "desc"},
                    {"token": "desc"},  # fallback sort
                ]
            ),
            include={"object_permission": True, "litellm_budget_table": True},
        )

    verbose_proxy_logger.debug("Fetched %s keys", len(keys))

    # Get total count of keys
    if use_deleted_table:
        total_count = await _deleted_verification_token_table(prisma_client).count(where=where)
    else:
        total_count = await _prisma_table(VerificationTokenRepository(prisma_client)).count(where=where)

    verbose_proxy_logger.debug("Total count of keys: %s", total_count)

    # Calculate total pages
    total_pages: Final = -(-total_count // size)  # Ceiling division

    # Fetch user information if expand includes "user"
    user_map = dict[str | None, _UserRowLike]()
    if expand and "user" in expand:
        user_ids: Final = [key.user_id for key in keys if key.user_id]
        created_by_ids: Final = [key.created_by for key in keys if key.created_by]
        all_ids: Final = list(set(user_ids + created_by_ids))  # Remove duplicates
        if all_ids:
            users: Final[Sequence[_UserRowLike]] = await _user_table(prisma_client).find_many(
                where={"user_id": {"in": all_ids}}
            )
            user_map = {user.user_id: user for user in users}

    returns_full_objects: Final = return_full_object is True or bool(expand and "user" in expand)
    read_permissions: Final = include_mcp_auth_profiles and returns_full_objects and not use_deleted_table
    permissions: Final[KeyPermissions] = (
        await key_permissions(prisma_client.db, (key.object_permission_id for key in keys)) if read_permissions else {}
    )

    # Prepare response
    key_list: Final[list[str | UserAPIKeyAuth | LiteLLM_DeletedVerificationToken]] = []
    for key in keys:
        # Convert Prisma model to dict (supports both Pydantic v1 and v2)
        try:
            key_dict = key.model_dump()
        except Exception:
            # Fallback for Pydantic v1 compatibility
            key_dict = key.dict()  # pyright: ignore[reportDeprecated]  # deliberate pydantic v1 fallback
        # Attach object_permission if object_permission_id is set (only for non-deleted keys)
        if read_permissions:
            key_dict.update(permissions.get(key.object_permission_id or "", {}))
        elif not use_deleted_table and returns_full_objects:
            key_dict = await attach_object_permission_to_dict(key_dict, prisma_client)

        # Include user information if expand includes "user"
        if expand and "user" in expand:
            if key.user_id and key.user_id in user_map:
                try:
                    key_dict["user"] = user_map[key.user_id].model_dump()
                except Exception:
                    key_dict["user"] = user_map[key.user_id].dict()
            if key.created_by and key.created_by in user_map:
                created_by_user = user_map[key.created_by]
                key_dict["created_by_user"] = {
                    "user_id": created_by_user.user_id,
                    "user_email": created_by_user.user_email,
                    "user_alias": created_by_user.user_alias,
                }

        if returns_full_objects:
            if use_deleted_table:
                # Use deleted key type to preserve deleted_at, deleted_by, etc.
                key_list.append(LiteLLM_DeletedVerificationToken.model_validate(key_dict))
            else:
                key_list.append(UserAPIKeyAuth.model_validate(key_dict))
        else:
            _token = key_dict.get("token")
            key_list.append(cast(str, _token))  # Return only the token

    return KeyListResponseObject(
        keys=key_list,
        total_count=total_count,
        current_page=page,
        total_pages=total_pages,
    )


_list_key_helper: Final = list_key_helper


def _get_condition_to_filter_out_ui_session_tokens() -> Mapping[str, object]:
    """
    Condition to filter out UI session tokens
    """
    return {
        "OR": [
            {"team_id": None},  # Include records where team_id is null
            {"team_id": {"not": UI_SESSION_TOKEN_TEAM_ID}},  # Include records where team_id != UI_SESSION_TOKEN_TEAM_ID
        ]
    }


async def _check_key_admin_access(
    user_api_key_dict: UserAPIKeyAuth,
    hashed_token: str | None,
    prisma_client: PrismaClient | None,
    user_api_key_cache: UserApiKeyCache,
    route: str,
) -> None:
    """
    Check that the caller has admin privileges for the target key.

    Allowed callers:
    - Proxy admin
    - Team admin for the key's team
    - Org admin for the key's team's organization

    Raises HTTPException(403) if the caller is not authorized.
    """

    if user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value:
        return

    # Look up the target key to find its team
    target_key_row: Final = await _prisma_table(VerificationTokenRepository(prisma_client)).find_unique(
        where={"token": hashed_token}
    )
    if target_key_row is None:
        raise HTTPException(
            status_code=404,
            detail={"error": f"Key not found: {hashed_token}"},
        )

    # If the key belongs to a team, check team admin / org admin
    if target_key_row.team_id:
        team_obj: Final = await get_team_object(
            team_id=target_key_row.team_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            check_db_only=True,
        )
        if team_obj is not None and await get_team_access().allows(user_api_key_dict, team_obj, TEAM_OR_ORG_ADMIN):
            return

    raise HTTPException(
        status_code=403,
        detail={
            "error": f"Only proxy admins, team admins, or org admins can call {route}. "
            f"user_role={user_api_key_dict.user_role}, user_id={user_api_key_dict.user_id}"
        },
    )


@router.post("/key/block", tags=["key management"], dependencies=[Depends(user_api_key_auth)])
@management_endpoint_wrapper
async def block_key(
    data: BlockKeyRequest,
    http_request: Request,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    litellm_changed_by: str | None = Header(
        None,
        description="The litellm-changed-by header enables tracking of actions performed by authorized users on behalf of other users, providing an audit trail for accountability",
    ),
) -> LiteLLM_VerificationToken | None:
    """
    Block an Virtual key from making any requests.

    Parameters:
    - key: str - The key to block. Can be either the unhashed key (sk-...) or the hashed key value

     Example:
    ```bash
    curl --location 'http://0.0.0.0:4000/key/block' \
    --header "Authorization: Bearer $LITELLM_MASTER_KEY" \
    --header 'Content-Type: application/json' \
    --data '{
        "key": "sk-your-key"
    }'
    ```

    Note: This is an admin-only endpoint. Only proxy admins, team admins, or org admins can block keys.
    """
    from litellm.proxy.management_helpers.audit_logs import (
        get_audit_log_changed_by,
        is_audit_logging_enabled,
    )
    from litellm.proxy.proxy_server import (
        create_audit_log_for_update,
        hash_token,
        litellm_proxy_admin_name,
        prisma_client,
        proxy_logging_obj,
        user_api_key_cache,
    )

    if prisma_client is None:
        raise Exception(f"{CommonProxyErrors.db_not_connected_error.value}")

    if not is_valid_api_key(data.key):
        raise ProxyException(
            message="Invalid key format.",
            type=ProxyErrorTypes.bad_request_error,
            param="key",
            code=status.HTTP_400_BAD_REQUEST,
        )
    if data.key.startswith("sk-"):
        hashed_token = hash_token(token=data.key)
    else:
        hashed_token = data.key

    # Admin-only: only proxy admins, team admins, or org admins can block keys
    await _check_key_admin_access(
        user_api_key_dict=user_api_key_dict,
        hashed_token=hashed_token,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        route="/key/block",
    )

    # Check if the key exists before trying to block it
    existing_record: Final = await _prisma_table(VerificationTokenRepository(prisma_client)).find_unique(
        where={"token": hashed_token}
    )
    if existing_record is None:
        raise ProxyException(
            message="Key not found.",
            type=ProxyErrorTypes.not_found_error,
            param="key",
            code=status.HTTP_404_NOT_FOUND,
        )

    record: Final = await _prisma_table(VerificationTokenRepository(prisma_client)).update(
        where={"token": hashed_token},
        data=with_settings_updated_at({"blocked": True}),
    )

    if is_audit_logging_enabled():
        asyncio.create_task(
            create_audit_log_for_update(
                request_data=with_audit_actor(
                    LiteLLM_AuditLogs(
                        id=str(uuid.uuid4()),
                        updated_at=datetime.now(timezone.utc),
                        changed_by=get_audit_log_changed_by(
                            litellm_changed_by=litellm_changed_by,
                            user_api_key_dict=user_api_key_dict,
                            litellm_proxy_admin_name=litellm_proxy_admin_name,
                        ),
                        changed_by_api_key=user_api_key_dict.api_key,
                        table_name=LitellmTableNames.KEY_TABLE_NAME,
                        object_id=hashed_token,
                        action="blocked",
                        updated_values="{}",
                        before_value=existing_record.model_dump_json(),
                    ),
                    user_api_key_dict,
                )
            )
        )

    ## UPDATE KEY CACHE - invalidate so next read re-fetches from DB
    await delete_cache_key_object(
        hashed_token=hashed_token,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )

    return record


@router.post("/key/unblock", tags=["key management"], dependencies=[Depends(user_api_key_auth)])
@management_endpoint_wrapper
async def unblock_key(
    data: BlockKeyRequest,
    http_request: Request,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    litellm_changed_by: str | None = Header(
        None,
        description="The litellm-changed-by header enables tracking of actions performed by authorized users on behalf of other users, providing an audit trail for accountability",
    ),
):
    """
    Unblock a Virtual key to allow it to make requests again.

    Parameters:
    - key: str - The key to unblock. Can be either the unhashed key (sk-...) or the hashed key value

    Example:
    ```bash
    curl --location 'http://0.0.0.0:4000/key/unblock' \
    --header "Authorization: Bearer $LITELLM_MASTER_KEY" \
    --header 'Content-Type: application/json' \
    --data '{
        "key": "sk-your-key"
    }'
    ```

    Note: This is an admin-only endpoint. Only proxy admins, team admins, or org admins can unblock keys.
    """
    from litellm.proxy.management_helpers.audit_logs import (
        get_audit_log_changed_by,
        is_audit_logging_enabled,
    )
    from litellm.proxy.proxy_server import (
        create_audit_log_for_update,
        hash_token,
        litellm_proxy_admin_name,
        prisma_client,
        proxy_logging_obj,
        user_api_key_cache,
    )

    if prisma_client is None:
        raise Exception(f"{CommonProxyErrors.db_not_connected_error.value}")

    if not is_valid_api_key(data.key):
        raise ProxyException(
            message="Invalid key format.",
            type=ProxyErrorTypes.bad_request_error,
            param="key",
            code=status.HTTP_400_BAD_REQUEST,
        )
    if data.key.startswith("sk-"):
        hashed_token = hash_token(token=data.key)
    else:
        hashed_token = data.key

    # Admin-only: only proxy admins, team admins, or org admins can unblock keys
    await _check_key_admin_access(
        user_api_key_dict=user_api_key_dict,
        hashed_token=hashed_token,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        route="/key/unblock",
    )

    # Check if the key exists before trying to unblock it
    existing_record: Final = await _prisma_table(VerificationTokenRepository(prisma_client)).find_unique(
        where={"token": hashed_token}
    )
    if existing_record is None:
        raise ProxyException(
            message="Key not found.",
            type=ProxyErrorTypes.not_found_error,
            param="key",
            code=status.HTTP_404_NOT_FOUND,
        )

    record: Final = await _prisma_table(VerificationTokenRepository(prisma_client)).update(
        where={"token": hashed_token},
        data=with_settings_updated_at({"blocked": False}),
    )

    if is_audit_logging_enabled():
        asyncio.create_task(
            create_audit_log_for_update(
                request_data=with_audit_actor(
                    LiteLLM_AuditLogs(
                        id=str(uuid.uuid4()),
                        updated_at=datetime.now(timezone.utc),
                        changed_by=get_audit_log_changed_by(
                            litellm_changed_by=litellm_changed_by,
                            user_api_key_dict=user_api_key_dict,
                            litellm_proxy_admin_name=litellm_proxy_admin_name,
                        ),
                        changed_by_api_key=user_api_key_dict.api_key,
                        table_name=LitellmTableNames.KEY_TABLE_NAME,
                        object_id=hashed_token,
                        action="unblocked",
                        updated_values="{}",
                        before_value=existing_record.model_dump_json(),
                    ),
                    user_api_key_dict,
                )
            )
        )

    ## UPDATE KEY CACHE - invalidate so next read re-fetches from DB
    await delete_cache_key_object(
        hashed_token=hashed_token,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )

    return record


@router.post(
    "/key/health",
    tags=["key management"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=KeyHealthResponse,
)
@management_endpoint_wrapper
async def key_health(
    request: Request,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Check the health of the key

    Checks:
    - If key based logging is configured correctly - sends a test log

    Usage 

    Pass the key in the request header

    ```bash
    curl -X POST "http://localhost:4000/key/health" \
     -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
     -H "Content-Type: application/json"
    ```

    Response when logging callbacks are setup correctly:

    ```json
    {
      "key": "healthy",
      "logging_callbacks": {
        "callbacks": [
          "gcs_bucket"
        ],
        "status": "healthy",
        "details": "No logger exceptions triggered, system is healthy. Manually check if logs were sent to ['gcs_bucket']"
      }
    }
    ```


    Response when logging callbacks are not setup correctly:
    ```json
    {
      "key": "unhealthy",
      "logging_callbacks": {
        "callbacks": [
          "gcs_bucket"
        ],
        "status": "unhealthy",
        "details": "Logger exceptions triggered, system is unhealthy: Failed to load vertex credentials. Check to see if credentials containing partial/invalid information."
      }
    }
    ```
    """
    try:
        # Get the key's metadata
        key_metadata: Final = user_api_key_dict.metadata

        health_status: Final[KeyHealthResponse] = KeyHealthResponse(
            key="healthy",
            logging_callbacks=None,
        )

        # Check if logging is configured in metadata
        if key_metadata and "logging" in key_metadata:
            logging_statuses: Final = await test_key_logging(
                user_api_key_dict=user_api_key_dict,
                request=request,
                key_logging=decrypt_callback_vars(key_metadata)["logging"],
            )
            health_status["logging_callbacks"] = logging_statuses

            # Check if any logging callback is unhealthy
            if logging_statuses.get("status") == "unhealthy":
                health_status["key"] = "unhealthy"

        return KeyHealthResponse(**health_status)

    except Exception as e:
        raise ProxyException(
            message=f"Key health check failed: {e}",
            type=ProxyErrorTypes.internal_server_error,
            param=openai_error_param(e),
            code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )


async def _can_user_query_key_info(
    user_api_key_dict: UserAPIKeyAuth,
    key: str | None,
    key_info: _QueriedKeyOwner,
) -> bool:
    """
    Helper to check if the user has access to the key's info
    """
    if (
        user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value
        or user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value
    ) or (user_api_key_dict.impersonated_by is None and user_api_key_dict.api_key == key):
        return True
    if user_api_key_dict.is_team_service_account:
        return False
    if key_info.user_id and key_info.user_id == user_api_key_dict.user_id:
        return True
    return await TeamMemberPermissionChecks.user_belongs_to_keys_team(
        user_api_key_dict=user_api_key_dict,
        existing_key_row=key_info,
    )


async def test_key_logging(
    user_api_key_dict: UserAPIKeyAuth,
    request: Request,
    key_logging: Sequence[Mapping[str, str]],
) -> LoggingCallbackStatus:
    """
    Test the key-based logging

    - Test that key logging is correctly formatted and all args are passed correctly
    - Make a mock completion call -> user can check if it's correctly logged
    - Check if any logger.exceptions were triggered -> if they were then returns it to the user client side
    """
    import logging
    from io import StringIO

    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request
    from litellm.proxy.proxy_server import general_settings, proxy_config

    logging_callbacks: Final[list[str]] = []
    for callback in key_logging:
        if callback.get("callback_name") is not None:
            logging_callbacks.append(callback["callback_name"])
        else:
            raise ValueError("callback_name is required in key_logging")

    log_capture_string: Final = StringIO()
    ch: Final = logging.StreamHandler(log_capture_string)
    ch.setLevel(logging.ERROR)
    logger: Final = logging.getLogger()
    logger.addHandler(ch)

    try:
        data = {
            "model": "openai/litellm-key-health-test",
            "messages": [
                {
                    "role": "user",
                    "content": "Hello, this is a test from litellm /key/health. No LLM API call was made for this",
                }
            ],
        }
        data = await add_litellm_data_to_request(
            data=data,
            user_api_key_dict=user_api_key_dict,
            proxy_config=proxy_config,
            general_settings=general_settings,
            request=request,
        )
        data["mock_response"] = "test response"
        await litellm.acompletion(**data)  # make mock completion call to trigger key based callbacks
    except Exception as e:
        return LoggingCallbackStatus(
            callbacks=logging_callbacks,
            status="unhealthy",
            details=f"Logging test failed: {e}",
        )

    await asyncio.sleep(2)  # wait for callbacks to run, callbacks use batching so wait for the flush event

    # Check if any logger exceptions were triggered
    log_contents: Final = log_capture_string.getvalue()
    logger.removeHandler(ch)
    if log_contents:
        return LoggingCallbackStatus(
            callbacks=logging_callbacks,
            status="unhealthy",
            details=f"Logger exceptions triggered, system is unhealthy: {log_contents}",
        )
    else:
        return LoggingCallbackStatus(
            callbacks=logging_callbacks,
            status="healthy",
            details=f"No logger exceptions triggered, system is healthy. Manually check if logs were sent to {logging_callbacks} ",
        )


_KEY_ALIAS_PATTERN: Final = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_\-/\.@]{0,253}[a-zA-Z0-9]$")
_KEY_ALIAS_PATTERN_MESSAGE: Final = (
    "Invalid key_alias format. Must be 2-255 characters, start/end with alphanumeric, and only contain a-zA-Z0-9_-/.@."
)
_KEY_ALIAS_MAX_LENGTH: Final = 255


def parse_key_alias_pattern(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(
            f"Invalid regex set for litellm_settings.key_alias_pattern - value={value!r}: must be a string"
        )
    try:
        re.compile(value)
    except re.error as e:
        raise ValueError(f"Invalid regex set for litellm_settings.key_alias_pattern - value={value}: {e}") from e
    return value


def _key_alias_rule() -> tuple[re.Pattern[str], str] | None:
    if litellm.key_alias_pattern is not None:
        return (
            re.compile(litellm.key_alias_pattern),
            f"Invalid key_alias format. Must be at most {_KEY_ALIAS_MAX_LENGTH} characters and match the configured"
            f" key_alias_pattern: {litellm.key_alias_pattern}",
        )
    if litellm.enable_key_alias_format_validation:
        return (_KEY_ALIAS_PATTERN, _KEY_ALIAS_PATTERN_MESSAGE)
    return None


def _validate_key_alias_format(key_alias: str | None) -> None:
    """
    Validate the format of the key_alias.

    Path traversal and control characters are always rejected. The alias then has to
    stay within ``_KEY_ALIAS_MAX_LENGTH`` and fully match ``litellm.key_alias_pattern``
    when one is configured, else the built-in pattern when
    ``litellm.enable_key_alias_format_validation`` is on, else nothing more is checked
    so existing workflows are not broken.
    """
    if key_alias is None:
        return

    try:
        raise_if_unsafe_secret_name(key_alias)
    except ValueError:
        raise ProxyException(
            message=(
                "Invalid key_alias: must not contain control characters (such as tab or newline) "
                + 'or a ".." path segment'
            ),
            type=ProxyErrorTypes.bad_request_error,
            param="key_alias",
            code=400,
        )

    rule: Final = _key_alias_rule()
    if rule is None:
        return

    pattern, message = rule
    if len(key_alias) > _KEY_ALIAS_MAX_LENGTH or pattern.fullmatch(key_alias) is None:
        raise ProxyException(
            message=message,
            type=ProxyErrorTypes.bad_request_error,
            param="key_alias",
            code=400,
        )


async def _enforce_unique_key_alias(
    key_alias: str | None,
    prisma_client: PrismaClient | None,
    existing_key_token: str | None = None,
) -> None:
    """
    Helper to enforce unique key aliases across all keys.

    Args:
        key_alias (Optional[str]): The key alias to check
        prisma_client (Any): Prisma client instance
        existing_key_token (Optional[str]): ID of existing key being updated, to exclude from uniqueness check
            (The Admin UI passes key_alias, in all Edit key requests. So we need to be sure that if we find a key with the same alias, it's not the same key we're updating)

    Raises:
        ProxyException: If key alias already exists on a different key
    """
    if key_alias is not None and prisma_client is not None:
        where_clause: Final[dict[str, object]] = {"key_alias": key_alias}
        if existing_key_token:
            # Exclude the current key from the uniqueness check
            where_clause["NOT"] = {"token": existing_key_token}

        existing_key = await _prisma_table(VerificationTokenRepository(prisma_client)).find_first(where=where_clause)
        if existing_key is not None:
            raise KeyAliasConflictError(
                message=f"Key with alias '{key_alias}' already exists. Unique key aliases across all keys are required.",
                type=ProxyErrorTypes.bad_request_error,
                param="key_alias",
                code=status.HTTP_400_BAD_REQUEST,
            )


def require_model_max_budget_license(model_max_budget: object) -> None:
    """Refuse a non-empty model_max_budget on a proxy without an enterprise license."""
    if not model_max_budget:
        return
    from litellm.proxy.proxy_server import CommonProxyErrors, premium_user

    if premium_user is not True:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "Invalid model_max_budget: You must have an enterprise license to set model_max_budget. "
                + CommonProxyErrors.not_premium_user.value
            },
        )


def validate_model_max_budget(model_max_budget: dict | None) -> None:
    """
    Validate the model_max_budget is GenericBudgetConfigType + enforce user has an enterprise license

    Raises:
        Exception: If model_max_budget is not a valid GenericBudgetConfigType
    """
    try:
        if model_max_budget is None:
            return
        if len(model_max_budget) == 0:
            return
        if model_max_budget is not None:
            from litellm.proxy.proxy_server import CommonProxyErrors, premium_user

            if premium_user is not True:
                raise ValueError(
                    f"You must have an enterprise license to set model_max_budget. {CommonProxyErrors.not_premium_user.value}"
                )
            for _model, _budget_info in model_max_budget.items():
                assert isinstance(_model, str)

                # Normalize to dict (Pydantic may already parse nested values as BudgetConfig)
                _info = _budget_info.model_dump() if hasattr(_budget_info, "model_dump") else dict(_budget_info)
                # /CRUD endpoints can pass budget_limit as a string, so we need to convert it to a float
                if "budget_limit" in _info:
                    _info["budget_limit"] = float(_info["budget_limit"])
                BudgetConfig(**_info)
    except Exception as e:
        raise ValueError(
            f"Invalid model_max_budget: {e}. Example of valid model_max_budget: https://docs.litellm.ai/docs/proxy/users"
        )
