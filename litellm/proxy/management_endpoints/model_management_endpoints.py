"""
Allow proxy admin to add/update/delete models in the db

Currently most endpoints are in `proxy_server.py`, but those should  be moved here over time.

Endpoints here:

model/{model_id}/update - PATCH endpoint for model update.
"""

#### MODEL MANAGEMENT ####

import asyncio
import datetime
import itertools
import json
from collections.abc import AsyncGenerator, Awaitable, Callable, Collection, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, replace
from fnmatch import fnmatchcase
from functools import partial
from json import JSONDecodeError
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Final, Literal, Protocol, TypeAlias, TypeVar, cast, runtime_checkable

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, field_validator

import litellm
from litellm._logging import verbose_proxy_logger
from litellm._uuid import uuid
from litellm.constants import (
    FLEET_MODEL_OWNERSHIP_FIELD,
    LITELLM_PROXY_ADMIN_NAME,
    TEAM_DELETE_TRANSACTION_TIMEOUT_SECONDS,
)
from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
    decoded_json_object,
    require_attributes,
)
from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap
from litellm.litellm_core_utils.ptu_pricing import (
    CUSTOM_PRICING_FIELDS,
    PTU_EMPTIED_PRICING_FIELDS,
    PTU_MODEL_INFO_FIELDS,
    PTU_ZEROED_PRICING_FIELDS,
    PTU_ZEROED_TABLE_FIELDS,
    SEARCH_CONTEXT_SIZES,
    parsed_ptu_shares,
    ptu_config_error,
)
from litellm.litellm_core_utils.sensitive_data_masker import redact_credentials_in_payload
from litellm.llms.azure.ptu_capacity import is_str_keyed_mapping
from litellm.proxy._types import (
    BlockModelRequest,
    CommonProxyErrors,
    LiteLLM_ProxyModelTable,
    LiteLLM_TeamTable,
    LitellmTableNames,
    LitellmUserRoles,
    ModelInfoDelete,
    PrismaCompatibleUpdateDBModel,
    ProxyErrorTypes,
    ProxyException,
    ReconcileOutcome,
    TeamModelAddRequest,
    TeamModelDeleteRequest,
    UserAPIKeyAuth,
)
from litellm.proxy.auth.litellm_license import AUTO_ROUTER_LICENSE_REMEDY
from litellm.proxy.auth.model_checks import (
    GLOBAL_ALIASES_ONLY,
    OtherDeploymentsBill,
    WildcardDeployment,
    model_info_cost_map_entry,
    wildcard_deployment_priced_model,
    wildcard_row_filled_model,
)
from litellm.proxy.auth.team_grants import team_model_aliases
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.config_sync_pubsub import (
    coordination_redis_cache,
    publish_config_change,
)
from litellm.proxy.common_utils.credential_hydration import (
    effective_server_owned_wif_fields,
    hydrate_named_credential,
    submitted_litellm_params,
    write_touches_federation_surface,
)
from litellm.proxy.common_utils.encrypt_decrypt_utils import (
    decrypt_value_helper,
    encrypt_value_helper,
)
from litellm.proxy.common_utils.model_listing_utils import CallerAliases
from litellm.proxy.common_utils.openai_error_payload import proxy_exception_for
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.db.routing_prisma_wrapper import WriterPinnedClient
from litellm.proxy.management.teams.authz import TEAM_ADMIN_ONLY, is_team_admin
from litellm.proxy.management.teams.dependencies import get_team_access
from litellm.proxy.management_endpoints.team_endpoints import (  # noqa: F401  # legacy module exports
    _refresh_cached_team,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    append_team_models,
    refresh_cached_team,
    team_model_add,
    team_model_delete,
)
from litellm.proxy.management_endpoints.team_endpoints import (
    update_team as _legacy_update_team,
)
from litellm.proxy.management_helpers.access_group_model_sync import (
    sync_access_groups_for_deleted_model,
    sync_access_groups_for_renamed_model,
)
from litellm.proxy.management_helpers.audit_logs import create_object_audit_log
from litellm.proxy.management_helpers.auto_router_permissions import (
    MemberAutoRouterWrite,
    StoredAutoRouterIdentity,
    authorize_auto_router_dependencies,
    authorize_member_auto_router_dependencies,
    authorize_member_auto_router_team,
    authorize_member_auto_router_write,
    auto_router_environment_reference_error,
    member_may_manage_auto_routers,
    raise_auto_router_environment_reference_error,
)
from litellm.proxy.management_helpers.model_allowlist_rename_sync import sync_model_allowlists_for_renamed_model
from litellm.proxy.management_helpers.model_quota_policy import (
    ENFORCE_PROJECT_MODEL_QUOTA_SETTING,
    ModelQuotaPolicy,
    QuotaLimit,
    deployment_route,
    exempts_any_route,
    limits_added_by_team_write,
    parse_model_quota_setting,
    required_limits,
    team_write_serves,
    unmet_limits,
)
from litellm.proxy.spend_tracking.ptu_feature_flag import (
    PTU_COST_ATTRIBUTION_ENV_VAR,
    is_ptu_cost_attribution_enabled,
)
from litellm.proxy.utils import PrismaClient, ProxyLogging
from litellm.repositories.chunked_in import find_many_in
from litellm.repositories.credentials_repository import CredentialsRepository
from litellm.repositories.model_repository import ModelRepository
from litellm.repositories.prisma_protocols import TableActions
from litellm.repositories.project_repository import ProjectRepository
from litellm.repositories.table_repositories import ModelTableRepository
from litellm.repositories.team_repository import TeamRepository
from litellm.router import Router
from litellm.router_api import ChangeSet
from litellm.router_strategy.auto_router.auto_router_model_naming import (
    GATED_AUTO_ROUTER_CAPABILITIES,
    STRATEGY_ROUTER_PARAM_FIELDS,
    GatedAutoRouterCapability,
    StrategyRouterKind,
    capability_limit_violation,
    carries_complexity_router_settings,
    classify_strategy_router_model,
    complexity_router_default_model_violation,
    count_capability_routers,
    gated_capabilities_of,
    is_complexity_router_model,
    strategy_router_dependencies,
    validate_complexity_router_config_placement,
    validate_complexity_router_config_write,
    validate_strategy_router_model_write,
)
from litellm.router_strategy.auto_router.auto_router_tuning_baseline import (
    is_mutable_tuned_candidate,
    tuning_quota_violation,
)
from litellm.router_strategy.complexity_router import (
    DEFAULT_CLASSIFIER_CONTEXT_WINDOW_SIZE,
    ClassificationRubric,
    ComplexityRouterConfig,
    ComplexityTier,
    TierDefinition,
    built_in_tier_classification_prompt,
    classification_system_prompt,
    custom_tier_classification_prompt,
    normalize_classification_examples,
    normalize_classification_prompt,
)
from litellm.router_strategy.complexity_router.config import resolve_complexity_router_config_write
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.llms.bedrock import AwsSessionTag
from litellm.types.proxy.control_plane.fleet_models import (
    ModelComparison,
    ModelComparisonRequest,
    TeamModelRenameInfo,
    model_public_name,
)
from litellm.types.proxy.management_endpoints.model_management_endpoints import (
    AutoRouterClassifierDefaultPromptResponse,
    PatchModelRequest,
    UpdateUsefulLinksRequest,
)
from litellm.types.router import (
    SPECIAL_MODEL_INFO_PARAMS,
    Deployment,
    GenericLiteLLMParams,
    LiteLLM_Params,
    ModelInfo,
    server_owned_param_kind,
    updateDeployment,
    updateLiteLLMParams,
)
from litellm.types.utils import (
    COST_MAP_LOOKUP_KEY,
    OIDC_SECRET_REFERENCE_PREFIX,
    PRICING_OVERRIDES_KEY,
    echoed_cost_map_fields,
    echoed_cost_map_pricing_fields,
    is_server_derived_pricing_key,
    without_server_derived_pricing,
)
from litellm.utils import get_utc_datetime

if TYPE_CHECKING:
    from prisma import models as prisma_models
    from prisma import types as prisma_types

router: Final = APIRouter()


class KubernetesPodsResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    model_id: str
    service_host: str
    port: int | None
    pod_ips: tuple[str, ...]
    pod_count: int
    error: str | None


CLEARABLE_LITELLM_PARAMS: Final = frozenset(
    {"cache_control_injection_points", "keepalive_timeout", "litellm_credential_name"}
)
NULL_CLEARABLE_LITELLM_PARAMS: Final = frozenset((*SPECIAL_MODEL_INFO_PARAMS, *CLEARABLE_LITELLM_PARAMS))
_STR_OBJECT_DICT: Final = TypeAdapter(dict[str, object])
_OBJECT_LIST: Final = TypeAdapter(list[object])


_Node: TypeAlias = tuple[tuple[object, ...], object]


def _child_nodes(node: _Node) -> tuple[_Node, ...]:
    path, value = node
    if is_str_keyed_mapping(value):
        return tuple(((*path, key), child) for key, child in value.items())
    if isinstance(value, list):
        return tuple(((*path, index), child) for index, child in enumerate(_OBJECT_LIST.validate_python(value)))
    return ()


def _next_level(level: tuple[_Node, ...], _: None) -> tuple[_Node, ...]:
    return tuple(itertools.chain.from_iterable(map(_child_nodes, level)))


def _string_leaves(value: object) -> Mapping[tuple[object, ...], str]:
    levels: Final = itertools.takewhile(
        bool, itertools.accumulate(itertools.repeat(None), _next_level, initial=(((), value),))
    )
    return MappingProxyType(
        {path: leaf for path, leaf in itertools.chain.from_iterable(levels) if isinstance(leaf, str)}
    )


def _adds_environment_reference(value: object, stored: object) -> bool:
    kept: Final = _string_leaves(stored)
    return any(
        leaf.startswith("os.environ/") and kept.get(path) != leaf for path, leaf in _string_leaves(value).items()
    )


@dataclass(frozen=True, slots=True)
class _EnvironmentReferenceDenied:
    field: str


def _raise_environment_reference_denied(denial: _EnvironmentReferenceDenied | None) -> None:
    match denial:
        case None:
            return
        case _EnvironmentReferenceDenied(field=field):
            raise ProxyException(
                message=f"Only proxy admins can set an os.environ/ reference on a model ({field!r}).",
                type=ProxyErrorTypes.auth_error.value,
                code=status.HTTP_403_FORBIDDEN,
                param=field,
            )


async def update_team(*args, **kwargs: object):
    """
    Backward-compatible shim for tests/legacy call sites that patch this symbol.
    Team model management now uses team_model_add/team_model_delete directly.
    """
    return await _legacy_update_team(*args, **kwargs)


class UpdatePublicModelGroupsRequest(LiteLLMBaseModel):
    """Request model for updating public model groups"""

    model_groups: list[str] = Field(description="List of model group names to make public")

    model_config = ConfigDict(extra="forbid")


class _ProxyModelRow(Protocol):
    @property
    def model_id(self) -> str: ...

    @property
    def model_name(self) -> str: ...

    @property
    def model_info(self) -> object: ...

    def model_dump_json(self, *, exclude_none: bool = False) -> str: ...


def _model_write_response(
    row: _ProxyModelRow, member_write: MemberAutoRouterWrite | None
) -> _ProxyModelRow | Mapping[str, object]:
    if member_write is None:
        return row
    payload: Final = _STR_OBJECT_DICT.validate_json(row.model_dump_json())
    stored_params: Final = payload.get("litellm_params")
    params: Final = (
        _STR_OBJECT_DICT.validate_json(stored_params)
        if isinstance(stored_params, str)
        else _STR_OBJECT_DICT.validate_python(stored_params)
    )
    redacted: Final = redact_credentials_in_payload(params)
    return {
        **payload,
        "litellm_params": json.dumps(redacted) if isinstance(stored_params, str) else redacted,
    }


class _ProxyModelTable(Protocol):
    def find_unique(self, *, where: Mapping[str, object]) -> Awaitable[BaseModel | None]: ...

    def find_many(self, *, where: Mapping[str, object]) -> Awaitable[Sequence[_ProxyModelRow]]: ...

    def create(self, *, data: Mapping[str, object]) -> Awaitable[_ProxyModelRow]: ...

    def update(
        self, *, where: Mapping[str, object], data: Mapping[str, object]
    ) -> Awaitable[_ProxyModelRow | None]: ...

    def delete(self, *, where: Mapping[str, object]) -> Awaitable[_ProxyModelRow | None]: ...

    def delete_many(self, *, where: Mapping[str, object]) -> Awaitable[int]: ...


class _TxModelTables(Protocol):
    litellm_proxymodeltable: _ProxyModelTable

    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]: ...


@runtime_checkable
class _TransactionFactory(Protocol):
    def __call__(
        self, *, timeout: datetime.timedelta = ..., max_wait: datetime.timedelta = ...
    ) -> AbstractAsyncContextManager[_TxModelTables]: ...


class _ModelTransactionClient(LiteLLMBaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, from_attributes=True, hide_input_in_errors=True)

    tx: _TransactionFactory


@dataclass(frozen=True, slots=True)
class _TransactionClient:
    db: _TxModelTables


_RowT = TypeVar("_RowT")


class _ExistingModelRow(Protocol):
    @property
    def litellm_params(self) -> Mapping[str, object]: ...

    def model_dump_json(self, *, exclude_none: bool = False) -> str: ...


class _TeamRow(Protocol):
    @property
    def team_id(self) -> str: ...

    @property
    def models(self) -> Sequence[str]: ...

    def model_dump(self) -> Mapping[str, object]: ...


class _TeamLookupTable(Protocol):
    def find_unique(self, *, where: Mapping[str, object]) -> Awaitable[_TeamRow | None]: ...

    async def find_many(self, *, where: Mapping[str, object]) -> Sequence[_TeamRow]: ...


class _TeamTable(_TeamLookupTable, Protocol):
    def update(
        self, *, where: Mapping[str, object], data: Mapping[str, object], include: Mapping[str, bool]
    ) -> Awaitable[LiteLLM_TeamTable]: ...


class _TeamTableDatabase(Protocol):
    @property
    def litellm_teamtable(self) -> _TeamTable: ...


class _TeamTableClient(Protocol):
    @property
    def db(self) -> _TeamTableDatabase: ...


def _proxy_model_table(prisma_client: PrismaClient) -> _ProxyModelTable:
    return ModelRepository(prisma_client).table


def _repo_team_table(prisma_client: PrismaClient) -> _TeamLookupTable:
    return TeamRepository(WriterPinnedClient(prisma_client.db)).table


def _db_team_table(prisma_client: PrismaClient) -> _TeamTable:
    return require_attributes(prisma_client, _TeamTableClient, "db").db.litellm_teamtable


def _model_alias_table(prisma_client: PrismaClient) -> "TableActions[prisma_models.LiteLLM_ModelTable]":
    return ModelTableRepository(prisma_client).table


@dataclass(frozen=True, slots=True)
class _DumpedModelRow:
    fields: Mapping[str, object]
    deployment: Deployment


def _stored_deployment(fields: Mapping[str, object]) -> Deployment:
    """A stored row holds every string param as ciphertext, which a format check rejects, so a string param
    that fails validation is held out and put back as stored."""
    try:
        return Deployment.model_validate(fields)
    except ValidationError as error:
        stored_params: Final = as_str_mapping(fields.get("litellm_params")) or {}
        rejected: Final = {
            name
            for location in (failure["loc"] for failure in error.errors())
            if len(location) == 2 and location[0] == "litellm_params" and isinstance(name := location[1], str)
        }
        as_stored: Final = {name: value for name in rejected if isinstance(value := stored_params.get(name), str)}
        if not as_stored:
            raise
    validated: Final = Deployment.model_validate(
        {**fields, "litellm_params": {name: value for name, value in stored_params.items() if name not in as_stored}}
    )
    return validated.model_copy(update={"litellm_params": validated.litellm_params.model_copy(update=as_stored)})


def _dump_model_row(row: BaseModel, *, exclude_none: bool = False) -> _DumpedModelRow:
    fields: Final = row.model_dump(exclude_none=True) if exclude_none else row.model_dump()
    return _DumpedModelRow(fields=fields, deployment=_stored_deployment(fields))


async def get_db_model(model_id: str, prisma_client: PrismaClient) -> Deployment | None:
    db_model: Final = await _proxy_model_table(prisma_client).find_unique(where={"model_id": model_id})

    if not db_model:
        return None

    deployment_pydantic_obj: Final = _dump_model_row(db_model, exclude_none=True).deployment
    return deployment_pydantic_obj


def _self_routing_violation(
    model_name: str | None,
    incoming_params: GenericLiteLLMParams | None,
    existing_params: GenericLiteLLMParams | None,
) -> str | None:
    if not model_name:
        return None
    effective_params: Final = {
        **(_decrypted_litellm_params(existing_params) if existing_params is not None else {}),
        **(_dump_without_none(incoming_params) if incoming_params is not None else {}),
    }
    if any(dependency.model_name == model_name for dependency in strategy_router_dependencies(effective_params)):
        return f"A strategy router cannot route to itself: {model_name} is listed as one of its own models"
    return None


_COMPLEXITY_ROUTER_DEFAULT_SOURCES: Final = frozenset({"complexity_router_config", "complexity_router_default_model"})


def _strategy_router_write_violation(
    incoming_params: GenericLiteLLMParams | None,
    existing_params: GenericLiteLLMParams | None,
    removed_fields: frozenset[str] = frozenset(),
) -> str | None:
    """Reject writes that would corrupt a strategy router's pseudo-model.

    An auto-router deployment's ``litellm_params.model`` (``auto_router/...``) is
    the discriminator the router loads it by; a write that mangles it makes the
    router drop the deployment silently under ``ignore_invalid_deployments``.
    A patch adding auto-router settings is judged against the effective model,
    decrypting the stored model when the patch omits it, so a regular deployment
    cannot claim a strategy-router configuration. Unrelated partial patches and
    restores that do not touch strategy-router settings stay legal. A config is
    judged only when the write carries one, for the same reason: a rename must
    not be held hostage by a stored config it does not touch. Returns the
    violation, or None.
    """
    if incoming_params is None:
        return None
    from litellm.router_strategy.switchyard_router.config import validate_switchyard_config_write

    switchyard_violation: Final = validate_switchyard_config_write(incoming_params.switchyard_router_config)
    if switchyard_violation is not None:
        return switchyard_violation
    carries_config: Final = incoming_params.complexity_router_config is not None
    config_violation: Final = validate_complexity_router_config_write(
        complexity_router_config=(
            _effective_complexity_router_config(incoming_params, existing_params) if carries_config else None
        )
    )
    if config_violation is not None:
        return config_violation
    present_fields: Final = frozenset(
        field
        for field in STRATEGY_ROUTER_PARAM_FIELDS
        for source in (incoming_params, existing_params)
        if source is not None and getattr(source, field, None) is not None
    )
    effective_params: Final = _effective_complexity_router_params(incoming_params, existing_params)
    effective_model: Final = effective_params.get("model")
    if carries_complexity_router_settings(
        effective_model if isinstance(effective_model, str) else None, present_fields
    ):
        placement_violation: Final = validate_complexity_router_config_placement(incoming_params.model_extra)
        if placement_violation is not None:
            return placement_violation
    model_violation: Final = validate_strategy_router_model_write(
        model=effective_model if isinstance(effective_model, str) else "",
        present_fields=present_fields,
    )
    if model_violation is not None or not isinstance(effective_model, str):
        return model_violation
    if classify_strategy_router_model(effective_model) != "complexity":
        return None
    clears_default: Final = bool(removed_fields & _COMPLEXITY_ROUTER_DEFAULT_SOURCES)
    if not carries_config and not clears_default and incoming_params.complexity_router_default_model is None:
        return None
    stored_default_model: Final = _decrypted_stored_default_model(existing_params)
    default_model: Final = (
        incoming_params.complexity_router_default_model
        if incoming_params.complexity_router_default_model is not None
        else stored_default_model
    )
    default_violation: Final = complexity_router_default_model_violation(
        _effective_complexity_router_config(incoming_params, existing_params), default_model
    )
    if default_violation is None:
        return None
    return f"{default_violation}. The router could not load this deployment, so the write is rejected instead."


def _decrypted_stored_default_model(existing_params: GenericLiteLLMParams | None) -> str | None:
    if existing_params is None or existing_params.complexity_router_default_model is None:
        return None
    return decrypt_value_helper(
        value=existing_params.complexity_router_default_model,
        key="complexity_router_default_model",
        exception_type="debug",
        return_original_value=True,
    )


def _raise_on_strategy_router_write_violation(
    incoming_params: GenericLiteLLMParams | None,
    existing_params: GenericLiteLLMParams | None,
    model_name: str | None = None,
    removed_fields: frozenset[str] = frozenset(),
) -> None:
    violation: Final = _self_routing_violation(model_name, incoming_params, existing_params) or (
        _strategy_router_write_violation(
            incoming_params=incoming_params, existing_params=existing_params, removed_fields=removed_fields
        )
    )
    if violation is None:
        return
    raise ProxyException(
        message=violation,
        type=ProxyErrorTypes.validation_error.value,
        code=status.HTTP_400_BAD_REQUEST,
        param="litellm_params.model",
    )


def _blocked_flag_refusal_on_create(blocked: bool | None, user_api_key_dict: UserAPIKeyAuth) -> ProxyException | None:
    """Same proxy-admin-only rule patch_model applies to the blocked flag: a team admin passed
    the team-scoped auth check above, but must not be able to create a model already paused out
    from under the proxy admin.

    Only a blocking value is refused. A create that sends ``blocked: false`` asks for the state
    every create already lands in, and dashboards and SDKs send the whole model shape on every
    create, so refusing the flag's presence would turn a working non-admin create into a 403.
    """
    if not blocked or user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN:
        return None
    return ProxyException(
        message="Only proxy admins can set a model's blocked flag.",
        type=ProxyErrorTypes.auth_error.value,
        code=status.HTTP_403_FORBIDDEN,
        param="blocked",
    )


def _blocked_flag_refusal_on_patch(blocked: bool | None, user_api_key_dict: UserAPIKeyAuth) -> ProxyException | None:
    if blocked is None or user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN:
        return None
    return ProxyException(
        message="Only proxy admins can change a model's blocked flag.",
        type=ProxyErrorTypes.auth_error.value,
        code=status.HTTP_403_FORBIDDEN,
        param="blocked",
    )


def _stored_credential_name(existing_litellm_params: GenericLiteLLMParams | None) -> str | None:
    if existing_litellm_params is None or existing_litellm_params.litellm_credential_name is None:
        return None
    return decrypt_value_helper(
        value=existing_litellm_params.litellm_credential_name,
        key="litellm_credential_name",
        exception_type="debug",
        return_original_value=True,
    )


async def _raise_on_invalid_credential_name(
    litellm_params: updateLiteLLMParams | None,
    existing_litellm_params: GenericLiteLLMParams | None,
    prisma_client: PrismaClient,
) -> None:
    if litellm_params is None or "litellm_credential_name" not in litellm_params.model_fields_set:
        return
    credential_name: Final = litellm_params.litellm_credential_name
    if credential_name is None:
        return
    if credential_name == "":
        raise ProxyException(
            message="litellm_credential_name cannot be an empty string. Send null to detach the stored credential or omit the field to leave it unchanged.",
            type=ProxyErrorTypes.validation_error.value,
            code=status.HTTP_400_BAD_REQUEST,
            param="litellm_credential_name",
        )
    if credential_name == _stored_credential_name(existing_litellm_params):
        return
    if CredentialAccessor.find_credential(credential_name) is not None:
        return
    stored_credential: Final = await CredentialsRepository(WriterPinnedClient(prisma_client.db)).find_by_name(
        credential_name
    )
    if stored_credential is not None:
        return
    raise ProxyException(
        message=f"Credential '{credential_name}' not found. Create it via /credentials before attaching it to a model.",
        type=ProxyErrorTypes.validation_error.value,
        code=status.HTTP_400_BAD_REQUEST,
        param="litellm_credential_name",
    )


AUTO_ROUTER_CAPABILITY_SLOT_LOCK_KEY: Final = 5_872_301
_CAPABILITY_LOCK_SQL: Final = "SELECT 1 AS locked FROM pg_advisory_xact_lock($1)"
_MODEL_ROW_LOCK_SQL: Final = 'SELECT model_id FROM "LiteLLM_ProxyModelTable" WHERE model_id = $1 FOR UPDATE'
_STORED_LITELLM_PARAMS_SQL: Final = (
    "(CASE jsonb_typeof(litellm_params) WHEN 'string' THEN (litellm_params #>> '{}')::jsonb ELSE litellm_params END)"
)
_STORED_COMPLEXITY_CONFIG_SQL: Final = f"{_STORED_LITELLM_PARAMS_SQL} -> 'complexity_router_config'"
_CAPABILITY_DB_ROWS_SQL: Final[Mapping[str, str]] = MappingProxyType(
    {
        capability.key: f"""
SELECT {_STORED_LITELLM_PARAMS_SQL} ->> 'model' AS model
FROM "LiteLLM_ProxyModelTable"
WHERE model_id <> $1
  AND ({capability.sql_config_predicate.format(config=_STORED_COMPLEXITY_CONFIG_SQL)})
"""
        for capability in GATED_AUTO_ROUTER_CAPABILITIES
    }
)


def _effective_complexity_router_config(
    incoming_params: GenericLiteLLMParams | None, existing_params: GenericLiteLLMParams | None
) -> Mapping[str, object] | None:
    incoming: Final = None if incoming_params is None else incoming_params.complexity_router_config
    existing: Final = None if existing_params is None else existing_params.complexity_router_config
    config_adapter: Final[TypeAdapter[Mapping[str, object] | None]] = TypeAdapter(Mapping[str, object] | None)
    return resolve_complexity_router_config_write(
        config_adapter.validate_python(incoming), config_adapter.validate_python(existing)
    ).effective


def _encrypted_litellm_params(
    dumped: Mapping[str, object],
    incoming_params: GenericLiteLLMParams | None,
    existing_params: GenericLiteLLMParams | None,
) -> Mapping[str, object]:
    return {
        name: (
            _effective_complexity_router_config(incoming_params, existing_params)
            if name == "complexity_router_config"
            else encrypt_value_helper(value)
        )
        for name, value in dumped.items()
    }


def _dump_without_none(model: BaseModel) -> Mapping[str, object]:
    return model.model_dump(exclude_none=True)


def _decrypted_litellm_params(
    litellm_params: GenericLiteLLMParams, *, exclude_unset: bool = False
) -> Mapping[str, object]:
    dumped: Final = litellm_params.model_dump(exclude_none=True, exclude_unset=exclude_unset)
    return MappingProxyType(
        {
            name: (
                decrypt_value_helper(value=value, key=name, exception_type="debug", return_original_value=True)
                if isinstance(value, str)
                else value
            )
            for name, value in dumped.items()
        }
    )


def _effective_model(
    incoming_params: GenericLiteLLMParams | None, existing_params: GenericLiteLLMParams | None
) -> str | None:
    """The model a write leaves on the row, decrypting an existing value only when the patch omits it."""
    incoming: Final = None if incoming_params is None else incoming_params.model
    if incoming is not None:
        return incoming
    existing: Final = None if existing_params is None else existing_params.model
    if existing is None:
        return None
    decrypted: Final = decrypt_value_helper(
        value=existing,
        key="model",
        exception_type="debug",
        return_original_value=True,
    )
    return decrypted if isinstance(decrypted, str) else None


def _effective_complexity_router_params(
    incoming_params: GenericLiteLLMParams | None, existing_params: GenericLiteLLMParams | None
) -> Mapping[str, object]:
    """The model and complexity config a write leaves, for placement and capability decisions."""
    return MappingProxyType(
        {
            "model": _effective_model(incoming_params, existing_params),
            "complexity_router_config": _effective_complexity_router_config(incoming_params, existing_params),
        }
    )


def _effective_strategy_router_params(
    incoming_params: GenericLiteLLMParams | None,
    existing_params: GenericLiteLLMParams | None,
    removed_fields: tuple[str, ...],
) -> Mapping[str, object]:
    remaining: Final = (
        existing_params.model_copy(update=dict.fromkeys(removed_fields)) if existing_params is not None else None
    )
    stored: Final[Mapping[str, object]] = _decrypted_litellm_params(remaining) if remaining is not None else {}
    incoming: Final[Mapping[str, object]] = _dump_without_none(incoming_params) if incoming_params is not None else {}
    complexity_config: Final = (
        {"complexity_router_config": _effective_complexity_router_config(incoming_params, remaining)}
        if is_complexity_router_model(_effective_model(incoming_params, remaining))
        else {}
    )
    return MappingProxyType({**stored, **incoming, **complexity_config})


def _member_auto_router_marker_for_update(
    *,
    incoming_params: updateLiteLLMParams | None,
    existing: Deployment,
    member_write: MemberAutoRouterWrite | None,
) -> bool | None:
    if member_write is not None:
        return True
    if not existing.model_info.member_auto_router:
        return None
    if incoming_params is None:
        return True
    if any(getattr(incoming_params, field, None) is not None for field in STRATEGY_ROUTER_PARAM_FIELDS):
        return False
    if incoming_params.model is not None and incoming_params.model != _effective_model(None, existing.litellm_params):
        return False
    return True


def _decrypted_model(stored_model: object) -> str | None:
    if not isinstance(stored_model, str):
        return None
    decrypted: Final = decrypt_value_helper(
        value=stored_model, key="model", exception_type="debug", return_original_value=True
    )
    return decrypted if isinstance(decrypted, str) else None


def _tuning_candidate(effective_params: Mapping[str, object], model_id: str | None) -> Mapping[str, object]:
    return MappingProxyType(
        {
            "litellm_params": effective_params,
            "model_info": MappingProxyType({"id": model_id, "db_model": True}),
        }
    )


def _raise_on_tuning_quota_violation(
    *,
    candidate: Mapping[str, object],
    others: Sequence[Mapping[str, object]],
    baselines: Mapping[str, str],
    limit: int | None,
) -> None:
    violation: Final = tuning_quota_violation(candidate=candidate, others=others, baselines=baselines, limit=limit)
    if violation is not None:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=f"{violation} {AUTO_ROUTER_LICENSE_REMEDY}")


async def _claimed_capability_violation(
    tables: _TxModelTables,
    *,
    capability: GatedAutoRouterCapability,
    config_rows: Sequence[Mapping[str, object]],
    model_id: str | None,
    limit: int | None,
) -> str | None:
    rows: Final = await tables.query_raw(_CAPABILITY_DB_ROWS_SQL[capability.key], model_id or "")
    db_held: Final = sum(1 for row in rows if is_complexity_router_model(_decrypted_model(row.get("model"))))
    held: Final = db_held + count_capability_routers(config_rows, capability=capability)
    return capability_limit_violation(capability=capability, held=held + 1, limit=limit)


_UNIQUE_STRATEGY_ROUTER_LABELS: Final[Mapping[StrategyRouterKind, str]] = MappingProxyType(
    {
        "semantic": "Auto-router",
        "complexity": "Complexity-router",
        "quality": "Quality-router",
        "switchyard": "Switchyard",
        "adaptive": "Adaptive-router",
    }
)
_ROUTER_TAGS: Final[TypeAdapter[tuple[str, ...] | None]] = TypeAdapter(tuple[str, ...] | None)
_STRATEGY_ROUTER_IDENTITY_ROWS_SQL: Final = f"""
SELECT model_id, model_name, {_STORED_LITELLM_PARAMS_SQL} ->> 'model' AS model,
       ({_STORED_LITELLM_PARAMS_SQL} -> 'tags')::text AS tags
FROM "LiteLLM_ProxyModelTable"
WHERE model_id = $2
   OR model_name = COALESCE($1::text, (SELECT model_name FROM "LiteLLM_ProxyModelTable" WHERE model_id = $2))
"""


@dataclass(frozen=True, slots=True)
class _StrategyRouterIdentity:
    """The key the router's pre-routing registry holds only one router under. ``model_name`` is None
    when the write keeps the row's stored name, which is read under the lock."""

    model_name: str | None
    kind: StrategyRouterKind
    tags: tuple[str, ...]


class _StoredRouterIdentityRow(BaseModel):
    model_config = ConfigDict(frozen=True, protected_namespaces=())

    model_id: str
    model_name: str
    model: str | None
    tags: str | None


def _strategy_router_identity(model_name: str | None, model: object, tags: object) -> _StrategyRouterIdentity | None:
    kind: Final = classify_strategy_router_model(model) if isinstance(model, str) else None
    if kind is None or kind not in _UNIQUE_STRATEGY_ROUTER_LABELS:
        return None
    return _StrategyRouterIdentity(model_name=model_name, kind=kind, tags=_ROUTER_TAGS.validate_python(tags) or ())


def _stored_router_identity(row: _StoredRouterIdentityRow) -> _StrategyRouterIdentity | None:
    tags: Final = None if row.tags is None else _ROUTER_TAGS.validate_json(row.tags)
    return _strategy_router_identity(row.model_name, _decrypted_model(row.model), tags)


def _deployment_router_identity(deployment: Deployment) -> _StrategyRouterIdentity | None:
    return _strategy_router_identity(
        deployment.model_name, deployment.litellm_params.model, deployment.litellm_params.tags
    )


async def _raise_on_duplicate_strategy_router(
    tables: _TxModelTables,
    *,
    written: _StrategyRouterIdentity,
    model_id: str,
    config_rows: Sequence[Mapping[str, object]],
) -> None:
    """Refuse a write that would leave two rows the router registers under one name and tag tuple.

    The router keeps only the first and drops the other after it is saved, so the second row would
    be hidden until the first is deleted. A row that already has this identity keeps it, so edits to
    duplicates saved before this check still go through.
    """
    rows: Final = tuple(
        _StoredRouterIdentityRow.model_validate(row)
        for row in await tables.query_raw(_STRATEGY_ROUTER_IDENTITY_ROWS_SQL, written.model_name, model_id)
    )
    current: Final = next((row for row in rows if row.model_id == model_id), None)
    model_name: Final = written.model_name or (None if current is None else current.model_name)
    if model_name is None:
        return
    identity: Final = replace(written, model_name=model_name)
    if current is not None and _stored_router_identity(current) == identity:
        return
    stored_identities: Final = (_stored_router_identity(row) for row in rows if row.model_id != model_id)
    config_deployments: Final = (
        Deployment.model_validate(row) for row in config_rows if row.get("model_name") == model_name
    )
    config_identities: Final = (
        _deployment_router_identity(deployment)
        for deployment in config_deployments
        if deployment.model_info.id != model_id
    )
    if identity not in (*stored_identities, *config_identities):
        return
    raise HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail=(
            f"{_UNIQUE_STRATEGY_ROUTER_LABELS[identity.kind]} deployment {model_name} with tags "
            f"{list(identity.tags)} already exists. Please use a different model name or set different tags."
        ),
    )


@asynccontextmanager
async def _auto_router_capability_slot(
    prisma_client: PrismaClient,
    *,
    effective_params: Mapping[str, object],
    model_id: str | None,
    member_write: MemberAutoRouterWrite | None = None,
    lock_model_row: bool = False,
    router_identity: _StrategyRouterIdentity | None = None,
) -> AsyncGenerator[_ProxyModelTable, None]:
    """Hand out the model table to write through while the row's claim on a licensed capability is settled.

    A write that leaves the row claiming a licensed capability under a limited license runs
    inside one transaction that takes an advisory lock in its own statement before counting
    (a statement's snapshot predates anything it locks), so pods cannot both pass the count:
    the DB rows (any pod, either JSON shape) plus this proxy's config.yaml routers are judged
    against the license limit and the write is refused with a 403 before it happens. The row
    being edited keeps its own slot through ``model_id``. Member writes also recheck their
    authorization under this lock. Team model bookkeeping needs a second connection and
    must wait until the transaction has committed and the lock is released. The transaction
    writes bypass the repository's publish-on-write, so the config change is published once
    after commit, the way delete_team_models does.

    A heuristic-v1 router whose tuning has moved off its recorded baseline is judged the same
    way under the same lock, against the DB rows plus this proxy's config.yaml routers.

    ``lock_model_row`` runs the write in a transaction holding the row's ``FOR UPDATE`` lock,
    so a caller that re-reads the row through the yielded table writes onto its committed state.

    ``router_identity`` is the strategy router the write leaves on the row. It is checked for a
    duplicate under the same advisory lock, so two pods cannot both save the same router.
    """
    from litellm.proxy.proxy_server import (
        _license_check,  # pyright: ignore[reportPrivateUsage]  # existing capability slot reads the proxy license singleton
        heuristic_v1_tuning_baselines,
        llm_router,
        premium_user,
    )

    limit: Final = _license_check.auto_router_capability_limit()
    capabilities: Final = gated_capabilities_of(effective_params)
    baselines: Final = heuristic_v1_tuning_baselines
    tuning_candidate: Final = _tuning_candidate(effective_params, model_id=model_id)
    judges_tuning: Final = baselines is not None and is_mutable_tuned_candidate(tuning_candidate, baselines)
    checks_license: Final = member_write is not None or (limit is not None and (bool(capabilities) or judges_tuning))
    if not checks_license and not lock_model_row and router_identity is None:
        yield _proxy_model_table(prisma_client)
        return
    transaction_client: Final = _ModelTransactionClient.model_validate(prisma_client.db)
    transaction: Final = (
        transaction_client.tx(timeout=datetime.timedelta(seconds=30))
        if member_write is not None
        else transaction_client.tx()
    )
    async with transaction as tx_ctx:
        tables: Final[_TxModelTables] = tx_ctx
        if checks_license or router_identity is not None:
            await tx_ctx.query_raw(_CAPABILITY_LOCK_SQL, AUTO_ROUTER_CAPABILITY_SLOT_LOCK_KEY)
        locked_model_id: Final = (
            member_write.model_id if member_write is not None else (model_id if lock_model_row else None)
        )
        if locked_model_id is not None:
            await tx_ctx.query_raw(_MODEL_ROW_LOCK_SQL, locked_model_id)
        config_rows: Final = () if llm_router is None else tuple(llm_router.registry().deployments(source="config"))
        if member_write is not None:
            pinned_client: Final = _TransactionClient(tx_ctx)
            team_where: Final[prisma_types.LiteLLM_TeamTableWhereUniqueInput] = {"team_id": member_write.team_id}
            team_include: Final[prisma_types.LiteLLM_TeamTableInclude] = {"litellm_model_table": True}
            team_row: Final = await TeamRepository(pinned_client).table.find_unique(
                where=team_where, include=team_include
            )
            if team_row is None or llm_router is None:
                raise HTTPException(status_code=403, detail="The auto router's team or model catalog is unavailable.")
            team: Final = LiteLLM_TeamTable.model_validate(team_row.model_dump())
            authorize_member_auto_router_team(
                user_api_key_dict=member_write.actor, team=team, premium_user=premium_user
            )
            if member_write.model_id is not None:
                model_where: Final[prisma_types.LiteLLM_ProxyModelTableWhereInput] = {"model_id": member_write.model_id}
                current_row: Final = await tables.litellm_proxymodeltable.find_unique(where=model_where)
                current_identity: Final = (
                    StoredAutoRouterIdentity.model_validate(current_row.model_dump())
                    if current_row is not None
                    else None
                )
                current_model: Final = _dump_model_row(current_row).deployment if current_row is not None else None
                if (
                    current_identity is None
                    or current_identity.created_by != member_write.actor.user_id
                    or current_model is None
                    or current_model.model_info.team_id != member_write.team_id
                ):
                    raise HTTPException(status_code=403, detail="Team members can update only their own auto routers.")
                if current_identity.updated_at != member_write.updated_at:
                    raise HTTPException(status_code=409, detail="This auto router changed. Reload it before updating.")
            else:
                all_models: Final[prisma_types.LiteLLM_ProxyModelTableWhereInput] = {}
                rows_for_names: Final = await tables.litellm_proxymodeltable.find_many(where=all_models)
                stored_names: Final = tuple(
                    (
                        row.model_name,
                        model_info_as_mapping(row.model_info),
                    )
                    for row in rows_for_names
                )
                config_names: Final = tuple(
                    (str(row.get("model_name", "")), model_info_as_mapping(row.get("model_info")))
                    for row in config_rows
                )
                team_aliases: Final = team_model_aliases(team)
                aliases: Final = (
                    *(llm_router.registry().aliases() or ()),
                    *(litellm.model_alias_map or ()),
                    *(team_aliases or ()),
                )
                if member_write.public_name in aliases or any(
                    fnmatchcase(
                        member_write.public_name,
                        str(info.get("team_public_model_name") or name)
                        if info is not None and info.get("team_id") == member_write.team_id
                        else name,
                    )
                    for name, info in (*stored_names, *config_names)
                    if info is None or info.get("team_id") in (None, member_write.team_id)
                ):
                    raise HTTPException(status_code=409, detail="This auto-router name is already used by a model.")
            await authorize_member_auto_router_dependencies(
                config=member_write.config,
                default_model=member_write.default_model,
                user_api_key_dict=member_write.actor,
                team=team,
                prisma_client=pinned_client,
                llm_router=llm_router,
            )
        if router_identity is not None:
            await _raise_on_duplicate_strategy_router(
                tables, written=router_identity, model_id=model_id or "", config_rows=config_rows
            )
        judged_capabilities: Final = capabilities if checks_license else ()
        for capability in judged_capabilities:
            if (
                violation := await _claimed_capability_violation(
                    tables, capability=capability, config_rows=config_rows, model_id=model_id, limit=limit
                )
            ) is not None:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN, detail=f"{violation} {AUTO_ROUTER_LICENSE_REMEDY}"
                )
        if checks_license and judges_tuning and baselines is not None:
            model_rows: Final = await ModelRepository(_TransactionClient(tx_ctx)).find_all_except(model_id or "")
            _raise_on_tuning_quota_violation(
                candidate=tuning_candidate,
                others=tuple(
                    MappingProxyType(
                        {
                            "litellm_params": row.litellm_params,
                            "model_info": MappingProxyType({"id": row.model_id, "db_model": True}),
                        }
                    )
                    for row in model_rows
                )
                + config_rows,
                baselines=baselines,
                limit=limit,
            )
        yield tables.litellm_proxymodeltable
    await publish_config_change(
        redis_cache=coordination_redis_cache(),
        object_type="litellm_proxymodeltable",
        model_ids=() if model_id is None else (model_id,),
    )


ENFORCE_RPM_TPM_ON_MODEL_ADD_SETTING: Final = "enforce_rpm_tpm_on_model_add"


_ROUTING_KEYS: Final = ("model", "custom_llm_provider", "api_base")
_RATE_LIMIT_KEYS: Final = ("rpm", "tpm")
_NOTHING_SENT: Final[Mapping[str, object]] = MappingProxyType({})


def _merged_litellm_params(
    incoming: GenericLiteLLMParams | None, existing: GenericLiteLLMParams | None, keys: tuple[str, ...]
) -> Mapping[str, object]:
    sent: Final = _NOTHING_SENT if incoming is None else _dump_without_none(incoming)
    stored: Final = _NOTHING_SENT if existing is None else _decrypted_litellm_params(existing)
    return MappingProxyType({key: sent.get(key, stored.get(key)) for key in keys})


def _written_routing_params(
    incoming: GenericLiteLLMParams | None, existing: GenericLiteLLMParams | None
) -> Mapping[str, object]:
    return _merged_litellm_params(incoming, existing, _ROUTING_KEYS)


def _quota_policy(general_settings: Mapping[str, object], setting: str) -> ModelQuotaPolicy | None:
    try:
        return parse_model_quota_setting(general_settings.get(setting))
    except ValidationError as e:
        raise ProxyException(
            message=f"general_settings.{setting} is invalid: {e}",
            type=ProxyErrorTypes.internal_server_error.value,
            code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            param=None,
        ) from e


def _raise_if_rate_limits_required_but_missing(
    *, model_name: str, litellm_params: LiteLLM_Params, team_model: bool, policy: ModelQuotaPolicy | None
) -> None:
    """Off by default, so deployments keep adding models without limits. Once the operator opts in under
    general_settings, the policy decides per model name and provider which of rpm and tpm a new model needs,
    and a model missing one, or carrying a zero or negative one, is rejected rather than stored unbounded
    (or effectively excluded from routing)."""
    if policy is None:
        return
    _raise_on_missing_rate_limits(
        model_name,
        unmet_limits(
            required_limits(
                policy, model_name, deployment_route(_written_routing_params(litellm_params, None), team_model)
            ),
            MappingProxyType({"rpm": litellm_params.rpm, "tpm": litellm_params.tpm}),
        ),
    )


def _raise_if_model_update_adds_missing_rate_limits(
    *,
    existing: Deployment,
    written_name: str,
    written_team_model: bool,
    incoming_params: GenericLiteLLMParams | None,
    remaining_params: GenericLiteLLMParams,
    policy: ModelQuotaPolicy | None,
) -> None:
    if policy is None:
        return
    before: Final = required_limits(
        policy,
        existing.model_info.team_public_model_name or existing.model_name,
        deployment_route(
            _written_routing_params(None, existing.litellm_params), existing.model_info.team_id is not None
        ),
    )
    after: Final = required_limits(
        policy,
        written_name,
        deployment_route(_written_routing_params(incoming_params, remaining_params), written_team_model),
    )
    written_limits: Final = _merged_litellm_params(incoming_params, remaining_params, _RATE_LIMIT_KEYS)
    checked: Final = after - before
    _raise_on_missing_rate_limits(
        written_name, unmet_limits(checked, MappingProxyType({limit: written_limits.get(limit) for limit in checked}))
    )


def _raise_on_missing_rate_limits(model_name: str, missing: tuple[QuotaLimit, ...]) -> None:
    if not missing:
        return
    raise ProxyException(
        message=(
            f"{' and '.join(missing)} must be set to a positive value for '{model_name}' when "
            f"'{ENFORCE_RPM_TPM_ON_MODEL_ADD_SETTING}' is enabled in general_settings"
        ),
        type=ProxyErrorTypes.validation_error.value,
        code=status.HTTP_400_BAD_REQUEST,
        param=f"litellm_params.{missing[0]}",
    )


def _project_limit(metadata: object, limits_key: str, model: str) -> object:
    limits: Final = metadata.get(limits_key) if is_str_keyed_mapping(metadata) else None
    return limits.get(model) if is_str_keyed_mapping(limits) else None


def _projects_short_on(
    projects: Sequence["prisma_models.LiteLLM_ProjectTable"], model: str, added: frozenset[QuotaLimit]
) -> tuple[str, ...]:
    return tuple(
        project.project_alias or project.project_id
        for project in projects
        if model in project.models
        and unmet_limits(
            added,
            MappingProxyType(
                {
                    "rpm": _project_limit(project.metadata, "model_rpm_limit", model),
                    "tpm": _project_limit(project.metadata, "model_tpm_limit", model),
                }
            ),
        )
    )


async def _raise_if_team_write_leaves_projects_short(
    *,
    prisma_client: PrismaClient,
    general_settings: Mapping[str, object],
    llm_router: Router | None,
    team_id: str | None,
    public_name: str,
    replaced_id: str | None,
    written_params: Mapping[str, object] | None,
) -> None:
    if team_id is None:
        return
    policy: Final = _quota_policy(general_settings, ENFORCE_PROJECT_MODEL_QUOTA_SETTING)
    if policy is None or not exempts_any_route(policy):
        return
    projects: Final = await ProjectRepository(prisma_client).table.find_many(where={"team_id": team_id})
    listed: Final = frozenset(itertools.chain.from_iterable(project.models for project in projects))
    served: Final = sorted(model for model in listed if team_write_serves(llm_router, team_id, public_name, model))
    shortfall: Final = next(
        (
            (model, added, short)
            for model in served
            if (
                added := limits_added_by_team_write(
                    policy, llm_router, team_id, public_name, replaced_id, written_params, model
                )
            )
            and (short := _projects_short_on(projects, model, added))
        ),
        None,
    )
    if shortfall is None:
        return
    short_model, short_limits, short_projects = shortfall
    raise ProxyException(
        message=(
            f"projects {', '.join(short_projects)} list '{short_model}' without a positive "
            f"{' and '.join(sorted(short_limits))} "
            f"quota, which '{ENFORCE_PROJECT_MODEL_QUOTA_SETTING}' requires once this team model change applies. "
            "Set those limits on the projects first"
        ),
        type=ProxyErrorTypes.validation_error.value,
        code=status.HTTP_400_BAD_REQUEST,
        param=None,
    )


async def _raise_if_team_update_leaves_projects_short(
    *,
    prisma_client: PrismaClient,
    general_settings: Mapping[str, object],
    llm_router: Router | None,
    existing: Deployment,
    written_team_id: str | None,
    written_name: str,
    incoming_params: GenericLiteLLMParams | None,
    remaining_params: GenericLiteLLMParams,
) -> None:
    if written_team_id is None and existing.model_info.team_id is None:
        return
    stored_name: Final = existing.model_info.team_public_model_name or existing.model_name
    await _raise_if_team_write_leaves_projects_short(
        prisma_client=prisma_client,
        general_settings=general_settings,
        llm_router=llm_router,
        team_id=written_team_id,
        public_name=written_name,
        replaced_id=existing.model_info.id,
        written_params=_written_routing_params(incoming_params, remaining_params),
    )
    if (written_team_id, written_name) == (existing.model_info.team_id, stored_name):
        return
    await _raise_if_team_write_leaves_projects_short(
        prisma_client=prisma_client,
        general_settings=general_settings,
        llm_router=llm_router,
        team_id=existing.model_info.team_id,
        public_name=stored_name,
        replaced_id=existing.model_info.id,
        written_params=None,
    )


_PTU_PRICED_PAIR: Final = frozenset({"ptu_count", "cost_per_ptu_per_hour"})


def _explicitly_cleared_ptu_fields(model_info: ModelInfo | None) -> frozenset[str]:
    """The PTU fields a patch sends as an explicit null, which update_db_model drops.

    Empty while the feature is off, so disabling pauses PTU rather than letting a client
    that round-trips a model_info blob erase a configuration set up during an earlier opt-in.
    """
    if model_info is None or not is_ptu_cost_attribution_enabled():
        return frozenset()
    return frozenset(
        field
        for field in PTU_MODEL_INFO_FIELDS
        if field in model_info.model_fields_set and getattr(model_info, field) is None
    )


def _merged_ptu_model_info(*, db_model: Deployment, patch_data: updateDeployment) -> Mapping[str, object]:
    """The model_info a patch would store, which is the stored blob updated by the patch.

    A PTU invariant holds over the deployment as it will exist, not over whichever subset
    of fields a caller happened to send.
    """
    stored: Final = db_model.model_info.model_dump(exclude_none=True) if db_model.model_info else _EMPTY_MODEL_INFO
    incoming: Final = (
        patch_data.model_info.model_dump(exclude_none=True) if patch_data.model_info else _EMPTY_MODEL_INFO
    )
    cleared: Final = _explicitly_cleared_ptu_fields(patch_data.model_info)
    return MappingProxyType({k: v for k, v in {**stored, **incoming}.items() if k not in cleared})


def _raise_if_ptu_cost_attribution_disabled(incoming_model_info: Mapping[str, object]) -> None:
    """Reject PTU model_info fields unless the operator opted into PTU cost attribution.

    Takes the incoming request's model_info rather than the merged deployment, so an
    unrelated patch of a model that still stores PTU config from an earlier opt-in is
    left alone. The fields are rejected rather than dropped so a caller never believes
    a flat cost was configured while the rollup that would price it is not running.

    Only a value is rejected. An explicit null reaches the clear loop, which is gated on
    the same flag, so a disabled proxy neither writes PTU config nor erases what an
    earlier opt-in stored. Disabling pauses the feature rather than discarding its setup.
    """
    if is_ptu_cost_attribution_enabled():
        return
    supplied: Final = tuple(field for field in PTU_MODEL_INFO_FIELDS if incoming_model_info.get(field) is not None)
    if not supplied:
        return
    raise HTTPException(
        status_code=400,
        detail=(
            f"PTU cost attribution is disabled, so {', '.join(supplied)} cannot be set. "
            f"Set {PTU_COST_ATTRIBUTION_ENV_VAR}=true to enable it."
        ),
    )


_ACCESS_GROUPS: Final[TypeAdapter[tuple[str, ...] | None]] = TypeAdapter(tuple[str, ...] | None)


def _raise_if_access_groups_malformed(model_info_writes: Mapping[str, object]) -> None:
    try:
        _ACCESS_GROUPS.validate_python(model_info_writes.get("access_groups"))
    except ValidationError:
        raise HTTPException(status_code=400, detail="model_info.access_groups must be a list of strings") from None


def _validate_ptu_model_info(model_info: Mapping[str, object]) -> None:
    """Enforce the PTU cross-field invariant on the effective model_info.

    The rules live in litellm_core_utils.ptu_pricing so that config.yaml registration
    refuses the same deployments this endpoint does, for the same reason. Per-field bounds
    (positive count, non-negative rate) are enforced by ModelInfo itself.

    Registration additionally requires an operator-declared ``model_info.id``, which this
    endpoint does not: a stored deployment already holds a stable primary key, where a
    config-declared one is otherwise keyed by a hash of its own parameters.
    """
    error: Final = ptu_config_error(model_info)
    if error is not None:
        raise HTTPException(status_code=400, detail=error)


async def _raise_if_ptu_share_teams_missing(
    model_info: Mapping[str, object], team_table: Callable[[], _TeamLookupTable]
) -> None:
    """Hold every team named in ``ptu_shares`` to the existence check ``team_id`` already gets."""
    shares: Final = parsed_ptu_shares(model_info.get("ptu_shares"))
    if shares is None:
        return
    rows: Final = await find_many_in(team_table(), "team_id", shares.keys())
    found: Final = frozenset(row.team_id for row in rows)
    missing: Final = tuple(team_id for team_id in shares if team_id not in found)
    if not missing:
        return
    raise HTTPException(status_code=400, detail={"error": f"Team id={', '.join(missing)} does not exist in db"})


# The mirrored per-token pricing fields plus the remaining rates the public cost map or a
# provider default would otherwise supply (the cache back-fills, the Maps grounding rate). An
# unset field falls back to those sources, so a field left out here is one a PTU deployment
# still bills.
# tiered_pricing is the one mirrored field that is a table of ranges, not a rate, so it is stored
# empty (see _PTU_EMPTIED_PRICING_FIELDS): its tiers outrank the zeros written beside them, so
# dropping it would leave the cost map's tiers billing the traffic the reserved capacity covers.
_PTU_ZEROED_PRICING_FIELDS: Final = PTU_ZEROED_PRICING_FIELDS
_PTU_EMPTIED_PRICING_FIELDS: Final = PTU_EMPTIED_PRICING_FIELDS
_PTU_ZEROED_PRICING: Final[Mapping[str, float | tuple[()]]] = MappingProxyType(
    {
        **dict.fromkeys(_PTU_ZEROED_PRICING_FIELDS, 0.0),
        **dict.fromkeys(_PTU_EMPTIED_PRICING_FIELDS, ()),
    }
)
_NO_PRICING_OVERRIDE: Final[Mapping[str, float | tuple[()]]] = MappingProxyType({})
_EMPTY_MODEL_INFO: Final[Mapping[str, object]] = _NO_PRICING_OVERRIDE
# Rate fields only. CustomPricingLiteLLMParams also carries settings that are not charges
# (an embedding's output_vector_size, the regional uplift multipliers), and zeroing one of
# those would destroy the deployment's configuration rather than stop a charge.
_CUSTOM_PRICING_FIELDS: Final = CUSTOM_PRICING_FIELDS
# search_context_cost_per_query holds its rates in a table keyed by context size, and an absent
# table means the provider's own default rate rather than free (litellm/llms/gemini/cost_calculator
# falls back to $0.035), so it is zeroed in place rather than emptied like tiered_pricing, and
# written on every PTU deployment rather than only where a table is already stored.
_PTU_ZEROED_TABLE_FIELDS: Final = PTU_ZEROED_TABLE_FIELDS
_SEARCH_CONTEXT_SIZES: Final = SEARCH_CONTEXT_SIZES


def _is_nonzero_rate(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value != 0


def _is_nonzero_price(value: object) -> bool:
    if isinstance(value, dict):  # an all-zero table is how a rate is expressed as free
        return any(_is_nonzero_rate(rate) for rate in value.values())
    return _is_nonzero_rate(value)


def _is_zero_price(value: object) -> bool:
    if isinstance(value, dict):
        return bool(value) and not _is_nonzero_price(value)
    if isinstance(value, (list, tuple)):
        return not value
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value == 0


def _raise_if_ptu_deployment_is_priced(*, model_info: Mapping[str, object], supplied: Mapping[str, object]) -> None:
    """Refuse a rate the caller supplies for a deployment that bills reserved capacity.

    Separate from the zeroing so the team-model path can run it before it touches the team, whose
    ACL write autocommits: a refusal raised after it would leave the team changed and the
    deployment row never written.
    """
    if not is_ptu_cost_attribution_enabled():
        return
    if model_info.get("ptu_count") is None or model_info.get("cost_per_ptu_per_hour") is None:
        return
    priced: Final = tuple(
        sorted(
            tuple(field for field in _CUSTOM_PRICING_FIELDS if _is_nonzero_price(supplied.get(field)))
            + tuple(field for field in _PTU_EMPTIED_PRICING_FIELDS if supplied.get(field))
        )
    )
    if not priced:
        return
    raise HTTPException(
        status_code=400,
        detail=(
            f"A PTU deployment bills by reserved capacity, so {', '.join(priced)} cannot be charged on "
            "top of it. Send 0 or no value, or remove ptu_count and cost_per_ptu_per_hour to bill per token."
        ),
    )


def _bills_reserved_capacity(model_info: Mapping[str, object]) -> bool:
    return is_ptu_cost_attribution_enabled() and all(model_info.get(field) is not None for field in _PTU_PRICED_PAIR)


def _ptu_zeroed_pricing(
    *,
    model_info: Mapping[str, object],
    litellm_params: Mapping[str, object],
    supplied: Mapping[str, object],
) -> Mapping[str, float | tuple[()] | Mapping[str, float]]:
    """The pricing a PTU deployment must carry, empty unless one is being stored.

    Reserved capacity is already billed by the flat cost the rollup writes, so charging the
    traffic it serves bills the same tokens twice. Left unset the rate falls back to the public
    cost map, which makes the double charge the default rather than an opt-in.

    Only a price the caller supplies is refused. A non-zero price already on the row is zeroed
    instead, so a deployment priced through a path this rule does not cover heals on its next
    save rather than rejecting every later edit of a field that has nothing to do with pricing.

    ``supplied`` is the caller's litellm_params alone, because that is the blob a price is
    authored on. model_info's copy is written by the server, both by the mirror in
    ``Deployment.__init__`` and by the cost-map defaults /model/info fills in, so a client that
    round-trips a model_info blob sends back prices it never chose.
    """
    if not is_ptu_cost_attribution_enabled():
        return _NO_PRICING_OVERRIDE
    if model_info.get("ptu_count") is None or model_info.get("cost_per_ptu_per_hour") is None:
        return _NO_PRICING_OVERRIDE
    _raise_if_ptu_deployment_is_priced(model_info=model_info, supplied=supplied)
    stored: Final = frozenset(
        field
        for field in _CUSTOM_PRICING_FIELDS
        if _is_nonzero_price(model_info.get(field)) or _is_nonzero_price(litellm_params.get(field))
    )
    return MappingProxyType(
        {
            **_PTU_ZEROED_PRICING,
            **dict.fromkeys(_PTU_ZEROED_TABLE_FIELDS, dict.fromkeys(_SEARCH_CONTEXT_SIZES, 0.0)),
            **dict.fromkeys(stored - _PTU_ZEROED_TABLE_FIELDS, 0.0),
        }
    )


def _ptu_pricing_delta(
    *,
    stored_model_info: Mapping[str, object],
    stored_litellm_params: Mapping[str, object],
    model_info: Mapping[str, object],
    litellm_params: Mapping[str, object],
    patch: updateDeployment,
) -> tuple[Mapping[str, float | tuple[()] | Mapping[str, float]], frozenset[str]]:
    """The pricing a patch must write into both blobs, and the pricing it must drop from them.

    A patch that takes the deployment off PTU takes the zeroed pricing with it, since the zeros
    exist only to stop the double charge. Left behind they would serve the deployment for free.
    Reading the stored row rather than the patch alone keeps that release off a deployment that
    never carried PTU config, whose zero price is a rate its operator chose. A zero the patch
    itself carries is released with the rest, because the dashboard echoes the whole stored
    blob on every save, so a supplied zero cannot be told apart from the one this rule wrote.

    The release spans every field the zeroing could have written, not just the mirrored ones, or
    a rate zeroed on the way in (per-second, per-character tiers) would bill nothing forever.
    """
    supplied: Final = patch.litellm_params.model_dump(exclude_none=True) if patch.litellm_params else _EMPTY_MODEL_INFO
    zeroed: Final = _ptu_zeroed_pricing(model_info=model_info, litellm_params=litellm_params, supplied=supplied)
    if zeroed:
        retains_ptu: Final = all(stored_model_info.get(field) is not None for field in _PTU_PRICED_PAIR)
        protected_pricing: Final = frozenset(
            field
            for field in _CUSTOM_PRICING_FIELDS
            if retains_ptu
            and (stored_litellm_params.get(field) is not None or stored_model_info.get(field) is not None)
        ).union(zeroed)
        removed_ptu_pricing: Final = tuple(
            field for field in _param_keys_to_remove(patch) if field in protected_pricing
        )
        if removed_ptu_pricing:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"PTU billing requires {', '.join(removed_ptu_pricing)}, so these pricing parameters cannot be removed. "
                    "Keep them when enabling PTU, or clear ptu_count and cost_per_ptu_per_hour together to disable it."
                ),
            )
        return zeroed, frozenset()
    was_ptu: Final = any(stored_model_info.get(field) is not None for field in _PTU_PRICED_PAIR)
    if not was_ptu or not _explicitly_cleared_ptu_fields(patch.model_info) & _PTU_PRICED_PAIR:
        return _NO_PRICING_OVERRIDE, frozenset()
    return _NO_PRICING_OVERRIDE, frozenset(
        field
        for field in _CUSTOM_PRICING_FIELDS.union(_PTU_ZEROED_PRICING_FIELDS, _PTU_EMPTIED_PRICING_FIELDS)
        if _is_zero_price(model_info.get(field)) or _is_zero_price(litellm_params.get(field))
    )


def _ptu_priced_deployment(model_params: Deployment) -> Deployment:
    """``model_params`` with PTU pricing applied, or itself when it configures no PTU."""
    model_info: Final = model_params.model_info.model_dump(exclude_none=True)
    litellm_params: Final = model_params.litellm_params.model_dump(exclude_none=True)
    override: Final = _ptu_zeroed_pricing(model_info=model_info, litellm_params=litellm_params, supplied=litellm_params)
    if not override:
        return model_params
    # model_copy validates nothing, so the emptied tier table has to arrive as the list the field
    # declares or Pydantic warns on every later dump of it
    stored: Final = MappingProxyType(
        {key: [] if isinstance(value, tuple) else value for key, value in override.items()}
    )
    return model_params.model_copy(
        update=MappingProxyType(
            {
                "litellm_params": model_params.litellm_params.model_copy(update=stored),
                "model_info": model_params.model_info.model_copy(update=stored),
            }
        )
    )


@dataclass(frozen=True, slots=True)
class _ListedRow:
    name: str | None = None
    llm_router: Router | None = None
    caller_aliases: CallerAliases = GLOBAL_ALIASES_ONLY


_NO_LISTED_ROW: Final = _ListedRow()


def _live_cost_map_model(db_model: Deployment, listed_row: _ListedRow) -> str | None:
    stored_model: Final = _decrypted_model(db_model.litellm_params.model)
    if stored_model is None or "*" not in stored_model or listed_row.name is None or listed_row.llm_router is None:
        return stored_model
    return wildcard_row_filled_model(
        listed_row.llm_router, db_model.model_name, stored_model, listed_row.name, listed_row.caller_aliases
    )


def _cost_map_entry(
    db_model: Deployment, incoming_model_info: Mapping[str, object], listed_row: _ListedRow = _NO_LISTED_ROW
) -> Mapping[str, object]:
    base_model: Final = incoming_model_info.get("base_model")
    lookup: Final = base_model if isinstance(base_model, str) else _live_cost_map_model(db_model, listed_row)
    return MappingProxyType({}) if lookup is None else model_info_cost_map_entry(lookup)


def _discovered_limits(
    db_model: Deployment, incoming_model_info: Mapping[str, object], listed_row: _ListedRow
) -> tuple[Mapping[str, object], ...]:
    if listed_row.llm_router is None:
        return ()
    catalog_key: Final = incoming_model_info.get(COST_MAP_LOOKUP_KEY)
    registry: Final = listed_row.llm_router.registry()
    shown_as: Final = (
        (model, registry.discovered_model_info(db_model.model_info.id, model))
        for model in (_live_cost_map_model(db_model, listed_row), catalog_key if isinstance(catalog_key, str) else None)
    )
    return tuple(MappingProxyType({**limits, COST_MAP_LOOKUP_KEY: model}) for model, limits in shown_as if limits)


def _routed_cost_map_entry(db_model: Deployment, listed_row: _ListedRow) -> Mapping[str, object]:
    stored_model: Final = _decrypted_model(db_model.litellm_params.model)
    if stored_model is None or "*" not in stored_model or listed_row.name is None or listed_row.llm_router is None:
        return MappingProxyType({})
    priced_as: Final = wildcard_deployment_priced_model(
        listed_row.llm_router,
        WildcardDeployment(
            db_model.model_info.id or "", db_model.model_name, stored_model, db_model.model_info.team_id
        ),
        listed_row.name,
        listed_row.caller_aliases,
    )
    billed_model: Final = priced_as.model if isinstance(priced_as, OtherDeploymentsBill) else priced_as
    return model_info_cost_map_entry(billed_model) if isinstance(billed_model, str) else MappingProxyType({})


LoadedCatalog: TypeAlias = Callable[[], Mapping[str, Mapping[str, object]]]


def _unlisted_wildcard_entries(
    db_model: Deployment, listed_row: _ListedRow, loaded_catalog: LoadedCatalog
) -> tuple[Mapping[str, object], ...]:
    """Every cost map entry a wildcard deployment can show, for a save that does not say which row it showed."""
    stored_model: Final = _decrypted_model(db_model.litellm_params.model)
    if stored_model is None or "*" not in stored_model or listed_row.name is not None:
        return ()
    provider, _, pattern = stored_model.partition("/")
    return tuple(
        entry
        for key, entry in loaded_catalog().items()
        if fnmatchcase(key, stored_model) or (entry.get("litellm_provider") == provider and fnmatchcase(key, pattern))
    )


def _requested_model_entry(litellm_params: BaseModel | None) -> Mapping[str, object]:
    """The cost map entry of a model the same request moves the deployment to, whose prices a client also shows."""
    model: Final = getattr(litellm_params, "model", None)
    return model_info_cost_map_entry(model) if isinstance(model, str) and "*" not in model else MappingProxyType({})


def _prices_typed_on_model_info(
    incoming_model_info: Mapping[str, object],
    cost_map_entries: Sequence[Mapping[str, object]],
    sent_litellm_params: Collection[str],
    ptu_model_info: Mapping[str, object] | None = None,
) -> Mapping[str, int | float]:
    """Prices a caller set on ``model_info``, to be stored on ``litellm_params`` where a deployment bills from.

    None on a deployment that bills reserved capacity, read from ``ptu_model_info`` when the request is
    an update whose PTU config lives on the stored row. Its ``model_info`` prices stay ignored, as before.

    Only ``/model/info`` emits ``key`` and ``pricing_overrides``, so a body carrying either is that response
    sent back, whose prices nobody typed and may be stale by the save. A value equal to a cost map entry is the
    same display value from a client that dropped the markers. Storing either would freeze the deployment at
    that day's price. A price the same request also sets on ``litellm_params`` wins.
    """
    if COST_MAP_LOOKUP_KEY in incoming_model_info or PRICING_OVERRIDES_KEY in incoming_model_info:
        return MappingProxyType({})
    if _bills_reserved_capacity(ptu_model_info if ptu_model_info is not None else incoming_model_info):
        return MappingProxyType({})
    return MappingProxyType(
        {
            k: v
            for k, v in incoming_model_info.items()
            if is_server_derived_pricing_key(k)
            and isinstance(v, (int, float))
            and not isinstance(v, bool)
            and k not in sent_litellm_params
            and not any(k in entry and entry[k] == v for entry in cost_map_entries)
        }
    )


def _loaded_catalog_entry(
    incoming_model_info: Mapping[str, object], loaded_catalog: LoadedCatalog
) -> Mapping[str, object]:
    catalog_key: Final = incoming_model_info.get(COST_MAP_LOOKUP_KEY)
    if not isinstance(catalog_key, str):
        return MappingProxyType({})
    return loaded_catalog().get(catalog_key, MappingProxyType({}))


_LEGACY_UPDATE_IGNORED_MODEL_INFO_FIELDS: Final = frozenset(
    {
        "id",
        "db_model",
        "created_at",
        "created_by",
        "updated_at",
        "updated_by",
        "blocked",
        "member_auto_router",
        "team_id",
        "team_public_model_name",
        "direct_access",
        "access_via_team_ids",
        COST_MAP_LOOKUP_KEY,
        *PTU_MODEL_INFO_FIELDS,
    }
)


def _requested_legacy_model_info(incoming_model_info: ModelInfo) -> Mapping[str, object]:
    return _STR_OBJECT_DICT.validate_python(incoming_model_info.model_dump(exclude_unset=True, exclude_none=True))


def _legacy_update_cost_map_entries(
    db_model: Deployment, requested: Mapping[str, object], loaded_catalog: LoadedCatalog, listed_row: _ListedRow
) -> tuple[Mapping[str, object], ...]:
    stored: Final = db_model.model_info.model_dump(exclude_none=True)
    sent: Final = {k: v for k, v in requested.items() if k not in _LEGACY_UPDATE_IGNORED_MODEL_INFO_FIELDS and v != ""}
    return (
        _cost_map_entry(db_model, {**stored, **sent}, listed_row),
        _routed_cost_map_entry(db_model, listed_row),
        _loaded_catalog_entry(requested, loaded_catalog),
        *_discovered_limits(db_model, requested, listed_row),
    )


def legacy_update_model_info_prices(
    db_model: Deployment,
    incoming_model_info: ModelInfo,
    sent_litellm_params: BaseModel,
    loaded_catalog: LoadedCatalog = GetModelCostMap.loaded_model_cost_map,
    listed_row: _ListedRow = _NO_LISTED_ROW,
) -> Mapping[str, int | float]:
    requested: Final = _requested_legacy_model_info(incoming_model_info)
    return _prices_typed_on_model_info(
        requested,
        (
            *_legacy_update_cost_map_entries(db_model, requested, loaded_catalog, listed_row),
            *_unlisted_wildcard_entries(db_model, listed_row, loaded_catalog),
            _requested_model_entry(sent_litellm_params),
        ),
        sent_litellm_params.model_dump(exclude_unset=True),
        {**db_model.model_info.model_dump(exclude_none=True), **requested},
    )


def legacy_update_model_info_changes(
    db_model: Deployment,
    incoming_model_info: ModelInfo,
    loaded_catalog: LoadedCatalog = GetModelCostMap.loaded_model_cost_map,
    listed_row: _ListedRow = _NO_LISTED_ROW,
) -> Mapping[str, object]:
    """The ``model_info`` fields ``POST /model/update`` persists from its request.

    Only fields the caller sent with a value count, so ``ModelInfo`` defaults and the blank
    strings typed clients send for unset fields never overwrite stored values. Server-owned,
    display-only, team, PTU and pricing fields keep their dedicated write paths. As on
    ``update_db_model``, only a body carrying the ``key`` that ``/model/info`` emits is an echo:
    its values equal to the cost map entry of the base model the row has after the write, the
    entry ``key`` names, or a limit discovered from the upstream stay display-only, and an echoed
    value that differs from the stored override resets that override (``None``).
    """
    stored: Final = db_model.model_info.model_dump(exclude_none=True)
    requested: Final = _requested_legacy_model_info(incoming_model_info)
    sent: Final = {k: v for k, v in requested.items() if k not in _LEGACY_UPDATE_IGNORED_MODEL_INFO_FIELDS and v != ""}
    echoed: Final = frozenset(
        echoed_cost_map_fields(
            requested, *_legacy_update_cost_map_entries(db_model, requested, loaded_catalog, listed_row)
        )
    )
    kept: Final[Mapping[str, object]] = without_server_derived_pricing(sent)
    return MappingProxyType(
        {
            **{k: getattr(incoming_model_info, k) for k in kept if k not in echoed},
            **{k: None for k, v in kept.items() if k in echoed and stored.get(k) not in (None, v)},
        }
    )


def _legacy_update_model_info_writes(
    current: Deployment,
    incoming_model_info: ModelInfo,
    member_marker: bool | None,
    listed_row: _ListedRow,
) -> Mapping[str, object]:
    changes: Final = {
        **legacy_update_model_info_changes(current, incoming_model_info, listed_row=listed_row),
        **({"member_auto_router": member_marker} if member_marker is not None else {}),
    }
    return MappingProxyType({k: v for k, v in changes.items() if getattr(current.model_info, k, None) != v})


async def _locked_legacy_update_model_info_json(
    table: _ProxyModelTable,
    model_id: str,
    incoming_model_info: ModelInfo,
    member_marker: bool | None,
    listed_row: _ListedRow,
) -> str | None:
    row: Final = await table.find_unique(where={"model_id": model_id})
    if row is None:
        return None
    dumped: Final = _dump_model_row(row)
    writes: Final = _legacy_update_model_info_writes(dumped.deployment, incoming_model_info, member_marker, listed_row)
    if not writes:
        return None
    stored_model_info: Final[object] = dumped.fields.get("model_info")
    stored: Final = (
        _STR_OBJECT_DICT.validate_json(stored_model_info)
        if isinstance(stored_model_info, str)
        else _STR_OBJECT_DICT.validate_python(stored_model_info or {})
    )
    return _STR_OBJECT_DICT.dump_json(
        {
            **{k: v for k, v in stored.items() if k not in writes},
            **{k: v for k, v in writes.items() if v is not None},
        }
    ).decode()


def _defaults_for_declared_nulls(params: BaseModel) -> Mapping[str, object]:
    sent_as_null: Final = (
        name for name in params.model_fields_set & type(params).model_fields.keys() if getattr(params, name) is None
    )
    defaults: Final = (
        (name, type(params).model_fields[name].get_default(call_default_factory=True)) for name in sent_as_null
    )
    return {name: value for name, value in defaults if value is not None}


def _param_keys_to_remove(patch: updateDeployment) -> tuple[str, ...]:
    return patch.litellm_params_to_remove if isinstance(patch, PatchModelRequest) else ()


def update_db_model(
    db_model: Deployment,
    updated_patch: updateDeployment,
    loaded_catalog: LoadedCatalog = GetModelCostMap.loaded_model_cost_map,
    llm_router: Router | None = None,
    caller_aliases: CallerAliases = GLOBAL_ALIASES_ONLY,
    listed_name: str | None = None,
) -> PrismaCompatibleUpdateDBModel:
    if updated_patch.model_info is not None:
        _raise_if_ptu_cost_attribution_disabled(updated_patch.model_info.model_dump(exclude_none=True))
    merged_model_name: Final = updated_patch.model_name or db_model.model_name
    stored_litellm_params: Final = db_model.litellm_params.model_dump(exclude_none=True, exclude_unset=True)
    merged_litellm_params: Final = dict(stored_litellm_params)
    stored_model_info: Final = _dump_without_none(db_model.model_info)
    echoed_pricing: Final = echoed_cost_map_pricing_fields(stored_model_info)
    merged_model_info: Final[dict[str, object]] = {
        k: v for k, v in stored_model_info.items() if k not in echoed_pricing
    }

    # update litellm params
    if updated_patch.litellm_params:
        # Encrypt any sensitive values
        encrypted_params: Final = _encrypted_litellm_params(
            updated_patch.litellm_params.model_dump(exclude_none=True, exclude_unset=True),
            updated_patch.litellm_params,
            db_model.litellm_params,
        )

        merged_litellm_params.update(encrypted_params)

    # update model info
    if updated_patch.model_info:
        incoming_model_info: Final = updated_patch.model_info.model_dump(exclude_none=True)
        listed_row: Final = _ListedRow(listed_name or updated_patch.model_name, llm_router, caller_aliases)
        cost_map_entries: Final = (
            _cost_map_entry(db_model, incoming_model_info, listed_row),
            _routed_cost_map_entry(db_model, listed_row),
            _loaded_catalog_entry(incoming_model_info, loaded_catalog),
            *_discovered_limits(db_model, incoming_model_info, listed_row),
        )
        echoed_fields: Final = echoed_cost_map_fields(incoming_model_info, *cost_map_entries)
        stored_model_info_fields: Final[Mapping[str, object]] = without_server_derived_pricing(incoming_model_info)
        merged_model_info.update(
            MappingProxyType(dict((k, v) for k, v in stored_model_info_fields.items() if k not in echoed_fields))
        )
        for k in echoed_fields:
            if k in merged_model_info and merged_model_info[k] != incoming_model_info[k]:
                del merged_model_info[k]
        merged_litellm_params.update(
            _prices_typed_on_model_info(
                incoming_model_info,
                (
                    *cost_map_entries,
                    *_unlisted_wildcard_entries(db_model, listed_row, loaded_catalog),
                    _requested_model_entry(updated_patch.litellm_params),
                ),
                updated_patch.litellm_params.model_dump(exclude_unset=True) if updated_patch.litellm_params else (),
                {
                    k: v
                    for k, v in merged_model_info.items()
                    if k not in _explicitly_cleared_ptu_fields(updated_patch.model_info)
                },
            )
        )

    # Honor explicit-null clears LAST, after both merges, so a model_info blob a client
    # passes through cannot silently undo a litellm_params clear via .update().
    #
    # Restricted to SPECIAL_MODEL_INFO_PARAMS (input/output cost per token/character
    # and cache read/write costs) so this path cannot be used to null out privileged
    # model_info fields like team_id or access groups. SPECIAL_MODEL_INFO_PARAMS are
    # mirrored between litellm_params and model_info by Deployment.__init__, so the
    # clear propagates to both blobs.
    if updated_patch.litellm_params:
        for field in updated_patch.litellm_params.model_fields_set:
            if getattr(updated_patch.litellm_params, field) is None and field in NULL_CLEARABLE_LITELLM_PARAMS:
                merged_litellm_params.pop(field, None)
                merged_model_info.pop(field, None)
            elif (
                field
                in (
                    "auto_router_routing_compression",
                    "auto_router_model_compression",
                )
                and getattr(updated_patch.litellm_params, field) is None
            ):
                merged_litellm_params.pop(field, None)
    if updated_patch.model_info:
        for field in updated_patch.model_info.model_fields_set:
            if field not in SPECIAL_MODEL_INFO_PARAMS or getattr(updated_patch.model_info, field) is not None:
                continue
            merged_model_info.pop(field, None)
            if updated_patch.litellm_params is None or field not in updated_patch.litellm_params.model_fields_set:
                merged_litellm_params.pop(field, None)
        for field in _explicitly_cleared_ptu_fields(updated_patch.model_info):
            merged_model_info.pop(field, None)

    for field in _param_keys_to_remove(updated_patch):
        merged_litellm_params.pop(field, None)
        if is_server_derived_pricing_key(field):
            merged_model_info.pop(field, None)

    _validate_ptu_model_info(merged_model_info)
    ptu_pricing, ptu_released = _ptu_pricing_delta(
        stored_model_info=db_model.model_info.model_dump(exclude_none=True)
        if db_model.model_info
        else _EMPTY_MODEL_INFO,
        stored_litellm_params=stored_litellm_params,
        model_info=merged_model_info,
        litellm_params=merged_litellm_params,
        patch=updated_patch,
    )
    merged_model_info.update(ptu_pricing)
    merged_litellm_params.update(ptu_pricing)
    for field in ptu_released:
        merged_model_info.pop(field, None)
        merged_litellm_params.pop(field, None)

    # convert to prisma compatible format

    prisma_compatible_model_dict: Final = PrismaCompatibleUpdateDBModel(
        model_name=merged_model_name,
        litellm_params=json.dumps(merged_litellm_params),
        model_info=_STR_OBJECT_DICT.dump_json(merged_model_info).decode(),
    )

    if updated_patch.blocked is not None:
        prisma_compatible_model_dict["blocked"] = updated_patch.blocked

    return prisma_compatible_model_dict


@router.get(
    "/model/{model_id}/kubernetes_pods",
    response_model=KubernetesPodsResponse,
    tags=["model management"],
    dependencies=[Depends(user_api_key_auth)],
)
async def get_kubernetes_pods(
    model_id: str,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> KubernetesPodsResponse:
    if user_api_key_dict.user_role not in (
        LitellmUserRoles.PROXY_ADMIN,
        LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
    ):
        raise ProxyException(
            message="Only proxy admins can view Kubernetes pods",
            type=ProxyErrorTypes.auth_error.value,
            code=status.HTTP_403_FORBIDDEN,
            param=None,
        )

    from litellm.proxy.proxy_server import llm_router

    if llm_router is None:
        raise ProxyException(
            message=CommonProxyErrors.no_llm_router.value,
            type=ProxyErrorTypes.internal_server_error.value,
            code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            param=None,
        )

    deployment: Final[Mapping[str, object] | None] = _OPTIONAL_JSON_OBJECT.validate_python(
        llm_router.registry().deployment_dict(model_id)  # pyright: ignore[reportUnknownMemberType]  # validated below
    )
    if deployment is None:
        raise ProxyException(
            message=f"Model with id {model_id} not found",
            type=ProxyErrorTypes.not_found_error.value,
            code=status.HTTP_404_NOT_FOUND,
            param="model_id",
        )

    lookup: Final = await llm_router.settings().kubernetes_pod_discovery.async_lookup_pods(deployment)
    if lookup is None:
        raw_litellm_params: Final = deployment.get("litellm_params")
        litellm_params: Final[Mapping[str, object] | None] = (
            _JSON_OBJECT.validate_python(raw_litellm_params) if isinstance(raw_litellm_params, Mapping) else None
        )
        discovery_enabled: Final = litellm_params is not None and litellm_params.get("kubernetes_pod_discovery") is True
        raise ProxyException(
            message=(
                "Kubernetes pod discovery is enabled for this model, but its api_base is not an http:// "
                "service hostname, so no pods are resolved"
                if discovery_enabled
                else "Kubernetes pod discovery is not enabled for this model"
            ),
            type=ProxyErrorTypes.bad_request_error.value,
            code=status.HTTP_400_BAD_REQUEST,
            param="model_id",
        )

    return KubernetesPodsResponse(
        model_id=model_id,
        service_host=lookup.service_host,
        port=lookup.port,
        pod_ips=tuple(lookup.pod_ips),
        pod_count=len(lookup.pod_ips),
        error=lookup.error,
    )


_fleet_compare_auth: Final = Depends(
    cast(Callable[..., Awaitable[UserAPIKeyAuth]], user_api_key_auth)  # cast-ok: tracer preserves callable signature
)


@router.post(
    "/model/{model_id}/fleet/compare",
    include_in_schema=False,
    tags=["model management"],
)
async def compare_fleet_model(
    model_id: str,
    request: ModelComparisonRequest,
    user_api_key_dict: UserAPIKeyAuth = _fleet_compare_auth,
) -> ModelComparison:
    from litellm.proxy.proxy_server import llm_router, prisma_client, store_model_in_db

    if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(status_code=403, detail="Only proxy administrators can compare fleet deployments.")
    if prisma_client is None or not store_model_in_db:
        raise HTTPException(status_code=503, detail="Database-backed model management is required.")
    row: Final = await ModelRepository(WriterPinnedClient(prisma_client.db)).table.find_unique(
        where={"model_id": model_id}
    )
    if row is None:
        if llm_router is not None and llm_router.registry().deployment(model_id) is not None:
            raise HTTPException(status_code=409, detail="The deployment is not stored in the database.")
        return ModelComparison(exists=False)
    model: Final = _dump_model_row(row).deployment
    ownership_matches: Final = (
        request.ownership_marker is not None
        and (model.model_info.model_extra or {}).get(FLEET_MODEL_OWNERSHIP_FIELD) == request.ownership_marker
    )
    if request.desired is None:
        return ModelComparison(exists=True, ownership_matches=ownership_matches)
    actual: Final = _decrypted_litellm_params(model.litellm_params, exclude_unset=True)
    info: Final = model.model_info
    team_id: Final = info.team_id
    name_differs: Final = (
        model_public_name(model.model_name, team_id, info.team_public_model_name) != request.desired.model_name
    )
    return ModelComparison(
        exists=True,
        ownership_matches=ownership_matches,
        name_differs=name_differs,
        team_id=team_id,
        team_model_info=(
            TeamModelRenameInfo(id=info.id, db_model=info.db_model, member_auto_router=info.member_auto_router)
            if name_differs and team_id is not None
            else None
        ),
        differing_params=tuple(
            key for key, value in request.desired.managed_params().items() if actual.get(key) != value
        ),
    )


@router.patch(
    "/model/{model_id}/update",
    tags=["model management"],
    dependencies=[Depends(user_api_key_auth)],
)
async def patch_model(
    model_id: str,  # Get model_id from path parameter
    patch_data: PatchModelRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    PATCH Endpoint for partial model updates.

    Only updates the fields specified in the request while preserving other existing values.
    Follows proper PATCH semantics by only modifying provided fields.

    Args:
        model_id: The ID of the model to update
        patch_data: The fields to update and their new values
        user_api_key_dict: User authentication information

    Returns:
        Updated model information

    Raises:
        ProxyException: For various error conditions including authentication and database errors
    """
    from litellm.proxy.proxy_server import (
        general_settings_view,
        litellm_proxy_admin_name,
        llm_router,
        premium_user,
        prisma_client,
        request_caller_aliases,
        store_model_in_db,
        user_api_key_cache,
    )

    try:
        if prisma_client is None:
            raise HTTPException(
                status_code=500,
                detail={"error": CommonProxyErrors.db_not_connected_error.value},
            )

        # Verify model exists and is stored in DB
        if not store_model_in_db:
            raise ProxyException(
                message="Model updates only supported for DB-stored models",
                type=ProxyErrorTypes.validation_error.value,
                code=status.HTTP_400_BAD_REQUEST,
                param=None,
            )

        # Fetch existing model
        db_model: Final = await get_db_model(model_id=model_id, prisma_client=prisma_client)

        if db_model is None:
            # Check if model exists in config but not DB
            if llm_router and llm_router.registry().deployment(model_id) is not None:
                raise ProxyException(
                    message="Cannot edit config-based model. Store model in DB via /model/new first.",
                    type=ProxyErrorTypes.validation_error.value,
                    code=status.HTTP_400_BAD_REQUEST,
                    param=None,
                )
            raise ProxyException(
                message=f"Model {model_id} not found on proxy.",
                type=ProxyErrorTypes.not_found_error,
                code=status.HTTP_404_NOT_FOUND,
                param=None,
            )

        removals: Final = _param_keys_to_remove(patch_data)
        incoming_params: Final = (
            updateLiteLLMParams.model_validate(
                {
                    **(patch_data.litellm_params.model_dump(exclude_unset=True) if patch_data.litellm_params else {}),
                    **dict.fromkeys(removals),
                }
            )
            if removals
            else patch_data.litellm_params
        )
        remaining_params: Final = db_model.litellm_params.model_copy(update=dict.fromkeys(removals))
        destination_team_id: Final = patch_data.model_info.team_id if patch_data.model_info else None
        blocked_flag_refusal: Final = _blocked_flag_refusal_on_patch(patch_data.blocked, user_api_key_dict)
        write_authorization: Final = await ModelManagementAuthChecks.can_user_make_model_call(
            model_params=db_model,
            user_api_key_dict=user_api_key_dict,
            prisma_client=prisma_client,
            premium_user=premium_user,
            incoming_params=submitted_litellm_params(incoming_params),
            member_operation="update",
            incoming_model_params=patch_data,
            destination_team_id=destination_team_id,
            blocked_flag_refusal=blocked_flag_refusal,
        )
        member_write: Final = write_authorization if isinstance(write_authorization, MemberAutoRouterWrite) else None
        member_marker: Final = (
            False
            if db_model.model_info.member_auto_router and STRATEGY_ROUTER_PARAM_FIELDS.intersection(removals)
            else _member_auto_router_marker_for_update(
                incoming_params=incoming_params, existing=db_model, member_write=member_write
            )
        )
        marker_info: Final = (
            ModelInfo(id=db_model.model_info.id)
            if member_write is not None
            else patch_data.model_info or ModelInfo(id=db_model.model_info.id)
        )
        effective_info: Final = (
            marker_info.model_copy(update=MappingProxyType({"member_auto_router": member_marker}))
            if member_marker is not None
            else patch_data.model_info
        )
        effective_patch: Final = (
            patch_data.model_copy(
                update=MappingProxyType(
                    {
                        "model_name": None if member_write is not None else patch_data.model_name,
                        "model_info": effective_info,
                    }
                )
            )
            if member_marker is not None
            else patch_data
        )

        # Pause/resume (`blocked`) is a proxy-admin-only privilege. Team admins
        # passed the auth check above for team-scoped models, but they must not
        # be able to unblock (or block) a model their proxy admin has paused.
        if blocked_flag_refusal is not None:
            raise blocked_flag_refusal

        ModelManagementAuthChecks.can_user_attach_credential(
            litellm_params=incoming_params,
            user_api_key_dict=user_api_key_dict,
            existing_litellm_params=db_model.litellm_params,
            null_detaches=True,
        )
        await _raise_on_invalid_credential_name(incoming_params, db_model.litellm_params, prisma_client)

        ModelManagementAuthChecks.can_user_set_aws_session_tags(
            litellm_params=incoming_params,
            user_api_key_dict=user_api_key_dict,
            existing_litellm_params=db_model.litellm_params,
            null_detaches="aws_session_tags" in removals,
        )

        _raise_on_strategy_router_write_violation(
            incoming_params=incoming_params,
            existing_params=remaining_params,
            model_name=patch_data.model_name or db_model.model_name,
            removed_fields=frozenset(removals),
        )

        written_team_id: Final = destination_team_id or db_model.model_info.team_id
        written_name: Final = _get_public_model_name(effective_patch, db_model)
        _raise_if_model_update_adds_missing_rate_limits(
            existing=db_model,
            written_name=written_name,
            written_team_model=written_team_id is not None,
            incoming_params=incoming_params,
            remaining_params=remaining_params,
            policy=_quota_policy(general_settings_view(), ENFORCE_RPM_TPM_ON_MODEL_ADD_SETTING),
        )
        await _raise_if_team_update_leaves_projects_short(
            prisma_client=prisma_client,
            general_settings=general_settings_view(),
            llm_router=llm_router,
            existing=db_model,
            written_team_id=written_team_id,
            written_name=written_name,
            incoming_params=incoming_params,
            remaining_params=remaining_params,
        )

        effective_params: Final = _effective_complexity_router_params(incoming_params, remaining_params)
        requested_model_name: Final = patch_data.model_name
        stored_model_name: str | None = None

        async def write_row(update_data: PrismaCompatibleUpdateDBModel) -> _ProxyModelRow | None:
            nonlocal stored_model_name
            stored_model_name = update_data.get("model_name")
            update_data["updated_by"] = user_api_key_dict.user_id or litellm_proxy_admin_name
            update_data["updated_at"] = cast(str, get_utc_datetime())
            written_litellm_params: Final = _STR_OBJECT_DICT.validate_json(update_data.get("litellm_params") or "{}")
            async with _auto_router_capability_slot(
                prisma_client,
                effective_params=effective_params,
                model_id=model_id,
                member_write=member_write,
                router_identity=_strategy_router_identity(
                    update_data.get("model_name") or db_model.model_name,
                    effective_params.get("model"),
                    written_litellm_params.get("tags"),
                ),
            ) as table:
                return await table.update(where={"model_id": model_id}, data=update_data)

        # Handle team model updates with proper alias management
        updated_model: Final = await _update_team_model_in_db(
            db_model=db_model,
            patch_data=effective_patch,
            user_api_key_dict=user_api_key_dict,
            prisma_client=prisma_client,
            write_row=write_row,
            llm_router=llm_router,
            caller_aliases=await request_caller_aliases(user_api_key_dict),
            authorized_destination=write_authorization if isinstance(write_authorization, LiteLLM_TeamTable) else None,
        )

        if updated_model is None:
            raise ProxyException(
                message=f"Model {model_id} not found on proxy.",
                type=ProxyErrorTypes.not_found_error,
                code=status.HTTP_404_NOT_FOUND,
                param=None,
            )

        if (
            stored_model_name is not None
            and stored_model_name == requested_model_name
            and stored_model_name != db_model.model_name
        ):
            await sync_access_groups_for_renamed_model(
                prisma_client=prisma_client,
                model_id=model_id,
                old_name=db_model.model_name,
                new_name=stored_model_name,
                llm_router=llm_router,
            )
            await sync_model_allowlists_for_renamed_model(
                prisma_client=prisma_client,
                model_id=model_id,
                old_name=db_model.model_name,
                new_name=stored_model_name,
                llm_router=llm_router,
                user_api_key_cache=user_api_key_cache,
            )

        # Clear cache and reload models (uses config setting or defaults to preserving config models for DB updates)
        live_before_reload: Final = live_model_ids_snapshot()
        reload_outcome: Final = await clear_cache()

        ## CREATE AUDIT LOG ##
        asyncio.create_task(
            create_object_audit_log(
                object_id=model_id,
                action="updated",
                user_api_key_dict=user_api_key_dict,
                table_name=LitellmTableNames.PROXY_MODEL_TABLE_NAME,
                before_value=db_model.model_dump_json(exclude_none=True),
                after_value=updated_model.model_dump_json(exclude_none=True),
                litellm_changed_by=user_api_key_dict.user_id,
                litellm_proxy_admin_name=LITELLM_PROXY_ADMIN_NAME,
            )
        )

        raise_if_reload_degraded_serving(
            before=live_before_reload,
            written_models=[(model_id, getattr(updated_model, "model_info", None))],
            action="update",
            still_desired=reload_outcome.still_desired,
            live_after=reload_outcome.live_after,
        )

        return _model_write_response(updated_model, member_write)

    except Exception as e:
        verbose_proxy_logger.exception("Error in patch_model: %s", e)

        if isinstance(e, (HTTPException, ProxyException)):
            raise e

        raise ProxyException(
            message=f"Error updating model: {e}",
            type=ProxyErrorTypes.internal_server_error,
            code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            param=None,
        )


async def _set_model_blocked_status(
    data: BlockModelRequest,
    user_api_key_dict: UserAPIKeyAuth,
    blocked: bool,
    action: Literal["blocked", "unblocked"],
    litellm_changed_by: str | None,
) -> LiteLLM_ProxyModelTable | None:
    from litellm.proxy.proxy_server import (
        litellm_proxy_admin_name,
        llm_router,
        prisma_client,
        store_model_in_db,
    )

    try:
        if prisma_client is None:
            raise HTTPException(
                status_code=500,
                detail={"error": CommonProxyErrors.db_not_connected_error.value},
            )

        if store_model_in_db is not True:
            raise ProxyException(
                message="Model updates only supported for DB-stored models",
                type=ProxyErrorTypes.validation_error.value,
                code=status.HTTP_400_BAD_REQUEST,
                param=None,
            )

        if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
            raise ProxyException(
                message="Only proxy admins can change a model's blocked flag.",
                type=ProxyErrorTypes.auth_error.value,
                code=status.HTTP_403_FORBIDDEN,
                param="blocked",
            )

        db_model: Final = await get_db_model(
            model_id=data.model_id,
            prisma_client=prisma_client,
        )

        if db_model is None:
            if llm_router and llm_router.registry().deployment(data.model_id) is not None:
                raise ProxyException(
                    message="Cannot edit config-based model. Store model in DB via /model/new first.",
                    type=ProxyErrorTypes.validation_error.value,
                    code=status.HTTP_400_BAD_REQUEST,
                    param=None,
                )
            raise ProxyException(
                message=f"Model {data.model_id} not found on proxy.",
                type=ProxyErrorTypes.not_found_error,
                code=status.HTTP_404_NOT_FOUND,
                param=None,
            )

        updated_model: Final = await ModelRepository(prisma_client).table.update(
            where={"model_id": data.model_id},
            data={
                "blocked": blocked,
                "updated_by": user_api_key_dict.user_id or litellm_proxy_admin_name,
                "updated_at": cast(str, get_utc_datetime()),
            },
        )

        live_before_reload: Final = live_model_ids_snapshot()
        reload_outcome: Final = await clear_cache()

        asyncio.create_task(
            create_object_audit_log(
                object_id=data.model_id,
                action=action,
                user_api_key_dict=user_api_key_dict,
                table_name=LitellmTableNames.PROXY_MODEL_TABLE_NAME,
                before_value=db_model.model_dump_json(exclude_none=True),
                after_value=(
                    updated_model.model_dump_json(exclude_none=True) if isinstance(updated_model, BaseModel) else None
                ),
                litellm_changed_by=litellm_changed_by,
                litellm_proxy_admin_name=litellm_proxy_admin_name,
            )
        )

        raise_if_reload_degraded_serving(
            before=live_before_reload,
            written_models=[(data.model_id, getattr(updated_model, "model_info", None))],
            action=action,
            still_desired=reload_outcome.still_desired,
            live_after=reload_outcome.live_after,
        )

        return updated_model  # pyright: ignore[reportReturnType]  # prisma row, coerced by this route's response_model

    except Exception as e:
        verbose_proxy_logger.exception("Error in model %s: %s", action, e)

        if isinstance(e, (HTTPException, ProxyException)):
            raise e

        raise ProxyException(
            message=f"Error updating model blocked status: {e}",
            type=ProxyErrorTypes.internal_server_error,
            code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            param=None,
        )


@router.post(
    "/model/block",
    tags=["model management"],
    dependencies=[Depends(user_api_key_auth)],
)
async def block_model(
    data: BlockModelRequest,
    http_request: Request,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    litellm_changed_by: str | None = Header(
        None,
        description="The litellm-changed-by header enables tracking of actions performed by authorized users on behalf of other users, providing an audit trail for accountability",
    ),
) -> LiteLLM_ProxyModelTable | None:
    """
    Block a DB-stored model deployment from serving requests.

    Parameters:
    - model_id: str - The model deployment id to block.
    """
    return await _set_model_blocked_status(
        data=data,
        user_api_key_dict=user_api_key_dict,
        blocked=True,
        action="blocked",
        litellm_changed_by=litellm_changed_by,
    )


@router.post(
    "/model/unblock",
    tags=["model management"],
    dependencies=[Depends(user_api_key_auth)],
)
async def unblock_model(
    data: BlockModelRequest,
    http_request: Request,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    litellm_changed_by: str | None = Header(
        None,
        description="The litellm-changed-by header enables tracking of actions performed by authorized users on behalf of other users, providing an audit trail for accountability",
    ),
) -> LiteLLM_ProxyModelTable | None:
    """
    Unblock a DB-stored model deployment so it can serve requests again.

    Parameters:
    - model_id: str - The model deployment id to unblock.
    """
    return await _set_model_blocked_status(
        data=data,
        user_api_key_dict=user_api_key_dict,
        blocked=False,
        action="unblocked",
        litellm_changed_by=litellm_changed_by,
    )


################################# Helper Functions #################################
####################################################################################
####################################################################################
####################################################################################


async def add_model_to_db(
    model_params: Deployment,
    user_api_key_dict: UserAPIKeyAuth,
    prisma_client: PrismaClient,
    new_encryption_key: str | None = None,
    should_create_model_in_db: bool = True,
    slot: AbstractAsyncContextManager[_ProxyModelTable] | None = None,
) -> "_ProxyModelRow | LiteLLM_ProxyModelTable":
    # encrypt litellm params #
    _litellm_params_dict: Final = _STR_OBJECT_DICT.validate_python(
        model_params.litellm_params.model_dump(exclude_none=True)
    )
    if "complexity_router_config" in _litellm_params_dict:
        _litellm_params_dict["complexity_router_config"] = _effective_complexity_router_config(
            model_params.litellm_params, None
        )
    _original_litellm_model_name: Final = model_params.litellm_params.model
    for k, v in _litellm_params_dict.items():
        encrypted_value = (
            encrypt_value_helper(value=v, new_encryption_key=new_encryption_key) if isinstance(v, str) else v
        )
        model_params.litellm_params[k] = encrypted_value
    _data: Final[dict] = {
        "model_id": model_params.model_info.id,
        "model_name": model_params.model_name,
        "litellm_params": model_params.litellm_params.model_dump_json(exclude_none=True),
        "model_info": model_params.model_info.model_dump_json(exclude_none=True),
        "created_by": user_api_key_dict.user_id or LITELLM_PROXY_ADMIN_NAME,
        "updated_by": user_api_key_dict.user_id or LITELLM_PROXY_ADMIN_NAME,
    }
    if model_params.model_info.id is not None:
        _data["model_id"] = model_params.model_info.id
    if model_params.blocked is not None:
        _data["blocked"] = model_params.blocked
    _create_data: Final = cast("Mapping[str, object]", _data)  # cast-ok: str-keyed json payload built just above
    if not should_create_model_in_db:
        return LiteLLM_ProxyModelTable(**_data)
    if slot is None:
        return await _proxy_model_table(prisma_client).create(data=_create_data)
    async with slot as table:
        return await table.create(data=_create_data)


_add_model_to_db: Final = add_model_to_db


async def add_team_model_to_db(
    model_params: Deployment,
    user_api_key_dict: UserAPIKeyAuth,
    prisma_client: PrismaClient,
    slot: AbstractAsyncContextManager[_ProxyModelTable] | None = None,
) -> "_ProxyModelRow | LiteLLM_ProxyModelTable | None":
    """
    If 'team_id' is provided,

    - generate a unique 'model_name' for the model (e.g. 'model_name_{team_id}_{uuid})
    - store the model in the db with the unique 'model_name'
    - add the public model name to the team's allowed models list
    """
    from litellm.proxy.proxy_server import proxy_logging_obj, user_api_key_cache

    _team_id: Final = model_params.model_info.team_id
    if _team_id is None:
        return None

    # Capture the original public name FIRST, before any mutations
    original_model_name: Final = model_params.model_name

    # Set team_public_model_name in model_info using the captured original_model_name
    # This must happen BEFORE mutating model_params.model_name so _add_model_to_db
    # serializes the correct team_public_model_name (not the internal UUID name)
    if original_model_name:
        model_params.model_info.team_public_model_name = original_model_name

    # Generate and assign unique internal model_name LAST
    # (after team_public_model_name is safely stored)
    unique_model_name: Final = f"model_name_{_team_id}_{uuid.uuid4()}"
    model_params.model_name = unique_model_name

    ## CREATE MODEL IN DB ##
    model_response: Final = await add_model_to_db(
        model_params=model_params,
        user_api_key_dict=user_api_key_dict,
        prisma_client=prisma_client,
        slot=slot,
    )

    if original_model_name:
        await append_team_models(
            data=TeamModelAddRequest(
                team_id=_team_id,
                models=[original_model_name],
            ),
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )

    return model_response


_add_team_model_to_db: Final = add_team_model_to_db


async def _update_team_model_in_db(
    db_model: Deployment,
    patch_data: updateDeployment,
    user_api_key_dict: UserAPIKeyAuth,
    prisma_client: PrismaClient,
    write_row: Callable[[PrismaCompatibleUpdateDBModel], Awaitable[_RowT]],
    llm_router: Router | None = None,
    caller_aliases: CallerAliases = GLOBAL_ALIASES_ONLY,
    *,
    authorized_destination: LiteLLM_TeamTable | None = None,
) -> _RowT:
    """
    Handle team model updates with proper alias management.

    If patch_data contains a team_id:
    - Creates unique internal model_name and team alias
    - Adds model to team object
    - Preserves team_public_model_name for external reference

    The row is written through ``write_row`` before the team's model list is touched, so a
    refused or failed write leaves the team as it was (the create path orders itself the same way).
    """
    # Validate team_id if present in patch_data
    from litellm.proxy.proxy_server import premium_user

    patch_team_id: Final = patch_data.model_info.team_id if patch_data.model_info else None
    if authorized_destination is None or authorized_destination.team_id != patch_team_id:
        await ModelManagementAuthChecks.allow_team_model_action(
            model_params=patch_data,
            user_api_key_dict=user_api_key_dict,
            prisma_client=prisma_client,
            premium_user=premium_user,
        )

    # Validated before the row write, beside the premium check the create path already runs here.
    #
    # The merged view is what gets stored, so that is what has to satisfy the invariants.
    # Validating the patch alone rejected a partial edit of an already valid deployment:
    # raising the rate on a configured model carries no ptu_effective_from, which the
    # stored row supplies.
    if patch_data.model_info is not None:
        incoming_model_info: Final = patch_data.model_info.model_dump(exclude_none=True)
        _raise_if_ptu_cost_attribution_disabled(incoming_model_info)
        _validate_ptu_model_info(_merged_ptu_model_info(db_model=db_model, patch_data=patch_data))
        await _raise_if_ptu_share_teams_missing(incoming_model_info, partial(_repo_team_table, prisma_client))
    _raise_if_ptu_deployment_is_priced(
        model_info=_merged_ptu_model_info(db_model=db_model, patch_data=patch_data),
        supplied=(
            patch_data.litellm_params.model_dump(exclude_none=True) if patch_data.litellm_params else _EMPTY_MODEL_INFO
        ),
    )

    # No team_id in patch, proceed with standard update
    if patch_team_id is None:
        return await write_row(
            update_db_model(
                db_model=db_model, updated_patch=patch_data, llm_router=llm_router, caller_aliases=caller_aliases
            )
        )

    # Determine public model name
    public_model_name: Final = _get_public_model_name(
        patch_data=patch_data,
        db_model=db_model,
    )

    # Check if team assignment is new or changed
    db_team_id: Final = db_model.model_info.team_id if db_model.model_info else None
    is_new_team_assignment: Final = db_team_id != patch_team_id

    # Team rows keep their internal UUID-based model_name; the public name lives in model_info
    team_patch: Final = patch_data.model_copy(
        update={
            "model_name": f"model_name_{patch_team_id}_{uuid.uuid4()}" if is_new_team_assignment else None,
            "model_info": (patch_data.model_info or ModelInfo()).model_copy(
                update={"team_public_model_name": public_model_name}
            ),
        }
    )
    row: Final = await write_row(
        update_db_model(
            db_model=db_model,
            updated_patch=team_patch,
            llm_router=llm_router,
            caller_aliases=caller_aliases,
            listed_name=patch_data.model_name,
        )
    )

    if is_new_team_assignment:
        await _setup_new_team_model_assignment(
            team_id=patch_team_id,
            public_model_name=public_model_name,
            user_api_key_dict=user_api_key_dict,
        )
    else:
        await _update_existing_team_model_assignment(
            team_id=patch_team_id,
            public_model_name=public_model_name,
            db_model=db_model,
            user_api_key_dict=user_api_key_dict,
            prisma_client=prisma_client,
        )

    return row


def _get_public_model_name(
    patch_data: updateDeployment,
    db_model: Deployment,
) -> str:
    """Determine the public model name from patch or existing model.

    The top-level ``model_name`` is the rename channel. For team-scoped rows
    the DB ``model_name`` column holds an internal routing key
    (``model_name_{team_id}_{uuid}``), and ``/model/info`` historically leaked
    it into the dashboard edit form, so a non-rename save (e.g. a TPM tweak)
    would PATCH the internal name and the update path would treat it as a
    rename -- overwriting ``team_public_model_name`` and rewriting the team ACL
    (see issue #28382).

    Guard against that by ignoring an incoming ``model_name`` that matches the
    internal shape, or is a no-op against the current DB column. Anything else
    is a genuine rename and wins. We deliberately do NOT read
    ``patch_data.model_info.team_public_model_name``: the dashboard passes the
    existing ``model_info`` blob through untouched on a rename, so honoring it
    would return the OLD public name and silently drop the rename.

    Precedence (highest first):
    1. patch_data.model_name -- a genuine rename: not internal-shape and not a
       no-op against db_model.model_name.
    2. db_model.model_info.team_public_model_name -- existing public name.
    3. db_model.model_name -- last-resort fallback for legacy rows.
    """
    team_id: Final = (patch_data.model_info.team_id if patch_data.model_info else None) or (
        db_model.model_info.team_id if db_model.model_info else None
    )

    def _is_internal_shape(name: str | None) -> bool:
        if team_id is None or not name:
            return False
        return name.startswith(f"model_name_{team_id}_")

    incoming: Final = patch_data.model_name
    if incoming and not _is_internal_shape(incoming) and incoming != db_model.model_name:
        return incoming

    if db_model.model_info and db_model.model_info.team_public_model_name:
        return db_model.model_info.team_public_model_name

    return db_model.model_name


async def _setup_new_team_model_assignment(
    team_id: str,
    public_model_name: str,
    user_api_key_dict: UserAPIKeyAuth,
) -> None:
    """Register a newly team-assigned model's public name on the team."""
    await team_model_add(
        data=TeamModelAddRequest(
            team_id=team_id,
            models=[public_model_name],
        ),
        http_request=Request(scope={"type": "http"}),
        user_api_key_dict=user_api_key_dict,
    )


async def _get_team_deployments(
    team_id: str, prisma_client: PrismaClient, table: _ProxyModelTable | None = None
) -> Sequence[_ProxyModelRow]:
    """
    Fetch all deployments for a given team_id from the database.

    Centralizes team deployment queries to ensure consistent filtering and error handling.
    This is the established helper pattern for team deployment DB access in this module.

    Note: prisma-client-py 0.11.0 does not support JSON path filtering, so we filter
    by the model_name prefix (team models use "model_name_{team_id}_*") and confirm
    team_id in model_info with Python-side filtering.

    Pass ``table`` (a transaction's proxy-model table) to run the read inside an
    existing transaction.
    """
    prefix: Final = f"model_name_{team_id}_"
    table = table or _proxy_model_table(prisma_client)
    response: Final = await table.find_many(
        where={
            "model_name": {"startswith": prefix},
        }
    )
    if not response:
        return []

    # Confirm team_id in model_info (defensive check)
    result: Final[list[_ProxyModelRow]] = []
    for row in response:
        model_info = model_info_as_mapping(row.model_info)
        if model_info is not None and model_info.get("team_id") == team_id:
            result.append(row)
    return result


async def delete_team_models(
    team_ids: list[str],
    prisma_client: PrismaClient,
    llm_router: Router | None,
) -> list[str]:
    """
    Delete every BYOK model owned by the given teams, from the DB and the router.

    The DB rows are removed inside a single transaction, so deletion is atomic
    across all team_ids. Each team's rows are deleted by the exact model_ids read
    in the same transaction, which keeps the deleted set identical to the set
    handed to the router. The router is synced only after the transaction commits,
    so a rollback can never leave a deployment live in the router without its row.

    Returns the model_ids that were deleted.
    """
    deleted_model_ids: Final[list[str]] = []
    transaction_client: Final = _ModelTransactionClient.model_validate(prisma_client.db)
    tx_budget: Final = datetime.timedelta(seconds=TEAM_DELETE_TRANSACTION_TIMEOUT_SECONDS)
    async with transaction_client.tx(max_wait=tx_budget, timeout=tx_budget) as tx:
        for team_id in team_ids:
            rows = await _get_team_deployments(team_id, prisma_client, table=tx.litellm_proxymodeltable)
            model_ids = [row.model_id for row in rows]
            if model_ids:
                await tx.litellm_proxymodeltable.delete_many(where={"model_id": {"in": model_ids}})
                deleted_model_ids.extend(model_ids)

    if deleted_model_ids:
        await publish_config_change(redis_cache=coordination_redis_cache(), object_type="litellm_proxymodeltable")

    # Under DB_RECONCILE_LOCK, for the same reason as delete_model: the rows are
    # gone, but a reconcile holding a pre-delete snapshot would upsert these ids back
    # onto this pod. The lock orders the eviction after any in-flight reconcile.
    from litellm.proxy.proxy_server import DB_RECONCILE_LOCK, proxy_config

    async with DB_RECONCILE_LOCK:
        proxy_config.remove_auto_router_catalog_entries(frozenset(deleted_model_ids))
        if llm_router is not None:
            for model_id in deleted_model_ids:
                llm_router.apply(ChangeSet(delete=[model_id]))

    return deleted_model_ids


async def _get_team_public_model_names(
    team_id: str,
    prisma_client: PrismaClient,
) -> set[str]:
    """
    Public model names currently backed by a deployment in the team.

    Called on delete (after the deployment row is removed) so a public name that is
    load-balanced across several deployments stays in team.models while a replica
    still serves it.
    """
    deployments: Final = await _get_team_deployments(team_id, prisma_client)
    public_names: Final[set[str]] = set()
    for row in deployments:
        model_info = model_info_as_mapping(row.model_info)
        if model_info is not None:
            public_name = model_info.get("team_public_model_name")
            if public_name:
                public_names.add(public_name)
    return public_names


async def _remove_unbacked_team_models(
    model_params: Deployment,
    prisma_client: PrismaClient,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
    llm_router: Router | None = None,
) -> None:
    """
    Strip a deleted team model's public name(s) from team.models and refresh the cache.

    Must be called after the deployment row is deleted: a public name is removed only
    when no remaining team deployment still backs it, so a load-balanced replica isn't
    revoked while siblings serve it, and concurrent deletes can't leave a ghost.

    Legacy team models (created before team_public_model_name existed) store a
    ``{public_name: "model_name_{team_id}_{uuid}"}`` entry in the team's model_aliases,
    so the alias scan runs for every team model; skipping it for internal-shaped names
    left stale aliases that rewrote requests to deployments that no longer exist.
    Aliases are scrubbed only when the deleted deployment's name no longer resolves in
    the router, so deleting one replica of a load-balanced group never breaks aliases
    that still route to the surviving replicas (in any team).

    A public name that still resolves to a live router deployment (e.g. a gateway-level
    model group shared with the team) is kept in team.models, so deleting a per-team
    duplicate does not revoke the team's access to the shared deployment.
    """
    team_id: Final = model_params.model_info.team_id
    if team_id is None:
        return

    deleted_name_still_served: Final = (
        llm_router is not None and model_params.model_name in llm_router.registry().index("model_name")
    )
    removed_model_aliases: Final[list[tuple[str, str]]] = (
        []
        if deleted_name_still_served
        else await delete_team_model_alias(
            public_model_name=model_params.model_name,
            prisma_client=prisma_client,
        )
    )
    removed_alias_names: Final = {alias for alias_team_id, alias in removed_model_aliases if alias_team_id == team_id}
    candidate_names: Final = (
        removed_alias_names | {model_params.model_info.team_public_model_name}
        if model_params.model_info.team_public_model_name is not None
        else removed_alias_names
    )
    if not candidate_names:
        return

    team_backed_names: Final = await _get_team_public_model_names(team_id=team_id, prisma_client=prisma_client)
    router_served_names: Final = (
        frozenset(name for name in candidate_names if name in llm_router.registry().index("model_name"))
        if llm_router is not None
        else frozenset()
    )
    names_to_remove: Final = candidate_names - team_backed_names - router_served_names
    if not names_to_remove:
        return

    existing_team_row: Final = await _db_team_table(prisma_client).find_unique(where={"team_id": team_id})
    if existing_team_row is None:
        return

    updated_team_row: Final[LiteLLM_TeamTable] = await _db_team_table(prisma_client).update(
        where={"team_id": team_id},
        data={"models": [model for model in existing_team_row.models if model not in names_to_remove]},
        include={"object_permission": True},
    )
    await refresh_cached_team(
        team_row=updated_team_row,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )


async def _update_existing_team_model_assignment(
    team_id: str,
    public_model_name: str,
    db_model: Deployment,
    user_api_key_dict: UserAPIKeyAuth,
    prisma_client: PrismaClient | None,
) -> None:
    """Update an existing team model if the public name changed.

    Note on DB scan: Prisma's JSON filtering does not support compound AND conditions
    across multiple JSON paths, so we fetch all deployments for the team and filter
    team_public_model_name in Python. For teams with many deployments this scan grows
    linearly; if team deployment counts become large this should be revisited.
    """

    def _get_team_public_model_name(
        model_info: object,
    ) -> str | None:
        parsed: Final = model_info_as_mapping(model_info)
        if parsed is None:
            return None
        value: Final = parsed.get("team_public_model_name")
        return value if isinstance(value, str) else None

    old_public_name: Final = db_model.model_info.team_public_model_name if db_model.model_info else None

    if old_public_name and public_model_name != old_public_name:
        if prisma_client is None:
            verbose_proxy_logger.warning(
                "prisma_client not initialized; skipping public name update entirely to avoid orphaned entries"
            )
            return

        # Query DB for all team deployments to check for sibling deployments
        team_deployments: Final = await _get_team_deployments(team_id, prisma_client)
        other_deployments_with_old_name: Final = [
            d
            for d in team_deployments
            if d.model_name != db_model.model_name and _get_team_public_model_name(d.model_info) == old_public_name
        ]

        # Add new name first, then delete old name to prevent access loss on partial failure
        await team_model_add(
            data=TeamModelAddRequest(
                team_id=team_id,
                models=[public_model_name],
            ),
            http_request=Request(scope={"type": "http"}),
            user_api_key_dict=user_api_key_dict,
        )

        if not other_deployments_with_old_name:
            await team_model_delete(
                data=TeamModelDeleteRequest(
                    team_id=team_id,
                    models=[old_public_name],
                ),
                http_request=Request(scope={"type": "http"}),
                user_api_key_dict=user_api_key_dict,
            )
    elif not old_public_name and public_model_name:
        # First-time assignment of public name on an existing team deployment:
        # ensure the team's models list is updated so team routing can resolve it.
        await team_model_add(
            data=TeamModelAddRequest(
                team_id=team_id,
                models=[public_model_name],
            ),
            http_request=Request(scope={"type": "http"}),
            user_api_key_dict=user_api_key_dict,
        )
    # else: old_public_name == public_model_name (no rename needed)
    # No team_model_add/delete calls required; public name is already registered


def _canonical_session_tags(tags: Sequence[AwsSessionTag]) -> tuple[tuple[str, str], ...]:
    return tuple(sorted((tag["Key"], tag["Value"]) for tag in tags))


class ModelManagementAuthChecks:
    """
    Common auth checks for model management endpoints
    """

    @staticmethod
    async def _authorize_team_model_action(
        team_id: str,
        user_api_key_dict: UserAPIKeyAuth,
        prisma_client: PrismaClient,
        premium_user: bool,
    ) -> LiteLLM_TeamTable:
        if premium_user is not True:
            raise HTTPException(
                status_code=403,
                detail={"error": CommonProxyErrors.not_premium_user.value},
            )
        row: Final = await _repo_team_table(prisma_client).find_unique(where={"team_id": team_id})
        if row is None:
            raise HTTPException(status_code=400, detail={"error": f"Team id={team_id} does not exist in db"})
        team: Final = LiteLLM_TeamTable.model_validate(row.model_dump())
        ModelManagementAuthChecks.can_user_make_team_model_call(
            team_id=team_id,
            user_api_key_dict=user_api_key_dict,
            team_obj=team,
            premium_user=premium_user,
        )
        return team

    @staticmethod
    def can_user_make_team_model_call(
        team_id: str,
        user_api_key_dict: UserAPIKeyAuth,
        team_obj: LiteLLM_TeamTable | None = None,
        premium_user: bool = False,
    ) -> Literal[True]:
        if premium_user is False:
            raise HTTPException(
                status_code=403,
                detail={"error": CommonProxyErrors.not_premium_user.value},
            )
        if user_api_key_dict.user_role and user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN:
            return True
        elif team_obj is None or not is_team_admin(user_api_key_dict=user_api_key_dict, team_obj=team_obj):
            raise HTTPException(
                status_code=403,
                detail={
                    "error": f"Team ID={team_id} does not match the API key's team ID={user_api_key_dict.team_id}, OR you are not the admin for this team. Check `/user/info` to verify your team admin status."
                },
            )
        return True

    @staticmethod
    def can_user_attach_credential(
        litellm_params: GenericLiteLLMParams | None,
        user_api_key_dict: UserAPIKeyAuth,
        existing_litellm_params: GenericLiteLLMParams | None = None,
        *,
        null_detaches: bool = False,
    ) -> Literal[True]:
        if litellm_params is None:
            return True
        if "litellm_credential_name" not in litellm_params.model_fields_set:
            return True
        if litellm_params.litellm_credential_name is None and not null_detaches:
            return True
        requested_credential_name: Final = litellm_params.litellm_credential_name
        if requested_credential_name == _stored_credential_name(existing_litellm_params):
            return True
        if user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN:
            return True
        action: Final = "detach" if requested_credential_name is None else "attach"
        raise ProxyException(
            message=f"Only a proxy admin can {action} a stored credential (litellm_credential_name) on a model. Your role={user_api_key_dict.user_role}.",
            type=ProxyErrorTypes.auth_error.value,
            code=status.HTTP_403_FORBIDDEN,
            param="litellm_credential_name",
        )

    @staticmethod
    def can_user_set_aws_session_tags(
        litellm_params: GenericLiteLLMParams | None,
        user_api_key_dict: UserAPIKeyAuth,
        existing_litellm_params: GenericLiteLLMParams | None = None,
        *,
        null_detaches: bool = False,
    ) -> Literal[True]:
        if litellm_params is None or (litellm_params.aws_session_tags is None and not null_detaches):
            return True
        if user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN:
            return True
        existing_tags: Final = existing_litellm_params.aws_session_tags if existing_litellm_params is not None else None
        if existing_tags is not None and _canonical_session_tags(existing_tags) == _canonical_session_tags(
            litellm_params.aws_session_tags or ()
        ):
            return True
        raise ProxyException(
            message=f"Only a proxy admin can set aws_session_tags on a model. Your role={user_api_key_dict.user_role}.",
            type=ProxyErrorTypes.auth_error.value,
            code=status.HTTP_403_FORBIDDEN,
            param="aws_session_tags",
        )

    @staticmethod
    async def allow_team_model_action(
        model_params: Deployment | updateDeployment,
        user_api_key_dict: UserAPIKeyAuth,
        prisma_client: PrismaClient,
        premium_user: bool,
    ) -> Literal[True]:
        if model_params.model_info is None or model_params.model_info.team_id is None:
            return True
        await ModelManagementAuthChecks._authorize_team_model_action(
            team_id=model_params.model_info.team_id,
            user_api_key_dict=user_api_key_dict,
            prisma_client=prisma_client,
            premium_user=premium_user,
        )
        return True

    @staticmethod
    async def _reject_non_admin_wif_write(
        *,
        model_params: Deployment,
        incoming_params: Mapping[str, object] | None,
        user_api_key_dict: UserAPIKeyAuth,
        prisma_client: PrismaClient,
    ) -> None:
        if user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN:
            return
        if not write_touches_federation_surface(incoming_params):
            return
        stored: Final = _decrypted_litellm_params(model_params.litellm_params)
        wif_fields: Final = await effective_server_owned_wif_fields(stored, incoming_params, prisma_client)
        if wif_fields:
            # ProxyException rather than HTTPException so the offending field stays a structured
            # `param`, which is the contract the narrower gate this replaced already published.
            raise ProxyException(
                message=(
                    f"Only proxy admins can change the credentials of a deployment configured for "
                    f"{server_owned_param_kind(wif_fields[0])}, or holding an oidc/ api_key secret "
                    f"reference ({wif_fields[0]!r})."
                ),
                type=ProxyErrorTypes.auth_error.value,
                code=status.HTTP_403_FORBIDDEN,
                param=wif_fields[0],
            )
        # A name the caller expects an admin to create later would resolve to nothing today and
        # start federating the moment it exists, so a non-admin may only attach one that is already there.
        named: Final = None if incoming_params is None else incoming_params.get("litellm_credential_name")
        if isinstance(named, str) and await hydrate_named_credential(named, prisma_client) is None:
            raise ProxyException(
                message=f"No credential named {named!r} exists.",
                type=ProxyErrorTypes.bad_request_error.value,
                code=status.HTTP_400_BAD_REQUEST,
                param="litellm_credential_name",
            )

    @staticmethod
    def _reject_team_inline_api_key_secret_reference(
        *,
        model_params: Deployment,
        incoming_params: Mapping[str, object] | None,
        incoming_model_params: updateDeployment | None,
    ) -> None:
        api_key: Final = None if incoming_params is None else incoming_params.get("api_key")
        incoming_model_info: Final = None if incoming_model_params is None else incoming_model_params.model_info
        team_id: Final = (
            incoming_model_info.team_id
            if incoming_model_info is not None and incoming_model_info.team_id is not None
            else model_params.model_info.team_id
        )
        if team_id is None or not isinstance(api_key, str) or not api_key.startswith(OIDC_SECRET_REFERENCE_PREFIX):
            return
        raise ProxyException(
            message=(
                "A team model cannot hold an oidc/ api_key secret reference, because LiteLLM resolves one only on a "
                "proxy-level model or in a stored credential. Store the reference in a credential and set "
                "litellm_credential_name on this model."
            ),
            type=ProxyErrorTypes.bad_request_error.value,
            code=status.HTTP_400_BAD_REQUEST,
            param="api_key",
        )

    @staticmethod
    def _non_admin_environment_reference(
        *,
        incoming_params: Mapping[str, object] | None,
        stored_params: GenericLiteLLMParams | None,
        user_api_key_dict: UserAPIKeyAuth,
    ) -> _EnvironmentReferenceDenied | None:
        if incoming_params is None or user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN:
            return None
        stored: Final[Mapping[str, object]] = (
            MappingProxyType({}) if stored_params is None else _decrypted_litellm_params(stored_params)
        )
        return next(
            (
                _EnvironmentReferenceDenied(name)
                for name, value in incoming_params.items()
                if _adds_environment_reference(value, stored.get(name))
            ),
            None,
        )

    @staticmethod
    async def can_user_make_model_call(
        model_params: Deployment,
        user_api_key_dict: UserAPIKeyAuth,
        prisma_client: PrismaClient,
        premium_user: bool,
        *,
        incoming_params: Mapping[str, object] | None,
        allow_missing_team: bool = False,
        member_operation: Literal["create", "update"] | None = None,
        incoming_model_params: updateDeployment | None = None,
        destination_team_id: str | None = None,
        blocked_flag_refusal: ProxyException | None = None,
    ) -> Literal[True] | MemberAutoRouterWrite | LiteLLM_TeamTable:
        if user_api_key_dict.user_role in (
            LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
            LitellmUserRoles.INTERNAL_USER_VIEW_ONLY,
        ):
            raise HTTPException(status_code=403, detail="View-only users cannot manage models.")
        ModelManagementAuthChecks._reject_team_inline_api_key_secret_reference(
            model_params=model_params, incoming_params=incoming_params, incoming_model_params=incoming_model_params
        )
        raise_auto_router_environment_reference_error(
            auto_router_environment_reference_error(
                config=_OPTIONAL_JSON_OBJECT.validate_python(
                    incoming_params.get("complexity_router_config") if incoming_params is not None else None
                ),
                user_api_key_dict=user_api_key_dict,
            )
        )
        # Federation fields choose which server-side secret is read and where the org-scoped token
        # it buys is sent, so only a proxy admin may point a federated deployment somewhere else.
        # Evaluated on the RESULTING deployment: a patch attaching a credential by name inherits
        # whatever that credential holds. `incoming_params` carries only the fields the write set
        # and is keyword-only with no default, so a new write path cannot typecheck without
        # deciding what it writes.
        await ModelManagementAuthChecks._reject_non_admin_wif_write(
            model_params=model_params,
            incoming_params=incoming_params,
            user_api_key_dict=user_api_key_dict,
            prisma_client=prisma_client,
        )

        ## Check team model auth
        if model_params.model_info.team_id is not None:
            team_obj_row: Final = await _repo_team_table(prisma_client).find_unique(
                where={"team_id": model_params.model_info.team_id}
            )
            if team_obj_row is None:
                # The team was deleted. Callers that opt in (e.g. model deletion) may
                # act on the orphaned model, but only as a proxy admin -- without the
                # team there is no team-admin membership left to verify.
                if allow_missing_team:
                    if user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN:
                        return True
                    raise HTTPException(
                        status_code=403,
                        detail={"error": "Only a proxy admin can delete a model whose team has been deleted."},
                    )
                raise HTTPException(
                    status_code=400,
                    detail={"error": f"Team id={model_params.model_info.team_id} does not exist in db"},
                )
            team_obj: Final = LiteLLM_TeamTable.model_validate(team_obj_row.model_dump())

            caller_is_admin: Final = await get_team_access().allows(user_api_key_dict, team_obj, TEAM_ADMIN_ONLY)
            if member_operation is not None and not caller_is_admin:
                if (
                    blocked_flag_refusal is not None
                    and premium_user
                    and not member_may_manage_auto_routers(user_api_key_dict=user_api_key_dict, team=team_obj)
                ):
                    raise blocked_flag_refusal
                from litellm.proxy.proxy_server import llm_router

                if llm_router is None or (member_operation == "update" and incoming_model_params is None):
                    raise HTTPException(
                        status_code=400, detail="An auto-router configuration and model catalog are required."
                    )
                return await authorize_member_auto_router_write(
                    incoming=incoming_model_params if incoming_model_params is not None else model_params,
                    existing=model_params if member_operation == "update" else None,
                    user_api_key_dict=user_api_key_dict,
                    team=team_obj,
                    premium_user=premium_user,
                    prisma_client=prisma_client,
                    llm_router=llm_router,
                )

            team_write: Final = ModelManagementAuthChecks.can_user_make_team_model_call(
                team_id=model_params.model_info.team_id,
                user_api_key_dict=user_api_key_dict,
                team_obj=team_obj,
                premium_user=premium_user,
            )
            _raise_environment_reference_denied(
                ModelManagementAuthChecks._non_admin_environment_reference(
                    incoming_params=incoming_params,
                    stored_params=model_params.litellm_params if member_operation == "update" else None,
                    user_api_key_dict=user_api_key_dict,
                )
            )
            if member_operation is not None and user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
                written: Final = (
                    model_params.litellm_params
                    if member_operation == "create"
                    else incoming_model_params.litellm_params
                    if incoming_model_params is not None
                    else None
                )
                stored: Final = model_params.litellm_params if member_operation == "update" else None
                if classify_strategy_router_model(_effective_model(written, stored) or "") is not None:
                    from litellm.proxy.proxy_server import llm_router as catalog

                    if catalog is None:
                        raise HTTPException(status_code=400, detail="An auto-router model catalog is required.")
                    destination: Final = (
                        await ModelManagementAuthChecks._authorize_team_model_action(
                            destination_team_id, user_api_key_dict, prisma_client, premium_user
                        )
                        if destination_team_id is not None and destination_team_id != team_obj.team_id
                        else None
                    )
                    await authorize_auto_router_dependencies(
                        litellm_params=_effective_strategy_router_params(
                            written,
                            stored,
                            _param_keys_to_remove(incoming_model_params) if incoming_model_params else (),
                        ),
                        user_api_key_dict=user_api_key_dict,
                        team=destination if destination is not None else team_obj,
                        prisma_client=prisma_client,
                        llm_router=catalog,
                    )
                    if destination is not None:
                        return destination
            return team_write
        ## Check non-team model auth
        elif user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
            raise HTTPException(
                status_code=403,
                detail={
                    "error": f"User does not have permission to make this model call. Your role={user_api_key_dict.user_role}. You can only make model calls if you are a PROXY_ADMIN or if you are a team admin, by specifying a team_id in the model_info."
                },
            )
        else:
            return True

        return True


#### [BETA] - This is a beta endpoint, format might change based on user feedback. - https://github.com/BerriAI/litellm/issues/964
@router.post(
    "/model/delete",
    description="Allows deleting models in the model list in the config.yaml",
    tags=["model management"],
    dependencies=[Depends(user_api_key_auth)],
)
async def delete_model(
    model_info: ModelInfoDelete,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    from litellm.proxy.proxy_server import llm_router

    try:
        """
        [BETA] - This is a beta endpoint, format might change based on user feedback. - https://github.com/BerriAI/litellm/issues/964

        - Check if id in db
        - Delete
        """

        from litellm.proxy.proxy_server import (
            DB_RECONCILE_LOCK,
            general_settings_view,
            llm_router,
            premium_user,
            prisma_client,
            proxy_config,
            proxy_logging_obj,
            store_model_in_db,
            user_api_key_cache,
        )

        if prisma_client is None:
            raise HTTPException(
                status_code=500,
                detail={
                    "error": "No DB Connected. Here's how to do it - https://docs.litellm.ai/docs/proxy/virtual_keys"
                },
            )

        model_in_db: Final = await _proxy_model_table(prisma_client).find_unique(where={"model_id": model_info.id})
        if model_in_db is None:
            raise HTTPException(
                status_code=400,
                detail={"error": f"Model with id={model_info.id} not found in db"},
            )

        model_params: Final = _dump_model_row(model_in_db).deployment
        await ModelManagementAuthChecks.can_user_make_model_call(
            model_params=model_params,
            user_api_key_dict=user_api_key_dict,
            prisma_client=prisma_client,
            premium_user=premium_user,
            incoming_params=None,
            allow_missing_team=True,
        )
        await _raise_if_team_write_leaves_projects_short(
            prisma_client=prisma_client,
            general_settings=general_settings_view(),
            llm_router=llm_router,
            team_id=model_params.model_info.team_id,
            public_name=model_params.model_info.team_public_model_name or model_params.model_name,
            replaced_id=model_params.model_info.id,
            written_params=None,
        )

        # update DB
        if store_model_in_db is True:
            """
            - store model_list in db
            - store keys separately
            """
            # encrypt litellm params #
            result: Final = await _proxy_model_table(prisma_client).delete(where={"model_id": model_info.id})

            if result is None:
                raise HTTPException(
                    status_code=400,
                    detail={"error": f"Model with id={model_info.id} not found in db"},
                )

            ## DELETE FROM ROUTER ##
            # Under DB_RECONCILE_LOCK. The db row is already gone, but a reconcile
            # that snapshotted the db BEFORE that delete still lists this id as desired,
            # and its _add_deployment upserts the deployment straight back -- leaving
            # this pod serving a model the database no longer has, until the next
            # reconcile. Taking the lock orders this eviction after any such in-flight
            # reconcile's re-add, so the eviction is the last word.
            async with DB_RECONCILE_LOCK:
                proxy_config.remove_auto_router_catalog_entries(frozenset({model_info.id}))
                if llm_router is not None:
                    llm_router.apply(ChangeSet(delete=[model_info.id]))

            # Runs after the row delete so the sibling check sees post-delete state.
            if model_params.model_info.team_id is not None:
                await _remove_unbacked_team_models(
                    model_params=model_params,
                    prisma_client=prisma_client,
                    user_api_key_cache=user_api_key_cache,
                    proxy_logging_obj=proxy_logging_obj,
                    llm_router=llm_router,
                )
            await sync_access_groups_for_deleted_model(
                prisma_client=prisma_client,
                model_id=model_info.id,
                model_name=model_params.model_name,
                llm_router=llm_router,
            )

            ## CREATE AUDIT LOG ##
            asyncio.create_task(
                create_object_audit_log(
                    object_id=model_info.id,
                    action="deleted",
                    user_api_key_dict=user_api_key_dict,
                    table_name=LitellmTableNames.PROXY_MODEL_TABLE_NAME,
                    before_value=result.model_dump_json(exclude_none=True),
                    after_value=None,
                    litellm_changed_by=user_api_key_dict.user_id,
                    litellm_proxy_admin_name=LITELLM_PROXY_ADMIN_NAME,
                )
            )
            return {"message": f"Model: {result.model_id} deleted successfully"}
        else:
            raise HTTPException(
                status_code=500,
                detail={"error": "Set `'STORE_MODEL_IN_DB='True'` in your env to enable this feature."},
            )

    except Exception as e:
        verbose_proxy_logger.exception("Failed to delete model. Due to error - %s", e)
        if isinstance(e, ProxyException):
            raise
        raise proxy_exception_for(e, default_status_code=status.HTTP_400_BAD_REQUEST) from e


async def delete_team_model_alias(
    public_model_name: str,
    prisma_client: PrismaClient,
) -> list[tuple[str, str]]:
    """
    Delete a team model alias

    Iterate through all team model aliases and delete the one that matches the model_id

    Returns:
    - List of team id + model alias pairs that were removed
    """
    team_model_aliases: Final = await _model_alias_table(prisma_client).find_many(include={"team": True})
    tasks: Final = []
    removed_model_aliases: Final[list[tuple[str, str]]] = []
    for team_model_alias in team_model_aliases:
        model_aliases = cast(  # cast-ok: prisma types Json columns as `str`; the driver hands back the parsed dict
            "dict[str, str]", team_model_alias.model_aliases
        )
        id = team_model_alias.id

        if public_model_name in model_aliases.values():
            key = list(model_aliases.keys())[list(model_aliases.values()).index(public_model_name)]
            if team_model_alias.team is not None:
                removed_model_aliases.append((team_model_alias.team.team_id, key))
            del model_aliases[key]
            tasks.append(
                _model_alias_table(prisma_client).update(
                    where={"id": id},
                    data={"model_aliases": json.dumps(model_aliases)},
                )
            )
    await asyncio.gather(*tasks)

    return removed_model_aliases


def _model_not_added_to_db() -> HTTPException:
    return HTTPException(
        status_code=500,
        detail={"error": "Failed to add model to db. Check your server logs for more details."},
    )


@router.post(
    "/model/new",
    description="Allows adding new models to the model list in the config.yaml",
    tags=["model management"],
    dependencies=[Depends(user_api_key_auth)],
)
async def add_new_model(
    model_params: Deployment,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Add a new model to the proxy.

    Parameters:
    - model_name: str - The name users will use to call this model (required)
    - litellm_params: dict - LiteLLM-specific parameters (required)
        - model: str - The actual model identifier, e.g., "azure/my-deployment-name" (required - this is the only required field in litellm_params)
        - api_key: str - API key for the provider (optional)
        - api_base: str - API base URL (optional)
        - Other optional params: api_version, timeout, max_retries, etc.
    - model_info: dict - Additional model metadata returned in /v1/model/info (optional)

    Example curl:

    ```bash
    curl -L -X POST 'http://0.0.0.0:4000/model/new' \
    -H 'Authorization: Bearer LITELLM_VIRTUAL_KEY' \
    -H 'Content-Type: application/json' \
    -d '{
      "model_name": "my-azure-model",
      "litellm_params": {
        "model": "azure/my-deployment-name",
        "api_key": "my-azure-api-key",
        "api_base": "https://my-endpoint.openai.azure.com"
      },
      "model_info": {
        "my_custom_key": "my_custom_value"
      }
    }'
    ```

    Returns:
    - The created model entry with model_id
    """
    from litellm.proxy.proxy_server import (
        general_settings,
        general_settings_view,
        llm_router,
        premium_user,
        prisma_client,
        proxy_config,
        proxy_logging_obj,
        store_model_in_db,
    )

    try:
        if prisma_client is None:
            raise HTTPException(
                status_code=500,
                detail={
                    "error": "No DB Connected. Here's how to do it - https://docs.litellm.ai/docs/proxy/virtual_keys"
                },
            )

        ## Auth check
        from litellm.proxy.ui_crud_endpoints.proxy_setting_endpoints import (
            model_creation_disabled_for_internal_users,
            sync_ui_settings_to_general_settings,
        )

        internal_user_creation: Final = user_api_key_dict.user_role == LitellmUserRoles.INTERNAL_USER
        if internal_user_creation:
            await sync_ui_settings_to_general_settings(prisma_client, require_fresh=True)
        if internal_user_creation and model_creation_disabled_for_internal_users(general_settings):
            raise HTTPException(
                status_code=403,
                detail="Model creation is disabled for internal users by disable_model_add_for_internal_users.",
            )
        blocked_flag_refusal: Final = _blocked_flag_refusal_on_create(model_params.blocked, user_api_key_dict)
        write_authorization: Final = await ModelManagementAuthChecks.can_user_make_model_call(
            model_params=model_params,
            user_api_key_dict=user_api_key_dict,
            prisma_client=prisma_client,
            premium_user=premium_user,
            incoming_params=submitted_litellm_params(model_params.litellm_params),
            member_operation="create",
            blocked_flag_refusal=blocked_flag_refusal,
        )
        member_write: Final = write_authorization if isinstance(write_authorization, MemberAutoRouterWrite) else None

        if blocked_flag_refusal is not None:
            raise blocked_flag_refusal

        ModelManagementAuthChecks.can_user_attach_credential(
            litellm_params=model_params.litellm_params,
            user_api_key_dict=user_api_key_dict,
        )

        ModelManagementAuthChecks.can_user_set_aws_session_tags(
            litellm_params=model_params.litellm_params,
            user_api_key_dict=user_api_key_dict,
        )

        _raise_on_strategy_router_write_violation(
            incoming_params=model_params.litellm_params,
            existing_params=None,
            model_name=model_params.model_name,
        )

        _raise_if_rate_limits_required_but_missing(
            model_name=model_params.model_name,
            litellm_params=model_params.litellm_params,
            team_model=model_params.model_info.team_id is not None,
            policy=_quota_policy(general_settings_view(), ENFORCE_RPM_TPM_ON_MODEL_ADD_SETTING),
        )
        await _raise_if_team_write_leaves_projects_short(
            prisma_client=prisma_client,
            general_settings=general_settings_view(),
            llm_router=llm_router,
            team_id=model_params.model_info.team_id,
            public_name=model_params.model_name,
            replaced_id=None,
            written_params=_written_routing_params(model_params.litellm_params, None),
        )

        new_model_info: Final = model_params.model_info.model_dump(exclude_none=True)
        model_params.litellm_params = model_params.litellm_params.model_copy(  # rebind-ok: same object as below
            update=_prices_typed_on_model_info(
                new_model_info,
                (
                    _cost_map_entry(model_params, new_model_info),
                    _loaded_catalog_entry(new_model_info, GetModelCostMap.loaded_model_cost_map),
                ),
                model_params.litellm_params.model_dump(exclude_none=True),
            )
        )
        clean_model_info: Final = ModelInfo.model_validate(dict(without_server_derived_pricing(new_model_info)))
        model_params.model_info = (  # rebind-ok: downstream team-model handling mutates this same object
            clean_model_info.model_copy(update=MappingProxyType({"member_auto_router": True}))
            if member_write is not None
            else clean_model_info
        )

        model_response: prisma_models.LiteLLM_ProxyModelTable | LiteLLM_ProxyModelTable | None = None
        # update DB
        incoming_model_info: Final = model_params.model_info.model_dump(exclude_none=True)
        _raise_if_ptu_cost_attribution_disabled(incoming_model_info)
        _validate_ptu_model_info(incoming_model_info)
        await _raise_if_ptu_share_teams_missing(incoming_model_info, partial(_repo_team_table, prisma_client))
        priced_model_params: Final = _ptu_priced_deployment(model_params)

        if store_model_in_db is True:
            """
            - store model_list in db
            - store keys separately
            """

            live_before_reload: Final = live_model_ids_snapshot()
            reload_outcome: ReconcileOutcome = ReconcileOutcome(still_desired=None, live_after=None)
            try:
                _original_litellm_model_name: Final = model_params.model_name
                add_model: Final = add_model_to_db if model_params.model_info.team_id is None else add_team_model_to_db
                model_response = await add_model(
                    model_params=priced_model_params,
                    user_api_key_dict=user_api_key_dict,
                    prisma_client=prisma_client,
                    slot=_auto_router_capability_slot(
                        prisma_client,
                        effective_params=_effective_complexity_router_params(
                            priced_model_params.litellm_params,
                            None,
                        ),
                        model_id=priced_model_params.model_info.id,
                        member_write=member_write,
                        router_identity=(
                            None
                            if priced_model_params.model_info.team_id is not None
                            else _deployment_router_identity(priced_model_params)
                        ),
                    ),
                )
                reload_outcome = await proxy_config.add_deployment(
                    prisma_client=prisma_client,
                    proxy_logging_obj=proxy_logging_obj,
                    ui_settings_already_synced=internal_user_creation,
                )
                # don't let failed slack alert block the /model/new response
                _alerting: Final = general_settings.get("alerting", []) or []
                if "slack" in _alerting:
                    # send notification - new model added
                    await proxy_logging_obj.slack_alerting_instance.model_added_alert(
                        model_name=priced_model_params.model_name,
                        litellm_model_name=_original_litellm_model_name,
                        passed_model_info=priced_model_params.model_info,
                    )
            except Exception as e:
                if isinstance(e, HTTPException):
                    raise
                verbose_proxy_logger.exception("Exception in add_new_model: %s", e)
                if model_response is None:
                    raise _model_not_added_to_db() from e

        else:
            raise HTTPException(
                status_code=500,
                detail={"error": "Set `'STORE_MODEL_IN_DB='True'` in your env to enable this feature."},
            )

        if model_response is None:
            raise _model_not_added_to_db()

        ## CREATE AUDIT LOG ##
        asyncio.create_task(
            create_object_audit_log(
                object_id=model_response.model_id,
                action="created",
                user_api_key_dict=user_api_key_dict,
                table_name=LitellmTableNames.PROXY_MODEL_TABLE_NAME,
                before_value=None,
                after_value=(
                    model_response.model_dump_json(exclude_none=True) if isinstance(model_response, BaseModel) else None
                ),
                litellm_changed_by=user_api_key_dict.user_id,
                litellm_proxy_admin_name=LITELLM_PROXY_ADMIN_NAME,
            )
        )

        raise_if_reload_degraded_serving(
            before=live_before_reload,
            written_models=[(model_response.model_id, getattr(model_response, "model_info", None))],
            action="create",
            still_desired=reload_outcome.still_desired,
            live_after=reload_outcome.live_after,
        )

        return _model_write_response(model_response, member_write)

    except Exception as e:
        verbose_proxy_logger.exception("litellm.proxy.proxy_server.add_new_model(): Exception occured - %s", e)
        if isinstance(e, ProxyException):
            raise
        raise proxy_exception_for(e, default_status_code=status.HTTP_400_BAD_REQUEST) from e


#### MODEL MANAGEMENT ####
@router.post(
    "/model/update",
    description="Edit existing model params",
    tags=["model management"],
    dependencies=[Depends(user_api_key_auth)],
)
async def update_model(
    model_params: updateDeployment,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Old endpoint for model update. A litellm_params key the request leaves out keeps its stored value.
    Sending a key that is not a declared field as null removes it. A declared field sent as null resets to its default.

    Use `/model/{model_id}/update` to PATCH the stored model in db.
    """
    from litellm.proxy.proxy_server import (
        LITELLM_PROXY_ADMIN_NAME,
        general_settings_view,
        llm_router,
        premium_user,
        prisma_client,
        request_caller_aliases,
        store_model_in_db,
        user_api_key_cache,
    )

    try:
        if prisma_client is None:
            raise HTTPException(
                status_code=500,
                detail={
                    "error": "No DB Connected. Here's how to do it - https://docs.litellm.ai/docs/proxy/virtual_keys"
                },
            )

        _model_id: str | None = None
        _model_info: Final[ModelInfo | None] = getattr(model_params, "model_info", None)
        if _model_info is None:
            raise Exception("model_info not provided")

        _model_id = _model_info.id
        if _model_id is None:
            raise Exception("model_info.id not provided")

        _existing_litellm_params = await ModelRepository(prisma_client).table.find_unique(where={"model_id": _model_id})

        if _existing_litellm_params is None:
            if llm_router is not None and llm_router.registry().deployment(_model_id) is not None:
                raise HTTPException(
                    status_code=400,
                    detail={"error": "Can't edit model. Model in config. Store model in db via `/model/new`. to edit."},
                )
            else:
                raise Exception("model not found")
        deployment: Final = _dump_model_row(_existing_litellm_params).deployment

        write_authorization: Final = await ModelManagementAuthChecks.can_user_make_model_call(
            model_params=deployment,
            user_api_key_dict=user_api_key_dict,
            prisma_client=prisma_client,
            premium_user=premium_user,
            incoming_params=submitted_litellm_params(model_params.litellm_params),
            member_operation="update",
            incoming_model_params=model_params,
        )
        member_write: Final = write_authorization if isinstance(write_authorization, MemberAutoRouterWrite) else None

        ModelManagementAuthChecks.can_user_attach_credential(
            litellm_params=model_params.litellm_params,
            user_api_key_dict=user_api_key_dict,
            existing_litellm_params=deployment.litellm_params,
        )

        ModelManagementAuthChecks.can_user_set_aws_session_tags(
            litellm_params=model_params.litellm_params,
            user_api_key_dict=user_api_key_dict,
            existing_litellm_params=deployment.litellm_params,
        )

        _raise_on_strategy_router_write_violation(
            incoming_params=model_params.litellm_params,
            existing_params=deployment.litellm_params,
            model_name=model_params.model_name or deployment.model_name,
        )
        renamed_to: Final = (
            model_params.model_name
            if model_params.model_name not in (None, deployment.model_name) and deployment.model_info.team_id is None
            else None
        )
        written_name: Final = renamed_to or deployment.model_info.team_public_model_name or deployment.model_name
        _raise_if_model_update_adds_missing_rate_limits(
            existing=deployment,
            written_name=written_name,
            written_team_model=deployment.model_info.team_id is not None,
            incoming_params=model_params.litellm_params,
            remaining_params=deployment.litellm_params,
            policy=_quota_policy(general_settings_view(), ENFORCE_RPM_TPM_ON_MODEL_ADD_SETTING),
        )
        await _raise_if_team_update_leaves_projects_short(
            prisma_client=prisma_client,
            general_settings=general_settings_view(),
            llm_router=llm_router,
            existing=deployment,
            written_team_id=deployment.model_info.team_id,
            written_name=written_name,
            incoming_params=model_params.litellm_params,
            remaining_params=deployment.litellm_params,
        )
        effective_params: Final = _effective_complexity_router_params(
            model_params.litellm_params, deployment.litellm_params
        )
        member_marker: Final = _member_auto_router_marker_for_update(
            incoming_params=model_params.litellm_params, existing=deployment, member_write=member_write
        )

        # update DB
        if store_model_in_db is True:
            existing_model_row: Final = cast(  # cast-ok: prisma types Json columns as `str`; the driver parses them
                "_ExistingModelRow", _existing_litellm_params
            )
            _existing_litellm_params_dict: Final = dict(existing_model_row.litellm_params)

            if model_params.litellm_params is None:
                raise Exception("litellm_params not provided")

            listed_row: Final = _ListedRow(
                model_params.model_name, llm_router, await request_caller_aliases(user_api_key_dict)
            )
            _new_litellm_params_dict: Final = {
                **legacy_update_model_info_prices(
                    deployment, _model_info, model_params.litellm_params, listed_row=listed_row
                ),
                **_defaults_for_declared_nulls(model_params.litellm_params),
                **model_params.litellm_params.model_dump(exclude_unset=True, exclude_none=True),
            }

            ### ENCRYPT PARAMS ###
            encrypted_params: Final = MappingProxyType(
                _encrypted_litellm_params(
                    _new_litellm_params_dict, model_params.litellm_params, deployment.litellm_params
                )
            )

            ### MERGE WITH EXISTING DATA ###
            cleared_keys: Final = frozenset(
                key for key, value in (model_params.litellm_params.model_extra or {}).items() if value is None
            )
            stored_params: Final = {
                key: value
                for key, value in _existing_litellm_params_dict.items()
                if value is not None and key not in cleared_keys
            }
            merged_dictionary: Final = {**stored_params, **encrypted_params}

            base_update: Final[PrismaCompatibleUpdateDBModel] = {
                "litellm_params": json.dumps(merged_dictionary),
                "updated_by": user_api_key_dict.user_id or LITELLM_PROXY_ADMIN_NAME,
            }
            renamed_update: Final[PrismaCompatibleUpdateDBModel] = (
                {**base_update, "model_name": renamed_to} if renamed_to is not None else base_update
            )
            requested_model_info: Final = _legacy_update_model_info_writes(
                deployment, _model_info, member_marker, listed_row
            )
            _raise_if_access_groups_malformed(requested_model_info)
            async with _auto_router_capability_slot(
                prisma_client,
                effective_params=effective_params,
                model_id=_model_id,
                member_write=member_write,
                lock_model_row=bool(requested_model_info),
                router_identity=_strategy_router_identity(
                    renamed_to, effective_params.get("model"), merged_dictionary.get("tags")
                ),
            ) as table:
                model_info_json: Final = (
                    await _locked_legacy_update_model_info_json(
                        table, _model_id, _model_info, member_marker, listed_row
                    )
                    if requested_model_info
                    else None
                )
                _data: Final[PrismaCompatibleUpdateDBModel] = (
                    {**renamed_update, "model_info": model_info_json} if model_info_json is not None else renamed_update
                )
                model_response: Final = await table.update(
                    where={"model_id": _model_id},
                    data=_data,
                )
            if renamed_to is not None:
                await sync_access_groups_for_renamed_model(
                    prisma_client=prisma_client,
                    model_id=_model_id,
                    old_name=deployment.model_name,
                    new_name=renamed_to,
                    llm_router=llm_router,
                )
                await sync_model_allowlists_for_renamed_model(
                    prisma_client=prisma_client,
                    model_id=_model_id,
                    old_name=deployment.model_name,
                    new_name=renamed_to,
                    llm_router=llm_router,
                    user_api_key_cache=user_api_key_cache,
                )

            # Clear cache and reload models (uses config setting or defaults to preserving config models for DB updates)
            live_before_reload: Final = live_model_ids_snapshot()
            reload_outcome: Final = await clear_cache()
            ## CREATE AUDIT LOG ##
            asyncio.create_task(
                create_object_audit_log(
                    object_id=_model_id,
                    action="updated",
                    user_api_key_dict=user_api_key_dict,
                    table_name=LitellmTableNames.PROXY_MODEL_TABLE_NAME,
                    before_value=(
                        existing_model_row.model_dump_json(exclude_none=True)
                        if isinstance(existing_model_row, BaseModel)
                        else None
                    ),
                    after_value=(
                        model_response.model_dump_json(exclude_none=True)
                        if isinstance(model_response, BaseModel)
                        else None
                    ),
                    litellm_changed_by=user_api_key_dict.user_id,
                    litellm_proxy_admin_name=LITELLM_PROXY_ADMIN_NAME,
                )
            )

            raise_if_reload_degraded_serving(
                before=live_before_reload,
                written_models=[(_model_id, getattr(model_response, "model_info", None))],
                action="update",
                still_desired=reload_outcome.still_desired,
                live_after=reload_outcome.live_after,
            )

            return None if model_response is None else _model_write_response(model_response, member_write)
    except Exception as e:
        verbose_proxy_logger.exception("litellm.proxy.proxy_server.update_model(): Exception occured - %s", e)
        if isinstance(e, ProxyException):
            raise
        raise proxy_exception_for(e, default_status_code=status.HTTP_400_BAD_REQUEST) from e


@router.post(
    "/model_group/make_public",
    description="Update which model groups are public",
    tags=["model management"],
    dependencies=[Depends(user_api_key_auth)],
)
async def update_public_model_groups(
    request: UpdatePublicModelGroupsRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Update which model groups are public.

    This endpoint allows admins to specify which model groups should be publicly accessible.
    Public model groups are visible via the /public/model_hub endpoint.

    Args:
        request: Request containing list of model group names to make public
        user_api_key_dict: User authentication information

    Returns:
        Success message with updated public model groups

    Raises:
        ProxyException: For various error conditions including authentication errors
    """
    try:
        # Update the public model groups
        from litellm.proxy.proxy_server import proxy_config, store_model_in_db

        # Check if user has admin permissions
        if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
            raise HTTPException(
                status_code=403,
                detail={
                    "error": f"Only proxy admins can update public model groups. Your role={user_api_key_dict.user_role}"
                },
            )

        # Check if STORE_MODEL_IN_DB is enabled
        if store_model_in_db is not True:
            raise HTTPException(
                status_code=500,
                detail={"error": "Set `'STORE_MODEL_IN_DB='True'` in your env to enable this feature."},
            )

        # Load existing config first (this may overwrite in-memory litellm settings
        # from DB values via _update_config_from_db), so set the in-memory value AFTER
        config: Final = await proxy_config.get_config()

        # Update config with new settings
        if "litellm_settings" not in config:
            config["litellm_settings"] = {}

        config["litellm_settings"]["public_model_groups"] = request.model_groups

        # Save the updated config
        await proxy_config.save_config(new_config=config)

        # Set in-memory value AFTER get_config() and save_config() to avoid
        # get_config() overwriting with stale DB value
        litellm.public_model_groups = request.model_groups

        verbose_proxy_logger.debug(
            "Updated public model groups to: %s by user: %s", request.model_groups, user_api_key_dict.user_id
        )

        return {
            "message": "Successfully updated public model groups",
            "public_model_groups": request.model_groups,
            "updated_by": user_api_key_dict.user_id,
        }

    except Exception as e:
        verbose_proxy_logger.exception("Error updating public model groups: %s", e)

        if isinstance(e, HTTPException):
            raise e

        raise ProxyException(
            message=f"Error updating public model groups: {e}",
            type=ProxyErrorTypes.internal_server_error,
            code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            param=None,
        )


@router.post(
    "/model_hub/update_useful_links",
    description="Update useful links",
    tags=["model management"],
    dependencies=[Depends(user_api_key_auth)],
)
async def update_useful_links(
    request: UpdateUsefulLinksRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Update useful links.
    """
    try:
        # Update the public model groups
        from litellm.proxy.proxy_server import proxy_config

        # Check if user has admin permissions
        if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
            raise HTTPException(
                status_code=403,
                detail={
                    "error": f"Only proxy admins can update public model groups. Your role={user_api_key_dict.user_role}"
                },
            )

        # Load existing config first (this may overwrite in-memory litellm settings
        # from DB values via _update_config_from_db), so set the in-memory value AFTER
        config: Final = await proxy_config.get_config()

        # Update config with new settings
        if "litellm_settings" not in config:
            config["litellm_settings"] = {}

        config["litellm_settings"]["public_model_groups_links"] = request.useful_links

        # Save the updated config
        await proxy_config.save_config(new_config=config)

        # Set in-memory value AFTER get_config() and save_config() to avoid
        # get_config() overwriting with stale DB value
        litellm.public_model_groups_links = request.useful_links

        verbose_proxy_logger.debug(
            "Updated useful links to: %s by user: %s", request.useful_links, user_api_key_dict.user_id
        )

        return {
            "message": "Successfully updated useful links",
            "useful_links": request.useful_links,
            "updated_by": user_api_key_dict.user_id,
        }

    except Exception as e:
        verbose_proxy_logger.exception("Error updating public model groups: %s", e)

        if isinstance(e, HTTPException):
            raise e

        raise ProxyException(
            message=f"Error updating public model groups: {e}",
            type=ProxyErrorTypes.internal_server_error,
            code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            param=None,
        )


_DECODED_JSON: Final = TypeAdapter(object)


def _validated_labeled_tiers(tier_labels: object) -> tuple[tuple[ComplexityTier, str], ...]:
    """Validate tier labels once for both prompt-preview transports."""
    try:
        return ComplexityRouterConfig.model_validate({"tier_labels": tier_labels}).labeled_tiers()
    except (TypeError, ValidationError) as e:
        raise ProxyException(
            message=f"tier_labels must be a JSON object of tier name to display name: {e}",
            type=ProxyErrorTypes.bad_request_error,
            code=status.HTTP_400_BAD_REQUEST,
            param="tier_labels",
        ) from e


def _labeled_tiers_from_query(tier_labels: str | None) -> tuple[tuple[ComplexityTier, str], ...] | None:
    """Resolve the tier_labels query param into the labeled tiers the rubric is built from."""
    if not tier_labels:
        return None
    try:
        parsed: Final = _DECODED_JSON.validate_python(json.loads(tier_labels))
    except JSONDecodeError as e:
        raise ProxyException(
            message=f"tier_labels must be a JSON object of tier name to display name: {e}",
            type=ProxyErrorTypes.bad_request_error,
            code=status.HTTP_400_BAD_REQUEST,
            param="tier_labels",
        ) from e
    return _validated_labeled_tiers(parsed)


class AutoRouterClassifierPromptPreviewRequest(LiteLLMBaseModel):
    """A POST rather than query params: the classification sections are the operator's own text,
    which must not reach access logs through a URL."""

    tier_definitions: tuple[TierDefinition, ...] | None = None
    tier_labels: dict[ComplexityTier, str] | None = None  # mutable-ok: FastAPI parses JSON object fields into dicts
    classification_rubric: ClassificationRubric | None = None
    context_window_size: Annotated[int, Field(ge=0)] = DEFAULT_CLASSIFIER_CONTEXT_WINDOW_SIZE
    classification_prompt: str | None = None
    classification_examples: str | None = None

    _normalize_prompt = field_validator("classification_prompt")(normalize_classification_prompt)
    _normalize_examples = field_validator("classification_examples")(normalize_classification_examples)


@router.post(
    "/auto_router/classifier/default_prompt",
    description="Get the system prompt an auto-router's LLM classifier sends for an edited tier set",
    tags=["model management"],
    dependencies=[Depends(user_api_key_auth)],
)
async def preview_auto_router_classifier_prompt(
    request: AutoRouterClassifierPromptPreviewRequest,
) -> AutoRouterClassifierDefaultPromptResponse:
    """
    Get the classifier system prompt an edited tier set sends, so the dashboard can show it.

    Built by the same function the live classifier uses, so the preview cannot drift from what the
    router sends. Payload validity beyond a renderable definition stays the dry-run's job.
    """
    labeled_tiers: Final = _validated_labeled_tiers(request.tier_labels or {})
    system_prompt: Final = (
        custom_tier_classification_prompt(
            request.tier_definitions,
            request.classification_prompt,
            request.context_window_size,
            classification_examples=request.classification_examples,
        )
        if request.tier_definitions is not None
        else built_in_tier_classification_prompt(
            request.classification_prompt,
            request.context_window_size,
            labeled_tiers=labeled_tiers,
            classification_rubric=request.classification_rubric,
            classification_examples=request.classification_examples,
        )
    )
    return AutoRouterClassifierDefaultPromptResponse(system_prompt=system_prompt)


@router.get(
    "/auto_router/classifier/default_prompt",
    description="Get the built-in system prompt used by an auto-router's LLM classifier",
    tags=["model management"],
    dependencies=[Depends(user_api_key_auth)],
)
async def get_auto_router_classifier_default_prompt(
    context_window_size: int = DEFAULT_CLASSIFIER_CONTEXT_WINDOW_SIZE,
    tier_labels: str | None = None,
    classification_rubric: ClassificationRubric | None = None,
) -> AutoRouterClassifierDefaultPromptResponse:
    """
    Get the classifier system prompt a router would send, so the dashboard can show it.

    The prompt's closing line depends on whether prior conversation turns are quoted to the
    classifier, its tier bullets are named by the router's tier_labels, and its calibration examples
    come from the router's classification rubric, so the caller passes all three to get the text that router
    would actually send rather than a rubric it does not use.

    An edited tier set replaces the whole rubric; POST to this path for that prompt, which carries
    the operator's own instructions and so must not ride in a query string.

    Parameters:
    - context_window_size: int - The router's classifier_context_window_size. Defaults to the
      built-in default.
    - tier_labels: str | None - The router's tier_labels as a JSON object of canonical tier name to
      display name, e.g. `{"SIMPLE": "Cheap"}`. Omit or pass an empty object for the default names.
    - classification_rubric: ClassificationRubric | None - The router's
      classifier_llm_config.classification_rubric. Omit for the default.
    """
    if context_window_size < 0:
        raise ProxyException(
            message="context_window_size must be non-negative",
            type=ProxyErrorTypes.bad_request_error,
            code=status.HTTP_400_BAD_REQUEST,
            param="context_window_size",
        )

    labeled_tiers: Final = _labeled_tiers_from_query(tier_labels)
    return AutoRouterClassifierDefaultPromptResponse(
        system_prompt=(
            classification_system_prompt(context_window_size, classification_rubric=classification_rubric)
            if labeled_tiers is None
            else classification_system_prompt(
                context_window_size, labeled_tiers=labeled_tiers, classification_rubric=classification_rubric
            )
        )
    )


def deduplicate_litellm_router_models(models: list[dict]) -> list[dict[str, object]]:
    """
    Deduplicate models based on their model_info.id field.
    Returns a list of unique models keeping only the first occurrence of each model ID.

    Args:
        models: List of model dictionaries containing model_info

    Returns:
        List of deduplicated model dictionaries
    """
    seen_ids: Final = set()
    unique_models: Final = []
    for model in models:
        model_id = model.get("model_info", {}).get("id", None)
        if model_id is not None and model_id not in seen_ids:
            unique_models.append(model)
            seen_ids.add(model_id)
    return unique_models


_deduplicate_litellm_router_models: Final = deduplicate_litellm_router_models


_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(hide_input_in_errors=True))
_OPTIONAL_JSON_OBJECT: Final[TypeAdapter[Mapping[str, object] | None]] = TypeAdapter(
    Mapping[str, object] | None,
    config=ConfigDict(hide_input_in_errors=True),
)


def model_info_as_mapping(model_info: object) -> Mapping[str, object] | None:
    """A DB row's model_info column arrives as a dict or as its JSON string depending on
    the query path, and every consumer needs the mapping. Single owner of that parse:
    returns None when no usable mapping exists (None, an unparseable string, or JSON
    that is not an object), and callers choose what None means for them."""
    if isinstance(model_info, Mapping):
        return model_info
    if not isinstance(model_info, str):
        return None
    try:
        return _JSON_OBJECT.validate_python(json.loads(model_info))
    except (TypeError, ValueError):
        return None


def _expects_liveness_on_this_pod(model_info: object) -> bool:
    from litellm.router import model_info_is_active_for_environment

    try:
        return model_info_is_active_for_environment(model_info=model_info_as_mapping(model_info))
    except ValueError:
        return True


def live_model_ids_snapshot() -> frozenset[str]:
    """The ids this pod's router is currently serving, read fresh from the module global
    because a reload can rebind it. The empirical ground truth every verdict below is
    computed from; an absent router serves nothing."""
    from litellm.proxy.proxy_server import llm_router

    if llm_router is None:
        return frozenset()
    return frozenset(llm_router.registry().names(kind="ids"))


def reload_serving_verdict(
    before: frozenset[str],
    written_models: Sequence[tuple[str, object]],
    written_must_serve: bool,
    still_desired: frozenset[str] | None = None,
    live_after: frozenset[str] | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Judge a write-triggered reload by diffing the router's serving state instead of
    trusting any layer of the reload stack to report its own failure.

    The full cell matrix, per id:
    - written, must-serve (the write's purpose is this model's serving state): live now
      is fine; not live is reported unless the row is deliberately inactive for this
      pod's LITELLM_ENVIRONMENT; a row whose model_info cannot be read counts as
      expecting to serve, so its drop is still reported
    - written, metadata-only (must_not_degrade): live before and gone now is reported;
      a row that was already not serving stays silent, because its deadness predates
      this write and blaming it would block unrelated metadata fixes
    - not written but live before and gone now: collateral degradation of this pod
      caused by the reload this request triggered (a wholesale re-add failure, or a
      newly introduced conflict), reported only when the db still wants that id

    ``still_desired`` is the db + config id set the reload just reconciled against. An
    id absent from it was deleted on purpose, most often by another pod this one had not
    yet polled, so the reload dropping it is the reconcile working rather than damage.
    Without it (no reconcile ran) every drop is reported, which is the safe direction.

    ``live_after`` is the router's serving state captured by the reload itself, while it
    still held DB_RECONCILE_LOCK. Pass it whenever the caller has it: re-reading the
    router here instead means sampling it after the lock was released, where the NEXT
    reconcile's leading wipe (clear_cache un-serves every db model before reloading
    them) shows up as this reload having dropped them. Falling back to a fresh read is
    only correct when no reconcile ran and there is nothing to be concurrent with.

    Returns (written ids violating their obligation, collateral ids no longer served).
    """
    now: Final = live_model_ids_snapshot() if live_after is None else live_after
    written_ids: Final = frozenset(model_id for model_id, _ in written_models)
    if written_must_serve:
        missing = tuple(
            model_id
            for model_id, model_info in written_models
            if model_id not in now and _expects_liveness_on_this_pod(model_info)
        )
    else:
        missing = tuple(model_id for model_id, _ in written_models if model_id in before and model_id not in now)
    dropped: Final = before - now - written_ids
    collateral: Final = tuple(sorted(dropped if still_desired is None else dropped & still_desired))
    return (missing, collateral)


def raise_if_reload_degraded_serving(
    before: frozenset[str],
    written_models: Sequence[tuple[str, object]],
    action: str,
    still_desired: frozenset[str] | None = None,
    live_after: frozenset[str] | None = None,
) -> None:
    """The caller-visible error this pod's model-write endpoints owe their caller when
    the model they wrote is not being served after the reload they triggered. The DB
    write is durable either way and every other pod reloads on its own interval; this
    speaks only for the handling pod.

    Callers hold a ReconcileOutcome from the reload; pass BOTH of its fields. Supplying
    still_desired without live_after mixes a snapshot taken under the reconcile lock
    with one taken after it was released, which is what makes a concurrent model write
    look like collateral damage."""
    missing, collateral = reload_serving_verdict(
        before=before,
        written_models=written_models,
        written_must_serve=True,
        still_desired=still_desired,
        live_after=live_after,
    )
    if not missing and not collateral:
        return
    missing_clause: Final = (
        f"the model id(s) {list(missing)} are not live in this pod's router after the reload and are not "
        "being served by this pod."
        if missing
        else "the reload it triggered degraded this pod's serving state."
    )
    collateral_clause: Final = (
        f" Previously served model id(s) {list(collateral)} are also no longer being served by this pod."
        if collateral
        else ""
    )
    raise ProxyException(
        message=(
            f"Model {action} was saved to the database, but {missing_clause}{collateral_clause} "
            "Other pods reload on their own interval. Check server logs for 'Error upserting deployment' or "
            "'Error creating deployment' for the cause."
        ),
        type=ProxyErrorTypes.internal_server_error,
        code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        param=None,
    )


async def clear_cache() -> ReconcileOutcome:
    """
    Clear router caches and reload models.

    Returns what the reload saw (see ReconcileOutcome) so callers can pass it to
    raise_if_reload_degraded_serving.

    Runs under DB_RECONCILE_LOCK for its whole extent, not just the reload at the
    end, so concurrent model writes cannot interleave their reconciles.
    The inner call is _add_deployment_locked because
    add_deployment would re-acquire the same non-reentrant lock and deadlock.
    """
    from litellm.proxy.proxy_server import (
        DB_RECONCILE_LOCK,
        llm_router,
        prisma_client,
        proxy_config,
        proxy_logging_obj,
        verbose_proxy_logger,
    )

    if llm_router is None or prisma_client is None:
        verbose_proxy_logger.debug("llm_router or prisma_client is None, skipping cache clear")
        return ReconcileOutcome(still_desired=None, live_after=None)

    async with DB_RECONCILE_LOCK:
        try:
            verbose_proxy_logger.debug("Reconciling DB models, preserving config models")

            # Get current models and filter out DB models
            current_models: Final = llm_router.registry().all().copy()
            config_models: Final[list[object]] = []
            db_model_ids: Final[list[object]] = []

            for model in as_object_list(current_models) or ():
                deployment = decoded_json_object(model)
                model_info = decoded_json_object(deployment.get("model_info", {}))
                if model_info.get("db_model", False):
                    db_model_ids.append(model_info.get("id"))
                else:
                    # This is a config model, preserved by the reconcile below
                    config_models.append(model)

            # Reload only DB models. _add_deployment_locked, not add_deployment: this
            # coroutine already holds DB_RECONCILE_LOCK and asyncio.Lock is not
            # reentrant, so the public wrapper would deadlock against itself.
            outcome: Final = await proxy_config.add_deployment_locked(
                prisma_client=prisma_client, proxy_logging_obj=proxy_logging_obj
            )

            verbose_proxy_logger.debug(
                "Reconciled %s DB models, preserved %s config models", len(db_model_ids), len(config_models)
            )
            return outcome
        except Exception as e:
            verbose_proxy_logger.exception("Failed to clear cache and reload models. Due to error - %s", e)
            return ReconcileOutcome(still_desired=None, live_after=None)
