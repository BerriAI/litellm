"""
Endpoints for /project operations

/project/new
/project/update
/project/delete
/project/info
/project/list
"""

#### PROJECT MANAGEMENT ####

import asyncio
import json
from collections.abc import Mapping, Sequence
from itertools import chain
from typing import TYPE_CHECKING, Final, Protocol, cast

from fastapi import APIRouter, Depends, HTTPException, Request
from litellm_enterprise.proxy.management_endpoints.project_model_quota import (
    describe_missing_quota,
    missing_project_model_quota,
)
from pydantic import TypeAdapter, ValidationError
from typing_extensions import LiteralString

from litellm._logging import verbose_proxy_logger
from litellm._uuid import uuid
from litellm.litellm_core_utils.core_helpers import attribute_or_none
from litellm.proxy._types import *
from litellm.proxy.auth.auth_checks import (
    delete_cached_project_object,
    is_concrete_model_name,
    model_matches_any_wildcard_pattern_in_list,
)
from litellm.proxy.auth.auth_utils import BatchLimitRequest, enforce_batch_limits_are_admin_only
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.timezone_utils import budget_duration_error, get_budget_reset_time, keeps_budget_reset
from litellm.proxy.guardrails.guardrail_helpers import validate_guardrail_names
from litellm.proxy.management.teams.authz import TEAM_OR_ORG_ADMIN, TeamAccess, is_team_admin, is_team_member
from litellm.proxy.management.teams.dependencies import get_team_access
from litellm.proxy.management.users.service import org_admin_org_ids
from litellm.proxy.management_endpoints.common_utils import _set_object_metadata_field, validate_budget_duration
from litellm.proxy.management_endpoints.team_admin_field_permissions import team_admin_may_manage_projects
from litellm.proxy.management_helpers.batch_allocation_guard import reject_batch_allocations_over_proxy_pools
from litellm.proxy.management_helpers.customer_hierarchy import BUDGET_REFERENCE_FIELDS
from litellm.proxy.management_helpers.model_quota_policy import (
    ENFORCE_PROJECT_MODEL_QUOTA_SETTING,
    REQUIRE_BOTH_LIMITS,
    ModelQuotaPolicy,
    RouteOf,
    no_route,
    parse_model_quota_setting,
    router_model_routes,
)
from litellm.proxy.management_helpers.utils import (
    budget_is_named_outside_its_relations,
    management_endpoint_wrapper,
    validate_scalar_budget_attachment,
)
from litellm.proxy.utils import PrismaClient, handle_exception_on_proxy
from litellm.repositories.access_group_repository import AccessGroupRepository
from litellm.repositories.base_repository import record_to_dict
from litellm.repositories.budget_repository import BudgetRepository
from litellm.repositories.object_permission_repository import ObjectPermissionRepository
from litellm.repositories.prisma_protocols import TableActions
from litellm.repositories.project_repository import ProjectRepository, project_model_spend
from litellm.repositories.table_repositories import PrismaTableRepository
from litellm.repositories.team_repository import TeamRepository
from litellm.repositories.user_repository import UserRepository
from litellm.repositories.verification_token_repository import VerificationTokenRepository

if TYPE_CHECKING:
    from prisma import Prisma
    from prisma import models as prisma_models

    from litellm import Router

router = APIRouter()

_OBJECT_PERMISSION_PAYLOAD: Final = TypeAdapter(dict[str, object])


def _team_table(prisma_client: PrismaClient) -> TableActions["prisma_models.LiteLLM_TeamTable"]:
    return TeamRepository(prisma_client).table


def _project_table(prisma_client: PrismaClient) -> TableActions["prisma_models.LiteLLM_ProjectTable"]:
    return ProjectRepository(prisma_client).table


def _writer_project_table(
    prisma_client: PrismaClient,
) -> TableActions["prisma_models.LiteLLM_ProjectTable"]:
    return cast(  # cast-ok: writer_db exposes generated Prisma tables through a dynamic wrapper
        "TableActions[prisma_models.LiteLLM_ProjectTable]",
        prisma_client.writer_db.litellm_projecttable,
    )


def _verification_token_table(
    prisma_client: PrismaClient,
) -> TableActions["prisma_models.LiteLLM_VerificationToken"]:
    return VerificationTokenRepository(prisma_client).table


class _WriterVerificationTokenRepository(PrismaTableRepository["prisma_models.LiteLLM_VerificationToken"]):
    table_name = "litellm_verificationtoken"


def _writer_verification_token_table(
    prisma_client: PrismaClient,
) -> TableActions["prisma_models.LiteLLM_VerificationToken"]:
    return _WriterVerificationTokenRepository(prisma_client, use_writer=True).table


def _budget_table(prisma_client: PrismaClient) -> TableActions["prisma_models.LiteLLM_BudgetTable"]:
    return BudgetRepository(prisma_client).table


def _object_permission_table(
    prisma_client: PrismaClient,
) -> TableActions["prisma_models.LiteLLM_ObjectPermissionTable"]:
    return ObjectPermissionRepository(prisma_client).table


def _user_table(prisma_client: PrismaClient) -> TableActions["prisma_models.LiteLLM_UserTable"]:
    return UserRepository(prisma_client).table


def _jsonified(prisma_client: PrismaClient, payload: dict[str, object]) -> dict[str, object]:
    jsonified: dict[str, object] = prisma_client.jsonify_object(payload)
    return jsonified


async def _check_project_batch_limits(
    data: BatchLimitRequest,
    existing_metadata: Mapping[str, object] | None,
    user_api_key_dict: UserAPIKeyAuth,
    project_id: str | None,
    prisma_client: PrismaClient,
) -> None:
    enforce_batch_limits_are_admin_only(
        data=data,
        existing_metadata=existing_metadata,
        user_api_key_dict=user_api_key_dict,
        entity="project",
    )
    await reject_batch_allocations_over_proxy_pools(
        requested_metadata=data.metadata if "metadata" in data.model_fields_set else existing_metadata,
        stored_metadata=existing_metadata,
        owner="project",
        owner_id=project_id,
        db=prisma_client.writer_db,
    )


def _stored_metadata_with(
    request: BatchLimitRequest, stored_metadata: Mapping[str, object]
) -> dict[str, object] | None:
    return None if request.metadata is None else {**stored_metadata, **request.metadata}


async def _check_user_permission_for_project(
    user_api_key_dict: UserAPIKeyAuth,
    team_id: str | None,
    prisma_client: PrismaClient,
    general_settings: Mapping[str, object],
    require_admin: bool = False,
    team_object: LiteLLM_TeamTable | None = None,
) -> bool:
    """
    Check if user has permission to manage a project.

    Returns True if user is proxy admin, or a team admin of ``team_id`` when the
    ``team_admin_editable_team_fields`` setting grants team admins the ``projects`` permission.
    If require_admin=True, only proxy admins are allowed.

    If team_object is provided, it will be used instead of fetching from DB
    (avoids duplicate DB queries when team was already fetched for validation).
    """
    is_proxy_admin: Final = user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN

    if require_admin or is_proxy_admin:
        return is_proxy_admin

    if not team_id or not user_api_key_dict.user_id or not team_admin_may_manage_projects(general_settings):
        return False

    team_row: Final = (
        team_object
        if team_object is not None
        else await _team_table(prisma_client).find_unique(where={"team_id": team_id})
    )
    if team_row is None:
        return False

    team: Final = LiteLLM_TeamTable.model_validate(team_row.model_dump())
    return is_team_admin(user_api_key_dict, team) or user_api_key_dict.user_id in (team.admins or [])


async def _can_view_team_projects(
    user_api_key_dict: UserAPIKeyAuth,
    team_id: str | None,
    prisma_client: PrismaClient,
    team_access: TeamAccess,
) -> bool:
    if user_api_key_has_admin_view(user_api_key_dict):
        return True
    if not team_id or not user_api_key_dict.user_id:
        return False
    team_row: Final = await _team_table(prisma_client).find_unique(where={"team_id": team_id})
    if team_row is None:
        return False
    team: Final = LiteLLM_TeamTable.model_validate(team_row.model_dump())
    return is_team_member(user_api_key_dict, team) or await team_access.allows(
        user_api_key_dict, team, TEAM_OR_ORG_ADMIN
    )


def _visible_projects_where(team_ids: list[str], admin_org_ids: frozenset[str]) -> dict[str, object]:
    # bounded-ok: one caller's team memberships
    member_scope: Final[dict[str, object]] = {"team_id": {"in": team_ids}}
    if not admin_org_ids:
        return member_scope
    org_scope: Final[dict[str, object]] = {
        # bounded-ok: orgs one caller administers
        "litellm_team_table": {"is": {"organization_id": {"in": sorted(admin_org_ids)}}}
    }
    return {"OR": [member_scope, org_scope]}


async def _validate_team_exists(
    team_id: str,
    prisma_client: PrismaClient,
) -> "prisma_models.LiteLLM_TeamTable":
    """Validate that a team exists. Returns the team row."""
    team = await _team_table(prisma_client).find_unique(
        where={"team_id": team_id},
    )

    if team is None:
        raise ProxyException(
            message=f"Team not found, team_id={team_id}",
            type="not_found",
            code=404,
            param="team_id",
        )

    return team


async def _team_access_group_model_names(
    team: LiteLLM_TeamTable, project_models: Sequence[str] | None, prisma_client: PrismaClient
) -> tuple[str, ...]:
    team_models: Final = team.models or ()
    if (
        not team.access_group_ids
        or not team_models
        or SpecialModelNames.all_proxy_models.value in team_models
        or not any(
            model != SpecialModelNames.all_team_models.value
            and model not in team_models
            and not _concrete_model_matches_wildcard(model, team_models)
            for model in (project_models or ())
        )
    ):
        return ()
    groups: Final = await AccessGroupRepository(prisma_client, use_writer=True).find_by_access_group_ids(
        team.access_group_ids
    )
    return tuple(chain.from_iterable(group.access_model_names or () for group in groups.values()))


def _concrete_model_matches_wildcard(model: str, allowed_models: Sequence[str]) -> bool:
    return is_concrete_model_name(model) and model_matches_any_wildcard_pattern_in_list(model, allowed_models)


def _check_team_project_limits(
    team_object: LiteLLM_TeamTable,
    data: NewProjectRequest | UpdateProjectRequest,
    *,
    access_group_models: Sequence[str] = (),
) -> None:
    """
    Check that project limits respect its parent Team's limits.

    Mirrors _check_org_team_limits() from team_endpoints.py.

    Validates:
    - Project models are a subset of Team models
    - Project max_budget <= Team max_budget
    - Project tpm_limit <= Team tpm_limit
    - Project rpm_limit <= Team rpm_limit
    - Budget values are non-negative
    - soft_budget < max_budget
    """
    # --- Budget non-negativity checks ---
    if data.max_budget is not None and data.max_budget < 0:
        raise HTTPException(
            status_code=400,
            detail={"error": f"max_budget cannot be negative. Received: {data.max_budget}"},
        )
    if data.soft_budget is not None and data.soft_budget < 0:
        raise HTTPException(
            status_code=400,
            detail={"error": f"soft_budget cannot be negative. Received: {data.soft_budget}"},
        )

    # --- soft_budget < max_budget ---
    if data.soft_budget is not None and data.max_budget is not None:
        if data.soft_budget >= data.max_budget:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": f"soft_budget ({data.soft_budget}) must be strictly lower than max_budget ({data.max_budget})"
                },
            )

    # --- Validate project models are a subset of team models ---
    project_models = data.models
    team_models: Final = team_object.models or []
    if project_models and len(team_models) > 0:
        # If team has 'all-proxy-models', skip validation as it allows all models
        if SpecialModelNames.all_proxy_models.value not in team_models:
            for m in project_models:
                if (
                    m != SpecialModelNames.all_team_models.value
                    and m not in team_models
                    and m not in access_group_models
                    and not _concrete_model_matches_wildcard(m, team_models)
                    and not _concrete_model_matches_wildcard(m, access_group_models)
                ):
                    raise HTTPException(
                        status_code=400,
                        detail={
                            "error": f"Model '{m}' not in team's allowed models. Team allowed models={team_models}. Team: {team_object.team_id}"
                        },
                    )

    # --- Validate project max_budget <= team max_budget ---
    # Team stores budget fields directly (max_budget, tpm_limit, rpm_limit)
    # unlike Project which uses a separate LiteLLM_BudgetTable relation
    if data.max_budget is not None and team_object.max_budget is not None and data.max_budget > team_object.max_budget:
        raise HTTPException(
            status_code=400,
            detail={
                "error": f"Project max_budget ({data.max_budget}) exceeds team's max_budget ({team_object.max_budget}). Team: {team_object.team_id}"
            },
        )

    # --- Validate project tpm_limit <= team tpm_limit ---
    if data.tpm_limit is not None and team_object.tpm_limit is not None and data.tpm_limit > team_object.tpm_limit:
        raise HTTPException(
            status_code=400,
            detail={
                "error": f"Project tpm_limit ({data.tpm_limit}) exceeds team's tpm_limit ({team_object.tpm_limit}). Team: {team_object.team_id}"
            },
        )

    # --- Validate project rpm_limit <= team rpm_limit ---
    if data.rpm_limit is not None and team_object.rpm_limit is not None and data.rpm_limit > team_object.rpm_limit:
        raise HTTPException(
            status_code=400,
            detail={
                "error": f"Project rpm_limit ({data.rpm_limit}) exceeds team's rpm_limit ({team_object.rpm_limit}). Team: {team_object.team_id}"
            },
        )


def _router_access_group_names(llm_router: "Router | None") -> frozenset[str]:
    return frozenset(llm_router.registry().access_groups()) if llm_router is not None else frozenset()


def _allow_legacy_team_model_quota(team: LiteLLM_TeamTable | None) -> bool:
    return team is not None and (not team.models or SpecialModelNames.all_proxy_models.value in team.models)


def _project_models_expanding_at_request_time(
    models: Sequence[str] | None, access_group_names: frozenset[str], *, allow_team_model_quota: bool
) -> tuple[str, ...]:
    """Entries project auth expands to many concrete models (inheritance sentinels, `*` patterns,
    access groups). The rate limiter looks quotas up by the exact requested model name, so a
    quota keyed on one of these entries is never applied."""
    return tuple(
        model
        for model in (models or ())
        if model == SpecialModelNames.all_proxy_models.value
        or (model == SpecialModelNames.all_team_models.value and not allow_team_model_quota)
        or "*" in model
        or model in access_group_names
    )


def _raise_on_project_models_expanding_at_request_time(
    models: Sequence[str] | None, access_group_names: frozenset[str], *, allow_team_model_quota: bool
) -> None:
    expanding: Final = _project_models_expanding_at_request_time(
        models, access_group_names, allow_team_model_quota=allow_team_model_quota
    )
    if not expanding:
        return
    raise HTTPException(
        status_code=400,
        detail={
            "error": f"models {list(expanding)} expand to multiple models at request time, so a per-model rpm/tpm quota cannot be enforced for them while '{ENFORCE_PROJECT_MODEL_QUOTA_SETTING}' is enabled. List concrete model names instead."
        },
    )


def _project_model_quota_policy(general_settings: Mapping[str, object]) -> ModelQuotaPolicy | None:
    try:
        return parse_model_quota_setting(general_settings.get(ENFORCE_PROJECT_MODEL_QUOTA_SETTING))
    except ValidationError as e:
        raise HTTPException(
            status_code=500,
            detail={"error": f"general_settings.{ENFORCE_PROJECT_MODEL_QUOTA_SETTING} is invalid: {e}"},
        ) from e


def _raise_on_missing_project_model_quota(
    data: NewProjectRequest | UpdateProjectRequest,
    access_group_names: frozenset[str] = frozenset(),
    policy: ModelQuotaPolicy = REQUIRE_BOTH_LIMITS,
    route_of: RouteOf = no_route,
    *,
    allow_team_model_quota: bool = False,
) -> None:
    """Require the positive `rpm`/`tpm` quotas the policy asks of each model on project CREATE.

    `model_rpm_limit`/`model_tpm_limit` are relocated into `metadata` by the request
    model's `set_model_info` validator, so they are read from there.
    """
    _raise_on_project_models_expanding_at_request_time(
        data.models, access_group_names, allow_team_model_quota=allow_team_model_quota
    )
    metadata = data.metadata or {}
    missing: Final = missing_project_model_quota(
        data.models or (), metadata.get("model_rpm_limit"), metadata.get("model_tpm_limit"), policy, route_of
    )
    if not missing:
        return
    raise HTTPException(
        status_code=400,
        detail={
            "error": f"models added to project without a positive rpm/tpm quota: {describe_missing_quota(missing)}. Set a positive value for each listed limit."
        },
    )


def _raise_on_missing_project_model_quota_on_update(
    data: UpdateProjectRequest,
    existing_project: object,
    access_group_names: frozenset[str] = frozenset(),
    policy: ModelQuotaPolicy = REQUIRE_BOTH_LIMITS,
    route_of: RouteOf = no_route,
    *,
    allow_team_model_quota: bool = False,
) -> None:
    """Require the positive `rpm`/`tpm` quotas the policy asks of each model over the RESULTING state on project UPDATE.

    `/project/update` replaces `models` and `metadata` when they are provided, so the
    check runs on what the project WILL look like: a partial update that doesn't touch
    models/quota keeps the existing values, while one that adds a model or clears a
    model's quota must leave every resulting model with the limits it needs.
    """
    resulting_models = data.models if data.models is not None else (getattr(existing_project, "models", None) or [])
    resulting_metadata = (
        data.metadata if data.metadata is not None else (getattr(existing_project, "metadata", None) or {})
    )
    _raise_on_project_models_expanding_at_request_time(
        resulting_models, access_group_names, allow_team_model_quota=allow_team_model_quota
    )
    missing: Final = missing_project_model_quota(
        resulting_models,
        resulting_metadata.get("model_rpm_limit"),
        resulting_metadata.get("model_tpm_limit"),
        policy,
        route_of,
    )
    if not missing:
        return
    raise HTTPException(
        status_code=400,
        detail={
            "error": f"models would be left on the project without a positive rpm/tpm quota: {describe_missing_quota(missing)}. Set a positive value for each listed limit."
        },
    )


_BUDGET_ROW: Final = TypeAdapter(dict[str, object])
_PROJECT_BUDGET_ROWS: Final = TypeAdapter(tuple[Mapping[str, object], ...])
_UNCOPIED_BUDGET_COLUMNS: Final = frozenset(
    {"budget_id", "name", "created_at", "updated_at", "created_by", "updated_by", "budget_reset_count"}
)
_LOCK_PROJECT_BUDGET: Final = 'SELECT budget_id FROM "LiteLLM_ProjectTable" WHERE project_id = $1 FOR UPDATE'


class _ProjectBudgetTx(Protocol):
    async def query_raw(self, query: LiteralString, *args: str) -> object: ...

    @property
    def litellm_budgettable(self) -> TableActions["prisma_models.LiteLLM_BudgetTable"]: ...

    @property
    def litellm_projecttable(self) -> TableActions["prisma_models.LiteLLM_ProjectTable"]: ...


def _project_budget_tx(tx: "Prisma") -> _ProjectBudgetTx:
    return tx  # pyright: ignore[reportReturnType]  # TableActions widens the generated inputs to Mapping, as the repositories do


def _budget_reset_for_duration(budget_duration: object, stored: Mapping[str, object]) -> Mapping[str, object]:
    stored_duration: Final = stored.get("budget_duration")
    stored_reset_at: Final = stored.get("budget_reset_at")
    if (
        not isinstance(budget_duration, str)
        or budget_duration_error(budget_duration) is not None
        or keeps_budget_reset(
            budget_duration,
            stored_duration if isinstance(stored_duration, str) else None,
            stored_reset_at if isinstance(stored_reset_at, datetime) else None,
        )
    ):
        return {}
    return {"budget_reset_at": get_budget_reset_time(budget_duration=budget_duration)}


async def _budget_has_other_references(tx: _ProjectBudgetTx, budget_id: str, project_id: str) -> bool:
    held_only_by_project: Final = await tx.litellm_budgettable.count(
        where={
            "budget_id": budget_id,
            "projects": {"every": {"project_id": project_id}},
            **{field: {"none": {}} for field in BUDGET_REFERENCE_FIELDS if field != "projects"},
        }
    )
    return held_only_by_project == 0 or await budget_is_named_outside_its_relations(tx, budget_id)


async def _copy_budget_for_project(
    prisma_client: PrismaClient,
    tx: _ProjectBudgetTx,
    shared_budget_id: str,
    requested: Mapping[str, object],
    budget_updates: Mapping[str, object],
    actor: str,
) -> str | None:
    """Create the project's own copy of a shared budget row with the edit applied, or None when nothing changes."""
    from prisma import Json

    shared_row: Final = await tx.litellm_budgettable.find_unique(where={"budget_id": shared_budget_id})
    shared: Final = _BUDGET_ROW.validate_python(record_to_dict(shared_row)) if shared_row is not None else {}
    if all(shared.get(field) == requested.get(field) for field in budget_updates):
        return None
    carried: Final = {
        column: value
        for column, value in shared.items()
        if value is not None and column not in _UNCOPIED_BUDGET_COLUMNS and column not in BUDGET_REFERENCE_FIELDS
    }
    copied: Final = await tx.litellm_budgettable.create(
        data={
            **_jsonified(prisma_client, carried),
            **({"budget_limits": Json(carried["budget_limits"])} if "budget_limits" in carried else {}),
            **budget_updates,
            **_budget_reset_for_duration(budget_updates.get("budget_duration"), shared),
            "created_by": actor,
            "updated_by": actor,
        }
    )
    return copied.budget_id


async def _write_project_budget_limits(
    prisma_client: PrismaClient,
    project_id: str,
    reassigned_budget_id: str | None,
    requested: Mapping[str, object],
    budget_updates: Mapping[str, object],
    actor: str,
) -> str | None:
    """Apply budget limits to the project's row, or to its own copy when the row is shared. Returns the copy's id."""
    async with prisma_client.tx() as prisma_tx:
        tx: Final = _project_budget_tx(prisma_tx)
        locked: Final = _PROJECT_BUDGET_ROWS.validate_python(await tx.query_raw(_LOCK_PROJECT_BUDGET, project_id))
        budget_id: Final = reassigned_budget_id or (locked[0].get("budget_id") if locked else None)
        if not isinstance(budget_id, str):
            return None
        if not await _budget_has_other_references(tx, budget_id, project_id):
            stored_row: Final = (
                await tx.litellm_budgettable.find_unique(where={"budget_id": budget_id})
                if "budget_duration" in budget_updates
                else None
            )
            stored: Final = _BUDGET_ROW.validate_python(record_to_dict(stored_row)) if stored_row is not None else {}
            await tx.litellm_budgettable.update(
                where={"budget_id": budget_id},
                data={
                    **budget_updates,
                    **_budget_reset_for_duration(budget_updates.get("budget_duration"), stored),
                    "updated_by": actor,
                },
            )
            return None
        own_budget_id: Final = await _copy_budget_for_project(
            prisma_client, tx, budget_id, requested, budget_updates, actor
        )
        if own_budget_id is not None:
            await tx.litellm_projecttable.update(where={"project_id": project_id}, data={"budget_id": own_budget_id})
        return own_budget_id


async def _create_budget_for_project(
    data: NewProjectRequest,
    user_id: str | None,
    litellm_proxy_admin_name: str,
    prisma_client: PrismaClient,
) -> str:
    """Create a budget for the project and return budget_id."""
    budget_params = LiteLLM_BudgetTable.model_fields.keys()
    _json_data: dict[str, object] = data.model_dump(exclude_none=True)
    _budget_data = {k: v for k, v in _json_data.items() if k in budget_params}
    budget_row = LiteLLM_BudgetTable.model_validate(_budget_data)

    reset: Final = (
        {"budget_reset_at": get_budget_reset_time(budget_duration=budget_row.budget_duration)}
        if budget_row.budget_duration is not None and budget_duration_error(budget_row.budget_duration) is None
        else {}
    )
    new_budget = _jsonified(prisma_client, {**budget_row.model_dump(exclude_none=True), **reset})

    _budget: Final = await _budget_table(prisma_client).create(
        data={
            **new_budget,
            "created_by": user_id or litellm_proxy_admin_name,
            "updated_by": user_id or litellm_proxy_admin_name,
        }
    )

    return _budget.budget_id


async def _set_project_object_permission(
    data: NewProjectRequest,
    prisma_client: PrismaClient | None,
) -> str | None:
    """
    Creates the LiteLLM_ObjectPermissionTable record for the project.
    Returns the object_permission_id if created, otherwise None.
    """
    if prisma_client is None:
        return None

    if data.object_permission is not None:
        created_object_permission: Final = await _object_permission_table(prisma_client).create(
            data=data.object_permission.model_dump(exclude_none=True),
        )
        del data.object_permission
        return created_object_permission.object_permission_id
    return None


def _remove_budget_fields_from_project_data(project_data: dict[str, object]) -> dict[str, object]:
    """
    Remove budget fields from project data.
    Budget fields belong to LiteLLM_BudgetTable, not LiteLLM_ProjectTable.
    Keep budget_id as it's a foreign key.

    Following the pattern from organization_endpoints.py
    """
    budget_fields = LiteLLM_BudgetTable.model_fields.keys()
    for field in list(budget_fields):
        if field != "budget_id":  # Keep the foreign key
            project_data.pop(field, None)
    return project_data


@router.post(
    "/project/new",
    tags=["project management"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=NewProjectResponse,
)
@management_endpoint_wrapper
async def new_project(
    data: NewProjectRequest,
    http_request: Request,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Create a new project. Projects sit between teams and keys in the hierarchy.

    Only admins or team admins can create projects.

    # Parameters

    - project_alias: *Optional[str]* - The name of the project.
    - description: *Optional[str]* - Description of the project's purpose and use case.
    - team_id: *str* - The team id that this project belongs to. Required.
    - models: *List* - The models the project has access to.
    - budget_id: *Optional[str]* - The id for a budget (tpm/rpm/max budget) for the project.
    ### IF NO BUDGET ID - CREATE ONE WITH THESE PARAMS ###
    - max_budget: *Optional[float]* - Max budget for project
    - tpm_limit: *Optional[int]* - Max tpm limit for project
    - rpm_limit: *Optional[int]* - Max rpm limit for project
    - max_parallel_requests: *Optional[int]* - Max parallel requests for project
    - soft_budget: *Optional[float]* - Get a slack alert when this soft budget is reached. Don't block requests.
    - model_max_budget: *Optional[dict]* - Max budget for a specific model. Example: {"gpt-4": 100.0, "gpt-3.5-turbo": 50.0}
    - model_rpm_limit: *Optional[dict]* - RPM limits per model. Example: {"gpt-4": 1000, "gpt-3.5-turbo": 5000}
    - model_tpm_limit: *Optional[dict]* - TPM limits per model. Example: {"gpt-4": 50000, "gpt-3.5-turbo": 100000}
    - budget_duration: *Optional[str]* - Frequency of reseting project budget
    - metadata: *Optional[dict]* - Metadata for project, store information for project. Example metadata - {"use_case_id": "SNOW-12345", "responsible_ai_id": "RAI-67890"}
    - tags: *Optional[list]* - Tags for the project. Example: ["production", "api"]
    - blocked: *bool* - Flag indicating if the project is blocked or not - will stop all calls from keys with this project_id.
    - object_permission: Optional[LiteLLM_ObjectPermissionBase] - project-specific object permission. Example - {"vector_stores": ["vector_store_1", "vector_store_2"]}. IF null or {} then no object permission.

    Example 1: Create new project **without** a budget_id, with model-specific limits

    ```bash
    curl --location 'http://0.0.0.0:4000/project/new' \\
    --header "Authorization: Bearer $LITELLM_MASTER_KEY" \\
    --header 'Content-Type: application/json' \\
    --data '{
        "project_alias": "flight-search-assistant",
        "description": "AI-powered flight search and booking assistant",
        "team_id": "team-123",
        "models": ["gpt-4", "gpt-3.5-turbo"],
        "max_budget": 100,
        "model_rpm_limit": {
            "gpt-4": 1000,
            "gpt-3.5-turbo": 5000
        },
        "model_tpm_limit": {
            "gpt-4": 50000,
            "gpt-3.5-turbo": 100000
        },
        "metadata": {
            "use_case_id": "SNOW-12345",
            "responsible_ai_id": "RAI-67890"
        }
    }'
    ```

    Example 2: Create new project **with** a budget_id

    ```bash
    curl --location 'http://0.0.0.0:4000/project/new' \\
    --header "Authorization: Bearer $LITELLM_MASTER_KEY" \\
    --header 'Content-Type: application/json' \\
    --data '{
        "project_alias": "hotel-recommendations",
        "description": "Personalized hotel recommendation engine",
        "team_id": "team-123",
        "models": ["claude-3-sonnet"],
        "budget_id": "428eeaa8-f3ac-4e85-a8fb-7dc8d7aa8689",
        "metadata": {
            "use_case_id": "SNOW-54321"
        }
    }'
    ```
    """
    from litellm.proxy.proxy_server import (
        general_settings,
        general_settings_view,
        litellm_proxy_admin_name,
        llm_router,
        premium_user,
        prisma_client,
    )

    try:
        if getattr(data, "tags", None) is not None and not premium_user:
            raise HTTPException(
                status_code=403,
                detail={
                    "error": "Only premium users can add tags to projects. " + CommonProxyErrors.not_premium_user.value
                },
            )

        if not premium_user:
            raise HTTPException(
                status_code=403,
                detail={
                    "error": "Project management is an enterprise feature. " + CommonProxyErrors.not_premium_user.value
                },
            )

        validate_budget_duration(data.budget_duration)

        # ADD METADATA FIELDS
        for field in LiteLLM_ManagementEndpoint_MetadataFields_Premium:
            if getattr(data, field, None) is not None:
                _set_object_metadata_field(
                    object_data=data,
                    field_name=field,
                    value=attribute_or_none(data, field),
                )
                delattr(data, field)

        if prisma_client is None:
            raise HTTPException(
                status_code=500,
                detail={"error": CommonProxyErrors.db_not_connected_error.value},
            )

        # Validate team exists and get team object with budget
        team_object: Final = LiteLLM_TeamTable.model_validate(
            (await _validate_team_exists(team_id=data.team_id, prisma_client=prisma_client)).model_dump()
        )

        # Check if user has permission to create projects for this team
        # only team admins can create projects for their team
        has_permission = await _check_user_permission_for_project(
            user_api_key_dict=user_api_key_dict,
            team_id=data.team_id,
            prisma_client=prisma_client,
            general_settings=general_settings,
            team_object=team_object,
        )

        if not has_permission:
            raise HTTPException(
                status_code=403,
                detail={
                    "error": f"Only admins or team admins can create projects. Your role is {user_api_key_dict.user_role}"
                },
            )
        _check_team_project_limits(
            team_object=team_object,
            data=data,
            access_group_models=await _team_access_group_model_names(team_object, data.models, prisma_client),
        )
        await _check_project_batch_limits(
            data=data,
            existing_metadata=None,
            user_api_key_dict=user_api_key_dict,
            project_id=data.project_id,
            prisma_client=prisma_client,
        )
        await validate_guardrail_names(
            None,
            data.metadata,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # request models declare `metadata` as bare dict
            None,
            prisma_client,
            license_first=False,
        )

        quota_policy: Final = _project_model_quota_policy(general_settings_view())
        if quota_policy is not None:
            _raise_on_missing_project_model_quota(
                data,
                _router_access_group_names(llm_router),
                quota_policy,
                router_model_routes(llm_router, data.team_id),
                allow_team_model_quota=_allow_legacy_team_model_quota(team_object),
            )

        # Generate project_id if not provided
        if data.project_id is None:
            data.project_id = str(uuid.uuid4())
        else:
            # Check if project_id already exists
            existing_project = await _project_table(prisma_client).find_unique(where={"project_id": data.project_id})
            if existing_project is not None:
                raise ProxyException(
                    message=f"Project id = {data.project_id} already exists. Please use a different project id.",
                    type="bad_request",
                    code=400,
                    param="project_id",
                )

        # Create budget if not provided
        await validate_scalar_budget_attachment(prisma_client, data.budget_id)
        if data.budget_id is None:
            data.budget_id = await _create_budget_for_project(
                data=data,
                user_id=user_api_key_dict.user_id,
                litellm_proxy_admin_name=litellm_proxy_admin_name,
                prisma_client=prisma_client,
            )

        ## Handle Object Permission - MCP, Vector Stores etc.
        object_permission_id = await _set_project_object_permission(
            data=data,
            prisma_client=prisma_client,
        )

        # Create project row (following organization_endpoints.py pattern)
        project_row_payload: dict[str, object] = data.model_dump(exclude_none=True)
        project_row = LiteLLM_ProjectTable.model_validate(
            {
                **project_row_payload,
                "object_permission_id": object_permission_id,
                "created_by": user_api_key_dict.user_id or litellm_proxy_admin_name,
                "updated_by": user_api_key_dict.user_id or litellm_proxy_admin_name,
            }
        )

        for field in LiteLLM_ManagementEndpoint_MetadataFields:
            if getattr(data, field, None) is not None:
                _set_object_metadata_field(
                    object_data=project_row,
                    field_name=field,
                    value=attribute_or_none(data, field),
                )

        new_project_row = _jsonified(prisma_client, project_row.model_dump(exclude_none=True))

        # Remove budget fields (following organization_endpoints.py pattern)
        new_project_row = _remove_budget_fields_from_project_data(new_project_row)

        verbose_proxy_logger.info(f"new_project_row: {json.dumps(new_project_row, indent=2)}")
        response: Final = await _project_table(prisma_client).create(
            data={**new_project_row},
            include={"litellm_budget_table": True},
        )

        return response
    except Exception as e:
        verbose_proxy_logger.exception(
            "litellm.proxy.management_endpoints.project_endpoints.new_project(): Exception occured - {}".format(str(e))
        )
        raise handle_exception_on_proxy(e)


@router.post(
    "/project/update",
    tags=["project management"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=LiteLLM_ProjectTable,
)
@management_endpoint_wrapper
async def update_project(
    data: UpdateProjectRequest,
    http_request: Request,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Update a project

    Parameters:
    - project_id: *str* - The project id to update. Required.
    - project_alias: *Optional[str]* - Updated name for the project
    - description: *Optional[str]* - Updated description for the project
    - team_id: *Optional[str]* - Updated team_id for the project
    - metadata: *Optional[dict]* - Updated metadata for project
    - models: *Optional[list]* - Updated list of models for the project
    - blocked: *Optional[bool]* - Updated blocked status
    - max_budget: *Optional[float]* - Updated max budget
    - tpm_limit: *Optional[int]* - Updated tpm limit
    - rpm_limit: *Optional[int]* - Updated rpm limit
    - model_rpm_limit: *Optional[dict]* - Updated RPM limits per model
    - model_tpm_limit: *Optional[dict]* - Updated TPM limits per model
    - budget_duration: *Optional[str]* - Updated budget duration
    - tags: *Optional[list]* - Updated list of tags for the project
    - object_permission: Optional[LiteLLM_ObjectPermissionBase] - Updated object permission

    Example:
    ```bash
    curl --location 'http://0.0.0.0:4000/project/update' \\
    --header "Authorization: Bearer $LITELLM_MASTER_KEY" \\
    --header 'Content-Type: application/json' \\
    --data '{
        "project_id": "project-123",
        "description": "Updated flight search system with enhanced capabilities",
        "max_budget": 200,
        "model_rpm_limit": {
            "gpt-4": 2000,
            "gpt-3.5-turbo": 10000
        },
        "metadata": {
            "use_case_id": "SNOW-12345",
            "status": "active"
        }
    }'
    ```
    """
    from litellm.proxy.proxy_server import (
        general_settings,
        general_settings_view,
        litellm_proxy_admin_name,
        llm_router,
        premium_user,
        prisma_client,
        user_api_key_cache,
    )

    try:
        if getattr(data, "tags", None) is not None and not premium_user:
            raise HTTPException(
                status_code=403,
                detail={
                    "error": "Only premium users can add tags to projects. " + CommonProxyErrors.not_premium_user.value
                },
            )

        if not premium_user:
            raise HTTPException(
                status_code=403,
                detail={
                    "error": "Project management is an enterprise feature. " + CommonProxyErrors.not_premium_user.value
                },
            )

        validate_budget_duration(data.budget_duration)

        # ADD METADATA FIELDS
        for field in LiteLLM_ManagementEndpoint_MetadataFields_Premium:
            if getattr(data, field, None) is not None:
                _set_object_metadata_field(
                    object_data=data,
                    field_name=field,
                    value=attribute_or_none(data, field),
                )
                delattr(data, field)

        if prisma_client is None:
            raise HTTPException(
                status_code=500,
                detail={"error": CommonProxyErrors.db_not_connected_error.value},
            )

        if data.project_id is None:
            raise HTTPException(
                status_code=400,
                detail={"error": "project_id is required"},
            )

        # Fetch existing project
        existing_project: prisma_models.LiteLLM_ProjectTable | None = await _project_table(prisma_client).find_unique(
            where={"project_id": data.project_id}
        )

        if existing_project is None:
            raise ProxyException(
                message=f"Project not found, project_id={data.project_id}",
                type="not_found",
                code=404,
                param="project_id",
            )

        # Permission to *edit* the project must be evaluated against the
        # project's CURRENT team. Sourcing the team from `data.team_id`
        # would let an admin of any team pass the check by supplying their
        # own team_id, hijacking the project (VERIA-55).
        target_team_id = data.team_id or existing_project.team_id
        target_team_obj = None
        if target_team_id is not None:
            target_team_obj = await _validate_team_exists(team_id=target_team_id, prisma_client=prisma_client)

        has_permission = await _check_user_permission_for_project(
            user_api_key_dict=user_api_key_dict,
            team_id=existing_project.team_id,
            prisma_client=prisma_client,
            general_settings=general_settings,
        )

        if not has_permission:
            raise HTTPException(
                status_code=403,
                detail={"error": "Only admins or team admins can update projects"},
            )

        # Reassigning to a different team also requires admin rights on the
        # destination team — otherwise a team admin could shed projects into
        # an unsuspecting team's namespace.
        if data.team_id is not None and data.team_id != existing_project.team_id:
            can_assign_to_target = await _check_user_permission_for_project(
                user_api_key_dict=user_api_key_dict,
                team_id=data.team_id,
                prisma_client=prisma_client,
                general_settings=general_settings,
                team_object=(
                    LiteLLM_TeamTable.model_validate(target_team_obj.model_dump()) if target_team_obj else None
                ),
            )
            if not can_assign_to_target:
                raise HTTPException(
                    status_code=403,
                    detail={"error": "Cannot reassign project to a team you are not an admin of"},
                )
        stored_metadata: Final[dict[str, object]] = (
            existing_project.metadata if isinstance(existing_project.metadata, dict) else {}
        )
        merged_metadata: Final = None if data.sent_metadata else _stored_metadata_with(data, stored_metadata)
        merged_request: Final = (
            data if merged_metadata is None else data.model_copy(update={"metadata": merged_metadata})
        )
        await _check_project_batch_limits(
            data=merged_request,
            existing_metadata=stored_metadata,
            user_api_key_dict=user_api_key_dict,
            project_id=data.project_id,
            prisma_client=prisma_client,
        )
        await validate_guardrail_names(
            None,
            data.metadata,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # request models declare `metadata` as bare dict
            existing_project.metadata if isinstance(existing_project.metadata, dict) else None,
            prisma_client,
            license_first=False,
        )

        # Validate project limits against team limits
        target_team: Final = (
            LiteLLM_TeamTable.model_validate(target_team_obj.model_dump()) if target_team_obj is not None else None
        )
        if target_team is not None:
            _check_team_project_limits(
                team_object=target_team,
                data=data,
                access_group_models=await _team_access_group_model_names(target_team, data.models, prisma_client),
            )

        quota_policy: Final = _project_model_quota_policy(general_settings_view())
        if quota_policy is not None:
            _raise_on_missing_project_model_quota_on_update(
                merged_request,
                existing_project,
                _router_access_group_names(llm_router),
                quota_policy,
                router_model_routes(llm_router, target_team_id),
                allow_team_model_quota=_allow_legacy_team_model_quota(target_team),
            )

        # Prepare update data
        reassigned_budget_id: Final = data.budget_id if data.budget_id != existing_project.budget_id else None
        if reassigned_budget_id is not None:
            if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
                raise HTTPException(
                    status_code=403,
                    detail={"error": "Only proxy admins can assign a different budget_id to a project"},
                )
            if await validate_scalar_budget_attachment(prisma_client, reassigned_budget_id) is None:
                raise ProxyException(
                    message=f"Budget not found, budget_id={reassigned_budget_id}",
                    type="bad_request",
                    code=400,
                    param="budget_id",
                )
        target_budget_id: Final = reassigned_budget_id or existing_project.budget_id
        update_data = _jsonified(prisma_client, merged_request.model_dump(exclude_none=True, exclude={"project_id"}))
        update_data["updated_by"] = user_api_key_dict.user_id or litellm_proxy_admin_name

        # Handle budget updates
        budget_fields = LiteLLM_BudgetTable.model_fields.keys()
        budget_updates = {
            **{k: v for k, v in update_data.items() if k in budget_fields and k != "budget_id"},
            **({"max_budget": None} if "max_budget" in data.model_fields_set and data.max_budget is None else {}),
        }

        object_permission_data: Final = update_data.pop("object_permission", None)
        object_permission_payload: Final = (
            _OBJECT_PERMISSION_PAYLOAD.validate_python(object_permission_data) if object_permission_data else None
        )

        if data.team_id is not None:
            current_project_record: Final = await _writer_project_table(prisma_client).find_unique(
                where={"project_id": data.project_id}
            )
            current_project: Final = (
                LiteLLM_ProjectTable.model_validate(record_to_dict(current_project_record))
                if current_project_record is not None
                else None
            )
            if current_project is not None and data.team_id != current_project.team_id:
                mismatched_key_count: Final = await _writer_verification_token_table(prisma_client).count(
                    where={
                        "project_id": data.project_id,
                        "OR": [{"team_id": {"not": data.team_id}}, {"team_id": None}],
                    }
                )
                if mismatched_key_count > 0:
                    raise ProxyException(
                        message=(
                            f"Project {data.project_id} has {mismatched_key_count} key(s) that do not belong to "
                            f"team {data.team_id}. Detach or delete them before moving the project."
                        ),
                        type="bad_request",
                        code=400,
                        param="team_id",
                    )

        if budget_updates and target_budget_id:
            own_budget_id: Final = await _write_project_budget_limits(
                prisma_client,
                data.project_id,
                reassigned_budget_id,
                data.model_dump(exclude_none=True),
                budget_updates,
                user_api_key_dict.user_id or litellm_proxy_admin_name,
            )
            if own_budget_id is not None:
                update_data["budget_id"] = own_budget_id
            # Remove budget fields from project update
            for field in budget_updates.keys():
                update_data.pop(field, None)

        if object_permission_payload is not None:
            if existing_project.object_permission_id:
                await _object_permission_table(prisma_client).update(
                    where={"object_permission_id": existing_project.object_permission_id},
                    data=object_permission_payload,
                )
            else:
                created_permission: Final = await _object_permission_table(prisma_client).create(
                    data=object_permission_payload,
                )
                update_data["object_permission_id"] = created_permission.object_permission_id

        # Handle metadata fields
        for field in LiteLLM_ManagementEndpoint_MetadataFields:
            if field in update_data:
                existing_metadata = update_data.get("metadata")
                metadata_dict: dict[str, object] = existing_metadata if isinstance(existing_metadata, dict) else {}
                metadata_dict[field] = update_data.pop(field)
                update_data["metadata"] = metadata_dict

        # Remove budget fields (following organization_endpoints.py pattern)
        update_data = _remove_budget_fields_from_project_data(update_data)

        # Update project
        updated_project: Final = await _project_table(prisma_client).update(
            where={"project_id": data.project_id},
            data=update_data,
            include={"litellm_budget_table": True, "object_permission": True},
        )

        await delete_cached_project_object(
            project_id=data.project_id,
            user_api_key_cache=user_api_key_cache,
        )
        if object_permission_payload is not None:
            from litellm.proxy.management_helpers.object_permission_utils import (
                invalidate_cached_object_permissions,
            )

            await invalidate_cached_object_permissions(
                (
                    existing_project.object_permission_id,
                    updated_project.object_permission_id if updated_project is not None else None,
                ),
                user_api_key_cache,
            )

        return updated_project
    except Exception as e:
        verbose_proxy_logger.exception(
            "litellm.proxy.management_endpoints.project_endpoints.update_project(): Exception occured - {}".format(
                str(e)
            )
        )
        raise handle_exception_on_proxy(e)


@router.delete(
    "/project/delete",
    tags=["project management"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=list[LiteLLM_ProjectTable],
)
@management_endpoint_wrapper
async def delete_project(
    data: DeleteProjectRequest,
    http_request: Request,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Delete projects

    Parameters:
    - project_ids: *List[str]* - List of project ids to delete

    Example:
    ```bash
    curl --location --request DELETE 'http://0.0.0.0:4000/project/delete' \\
    --header "Authorization: Bearer $LITELLM_MASTER_KEY" \\
    --header 'Content-Type: application/json' \\
    --data '{
        "project_ids": ["project-123", "project-456"]
    }'
    ```
    """
    from litellm.proxy.proxy_server import general_settings, premium_user, prisma_client, user_api_key_cache

    try:
        if not premium_user:
            raise HTTPException(
                status_code=403,
                detail={
                    "error": "Project management is an enterprise feature. " + CommonProxyErrors.not_premium_user.value
                },
            )

        if prisma_client is None:
            raise HTTPException(
                status_code=500,
                detail={"error": CommonProxyErrors.db_not_connected_error.value},
            )

        # Check if user is admin (only admins can delete projects)
        has_permission = await _check_user_permission_for_project(
            user_api_key_dict=user_api_key_dict,
            team_id=None,
            prisma_client=prisma_client,
            general_settings=general_settings,
            require_admin=True,
        )

        if not has_permission:
            raise HTTPException(
                status_code=403,
                detail={"error": "Only admins can delete projects"},
            )

        deleted_projects: list[prisma_models.LiteLLM_ProjectTable | None] = []

        for project_id in data.project_ids:
            # Check if project exists
            existing_project = await _project_table(prisma_client).find_unique(where={"project_id": project_id})

            if existing_project is None:
                raise ProxyException(
                    message=f"Project not found, project_id={project_id}",
                    type="not_found",
                    code=404,
                    param="project_ids",
                )

            # Check if there are any keys associated with this project
            associated_keys: Sequence[prisma_models.LiteLLM_VerificationToken] = await _verification_token_table(
                prisma_client
            ).find_many(where={"project_id": project_id})

            if len(associated_keys) > 0:
                raise ProxyException(
                    message=f"Cannot delete project {project_id}. {len(associated_keys)} key(s) are associated with it. Please delete or reassign the keys first.",
                    type="bad_request",
                    code=400,
                    param="project_ids",
                )

            # Delete the project
            deleted_project: prisma_models.LiteLLM_ProjectTable | None = await _project_table(prisma_client).delete(
                where={"project_id": project_id}
            )

            await delete_cached_project_object(
                project_id=project_id,
                user_api_key_cache=user_api_key_cache,
            )

            deleted_projects.append(deleted_project)

        return deleted_projects
    except Exception as e:
        verbose_proxy_logger.exception(
            "litellm.proxy.management_endpoints.project_endpoints.delete_project(): Exception occured - {}".format(
                str(e)
            )
        )
        raise handle_exception_on_proxy(e)


_MODEL_SPEND_TIMEOUT_SECONDS: Final = 5.0


async def _model_spend_update(prisma_client: "PrismaClient", project_id: str) -> Mapping[str, Mapping[str, float]]:
    try:
        return {
            "model_spend": await asyncio.wait_for(
                project_model_spend(prisma_client.db, project_id), timeout=_MODEL_SPEND_TIMEOUT_SECONDS
            )
        }
    except Exception as e:
        verbose_proxy_logger.warning(
            "project_info(): per-model spend unavailable for project_id=%s, returning the project without it: %r",
            project_id,
            e,
        )
        return {}


@router.get(
    "/project/info",
    tags=["project management"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=LiteLLM_ProjectTable,
)
async def project_info(
    project_id: str,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    team_access: TeamAccess = Depends(get_team_access),
):
    """
    Get information about a specific project

    Parameters:
    - project_id: *str* - The project id to fetch info for

    Example:
    ```bash
    curl --location 'http://0.0.0.0:4000/project/info?project_id=project-123' \\
    --header "Authorization: Bearer $LITELLM_MASTER_KEY"
    ```
    """
    from litellm.proxy.proxy_server import prisma_client

    try:
        if prisma_client is None:
            raise HTTPException(
                status_code=500,
                detail={"error": CommonProxyErrors.db_not_connected_error.value},
            )

        # Fetch project
        project: prisma_models.LiteLLM_ProjectTable | None = await _project_table(prisma_client).find_unique(
            where={"project_id": project_id},
            include={"litellm_budget_table": True, "object_permission": True},
        )

        if project is None:
            raise ProxyException(
                message=f"Project not found, project_id={project_id}",
                type="not_found",
                code=404,
                param="project_id",
            )

        if not await _can_view_team_projects(user_api_key_dict, project.team_id, prisma_client, team_access):
            raise HTTPException(
                status_code=403,
                detail={"error": "You don't have access to this project"},
            )

        return LiteLLM_ProjectTable.model_validate(project, from_attributes=True).model_copy(
            update=await _model_spend_update(prisma_client, project_id)
        )
    except Exception as e:
        verbose_proxy_logger.exception(
            "litellm.proxy.management_endpoints.project_endpoints.project_info(): Exception occured - {}".format(str(e))
        )
        raise handle_exception_on_proxy(e)


@router.get(
    "/project/list",
    tags=["project management"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=list[LiteLLM_ProjectTable],
)
async def list_projects(
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    List all projects that the user has access to

    Example:
    ```bash
    curl --location 'http://0.0.0.0:4000/project/list' \\
    --header "Authorization: Bearer $LITELLM_MASTER_KEY"
    ```
    """
    from litellm.proxy.proxy_server import prisma_client

    try:
        if prisma_client is None:
            raise HTTPException(
                status_code=500,
                detail={"error": CommonProxyErrors.db_not_connected_error.value},
            )

        # If proxy admin, get all projects
        if user_api_key_has_admin_view(user_api_key_dict):
            projects: Sequence[prisma_models.LiteLLM_ProjectTable] = await _project_table(prisma_client).find_many(
                include={"litellm_budget_table": True, "object_permission": True}
            )
        else:
            user_record: Final = await _user_table(prisma_client).find_unique(
                where={"user_id": user_api_key_dict.user_id},
                include={"organization_memberships": True},
            )
            user: Final = None if user_record is None else LiteLLM_UserTable.model_validate(user_record.model_dump())
            projects = await _project_table(prisma_client).find_many(
                where=_visible_projects_where(user.teams if user is not None else [], org_admin_org_ids(user)),
                include={"litellm_budget_table": True, "object_permission": True},
            )

        return projects
    except Exception as e:
        verbose_proxy_logger.exception(
            "litellm.proxy.management_endpoints.project_endpoints.list_projects(): Exception occured - {}".format(
                str(e)
            )
        )
        raise handle_exception_on_proxy(e)
