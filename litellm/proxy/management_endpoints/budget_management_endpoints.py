"""
BUDGET MANAGEMENT

All /budget management endpoints

/budget/new
/budget/info
/budget/update
/budget/delete
/budget/settings
/budget/list
"""

#### BUDGET TABLE MANAGEMENT ####
import math
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import (
    TYPE_CHECKING,
    Annotated,
    Final,
    Protocol,
    cast,  # noqa: TID251  # generated Prisma transactions need a structural protocol boundary
)

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, TypeAdapter, ValidationError

from litellm._internal_context import service_target
from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import attribute_or_none, require_attributes
from litellm.models.budget import (
    BudgetLimit,
    active_rollover_credit,
    carry_budget_limit_resets,
    initialize_budget_limits,
)
from litellm.proxy._types import *
from litellm.proxy.auth.customer_hierarchy_auth import (
    forget_customer_hierarchies,
    forget_customer_organization_aliases,
)
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.ai_tool_identity import ai_tool_budget_tags, ai_tool_id
from litellm.proxy.common_utils.cache_invalidation_pubsub import evict_and_broadcast
from litellm.proxy.common_utils.timezone_utils import (
    get_budget_reset_settings,
    get_budget_reset_time,
    keeps_budget_reset,
)
from litellm.proxy.management_endpoints.common_utils import (  # noqa: F401  # legacy module exports
    ROLLOVER_BUDGET_FIELDS,
    _user_has_admin_view,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    user_api_key_has_admin_view,
    validate_budget_duration,
    validate_rollover_budget_patch,
)
from litellm.proxy.management_helpers.customer_hierarchy import (
    BudgetGroupScope,
    Failure,
    PrismaRecord,
    budget_group_ids,
    budget_limit_json,
    budget_row_values,
    delete_unattached_customer_budget,
)
from litellm.proxy.management_helpers.utils import validate_budget_windows_update, validate_scalar_budget_attachment
from litellm.proxy.utils import PrismaClient, jsonify_object
from litellm.redis.stores.auth_cache import AuthObject
from litellm.repositories.budget_limits_repository import BudgetLimitsTransaction, lock_budget_limits
from litellm.repositories.budget_repository import BudgetRepository
from litellm.repositories.chunked_in import IN_LIST_CHUNK_SIZE, find_many_in
from litellm.repositories.prisma_protocols import TableActions, TransactionDatabase
from litellm.repositories.table_repositories import (
    CustomerMemberRepository,
    CustomerOrganizationRepository,
    CustomerTeamRepository,
)

if TYPE_CHECKING:
    from prisma import models as prisma_models

router: Final = APIRouter()
_WRITE_VALUES: Final = TypeAdapter(Mapping[str, object])
_UNLINK_TEAM_MEMBER_BUDGET: Final = """UPDATE "LiteLLM_TeamTable" SET metadata = metadata - 'team_member_budget_id'
WHERE metadata->>'team_member_budget_id' = $1 RETURNING team_id, team_alias"""


class _UnlinkedTeam(BaseModel, frozen=True):
    team_id: str
    team_alias: str | None


_UNLINKED_TEAM_ROWS: Final = TypeAdapter(tuple[_UnlinkedTeam, ...])
_MODEL_LIMIT_COLUMNS: Final = frozenset({"model_tpm_limit", "model_rpm_limit"})


def _with_json_nulls(data: Mapping[str, object]) -> Mapping[str, object]:
    from prisma import Json

    def cleared(key: str) -> object:
        # a JSON null on the budget's model_max_budget shadows the key's own value in the key view's COALESCE
        return "{}" if key == "model_max_budget" else Json(None) if key in _MODEL_LIMIT_COLUMNS else None

    return {key: cleared(key) if value is None else value for key, value in data.items()}


class _BudgetUpdateTx(BudgetLimitsTransaction, Protocol):
    @property
    def litellm_budgettable(self) -> TableActions["prisma_models.LiteLLM_BudgetTable"]: ...


class _BudgetAssignTx(Protocol):
    @property
    def litellm_endusertable(self) -> TableActions["prisma_models.LiteLLM_EndUserTable"]: ...

    @property
    def litellm_tagtable(self) -> TableActions["prisma_models.LiteLLM_TagTable"]: ...


class BudgetUserAgentAssignment(BaseModel, frozen=True):
    user_agent: str
    team_id: str
    user_id: str | None = None


class BudgetAssignRequest(BaseModel, frozen=True):
    budget_id: str
    end_user_ids: tuple[str, ...] = ()
    user_agent_assignments: tuple[BudgetUserAgentAssignment, ...] = ()


class AssignedUserAgentBudget(BaseModel, frozen=True):
    user_agent: str
    tool_id: str
    team_id: str
    user_id: str | None = None
    tag_name: str


class BudgetAssignResponse(BaseModel, frozen=True):
    budget_id: str
    assigned_end_user_ids: tuple[str, ...]
    assigned_user_agents: tuple[AssignedUserAgentBudget, ...]


def _stored_budget_limit(window: Mapping[str, object]) -> BudgetLimit | None:
    try:
        return BudgetLimit.model_validate(window)
    except ValidationError:
        return None


def _validate_member_rollover(budget: TeamMemberBudgetWrite) -> None:
    if (
        budget.rollover_max_budget is not None
        and active_rollover_credit(budget.max_budget, budget.rollover_max_budget, budget.budget_duration, None) is None
    ):
        raise HTTPException(
            status_code=400,
            detail="Member rollover requires a reset period and a positive member budget below the rollover cap.",
        )


async def _write_budget_update(
    prisma_client: PrismaClient,
    budget_id: str,
    data: Mapping[str, object],
    limits: tuple[BudgetLimit, ...] | None,
) -> "prisma_models.LiteLLM_BudgetTable | None":
    changes_rollover: Final = bool(data.keys() & ROLLOVER_BUDGET_FIELDS)
    if not changes_rollover and "budget_limits" not in data:
        return await BudgetRepository(prisma_client).table.update(where={"budget_id": budget_id}, data=data)
    if data.keys() & ROLLOVER_BUDGET_FIELDS == {"max_budget"} and "budget_limits" not in data:
        uncapped: Final = await BudgetRepository(prisma_client).table.update(
            where={"budget_id": budget_id, "rollover_max_budget": None}, data=data
        )
        if uncapped is not None:
            return uncapped
    async with prisma_client.tx() as tx_ctx:
        tx: Final = cast("_BudgetUpdateTx", tx_ctx)  # cast-ok: transaction exposes the same table actions
        if "rollover_max_budget" in data and data["rollover_max_budget"] is None:
            # Match the reset cascade's membership-first lock order.
            await tx.query_raw(
                'SELECT 1 AS locked FROM "LiteLLM_TeamMembership" WHERE budget_id = $1::text '
                'ORDER BY team_id COLLATE "C", user_id COLLATE "C" FOR UPDATE',
                budget_id,
            )
            await tx.execute_raw(
                'UPDATE "LiteLLM_TeamMembership" SET rollover_credit = NULL'
                " WHERE budget_id = $1 AND rollover_credit IS NOT NULL",
                budget_id,
            )
        current: Final = await lock_budget_limits(tx, "LiteLLM_BudgetTable", budget_id)
        duration: Final = data.get("budget_duration")
        stored: Final = (
            await tx.litellm_budgettable.find_unique(where={"budget_id": budget_id}) if changes_rollover else None
        )
        if stored is not None and changes_rollover:
            validate_rollover_budget_patch(
                data,
                {
                    "max_budget": stored.max_budget,
                    "rollover_max_budget": stored.rollover_max_budget,
                    "budget_duration": stored.budget_duration,
                },
            )
        reset_data: Final = (
            {"budget_reset_at": get_budget_reset_time(budget_duration=duration)}
            if isinstance(duration, str)
            and "budget_reset_at" not in data
            and not keeps_budget_reset(
                duration,
                stored.budget_duration if stored is not None else None,
                stored.budget_reset_at if stored is not None else None,
            )
            else {"budget_reset_at": None}
            if "budget_duration" in data and duration is None and "budget_reset_at" not in data
            else {}
        )
        previous: Final = tuple(
            limit for window in current or () if (limit := _stored_budget_limit(window)) is not None
        )
        window_data: Final[Mapping[str, object]] = (
            budget_row_values(
                {
                    "budget_limits": initialize_budget_limits(
                        carry_budget_limit_resets(limits, previous),
                        get_budget_reset_settings(),
                        datetime.now(timezone.utc),
                    )
                    if limits is not None
                    else None
                }
            )
            if "budget_limits" in data
            else {}
        )
        if limits:
            await validate_budget_windows_update(tx, budget_id)
        return await tx.litellm_budgettable.update(
            where={"budget_id": budget_id}, data={**data, **window_data, **reset_data}
        )


class _FieldWithDefault(Protocol):
    @property
    def default(self) -> object: ...


def _field_default(field: _FieldWithDefault) -> object:
    return field.default


async def new_budget(
    budget_obj: BudgetNewRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    *,
    transaction: TransactionDatabase | None = None,
) -> "prisma_models.LiteLLM_BudgetTable":
    """
    Create a new budget object. Can apply this to teams, orgs, end-users, keys.

    Parameters:
    - budget_duration: Optional[str] - Budget reset period ("30d", "1h", etc.)
    - budget_limits: Optional[list] - Concurrent budget windows with independent caps and reset times.
    - budget_id: Optional[str] - The id of the budget. If not provided, a new id will be generated.
    - max_budget: Optional[float] - The max budget for the budget.
    - soft_budget: Optional[float] - The soft budget for the budget.
    - max_parallel_requests: Optional[int] - The max number of parallel requests for the budget.
    - tpm_limit: Optional[int] - The tokens per minute limit for the budget.
    - rpm_limit: Optional[int] - The requests per minute limit for the budget.
    - tpd_limit: Optional[int] - The tokens per day limit for the budget. Charged by batch submissions instead of tpm_limit/rpm_limit.
    - model_max_budget: Optional[dict] - Specify max budget for a given model. Example: {"openai/gpt-4o-mini": {"max_budget": 100.0, "budget_duration": "1d", "tpm_limit": 100000, "rpm_limit": 100000}}
    - model_tpm_limit: Optional[dict] - Max tokens per minute per model, shared by everything on this budget. Example: {"gpt-4o": 400000}
    - model_rpm_limit: Optional[dict] - Max requests per minute per model, shared by everything on this budget. Example: {"gpt-4o": 200}
    - budget_reset_at: Optional[datetime] - Datetime when the initial budget is reset. Default is now.
    """
    from prisma.errors import UniqueViolationError

    from litellm.proxy.proxy_server import litellm_proxy_admin_name, prisma_client

    if transaction is None and prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )

    # Validate budget values are not negative
    if budget_obj.max_budget is not None and (not math.isfinite(budget_obj.max_budget) or budget_obj.max_budget < 0):
        raise HTTPException(
            status_code=400,
            detail={"error": f"max_budget must be a non-negative finite number. Received: {budget_obj.max_budget}"},
        )
    if budget_obj.soft_budget is not None and (not math.isfinite(budget_obj.soft_budget) or budget_obj.soft_budget < 0):
        raise HTTPException(
            status_code=400,
            detail={"error": f"soft_budget must be a non-negative finite number. Received: {budget_obj.soft_budget}"},
        )

    validate_budget_duration(budget_obj.budget_duration)
    if isinstance(budget_obj, TeamMemberBudgetWrite):
        _validate_member_rollover(budget_obj)

    # Validate model_max_budget if present
    if budget_obj.model_max_budget is not None and len(budget_obj.model_max_budget) > 0:
        from litellm.proxy.management_endpoints.key_management_endpoints import (
            validate_model_max_budget,
        )

        try:
            validate_model_max_budget(budget_obj.model_max_budget)
        except ValueError as e:
            raise HTTPException(status_code=400, detail={"error": str(e)})

    # if no budget_reset_at date is set, but a budget_duration is given, then set budget_reset_at initially to the first completed duration interval in future
    reset: Final = (
        {"budget_reset_at": get_budget_reset_time(budget_duration=budget_obj.budget_duration)}
        if budget_obj.budget_reset_at is None and budget_obj.budget_duration is not None
        else {}
    )

    budget_obj_json: Final = {**budget_obj.model_dump(exclude_none=True), **reset}
    budget_obj_jsonified: Final[dict[str, object]] = jsonify_object(budget_obj_json)  # mutable-ok: prisma create input
    window_data: Final = (
        {
            "budget_limits": budget_limit_json(
                initialize_budget_limits(
                    carry_budget_limit_resets(budget_obj.budget_limits, ()),
                    get_budget_reset_settings(),
                    datetime.now(timezone.utc),
                )
            )
        }
        if isinstance(budget_obj, BudgetWriteRequest) and budget_obj.budget_limits is not None
        else {}
    )
    try:
        response: Final = await BudgetRepository(prisma_client if transaction is None else transaction).table.create(
            data={
                **budget_obj_jsonified,
                **window_data,
                "created_by": user_api_key_dict.user_id or litellm_proxy_admin_name,
                "updated_by": user_api_key_dict.user_id or litellm_proxy_admin_name,
            }
        )
    except Exception as e:
        if not isinstance(e, UniqueViolationError):
            raise
        raise HTTPException(
            status_code=400,
            detail={"error": f"Budget with id '{budget_obj.budget_id}' already exists."},
        )

    return response


async def update_budget(
    budget_obj: BudgetNewRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Update an existing budget object.

    Parameters:
    - budget_duration: Optional[str] - Budget reset period ("30d", "1h", etc.)
    - budget_limits: Optional[list] - Replace concurrent budget windows. Null or an empty list clears them.
    - budget_id: Optional[str] - The id of the budget. If not provided, a new id will be generated.
    - max_budget: Optional[float] - The max budget for the budget.
    - soft_budget: Optional[float] - The soft budget for the budget.
    - max_parallel_requests: Optional[int] - The max number of parallel requests for the budget.
    - tpm_limit: Optional[int] - The tokens per minute limit for the budget.
    - rpm_limit: Optional[int] - The requests per minute limit for the budget.
    - tpd_limit: Optional[int] - The tokens per day limit for the budget. Charged by batch submissions instead of tpm_limit/rpm_limit.
    - model_max_budget: Optional[dict] - Specify max budget for a given model. Null or {} clears it (stored as {}). Example: {"openai/gpt-4o-mini": {"max_budget": 100.0, "budget_duration": "1d", "tpm_limit": 100000, "rpm_limit": 100000}}
    - model_tpm_limit: Optional[dict] - Max tokens per minute per model, shared by everything on this budget. Null or {} clears it. Example: {"gpt-4o": 400000}
    - model_rpm_limit: Optional[dict] - Max requests per minute per model, shared by everything on this budget. Null or {} clears it. Example: {"gpt-4o": 200}
    - budget_reset_at: Optional[datetime] - Update the Datetime when the budget was last reset.
    """
    from litellm.proxy.proxy_server import litellm_proxy_admin_name, prisma_client, user_api_key_cache

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )
    if budget_obj.budget_id is None:
        raise HTTPException(status_code=400, detail={"error": "budget_id is required"})

    # Validate budget values are not negative
    if budget_obj.max_budget is not None and (not math.isfinite(budget_obj.max_budget) or budget_obj.max_budget < 0):
        raise HTTPException(
            status_code=400,
            detail={"error": f"max_budget must be a non-negative finite number. Received: {budget_obj.max_budget}"},
        )
    if budget_obj.soft_budget is not None and (not math.isfinite(budget_obj.soft_budget) or budget_obj.soft_budget < 0):
        raise HTTPException(
            status_code=400,
            detail={"error": f"soft_budget must be a non-negative finite number. Received: {budget_obj.soft_budget}"},
        )

    validate_budget_duration(budget_obj.budget_duration)

    # Validate model_max_budget if present in update
    if budget_obj.model_max_budget is not None and len(budget_obj.model_max_budget) > 0:
        from litellm.proxy.management_endpoints.key_management_endpoints import (
            validate_model_max_budget,
        )

        try:
            validate_model_max_budget(budget_obj.model_max_budget)
        except ValueError as e:
            raise HTTPException(status_code=400, detail={"error": str(e)})

    budget_obj_jsonified: Final = _with_json_nulls(
        _WRITE_VALUES.validate_python(
            jsonify_object(
                {
                    **budget_obj.model_dump(exclude_unset=True),
                    "updated_by": user_api_key_dict.user_id or litellm_proxy_admin_name,
                }
            )
        )
    )

    response: Final = await _write_budget_update(
        prisma_client,
        budget_obj.budget_id,
        budget_obj_jsonified,
        budget_obj.budget_limits if isinstance(budget_obj, BudgetWriteRequest) else None,
    )
    await evict_and_broadcast((AuthObject.customer_app_budget(budget_obj.budget_id).key,), user_api_key_cache)
    members: Final = await CustomerMemberRepository(prisma_client).table.find_many(
        where={
            "OR": (
                {"budget_id": budget_obj.budget_id},
                {"budget_override_id": budget_obj.budget_id},
                {"parent_org": {"is": {"budget_id": budget_obj.budget_id}}},
            )
        }
    )
    await forget_customer_hierarchies(tuple(member.customer_member_id for member in members), user_api_key_cache)
    teams: Final = await CustomerTeamRepository(prisma_client).table.find_many(
        where={"OR": ({"budget_id": budget_obj.budget_id}, {"budget_override_id": budget_obj.budget_id})}
    )
    team_ids: Final = tuple(team.customer_team_id for team in teams)
    for offset in range(0, len(team_ids), IN_LIST_CHUNK_SIZE):
        await forget_customer_hierarchies(
            tuple(
                member.customer_member_id
                for member in await CustomerMemberRepository(prisma_client).table.find_many(
                    where={"parent_team_ids": {"has_some": team_ids[offset : offset + IN_LIST_CHUNK_SIZE]}}
                )
            ),
            user_api_key_cache,
        )
    organizations: Final = await CustomerOrganizationRepository(prisma_client).table.find_many(
        where={"budget_id": budget_obj.budget_id}
    )
    await forget_customer_organization_aliases(
        tuple(organization.alias for organization in organizations), user_api_key_cache
    )
    with service_target("team_member_budgets"):
        try:
            await user_api_key_cache.async_delete_cache(key=f"team_member_default_budget:{budget_obj.budget_id}")
        except Exception:  # noqa: BLE001  # Cache failure must not fail a committed budget update.
            verbose_proxy_logger.warning("Failed to evict the team member default budget cache", exc_info=True)

    return response


def _budget_response(row: "prisma_models.LiteLLM_BudgetTable | None") -> Mapping[str, object] | None:
    if row is None:
        return None
    excluded: Final = {"rollover_max_budget"} if row.rollover_max_budget is None else None
    return row.model_dump(mode="json", exclude=excluded)


@router.post(
    "/budget/new",
    tags=["budget management"],
    description=new_budget.__doc__,
    operation_id="new_budget_budget_new_post",
)
async def new_budget_endpoint(
    budget_obj: BudgetWriteRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> object:
    return _budget_response(await new_budget(budget_obj, user_api_key_dict))


@router.post(
    "/budget/update",
    tags=["budget management"],
    description=update_budget.__doc__,
    operation_id="update_budget_budget_update_post",
)
async def update_budget_endpoint(
    budget_obj: BudgetWriteRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> object:
    return _budget_response(await update_budget(budget_obj, user_api_key_dict))


@router.post(
    "/budget/info",
    tags=["budget management"],
    dependencies=[Depends(user_api_key_auth)],
)
async def info_budget(data: BudgetRequest):
    """
    Get the budget id specific information

    Parameters:
    - budgets: List[str] - The list of budget ids to get information for
    """
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=500, detail={"error": "No db connected"})

    if len(data.budgets) == 0:
        raise HTTPException(
            status_code=400,
            detail={"error": f"Specify list of budget id's to query. Passed in={data.budgets}"},
        )
    response: Final = await BudgetRepository(prisma_client).table.find_many(
        where={"budget_id": {"in": data.budgets}},
    )

    return tuple(_budget_response(row) for row in response)


@router.get(
    "/budget/settings",
    tags=["budget management"],
    dependencies=[Depends(user_api_key_auth)],
)
async def budget_settings(
    budget_id: str,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Get list of configurable params + current value for a budget item + description of each field

    Used on Admin UI.

    Query Parameters:
    - budget_id: str - The budget id to get information for
    """
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=400,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )

    if not user_api_key_has_admin_view(user_api_key_dict):
        raise HTTPException(
            status_code=400,
            detail={"error": f"{CommonProxyErrors.not_allowed_access.value}, your role={user_api_key_dict.user_role}"},
        )

    ## get budget item from db
    db_budget_row: Final = await BudgetRepository(prisma_client).table.find_first(where={"budget_id": budget_id})

    if db_budget_row is not None:
        db_budget_row_dict = db_budget_row.model_dump(exclude_none=True)
    else:
        db_budget_row_dict = {}

    allowed_args: Final = {
        "max_parallel_requests": {"type": "Integer"},
        "tpm_limit": {"type": "Integer"},
        "rpm_limit": {"type": "Integer"},
        "tpd_limit": {"type": "Integer"},
        "budget_duration": {"type": "String"},
        "max_budget": {"type": "Float"},
        "soft_budget": {"type": "Float"},
        "model_max_budget": {"type": "Object"},
        "model_tpm_limit": {"type": "Object"},
        "model_rpm_limit": {"type": "Object"},
        "budget_limits": {"type": "Object"},
    }

    return_val: Final[list[ConfigList]] = []

    for field_name, field_info in BudgetWriteRequest.model_fields.items():
        if field_name in allowed_args:
            _stored_in_db = True

            _response_obj = ConfigList(
                field_name=field_name,
                field_type=allowed_args[field_name]["type"],
                field_description=field_info.description or "",
                field_value=db_budget_row_dict.get(field_name, None),
                stored_in_db=_stored_in_db,
                field_default_value=_field_default(field_info),
            )
            return_val.append(_response_obj)

    return return_val


@router.get(
    "/budget/list",
    tags=["budget management"],
    dependencies=[Depends(user_api_key_auth)],
)
async def list_budget(
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """List all the created budgets in proxy db. Used on Admin UI."""
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=400,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )

    if not user_api_key_has_admin_view(user_api_key_dict):
        raise HTTPException(
            status_code=400,
            detail={"error": f"{CommonProxyErrors.not_allowed_access.value}, your role={user_api_key_dict.user_role}"},
        )

    response: Final = await BudgetRepository(prisma_client).table.find_many()

    return tuple(_budget_response(row) for row in response)


@router.post(
    "/budget/delete",
    tags=["budget management"],
    dependencies=[Depends(user_api_key_auth)],
)
async def delete_budget(
    data: BudgetDeleteRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Delete budget

    Parameters:
    - id: str - The budget id to delete
    """
    from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )

    if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(
            status_code=400,
            detail={"error": f"{CommonProxyErrors.not_allowed_access.value}, your role={user_api_key_dict.user_role}"},
        )

    config: Final = require_attributes(
        attribute_or_none(prisma_client.writer_db, "litellm_config"), TableActions[PrismaRecord], "find_unique"
    )
    for scope in BudgetGroupScope:
        if data.id in await budget_group_ids(config, scope):
            raise HTTPException(
                status_code=409, detail={"error": f"Remove this group through {scope.value.removesuffix('_ids')}s."}
            )
    customer_org_count: Final = await CustomerOrganizationRepository(prisma_client).table.count(
        where={"budget_template_ids": {"has": data.id}}
    )
    if customer_org_count:
        raise HTTPException(
            status_code=409,
            detail={
                "error": "Budget is a customer organization default budget. Delete it through "
                "/management/v1/customer_organizations/{customer_org_id}/default_budgets/{budget_id}"
            },
        )

    async with prisma_client.tx() as tx_ctx:
        tx: Final = cast("_BudgetUpdateTx", tx_ctx)  # cast-ok: transaction exposes the same table actions
        response: Final = await delete_unattached_customer_budget(tx.litellm_budgettable, data.id)
        if isinstance(response, Failure):
            raise HTTPException(
                status_code=409,
                detail={"error": "Budget is attached to a customer or app. Remove it through the owning entity."},
            )
        unlinked_teams: Final = _UNLINKED_TEAM_ROWS.validate_python(
            await tx.query_raw(_UNLINK_TEAM_MEMBER_BUDGET, data.id)
        )
    await evict_and_broadcast(
        (
            *(AuthObject.team(team.team_id).key for team in unlinked_teams),
            *(AuthObject.team_alias(team.team_alias).key for team in unlinked_teams if team.team_alias),
            AuthObject.team_member_default_budget(data.id).key,
        ),
        user_api_key_cache,
    )

    return _budget_response(response)


def _normalize_end_user_ids(raw_ids: Sequence[str]) -> tuple[str, ...]:
    stripped: Final = tuple(raw.strip() for raw in raw_ids)
    if any(not user_id for user_id in stripped):
        raise HTTPException(status_code=400, detail={"error": "End-user ID cannot be blank."})
    return tuple(dict.fromkeys(stripped))


def _resolve_single_user_agent(item: BudgetUserAgentAssignment) -> AssignedUserAgentBudget:
    user_agent: Final = item.user_agent.strip()
    team_id: Final = item.team_id.strip()
    user_id: Final = item.user_id.strip() if item.user_id is not None and item.user_id.strip() else None
    if not user_agent:
        raise HTTPException(status_code=400, detail={"error": "User-agent cannot be blank."})
    if not team_id:
        raise HTTPException(status_code=400, detail={"error": "team_id is required for user-agent budgets."})
    tool_id: Final = ai_tool_id(user_agent)
    if tool_id is None:
        raise HTTPException(
            status_code=400,
            detail={"error": f"Could not derive a user-agent identifier from '{user_agent}'."},
        )
    tag_name: Final = ai_tool_budget_tags(user_agent, team_id, user_id)[-1]
    return AssignedUserAgentBudget(
        user_agent=user_agent,
        tool_id=tool_id,
        team_id=team_id,
        user_id=user_id,
        tag_name=tag_name,
    )


def _resolve_user_agent_assignments(
    raw_assignments: Sequence[BudgetUserAgentAssignment],
) -> tuple[AssignedUserAgentBudget, ...]:
    deduped: Final[Mapping[str, AssignedUserAgentBudget]] = {
        resolved.tag_name: resolved for resolved in (_resolve_single_user_agent(item) for item in raw_assignments)
    }
    return tuple(deduped.values())


@router.post(
    "/budget/assign",
    tags=["budget management"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=BudgetAssignResponse,
    operation_id="assign_budget_budget_assign_post",
)
async def assign_budget(
    data: BudgetAssignRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> BudgetAssignResponse:
    """Assign an existing budget to one or more end-users and/or team-scoped user-agents."""
    from litellm.proxy.proxy_server import litellm_proxy_admin_name, prisma_client, user_api_key_cache

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": CommonProxyErrors.db_not_connected_error.value},
        )

    if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(
            status_code=403,
            detail={"error": f"{CommonProxyErrors.not_allowed_access.value}, your role={user_api_key_dict.user_role}"},
        )

    budget_id: Final = data.budget_id.strip()
    if not budget_id:
        raise HTTPException(status_code=400, detail={"error": "budget_id is required."})

    end_user_ids: Final = _normalize_end_user_ids(data.end_user_ids)
    resolved_user_agents: Final = _resolve_user_agent_assignments(data.user_agent_assignments)
    if not end_user_ids and not resolved_user_agents:
        raise HTTPException(
            status_code=400,
            detail={"error": "Provide at least one end-user or user-agent assignment."},
        )

    budget_row: Final = await validate_scalar_budget_attachment(prisma_client, budget_id)
    if budget_row is None:
        raise HTTPException(status_code=404, detail={"error": f"Budget '{budget_id}' not found."})

    if resolved_user_agents:
        unique_team_ids: Final = tuple(dict.fromkeys(item.team_id for item in resolved_user_agents))
        team_rows: Final = await find_many_in(prisma_client.db.litellm_teamtable, "team_id", unique_team_ids)
        found_team_ids: Final = frozenset(row.team_id for row in team_rows)
        missing_team_ids: Final = tuple(tid for tid in unique_team_ids if tid not in found_team_ids)
        if missing_team_ids:
            raise HTTPException(
                status_code=404,
                detail={"error": f"Team(s) not found: {', '.join(missing_team_ids)}"},
            )

    actor: Final = user_api_key_dict.user_id or litellm_proxy_admin_name
    async with prisma_client.tx() as tx_ctx:
        tx: Final = cast("_BudgetAssignTx", tx_ctx)  # cast-ok: transaction exposes the same table actions
        for end_user_id in end_user_ids:
            await tx.litellm_endusertable.upsert(
                where={"user_id": end_user_id},
                data={
                    "create": {"user_id": end_user_id, "budget_id": budget_id},
                    "update": {"budget_id": budget_id},
                },
            )
        for item in resolved_user_agents:
            description = (
                f"User-agent budget for {item.tool_id} (team {item.team_id}, user {item.user_id})"
                if item.user_id is not None
                else f"User-agent budget for {item.tool_id} (team {item.team_id})"
            )
            await tx.litellm_tagtable.upsert(
                where={"tag_name": item.tag_name},
                data={
                    "create": {
                        "tag_name": item.tag_name,
                        "description": description,
                        "models": [],
                        "model_info": "{}",
                        "spend": 0.0,
                        "budget_id": budget_id,
                        "created_by": actor,
                    },
                    "update": {"budget_id": budget_id},
                },
            )

    end_user_cache_keys: Final = (
        (
            *(AuthObject.end_user(eid).key for eid in end_user_ids),
            *(AuthObject.end_user_validation(eid).key for eid in end_user_ids),
            AuthObject.end_user_restricted_registry().key,
        )
        if end_user_ids
        else ()
    )
    tag_cache_keys: Final = (
        (*(AuthObject.tag(item.tag_name).key for item in resolved_user_agents), AuthObject.tag_registry().key)
        if resolved_user_agents
        else ()
    )
    await evict_and_broadcast((*end_user_cache_keys, *tag_cache_keys), user_api_key_cache)

    return BudgetAssignResponse(
        budget_id=budget_id,
        assigned_end_user_ids=end_user_ids,
        assigned_user_agents=resolved_user_agents,
    )
