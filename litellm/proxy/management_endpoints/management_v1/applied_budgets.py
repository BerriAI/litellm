"""`GET /management/v1/applied-budgets` and `GET /management/v1/applied-budgets/counts`."""

from collections.abc import Awaitable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType
from typing import Annotated, Final, Literal, TypeAlias, get_args

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import ConfigDict, TypeAdapter

from litellm._logging import verbose_proxy_logger
from litellm.constants import UI_SESSION_TOKEN_TEAM_ID
from litellm.proxy._types import (
    CommonProxyErrors,
    UserAPIKeyAuth,
    user_api_key_has_admin_view,
)
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.list_api.common import (
    PROBLEM_TYPE_BASE,
    ManagementProblem,
)
from litellm.proxy.list_api.list_framework import (
    FilterSpec,
    ListSpec,
    Predicate,
    QueryPlan,
    Scope,
    ScopeAll,
    ScopeDenied,
    SortKey,
    Within,
    build_query_plan,
    handle_list,
    order_by_sql,
    where_sql,
)
from litellm.proxy.management_endpoints.management_v1.common import MANAGEMENT_V1_PREFIX
from litellm.proxy.utils import PrismaClient, query_raw_within_statement_timeout
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.proxy.management_endpoints.management_v1 import (
    ListResponse,
    ProblemDetail,
)

router: Final = APIRouter(prefix=MANAGEMENT_V1_PREFIX)

AppliedBudgetEntityType: TypeAlias = Literal[
    "key", "user", "customer", "organization", "team", "team_member", "project", "tag"
]
ENTITY_TYPES: Final[tuple[AppliedBudgetEntityType, ...]] = get_args(AppliedBudgetEntityType)


class AppliedBudgetItem(LiteLLMBaseModel):
    """One entity that has a budget, with the limits in force on it and its own spend.

    `budget_id` is the budget template the entity points at, and is null when the limits
    are set on the entity itself. A key's own limit wins over its template's, the same
    precedence the key lookup applies.
    """

    model_config = ConfigDict(frozen=True)

    entity_type: AppliedBudgetEntityType
    entity_id: str
    entity_name: str | None = None
    parent_id: str | None = None
    budget_id: str | None = None
    spend: float | None = None
    max_budget: float | None = None
    tpm_limit: int | None = None
    rpm_limit: int | None = None
    budget_duration: str | None = None
    budget_reset_at: datetime | None = None


class AppliedBudgetCounts(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    counts: Mapping[AppliedBudgetEntityType, int]


class _TypeCount(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    entity_type: AppliedBudgetEntityType
    count: int


_ROWS: Final = TypeAdapter(tuple[AppliedBudgetItem, ...])
_TYPE_COUNTS: Final = TypeAdapter(tuple[_TypeCount, ...])

_TEMPLATE_LIMITS: Final = "b.max_budget, b.tpm_limit, b.rpm_limit, b.budget_duration, b.budget_reset_at"
_BUDGET_JOIN: Final = 'JOIN "LiteLLM_BudgetTable" b ON b.budget_id = e.budget_id'

_BRANCHES: Final[Mapping[AppliedBudgetEntityType, str]] = MappingProxyType(
    {
        "key": f"""
            SELECT 'key' AS entity_type, e.token AS entity_id, COALESCE(e.key_alias, e.key_name) AS entity_name,
                e.team_id AS parent_id, e.budget_id, e.spend,
                COALESCE(e.max_budget, b.max_budget) AS max_budget,
                COALESCE(e.tpm_limit, b.tpm_limit) AS tpm_limit,
                COALESCE(e.rpm_limit, b.rpm_limit) AS rpm_limit,
                COALESCE(e.budget_duration, b.budget_duration) AS budget_duration,
                COALESCE(e.budget_reset_at, b.budget_reset_at) AS budget_reset_at
            FROM "LiteLLM_VerificationToken" e LEFT {_BUDGET_JOIN}
            WHERE (e.budget_id IS NOT NULL OR e.max_budget IS NOT NULL)
                AND e.team_id IS DISTINCT FROM '{UI_SESSION_TOKEN_TEAM_ID}'""",
        "user": """
            SELECT 'user' AS entity_type, e.user_id AS entity_id, COALESCE(e.user_email, e.user_alias) AS entity_name,
                NULL AS parent_id, NULL AS budget_id, e.spend,
                e.max_budget, e.tpm_limit, e.rpm_limit, e.budget_duration, e.budget_reset_at
            FROM "LiteLLM_UserTable" e
            WHERE e.max_budget IS NOT NULL""",
        "customer": f"""
            SELECT 'customer' AS entity_type, e.user_id AS entity_id, e.alias AS entity_name,
                NULL AS parent_id, e.budget_id, e.spend, {_TEMPLATE_LIMITS}
            FROM "LiteLLM_EndUserTable" e {_BUDGET_JOIN}
            WHERE e.budget_id IS NOT NULL""",
        "organization": f"""
            SELECT 'organization' AS entity_type, e.organization_id AS entity_id, e.organization_alias AS entity_name,
                NULL AS parent_id, e.budget_id, e.spend, {_TEMPLATE_LIMITS}
            FROM "LiteLLM_OrganizationTable" e {_BUDGET_JOIN}""",
        "team": """
            SELECT 'team' AS entity_type, e.team_id AS entity_id, e.team_alias AS entity_name,
                e.organization_id AS parent_id, NULL AS budget_id, e.spend,
                e.max_budget, e.tpm_limit, e.rpm_limit, e.budget_duration, e.budget_reset_at
            FROM "LiteLLM_TeamTable" e
            WHERE e.max_budget IS NOT NULL""",
        "team_member": f"""
            SELECT 'team_member' AS entity_type, e.team_id || ':' || e.user_id AS entity_id, e.user_id AS entity_name,
                e.team_id AS parent_id, e.budget_id, e.spend, {_TEMPLATE_LIMITS}
            FROM "LiteLLM_TeamMembership" e {_BUDGET_JOIN}""",
        "project": f"""
            SELECT 'project' AS entity_type, e.project_id AS entity_id, e.project_alias AS entity_name,
                e.team_id AS parent_id, e.budget_id, e.spend, {_TEMPLATE_LIMITS}
            FROM "LiteLLM_ProjectTable" e {_BUDGET_JOIN}""",
        "tag": f"""
            SELECT 'tag' AS entity_type, e.tag_name AS entity_id, NULL AS entity_name,
                NULL AS parent_id, e.budget_id, e.spend, {_TEMPLATE_LIMITS}
            FROM "LiteLLM_TagTable" e {_BUDGET_JOIN}""",
    }
)


def _split_types(
    where: tuple[Predicate, ...],
) -> tuple[tuple[AppliedBudgetEntityType, ...], tuple[Predicate, ...]]:
    """The entity types a query asks for, and the predicates left to apply inside each one.

    Dropping a type here keeps its table out of the SQL altogether, so the Customers
    chip never touches the keys table.
    """
    wanted: Final = tuple(frozenset(p.values) for p in where if isinstance(p, Within) and p.field == "entity_type")
    rest: Final = tuple(p for p in where if not (isinstance(p, Within) and p.field == "entity_type"))
    return tuple(t for t in ENTITY_TYPES if all(t in values for values in wanted)), rest


@dataclass(frozen=True, slots=True)
class PrismaAppliedBudgetExecutor:
    """The database half of the applied budgets list. Every caller-supplied value is bound
    to a placeholder by `where_sql`; only this module's own SQL reaches the query text."""

    prisma_client: PrismaClient

    def _read(self, sql: str, *params: object) -> Awaitable[Sequence[Mapping[str, object]]]:
        return query_raw_within_statement_timeout(
            self.prisma_client, sql, *params, what="Applied budgets", hint="Filter by one type or narrow the search"
        )

    async def counts(self, where: tuple[Predicate, ...]) -> Mapping[AppliedBudgetEntityType, int]:
        types, rest = _split_types(where)
        clauses, params = where_sql(rest)
        if not types:
            return {}
        sql: Final = " UNION ALL ".join(
            f"SELECT '{t}' AS entity_type, COUNT(*) AS count FROM ({_BRANCHES[t]}) s"
            + (f" WHERE {clauses}" if clauses else "")
            for t in types
        )
        counted: Final = _TYPE_COUNTS.validate_python(await self._read(sql, *params))
        return {row.entity_type: row.count for row in counted}

    async def count(self, where: tuple[Predicate, ...]) -> int:
        return sum((await self.counts(where)).values())

    async def find_many(self, plan: QueryPlan) -> Sequence[AppliedBudgetItem]:
        types, rest = _split_types(plan.where)
        if not types:
            return ()
        clauses, params = where_sql(rest)
        window: Final = f"${len(params) + 1}"
        offset: Final = f"${len(params) + 2}"
        branches: Final = " UNION ALL ".join(
            f"(SELECT * FROM ({_BRANCHES[t]}) s"
            + (f" WHERE {clauses}" if clauses else "")
            + f' ORDER BY "entity_id" ASC LIMIT {window})'
            for t in types
        )
        sql: Final = (
            f"SELECT * FROM ({branches}) applied ORDER BY {order_by_sql(plan.order)}"
            f" LIMIT ${len(params) + 3} OFFSET {offset}"
        )
        return _ROWS.validate_python(await self._read(sql, *params, plan.skip + plan.take, plan.skip, plan.take))


def _serialize(row: AppliedBudgetItem) -> AppliedBudgetItem:
    return row


def _scope(caller: UserAPIKeyAuth) -> Scope:
    if user_api_key_has_admin_view(caller):
        return ScopeAll()
    return ScopeDenied(reason=f"Only proxy admins can list applied budgets, your role={caller.user_role}")


APPLIED_BUDGETS_LIST_SPEC: Final[ListSpec[AppliedBudgetItem, AppliedBudgetItem]] = ListSpec(
    resource="applied budgets",
    sortable=frozenset(("entity_type",)),
    searchable=frozenset(("entity_id", "entity_name", "budget_id")),
    filters=MappingProxyType({"entity_type": FilterSpec(type=str, ops=frozenset(("in",)))}),
    default_sort=(SortKey(field="entity_type", descending=False),),
    default_page_size=50,
    max_page_size=100,
    scope=_scope,
    serialize=_serialize,
    tiebreaker="entity_id",
)


def _executor() -> PrismaAppliedBudgetExecutor:
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise ManagementProblem(
            ProblemDetail(
                type=f"{PROBLEM_TYPE_BASE}database-not-connected",
                title="Database not connected",
                status=503,
                detail=CommonProxyErrors.db_not_connected_error.value,
            )
        )
    return PrismaAppliedBudgetExecutor(prisma_client=prisma_client)


def _internal_error(e: Exception) -> ManagementProblem:
    verbose_proxy_logger.exception(
        "litellm.proxy.management_endpoints.management_v1.applied_budgets: Exception occured - %s", e
    )
    return ManagementProblem(
        ProblemDetail(
            type=f"{PROBLEM_TYPE_BASE}internal-server-error",
            title="Internal server error",
            status=500,
            detail="Failed to list applied budgets.",
        )
    )


@router.get(
    "/applied-budgets",
    tags=["budget management"],
    dependencies=(Depends(user_api_key_auth),),
    response_model=ListResponse[AppliedBudgetItem],
)
async def list_applied_budgets(
    request: Request,
    response: Response,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> ListResponse[AppliedBudgetItem]:
    """
    Every key, user, customer, organization, team, team member, project, and tag that has
    a budget, one row each, with the limits in force on it and its own spend, for the
    Applied Budgets tab.

    Readable by a proxy admin or an admin viewer; anyone else is refused 403.

    An entity is listed when it points at a budget template through `budget_id`, or, for
    keys, users, and teams, when `max_budget` is set on the entity itself, in which case
    `budget_id` is null. Budgets that reach an entity only through inheritance or a budget
    scope are not expanded into rows.

    Rows are ordered by `entity_type`, then `entity_id`. `sort` takes `entity_type` or
    `-entity_type`. `q` is a case-insensitive substring match on `entity_id`,
    `entity_name`, and `budget_id`. `filter[entity_type][in]` takes a comma-separated list
    of `key`, `user`, `customer`, `organization`, `team`, `team_member`, `project`, and
    `tag`. `page_size` defaults to 50 and is capped at 100.

    Example curl:
    ```
    curl --location --globoff 'http://0.0.0.0:4000/management/v1/applied-budgets?filter[entity_type][in]=key,team&page_size=25' \
        --header "Authorization: Bearer $LITELLM_MASTER_KEY"
    ```
    """
    response.headers["Cache-Control"] = "no-store"  # rebind-ok: the injected Response is how FastAPI takes a header
    try:
        return await handle_list(
            spec=APPLIED_BUDGETS_LIST_SPEC,
            executor=_executor(),
            request=request,
            caller=user_api_key_dict,
        )
    except (ManagementProblem, HTTPException):
        raise
    except Exception as e:  # noqa: BLE001  # a driver error answers as a problem document, not the OpenAI error shape
        raise _internal_error(e)


@router.get(
    "/applied-budgets/counts",
    tags=["budget management"],
    dependencies=(Depends(user_api_key_auth),),
    response_model=AppliedBudgetCounts,
)
async def count_applied_budgets(
    request: Request,
    response: Response,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> AppliedBudgetCounts:
    """
    How many entities of each type have a budget, for the type filter on the Applied
    Budgets tab. Takes the same `q` and `filter[entity_type][in]` as
    `/management/v1/applied-budgets`, and the same roles may read it.
    """
    response.headers["Cache-Control"] = "no-store"  # rebind-ok: the injected Response is how FastAPI takes a header
    try:
        plan: Final = build_query_plan(
            spec=APPLIED_BUDGETS_LIST_SPEC, params=request.query_params, caller=user_api_key_dict
        )
        if isinstance(plan, ProblemDetail):
            raise ManagementProblem(plan)
        return AppliedBudgetCounts(counts=await _executor().counts(plan.where))
    except (ManagementProblem, HTTPException):
        raise
    except Exception as e:  # noqa: BLE001  # a driver error answers as a problem document, not the OpenAI error shape
        raise _internal_error(e)
