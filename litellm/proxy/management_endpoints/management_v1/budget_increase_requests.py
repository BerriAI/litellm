import os
from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime
from typing import (
    TYPE_CHECKING,
    Annotated,
    Final,
    Literal,
    TypeAlias,
    TypeVar,
    cast,  # noqa: TID251  # Prisma's generated transactions implement the repository protocol
)
from uuid import uuid4

import httpx
from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints, TypeAdapter, model_validator

from litellm._logging import verbose_proxy_logger
from litellm.integrations.lens.proxy.adapter import Identity, delegated_identity
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.cache_invalidation_pubsub import evict_and_broadcast
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.db.db_span import db_span
from litellm.proxy.management_helpers.customer_hierarchy import CustomerHierarchy, CustomerHierarchyStore, Page
from litellm.proxy.management_helpers.utils import management_endpoint_span_wrapper
from litellm.repositories.prisma_protocols import TableActions, TransactionDatabase
from litellm.repositories.table_repositories import PrismaTableRepository
from litellm.types.proxy.management_endpoints.management_v1 import ListResponse

from .budget_request_entities import (
    BudgetRow,
    Entity,
    EntityType,
    create_requested_budget,
    load_budget_row,
    load_current_budget_figures,
)
from .budget_request_insights import BudgetRequestInsights, fetch_budget_request_insights, lens_http_client
from .budget_request_notifications import (
    DailySpendPoint,
    ModelSpendSlice,
    UsageChartData,
    build_liteadmin_card_payload,
    notify_liteadmin,
    render_usage_chart_png,
)
from .common import MANAGEMENT_V1_PREFIX
from .customers import customer_actor, get_customer_hierarchy, get_user_api_key_cache, list_response, resolve

OSS_MAX_ALL_TIME_BUDGET_INCREASE_REQUESTS: Final = 10

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction

router: Final = APIRouter(prefix=f"{MANAGEMENT_V1_PREFIX}/budget_increase_requests", tags=["budget management"])

_Status: TypeAlias = Literal["pending_review", "approved", "denied"]
_Decision: TypeAlias = Literal["approved", "denied"]
_EntityId: TypeAlias = Annotated[str, StringConstraints(min_length=1, max_length=256)]
_BudgetId: TypeAlias = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=256)]
_Actor: TypeAlias = Annotated[str, Depends(customer_actor)]
_Caller: TypeAlias = Annotated[
    UserAPIKeyAuth,
    Depends(user_api_key_auth),  # pyright: ignore[reportArgumentType]  # user_api_key_auth has untyped decorator wrapper
]
_Hierarchy: TypeAlias = Annotated[CustomerHierarchy, Depends(get_customer_hierarchy)]
_Cache: TypeAlias = Annotated[UserApiKeyCache, Depends(get_user_api_key_cache)]
_T = TypeVar("_T")


class BudgetIncreaseSubmission(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    entity_type: EntityType
    entity_id: _EntityId
    requested_budget_id: _BudgetId | None = None
    requested_max_budget: Annotated[float | None, Field(gt=0, allow_inf_nan=False)] = None
    justification: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]

    @model_validator(mode="after")
    def _require_budget_target(self) -> "BudgetIncreaseSubmission":
        if self.requested_budget_id is None and self.requested_max_budget is None:
            raise ValueError("Provide either requested_budget_id or requested_max_budget")
        if self.requested_budget_id is not None and self.requested_max_budget is not None:
            raise ValueError("Provide either requested_budget_id or requested_max_budget, not both")
        return self


class SmartBudgetIncreaseRequest(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)

    request_id: str
    entity_type: EntityType
    entity_id: _EntityId
    requested_budget_id: str
    requested_max_budget: float | None = None
    justification: str
    current_max_budget: float | None = None
    current_spend: float | None = None
    status: _Status
    submitted_by: str
    submitted_at: datetime
    reviewed_by: str | None = None
    reviewed_at: datetime | None = None
    denial_reason: str | None = None


class BudgetIncreaseDenial(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    reason: Annotated[str | None, Field(max_length=4000)] = None


class BudgetIncreaseApproval(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    new_max_budget: Annotated[float | None, Field(gt=0, allow_inf_nan=False)] = None


class BudgetIncreaseQuota(BaseModel):
    model_config = ConfigDict(frozen=True)

    is_enterprise: bool
    enterprise_required_for_unlimited: bool = True
    used_all_time: int | None = None
    limit_all_time: int | None = None
    remaining: int | None = None
    upgrade_message: str | None = None


class _CallerBudgetMetadata(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)

    metadata: Mapping[str, object] | None = None
    team_metadata: Mapping[str, object] | None = None


def is_enterprise_budget_approval_license() -> bool:
    try:
        from litellm.proxy.proxy_server import premium_user

        if bool(premium_user):
            return True
    except (ImportError, AttributeError):
        verbose_proxy_logger.debug("proxy_server.premium_user unavailable; falling back to LITELLM_LICENSE")
    return bool((os.getenv("LITELLM_LICENSE") or "").strip())


async def _quota(store: CustomerHierarchyStore, *, is_enterprise: bool | None = None) -> BudgetIncreaseQuota:
    enterprise: Final = is_enterprise_budget_approval_license() if is_enterprise is None else is_enterprise
    if enterprise:
        return BudgetIncreaseQuota(
            is_enterprise=True,
            enterprise_required_for_unlimited=True,
            used_all_time=None,
            limit_all_time=None,
            remaining=None,
            upgrade_message=None,
        )
    # Bounded fetch (max 10 rows) avoids an unbounded COUNT(*) full-table scan on large tables.
    used_rows: Final = await _table(store).find_many(take=OSS_MAX_ALL_TIME_BUDGET_INCREASE_REQUESTS)
    used: Final = len(used_rows)
    remaining: Final = max(0, OSS_MAX_ALL_TIME_BUDGET_INCREASE_REQUESTS - used)
    return BudgetIncreaseQuota(
        is_enterprise=False,
        enterprise_required_for_unlimited=True,
        used_all_time=used,
        limit_all_time=OSS_MAX_ALL_TIME_BUDGET_INCREASE_REQUESTS,
        remaining=remaining,
        upgrade_message=(
            f"LiteLLM OSS includes {OSS_MAX_ALL_TIME_BUDGET_INCREASE_REQUESTS} free all-time budget approval requests "
            f"({remaining} remaining). Upgrade to LiteLLM Enterprise for unlimited approvals."
        ),
    )


class _RequestRepository(PrismaTableRepository[object]):
    table_name = "litellm_budgetincreaserequest"


_REQUESTS: Final = TypeAdapter(tuple[SmartBudgetIncreaseRequest, ...])


def _table(store: CustomerHierarchyStore) -> TableActions[object]:
    return _RequestRepository(TransactionDatabase(_db(store))).table


def _db(store: CustomerHierarchyStore) -> "PrismaTransaction":
    return cast("PrismaTransaction", store.db)  # cast-ok: typed query surface over the same Prisma transaction


async def _transaction(
    hierarchy: CustomerHierarchy, operation: Callable[[CustomerHierarchyStore], Awaitable[_T]]
) -> _T:
    return resolve(await hierarchy.transaction(operation))


async def _resolve_requested_budget(
    db: "PrismaTransaction",
    body: BudgetIncreaseSubmission,
    submitted_by: str,
    base_budget_id: str | None,
) -> BudgetRow:
    if body.requested_budget_id is not None:
        return await load_budget_row(db, body.requested_budget_id)
    if body.requested_max_budget is not None:
        return await create_requested_budget(
            db,
            body.requested_max_budget,
            submitted_by,
            base_budget_id=base_budget_id,
        )
    raise HTTPException(400, "Provide either requested_budget_id or requested_max_budget")


def _with_figures(
    request: SmartBudgetIncreaseRequest,
    figures: tuple[float | None, float | None],
    requested_max_budget: float | None,
) -> SmartBudgetIncreaseRequest:
    maximum, spend = figures
    return request.model_copy(
        update={
            "current_max_budget": maximum,
            "current_spend": spend,
            "requested_max_budget": requested_max_budget,
        }
    )


async def _submit(
    store: CustomerHierarchyStore,
    body: BudgetIncreaseSubmission,
    submitted_by: str,
    *,
    is_enterprise: bool | None = None,
) -> SmartBudgetIncreaseRequest:
    db: Final = _db(store)
    entity: Final = Entity(body.entity_type, body.entity_id)
    async with db_span("get_data", "LiteLLM_BudgetIncreaseRequest"):
        lock: Final = await db.query_first(
            "SELECT pg_try_advisory_xact_lock(hashtextextended($1::text, 0)) AS locked",
            f"budget_increase_request:{entity.type}:{entity.id}",
        )
    if lock is None or lock.get("locked") is not True:
        raise HTTPException(409, "Another budget increase request is being submitted for this entity")
    table: Final = _table(store)
    if await table.count(where={"entity_type": entity.type, "entity_id": entity.id, "status": "pending_review"}):
        raise HTTPException(409, "This entity already has a pending budget increase request")
    enterprise: Final = is_enterprise_budget_approval_license() if is_enterprise is None else is_enterprise
    if not enterprise:
        async with db_span("get_data", "LiteLLM_BudgetIncreaseRequest"):
            await db.query_first(
                "SELECT 1 AS locked FROM pg_advisory_xact_lock(hashtextextended($1::text, 0))",
                "budget_increase_request:oss_quota",
            )
    quota: Final = await _quota(store, is_enterprise=enterprise)
    if not quota.is_enterprise and quota.remaining == 0:
        raise HTTPException(402, quota.upgrade_message or "OSS budget approval request limit reached")
    entity_row: Final = await entity.load(db)
    figures_map, _ = await load_current_budget_figures(db, (entity,))
    figures: Final = figures_map.get(entity)
    if figures is None:
        raise HTTPException(404, "Budget entity not found")
    requested_budget: Final = await _resolve_requested_budget(db, body, submitted_by, entity_row.budget_id)
    row: Final = await table.create(
        data={
            "request_id": str(uuid4()),
            "entity_type": body.entity_type,
            "entity_id": body.entity_id,
            "requested_budget_id": requested_budget.budget_id,
            "justification": body.justification,
            "status": "pending_review",
            "submitted_by": submitted_by,
            "submitted_at": store.now,
        }
    )
    return _with_figures(
        SmartBudgetIncreaseRequest.model_validate(row, from_attributes=True),
        figures,
        requested_budget.max_budget,
    )


async def _list(
    store: CustomerHierarchyStore, where: Mapping[str, str], page: int, page_size: int
) -> Page[SmartBudgetIncreaseRequest]:
    table: Final = _table(store)
    rows: Final = await table.find_many(
        where=where,
        order=[{"submitted_at": "desc"}, {"request_id": "desc"}],
        skip=(page - 1) * page_size,
        take=page_size,
    )
    requests: Final = _REQUESTS.validate_python(rows, from_attributes=True)
    db: Final = _db(store)
    entities: Final = tuple(Entity(request.entity_type, request.entity_id) for request in requests)
    figures, caps = await load_current_budget_figures(
        db,
        entities,
        extra_budget_ids=frozenset(request.requested_budget_id for request in requests),
    )
    return Page(
        data=tuple(
            _with_figures(
                request,
                figures.get(entity, (None, None)),
                caps.get(request.requested_budget_id),
            )
            for request, entity in zip(requests, entities, strict=True)
        ),
        total_count=await table.count(where=where),
    )


async def _get(store: CustomerHierarchyStore, request_id: str) -> SmartBudgetIncreaseRequest:
    row: Final = await _table(store).find_unique(where={"request_id": request_id})
    if row is None:
        raise HTTPException(404, "Budget increase request not found")
    return SmartBudgetIncreaseRequest.model_validate(row, from_attributes=True)


async def _decide(
    store: CustomerHierarchyStore,
    request_id: str,
    actor: str,
    decision: _Decision,
    *,
    denial_reason: str | None = None,
    new_max_budget: float | None = None,
) -> tuple[SmartBudgetIncreaseRequest, tuple[str, ...]]:
    claimed: Final = await _table(store).update_many(
        where={"request_id": request_id, "status": "pending_review"},
        data={
            "status": decision,
            "reviewed_by": actor,
            "reviewed_at": store.now,
            "denial_reason": denial_reason,
        },
    )
    result: Final = await _get(store, request_id)
    if claimed != 1:
        raise HTTPException(409, "Budget increase request has already been decided")
    entity: Final = Entity(result.entity_type, result.entity_id)
    db: Final = _db(store)
    row: Final = await entity.load(db) if decision == "approved" else None
    if row is not None:
        await entity.approve_budget(db, row, result.requested_budget_id, actor, new_max_budget=new_max_budget)
    figures, caps = await load_current_budget_figures(
        db,
        (entity,),
        extra_budget_ids=frozenset((result.requested_budget_id,)),
    )
    return (
        _with_figures(result, figures.get(entity, (None, None)), caps.get(result.requested_budget_id)),
        entity.cache_keys(row) if row is not None else (),
    )


@router.get("/quota", response_model=BudgetIncreaseQuota)
async def get_budget_increase_quota(_actor: _Actor, hierarchy: _Hierarchy) -> BudgetIncreaseQuota:
    """Return OSS all-time request quota usage (10 free on OSS, unlimited on Enterprise)."""
    return await _transaction(hierarchy, _quota)


@router.post("", status_code=201, response_model=SmartBudgetIncreaseRequest)
@management_endpoint_span_wrapper
async def submit_budget_increase_request(
    body: BudgetIncreaseSubmission, user_api_key_dict: _Caller, hierarchy: _Hierarchy
) -> SmartBudgetIncreaseRequest:
    """Submit a budget increase request pointing to a LiteLLM_BudgetTable entry."""
    Entity(body.entity_type, body.entity_id).authorize_submission(user_api_key_dict)
    created: Final = await _transaction(
        hierarchy, lambda store: _submit(store, body, user_api_key_dict.user_id or user_api_key_dict.key_alias or "key")
    )
    metadata: Final = _CallerBudgetMetadata.model_validate(user_api_key_dict)
    await _maybe_notify_liteadmin_for_request(
        created,
        key_metadata=metadata.metadata,
        team_metadata=metadata.team_metadata,
        entity_label=user_api_key_dict.key_alias or created.entity_id,
    )
    return created


@router.get("", response_model=ListResponse[SmartBudgetIncreaseRequest])
async def list_budget_increase_requests(
    request: Request,
    actor: _Actor,
    hierarchy: _Hierarchy,
    entity_type: Annotated[EntityType | None, Query()] = None,
    status: Annotated[_Status | None, Query()] = None,
    entity_id: Annotated[str | None, Query(min_length=1, max_length=256)] = None,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> ListResponse[SmartBudgetIncreaseRequest]:
    """List the admin review queue, optionally filtered by entity type, ID, and status."""
    where: Final = {
        k: v for k, v in (("entity_type", entity_type), ("status", status), ("entity_id", entity_id)) if v is not None
    }
    return list_response(
        await _transaction(hierarchy, lambda store: _list(store, where, page, page_size)), request, page, page_size
    )


@router.post("/{request_id}/approve", response_model=SmartBudgetIncreaseRequest)
@management_endpoint_span_wrapper
async def approve_budget_increase_request(
    request_id: str,
    actor: _Actor,
    hierarchy: _Hierarchy,
    cache: _Cache,
    body: Annotated[BudgetIncreaseApproval | None, Body()] = None,
) -> SmartBudgetIncreaseRequest:
    """Approve a pending request and point the entity at the requested budget."""
    approved_cap: Final = body.new_max_budget if body is not None else None
    result, keys = await _transaction(
        hierarchy, lambda store: _decide(store, request_id, actor, "approved", new_max_budget=approved_cap)
    )
    await evict_and_broadcast(keys, cache)
    return result


@router.post("/{request_id}/deny", response_model=SmartBudgetIncreaseRequest)
@management_endpoint_span_wrapper
async def deny_budget_increase_request(
    request_id: str, actor: _Actor, hierarchy: _Hierarchy, body: Annotated[BudgetIncreaseDenial | None, Body()] = None
) -> SmartBudgetIncreaseRequest:
    """Deny a pending request as a proxy admin, with an optional reason."""
    result, _ = await _transaction(
        hierarchy,
        lambda store: _decide(store, request_id, actor, "denied", denial_reason=body.reason if body else None),
    )
    return result


@router.get("/{request_id}/insights", response_model=BudgetRequestInsights)
async def get_budget_increase_insights(
    request_id: str,
    actor: _Actor,
    hierarchy: _Hierarchy,
    identity: Annotated[Identity, Depends(delegated_identity)],
    client: Annotated[httpx.AsyncClient, Depends(lens_http_client)],
) -> BudgetRequestInsights:
    """Read Lens insights for the entity on this request as a proxy admin."""
    result: Final = await _transaction(hierarchy, lambda store: _get(store, request_id))
    return await fetch_budget_request_insights(Entity(result.entity_type, result.entity_id), identity, client)


@router.get("/{request_id}/chart.png")
async def get_budget_increase_chart(
    request_id: str,
    _actor: _Actor,
    hierarchy: _Hierarchy,
) -> Response:
    """Render an on-demand usage chart PNG for the request without persisting blobs in Postgres."""

    async def read_chart_request(store: CustomerHierarchyStore) -> SmartBudgetIncreaseRequest:
        request: Final = await _get(store, request_id)
        entity: Final = Entity(request.entity_type, request.entity_id)
        figures, caps = await load_current_budget_figures(
            _db(store),
            (entity,),
            extra_budget_ids=frozenset((request.requested_budget_id,)),
        )
        return _with_figures(
            request,
            figures.get(entity, (None, None)),
            caps.get(request.requested_budget_id),
        )

    result: Final = await _transaction(hierarchy, read_chart_request)
    chart_cap: Final = (
        result.current_max_budget if result.current_max_budget is not None else (result.requested_max_budget or 0.0)
    )
    chart_png: Final = render_usage_chart_png(
        UsageChartData(
            entity_label=f"{result.entity_type}:{result.entity_id[:16]}",
            current_spend=result.current_spend or 0.0,
            current_max_budget=chart_cap,
        )
    )
    return Response(content=chart_png, media_type="image/png", headers={"Cache-Control": "no-store"})


def _resolve_approver_channel(
    key_metadata: Mapping[str, object] | None,
    team_metadata: Mapping[str, object] | None,
) -> str | None:
    for meta in (key_metadata or {}, team_metadata or {}):
        for field in ("budget_approval_slack_target", "team_lead_slack_id"):
            raw = meta.get(field)
            if isinstance(raw, str) and raw.strip():
                return raw.strip()
    return None


async def _maybe_notify_liteadmin_for_request(
    req: SmartBudgetIncreaseRequest,
    *,
    key_metadata: Mapping[str, object] | None,
    team_metadata: Mapping[str, object] | None,
    entity_label: str,
    lens_insights: JsonValue = None,
    daily_points: tuple[DailySpendPoint, ...] = (),
    model_slices: tuple[ModelSpendSlice, ...] = (),
    http_client: httpx.AsyncClient | None = None,
) -> bool:
    channel: Final = _resolve_approver_channel(key_metadata, team_metadata)
    if channel is None:
        return False
    current_spend: Final = req.current_spend or 0.0
    requested_cap: Final = req.requested_max_budget or 0.0
    current_cap: Final = req.current_max_budget if req.current_max_budget is not None else requested_cap
    chart_png: Final = render_usage_chart_png(
        UsageChartData(
            entity_label=entity_label,
            current_spend=current_spend,
            current_max_budget=current_cap,
            daily_points=daily_points,
            model_slices=model_slices,
        )
    )
    card: Final = build_liteadmin_card_payload(
        request_id=req.request_id,
        entity_type=req.entity_type,
        entity_label=entity_label,
        submitted_by=req.submitted_by,
        justification=req.justification,
        current_spend=current_spend,
        current_max_budget=current_cap,
        requested_max_budget=requested_cap,
        lens_insights=lens_insights if isinstance(lens_insights, dict) else None,
    )
    return await notify_liteadmin(
        channel=channel,
        request_id=req.request_id,
        payload=card,
        chart_png=chart_png,
        http_client=http_client,
    )
