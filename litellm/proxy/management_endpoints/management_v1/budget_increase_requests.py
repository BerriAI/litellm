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
from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter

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
from litellm.router import Router
from litellm.types.proxy.management_endpoints.management_v1 import ListResponse

from .budget_request_entities import Entity, EntityType
from .budget_request_insights import BudgetRequestInsights, fetch_budget_request_insights, lens_http_client
from .common import MANAGEMENT_V1_PREFIX
from .customers import customer_actor, get_customer_hierarchy, get_user_api_key_cache, list_response, resolve

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction

router: Final = APIRouter(prefix=f"{MANAGEMENT_V1_PREFIX}/budget_increase_requests", tags=["budget management"])

_Status: TypeAlias = Literal["pending_review", "approved", "denied", "autorouter_assigned"]
_Decision: TypeAlias = Literal["approved", "denied", "autorouter_assigned"]
_EntityId: TypeAlias = Annotated[str, StringConstraints(min_length=1, max_length=256)]
_Actor: TypeAlias = Annotated[str, Depends(customer_actor)]
_Caller: TypeAlias = Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)]
_Hierarchy: TypeAlias = Annotated[CustomerHierarchy, Depends(get_customer_hierarchy)]
_Cache: TypeAlias = Annotated[UserApiKeyCache, Depends(get_user_api_key_cache)]
_T = TypeVar("_T")


class BudgetIncreaseSubmission(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    entity_type: EntityType
    entity_id: _EntityId
    requested_max_budget: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    justification: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
    current_max_budget: Annotated[float | None, Field(ge=0, allow_inf_nan=False)] = None
    current_spend: Annotated[float | None, Field(ge=0, allow_inf_nan=False)] = None


class SmartBudgetIncreaseRequest(BudgetIncreaseSubmission):
    request_id: str
    status: _Status
    submitted_by: str
    submitted_at: datetime
    reviewed_by: str | None = None
    reviewed_at: datetime | None = None
    denial_reason: str | None = None
    autorouter_model: str | None = None


class AutorouterAssignment(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    autorouter_model: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=256)]


class BudgetIncreaseDenial(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    reason: Annotated[str | None, Field(max_length=4000)] = None


class BudgetIncreaseApproval(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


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


async def _submit(
    store: CustomerHierarchyStore, body: BudgetIncreaseSubmission, submitted_by: str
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
    current: Final = await entity.load(db)
    row: Final = await table.create(
        data={
            **body.model_dump(),
            "current_max_budget": await entity.current_max_budget(db, current),
            "current_spend": current.spend,
            "request_id": str(uuid4()),
            "status": "pending_review",
            "submitted_by": submitted_by,
            "submitted_at": store.now,
        }
    )
    return SmartBudgetIncreaseRequest.model_validate(row, from_attributes=True)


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
    return Page(data=_REQUESTS.validate_python(rows, from_attributes=True), total_count=await table.count(where=where))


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
    assignment: AutorouterAssignment | None = None,
    llm_router: "Router | None" = None,
) -> tuple[SmartBudgetIncreaseRequest, tuple[str, ...]]:
    claimed: Final = await _table(store).update_many(
        where={"request_id": request_id, "status": "pending_review"},
        data={
            "status": decision,
            "reviewed_by": actor,
            "reviewed_at": store.now,
            "denial_reason": denial_reason,
            "autorouter_model": assignment.autorouter_model if assignment is not None else None,
        },
    )
    result: Final = await _get(store, request_id)
    if claimed != 1:
        raise HTTPException(409, "Budget increase request has already been decided")
    if decision == "denied":
        return result, ()
    entity: Final = Entity(result.entity_type, result.entity_id)
    row: Final = await entity.load(_db(store))
    if decision == "approved":
        await entity.approve_budget(_db(store), row, result.requested_max_budget, actor)
    elif assignment is not None:
        await entity.assign_autorouter(_db(store), row, llm_router, assignment.autorouter_model)
    return result, entity.cache_keys(row)


def get_budget_request_router() -> "Router | None":
    from litellm.proxy.proxy_server import llm_router

    return llm_router


@router.post("", status_code=201, response_model=SmartBudgetIncreaseRequest)
@management_endpoint_span_wrapper
async def submit_budget_increase_request(
    body: BudgetIncreaseSubmission, user_api_key_dict: _Caller, hierarchy: _Hierarchy
) -> SmartBudgetIncreaseRequest:
    """Submit a budget increase request. For a key, use the stored token hash as its entity ID."""
    Entity(body.entity_type, body.entity_id).authorize_submission(user_api_key_dict)
    return await _transaction(
        hierarchy, lambda store: _submit(store, body, user_api_key_dict.user_id or user_api_key_dict.key_alias or "key")
    )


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
    """Approve a pending request and raise its entity's budget cap as a proxy admin."""
    result, keys = await _transaction(hierarchy, lambda store: _decide(store, request_id, actor, "approved"))
    await evict_and_broadcast(keys, cache)
    return result


@router.post("/{request_id}/assign_autorouter", response_model=SmartBudgetIncreaseRequest)
@management_endpoint_span_wrapper
async def assign_budget_request_autorouter(
    request_id: str,
    body: AutorouterAssignment,
    actor: _Actor,
    hierarchy: _Hierarchy,
    cache: _Cache,
    llm_router: Annotated[Router | None, Depends(get_budget_request_router)],
) -> SmartBudgetIncreaseRequest:
    """Grant access to an existing Autorouter without changing the entity's cap."""
    result, keys = await _transaction(
        hierarchy,
        lambda store: _decide(store, request_id, actor, "autorouter_assigned", assignment=body, llm_router=llm_router),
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
