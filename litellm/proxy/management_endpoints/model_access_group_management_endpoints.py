"""
Allow proxy admin to manage model access groups

Endpoints here:
- POST /access_group/new - Create a new access group with multiple model names
- GET /access_group/list - List every access group
- GET /access_group/{access_group}/info - Read one access group, including its budget
- PUT /access_group/{access_group}/update - Replace an access group's deployments
- DELETE /access_group/{access_group}/delete - Delete an access group and its budget
- GET /access_group/{access_group}/budget - Read an access group's shared budget and spend
- PUT /access_group/{access_group}/budget - Set or replace an access group's shared budget
- DELETE /access_group/{access_group}/budget - Clear an access group's shared budget
"""

import asyncio
import contextlib
import itertools
import json
import time
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Final, Protocol

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, TypeAdapter
from typing_extensions import ReadOnly, TypedDict

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import as_object_list, json_contains, require_attributes
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.config_sync_pubsub import publish_model_rows_written
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.db.routing_prisma_wrapper import WriterPinnedClient, writer_wrapper
from litellm.proxy.management_endpoints.common_utils import validate_budget_duration

# Clear cache and reload models to pick up the access group changes
from litellm.proxy.management_endpoints.model_management_endpoints import (
    clear_cache,
    live_model_ids_snapshot,
    model_info_as_mapping,
    reload_serving_verdict,
)
from litellm.proxy.management_helpers.utils import handle_budget_for_entity
from litellm.proxy.utils import PrismaClient
from litellm.redis.stores.auth_cache import AuthObject
from litellm.repositories.chunked_in import find_many_in
from litellm.repositories.model_access_group_budget_repository import ModelAccessGroupBudgetRepository
from litellm.repositories.model_repository import ModelRepository
from litellm.types.proxy.auth.user_api_key_auth import user_api_key_has_admin_view
from litellm.types.proxy.management_endpoints.model_management_endpoints import (
    AccessGroupBudget,
    AccessGroupBudgetRequest,
    AccessGroupBudgetResponse,
    AccessGroupInfo,
    DeleteAccessGroupBudgetResponse,
    DeleteModelGroupResponse,
    ListAccessGroupsResponse,
    NewModelGroupRequest,
    NewModelGroupResponse,
    UpdateModelGroupRequest,
)

if TYPE_CHECKING:
    from litellm import Router

router: Final = APIRouter(tags=["model management"])

_AUTH_DEPENDENCIES: Final = (Depends(user_api_key_auth),)


class _ErrorDetail(TypedDict):
    error: ReadOnly[str]


class _ModelAccessGroupWhere(TypedDict):
    access_group_name: ReadOnly[str]


class _BudgetInclude(TypedDict):
    litellm_budget_table: ReadOnly[bool]


class _ModelAccessGroupBudgetCreate(TypedDict):
    access_group_name: ReadOnly[str]
    budget_id: ReadOnly[str | None]
    created_by: ReadOnly[str]
    updated_by: ReadOnly[str]


class _ModelAccessGroupBudgetUpdate(TypedDict):
    budget_id: ReadOnly[str | None]
    updated_by: ReadOnly[str]


class _ModelAccessGroupBudgetUpsert(TypedDict):
    create: ReadOnly[_ModelAccessGroupBudgetCreate]
    update: ReadOnly[_ModelAccessGroupBudgetUpdate]


def _http_error(status_code: int, message: str) -> HTTPException:
    detail: Final[_ErrorDetail] = {"error": message}
    return HTTPException(status_code=status_code, detail=detail)


class _AppendableAccessGroups(Protocol):
    def append(self, value: str, /) -> None: ...


class _RemovableAccessGroups(Protocol):
    def remove(self, value: str, /) -> None: ...


class _DeploymentRow(Protocol):
    @property
    def model_id(self) -> str: ...

    @property
    def model_name(self) -> str: ...

    @property
    def model_info(self) -> object: ...


class _ModelTableClient(Protocol):
    async def find_many(self, *, where: Mapping[str, object] | None = None) -> Sequence[_DeploymentRow]: ...

    async def find_unique(self, *, where: Mapping[str, object]) -> _DeploymentRow | None: ...

    async def update(self, *, where: Mapping[str, object], data: Mapping[str, object]) -> object: ...


class _ModelTableBatchActions(Protocol):
    def update(self, *, where: Mapping[str, object], data: Mapping[str, object]) -> None: ...


class _ModelTableBatch(Protocol):
    @property
    def litellm_proxymodeltable(self) -> _ModelTableBatchActions: ...


class _ModelTableTxActions(Protocol):
    async def find_many(self) -> Sequence[_DeploymentRow]: ...


class _ModelTableTx(Protocol):
    @property
    def litellm_proxymodeltable(self) -> _ModelTableTxActions: ...

    async def query_raw(self, query: str, *args: object) -> object: ...

    def batch_(self) -> contextlib.AbstractAsyncContextManager[_ModelTableBatch]: ...


class _BudgetRow(Protocol):
    @property
    def budget_id(self) -> str: ...

    @property
    def max_budget(self) -> float | None: ...

    @property
    def soft_budget(self) -> float | None: ...

    @property
    def budget_duration(self) -> str | None: ...

    @property
    def budget_reset_at(self) -> datetime | None: ...


class _ModelAccessGroupBudgetRow(Protocol):
    @property
    def access_group_name(self) -> str: ...

    @property
    def spend(self) -> float: ...

    @property
    def budget_id(self) -> str | None: ...

    @property
    def litellm_budget_table(self) -> _BudgetRow | None: ...


class _ModelAccessGroupBudgetTableClient(Protocol):
    async def find_unique(
        self, *, where: Mapping[str, object], include: Mapping[str, object] | None = None
    ) -> _ModelAccessGroupBudgetRow | None: ...

    async def upsert(
        self,
        *,
        where: Mapping[str, object],
        data: Mapping[str, object],
        include: Mapping[str, object] | None = None,
    ) -> _ModelAccessGroupBudgetRow: ...

    async def find_many(
        self, *, include: Mapping[str, object] | None = None
    ) -> Sequence[_ModelAccessGroupBudgetRow]: ...

    async def delete(self, *, where: Mapping[str, object]) -> _ModelAccessGroupBudgetRow | None: ...


def _model_table(prisma_client: PrismaClient) -> _ModelTableClient:
    return ModelRepository(WriterPinnedClient(prisma_client.db)).table


_TRY_LOCK_ACCESS_GROUP: Final = (
    "SELECT pg_try_advisory_xact_lock(hashtext('model_access_group'), hashtext($1)) AS locked"
)
_LOCK_MODEL_ROWS: Final = (
    'SELECT model_id FROM "LiteLLM_ProxyModelTable" WHERE model_id = ANY($1::text[]) '
    "ORDER BY model_id FOR UPDATE SKIP LOCKED"
)
_MEMBERSHIP_TX_TIMEOUT: Final = timedelta(seconds=30)
_LOCK_RETRY_BUDGET_SECONDS: Final = _MEMBERSHIP_TX_TIMEOUT.total_seconds()
_LOCK_RETRY_BACKOFF_SECONDS: Final = (0.05, 0.1, 0.2, 0.4, 0.8)
_LOCK_RETRY_LONGEST_DELAY_SECONDS: Final = 1.0


class _LockedModelRow(BaseModel):
    model_config = ConfigDict(frozen=True)

    model_id: str


_LOCKED_MODEL_ROWS: Final = TypeAdapter(tuple[_LockedModelRow, ...])


class _AccessGroupLock(BaseModel):
    model_config = ConfigDict(frozen=True)

    locked: bool


_ACCESS_GROUP_LOCK: Final = TypeAdapter(tuple[_AccessGroupLock])


def _model_table_tx(prisma_client: PrismaClient) -> contextlib.AbstractAsyncContextManager[_ModelTableTx]:
    return writer_wrapper(prisma_client.db).tx(timeout=_MEMBERSHIP_TX_TIMEOUT)


def _model_access_group_budget_table(prisma_client: PrismaClient) -> _ModelAccessGroupBudgetTableClient:
    return ModelAccessGroupBudgetRepository(prisma_client).table


def _prisma_client_or_500() -> PrismaClient:
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise _http_error(500, "Database not connected.")
    return prisma_client


def _auth_cache() -> UserApiKeyCache:
    from litellm.proxy.proxy_server import user_api_key_cache

    return user_api_key_cache


async def _evict_model_access_group_cache_keys(access_group: str, auth_cache: UserApiKeyCache) -> None:
    """
    Every endpoint that writes an access group budget row must call this, or the budget stays
    unenforced until the TTL expires: auth gates the feature on a cached registry of the groups
    that have a budget row, read cache-first with no freshness check.
    """
    from litellm.proxy.common_utils.cache_invalidation_pubsub import (
        evict_and_broadcast,
    )

    await evict_and_broadcast(
        cache_keys=(AuthObject.model_access_group(access_group).key, AuthObject.model_access_group_registry().key),
        user_api_key_cache=auth_cache,
    )


async def _model_access_group_budget_row(
    access_group: str, prisma_client: PrismaClient
) -> _ModelAccessGroupBudgetRow | None:
    where: Final[_ModelAccessGroupWhere] = {"access_group_name": access_group}
    include: Final[_BudgetInclude] = {"litellm_budget_table": True}
    return await _model_access_group_budget_table(prisma_client).find_unique(where=where, include=include)


async def _model_access_group_budget_rows(
    prisma_client: PrismaClient,
) -> Mapping[str, _ModelAccessGroupBudgetRow]:
    """Every group's budget row in one read, so listing groups does not fan out into one query
    per group."""
    include: Final[_BudgetInclude] = {"litellm_budget_table": True}
    rows: Final = await _model_access_group_budget_table(prisma_client).find_many(include=include)
    return MappingProxyType({row.access_group_name: row for row in rows})


def _with_budget(info: AccessGroupInfo, row: _ModelAccessGroupBudgetRow | None) -> AccessGroupInfo:
    """The group as listed, plus whatever budget hangs off it. A group with no row has spent
    nothing, because clearing a budget drops the row that recorded the spend."""
    return info.model_copy(update={"spend": row.spend if row is not None else 0.0, "budget": _budget_or_none(row)})


def _budget_or_none(row: _ModelAccessGroupBudgetRow | None) -> AccessGroupBudget | None:
    budget: Final = row.litellm_budget_table if row is not None else None
    if budget is None:
        return None
    return AccessGroupBudget(
        budget_id=budget.budget_id,
        max_budget=budget.max_budget,
        soft_budget=budget.soft_budget,
        budget_duration=budget.budget_duration,
        budget_reset_at=budget.budget_reset_at,
    )


def _budget_response(access_group: str, row: _ModelAccessGroupBudgetRow | None) -> AccessGroupBudgetResponse:
    return AccessGroupBudgetResponse(
        access_group=access_group,
        spend=row.spend if row is not None else 0.0,
        budget=_budget_or_none(row),
    )


async def _delete_model_access_group_budget_row(
    access_group: str, prisma_client: PrismaClient, auth_cache: UserApiKeyCache
) -> bool:
    """
    Drop the group's budget row only, matching /tag/delete: the LiteLLM_BudgetTable row survives
    because the link is ON DELETE SET NULL and a budget_id an admin passed in may be shared with
    other entities.

    Evicts unconditionally: a group with no row of its own can still be sitting in the cached
    registry, so skipping the eviction when nothing was deleted would leave that stale.
    """
    where: Final[_ModelAccessGroupWhere] = {"access_group_name": access_group}
    row: Final = await _model_access_group_budget_table(prisma_client).delete(where=where)
    await _evict_model_access_group_cache_keys(access_group, auth_cache)
    return row is not None


async def _raise_404_if_model_access_group_missing(access_group: str, prisma_client: PrismaClient) -> None:
    access_groups_map: Final = await get_all_access_groups_from_db(prisma_client=prisma_client)
    if access_group not in access_groups_map:
        raise _http_error(404, f"Access group '{access_group}' not found")


def validate_models_exist(model_names: Sequence[str], llm_router: "Router | None") -> tuple[bool, Sequence[str]]:
    """
    Validate that all requested model names exist in the router.
    Checks only exact model name matches.

    Returns:
        (all_valid, missing_models)
    """
    if llm_router is None:
        return False, model_names

    router_model_names: Final = frozenset(llm_router.registry().names())
    missing: Final = tuple(m for m in model_names if m not in router_model_names)
    return (not missing, missing)


async def _missing_models_after_read_through(
    model_names: Sequence[str], llm_router: "Router | None"
) -> tuple[str, ...]:
    from litellm.proxy import proxy_server
    from litellm.proxy.common_utils.registry_read_through import (
        model_registry_read_through,
    )

    _, missing = validate_models_exist(model_names=model_names, llm_router=llm_router)
    if not missing:
        return ()
    for name in missing:
        await model_registry_read_through.attempt(name)
    _, still_missing = validate_models_exist(model_names=model_names, llm_router=proxy_server.llm_router)
    return tuple(still_missing)


def add_access_group_to_deployment(model_info: dict[str, object], access_group: str) -> tuple[dict[str, object], bool]:
    """
    Add an access group to a deployment's model_info.

    Args:
        model_info: The model_info dictionary from the deployment
        access_group: The access group name to add

    Returns:
        tuple[dict[str, object], bool]: (updated_model_info, was_modified)
    """
    access_groups: Final = model_info.get("access_groups", [])

    # Check if access group already exists
    if json_contains(access_groups, access_group):
        return model_info, False

    # Add the access group
    require_attributes(access_groups, _AppendableAccessGroups, "append").append(access_group)
    model_info["access_groups"] = access_groups

    return model_info, True


def _raise_http_if_reload_degraded_serving(
    before: frozenset[str],
    written_models: Sequence[tuple[str, object]],
    access_group: str,
    still_desired: frozenset[str] | None,
    live_after: frozenset[str] | None,
) -> None:
    """Same verdict as the model-write endpoints, expressed through this file's
    HTTPException error convention, with the metadata-only obligation: these writes
    change group membership, not the models themselves, so a row that was already not
    serving before the reload is never blamed here; only a model this reload stopped
    serving is reported."""
    missing, collateral = reload_serving_verdict(
        before=before,
        written_models=written_models,
        written_must_serve=False,
        still_desired=still_desired,
        live_after=live_after,
    )
    gone: Final = tuple(dict.fromkeys((*missing, *collateral)))
    if not gone:
        return
    raise HTTPException(
        status_code=500,
        detail={
            "error": (
                f"Access group '{access_group}' was saved to the database, but model id(s) {list(gone)} that "
                "this pod was serving are no longer live after the reload it triggered. Other pods reload on "
                "their own interval. Check server logs for 'Error upserting deployment' for the cause."
            )
        },
    )


async def _tag_deployment_with_access_group(
    model_id: str,
    model_info: object,
    access_group: str,
    prisma_client: PrismaClient,
) -> tuple[str, Mapping[str, object]] | None:
    """Write `access_group` into one deployment's model_info; returns the
    (model_id, updated model_info) pair when a write happened, None when the
    deployment already carried the group."""
    updated_model_info: Final = _model_info_with_access_group(
        model_id=model_id, model_info=model_info, access_group=access_group
    )
    if updated_model_info is None:
        return None
    await _model_table(prisma_client).update(
        where={"model_id": model_id},
        data={"model_info": json.dumps(updated_model_info)},
    )
    verbose_proxy_logger.debug("Updated deployment %s with access group: %s", model_id, access_group)
    return (model_id, updated_model_info)


def _model_info_with_access_group(model_id: str, model_info: object, access_group: str) -> Mapping[str, object] | None:
    updated_model_info, was_modified = add_access_group_to_deployment(
        model_info=dict(_readable_model_info_or_raise(model_id=model_id, model_info=model_info)),
        access_group=access_group,
    )
    return updated_model_info if was_modified else None


def _model_info_without_access_group(
    model_id: str, model_info: object, access_group: str
) -> Mapping[str, object] | None:
    updated_model_info, was_modified = remove_access_group_from_deployment(
        model_info=dict(_readable_model_info_or_raise(model_id=model_id, model_info=model_info)),
        access_group=access_group,
    )
    return updated_model_info if was_modified else None


def _membership_rewrite(deployment: _DeploymentRow, selected: bool, access_group: str) -> Mapping[str, object] | None:
    if selected:
        return _model_info_with_access_group(
            model_id=deployment.model_id, model_info=deployment.model_info, access_group=access_group
        )
    return _model_info_without_access_group(
        model_id=deployment.model_id, model_info=deployment.model_info, access_group=access_group
    )


def _membership_rewrites(
    deployments: Sequence[_DeploymentRow], selected_model_ids: frozenset[str], access_group: str
) -> tuple[tuple[str, Mapping[str, object]], ...]:
    rewrites: Final = (
        (
            deployment.model_id,
            _membership_rewrite(
                deployment=deployment,
                selected=deployment.model_id in selected_model_ids,
                access_group=access_group,
            ),
        )
        for deployment in deployments
    )
    return tuple((model_id, model_info) for model_id, model_info in rewrites if model_info is not None)


def _carries_access_group(model_info: object, access_group: str) -> bool:
    access_groups: Final = (model_info_as_mapping(model_info) or {}).get("access_groups")
    return isinstance(access_groups, list) and access_group in access_groups


def _model_ids_to_lock(
    deployments: Sequence[_DeploymentRow], access_group: str, data: UpdateModelGroupRequest
) -> frozenset[str]:
    selected_model_ids: Final = frozenset(data.model_ids or ())
    selected_model_names: Final = frozenset(() if data.model_ids else data.model_names or ())
    return frozenset(
        deployment.model_id
        for deployment in deployments
        if deployment.model_id in selected_model_ids
        or deployment.model_name in selected_model_names
        or _carries_access_group(deployment.model_info, access_group)
    )


async def _raise_404_unless_the_primary_carries(access_group: str, prisma_client: PrismaClient) -> None:
    if access_group not in _access_groups_of_deployments(await _model_table(prisma_client).find_many()):
        raise _http_error(404, f"Access group '{access_group}' not found")


async def _rewrite_membership_unless_locked(
    prisma_client: PrismaClient, access_group: str, data: UpdateModelGroupRequest
) -> tuple[tuple[_DeploymentRow, ...], tuple[tuple[str, Mapping[str, object]], ...]] | None:
    async with _model_table_tx(prisma_client) as tx:
        (group_lock,) = _ACCESS_GROUP_LOCK.validate_python(await tx.query_raw(_TRY_LOCK_ACCESS_GROUP, access_group))
        if not group_lock.locked:
            return None
        model_ids_to_lock: Final = _model_ids_to_lock(
            deployments=await tx.litellm_proxymodeltable.find_many(), access_group=access_group, data=data
        )
        locked_rows: Final = _LOCKED_MODEL_ROWS.validate_python(
            await tx.query_raw(_LOCK_MODEL_ROWS, sorted(model_ids_to_lock))
        )
        if frozenset(row.model_id for row in locked_rows) != model_ids_to_lock:
            return None
        deployments: Final = tuple(
            deployment
            for deployment in await tx.litellm_proxymodeltable.find_many()
            if deployment.model_id in model_ids_to_lock
        )
        if access_group not in _access_groups_of_deployments(deployments):
            raise HTTPException(
                status_code=404,
                detail={"error": f"Access group '{access_group}' not found"},
            )
        selected_deployments: Final = _selected_deployments_or_400(deployments=deployments, data=data)
        rewrites: Final = _membership_rewrites(
            deployments=deployments,
            selected_model_ids=frozenset(deployment.model_id for deployment in selected_deployments),
            access_group=access_group,
        )
        if rewrites:
            async with tx.batch_() as batch:
                for model_id, model_info in rewrites:
                    batch.litellm_proxymodeltable.update(
                        where={"model_id": model_id}, data={"model_info": json.dumps(model_info)}
                    )
    return selected_deployments, rewrites


def _lock_retry_delays() -> Iterator[float]:
    return itertools.chain(_LOCK_RETRY_BACKOFF_SECONDS, itertools.repeat(_LOCK_RETRY_LONGEST_DELAY_SECONDS))


async def _rewrite_membership_once_unlocked(
    prisma_client: PrismaClient,
    access_group: str,
    data: UpdateModelGroupRequest,
    retry_budget_seconds: float = _LOCK_RETRY_BUDGET_SECONDS,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[tuple[_DeploymentRow, ...], tuple[tuple[str, Mapping[str, object]], ...]]:
    deadline: Final = clock() + retry_budget_seconds
    for delay in _lock_retry_delays():
        if (
            rewritten := await _rewrite_membership_unless_locked(
                prisma_client=prisma_client, access_group=access_group, data=data
            )
        ) is not None:
            return rewritten
        if clock() + delay > deadline:
            break
        await sleep(delay)
    raise _http_error(409, f"Another edit holds access group '{access_group}' or one of its models, try again")


def _readable_model_info_or_raise(model_id: str, model_info: object) -> Mapping[str, object]:
    """These helpers rewrite the model_info column wholesale, so a present-but-unreadable
    value must refuse loudly rather than be silently replaced with a fresh object; an
    absent value stays a legitimate empty start."""
    parsed: Final = model_info_as_mapping(model_info)
    if parsed is None and model_info is not None:
        raise ValueError(f"model_info for deployment {model_id} is not a readable JSON object; refusing to rewrite it")
    return parsed or {}


async def _strip_access_group_from_deployment(
    model_id: str,
    model_info: object,
    access_group: str,
    prisma_client: PrismaClient,
) -> tuple[str, Mapping[str, object]] | None:
    """Remove `access_group` from one deployment's model_info; returns the
    (model_id, updated model_info) pair when a write happened, None when the
    deployment did not carry the group."""
    updated_model_info: Final = _model_info_without_access_group(
        model_id=model_id, model_info=model_info, access_group=access_group
    )
    if updated_model_info is None:
        return None
    await _model_table(prisma_client).update(
        where={"model_id": model_id},
        data={"model_info": json.dumps(updated_model_info)},
    )
    return (model_id, updated_model_info)


async def update_deployments_with_access_group(
    model_names: list[str],
    access_group: str,
    prisma_client: PrismaClient,
) -> tuple[tuple[str, Mapping[str, object]], ...]:
    """
    Update all deployments for the given model names to include the access group.

    Args:
        model_names: List of model names whose deployments should be updated
        access_group: The access group name to add
        prisma_client: Database client

    Returns:
        The (model_id, updated model_info) pair of every deployment actually written,
        so callers can verify each one survived the post-write reload
    """
    deployments: Final = await _model_table(prisma_client).find_many(where={"model_name": {"in": model_names}})
    verbose_proxy_logger.debug("Found %s deployments for model_names: %s", len(deployments), model_names)

    found_names: Final = {deployment.model_name for deployment in deployments}
    for model_name in model_names:
        if model_name not in found_names:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": f"Can't find model '{model_name}' in Database. Access group management is only supported for database models."
                },
            )

    tagged: Final = [
        await _tag_deployment_with_access_group(
            model_id=deployment.model_id,
            model_info=deployment.model_info,
            access_group=access_group,
            prisma_client=prisma_client,
        )
        for deployment in deployments
    ]
    return tuple(pair for pair in tagged if pair is not None)


async def update_specific_deployments_with_access_group(
    model_ids: list[str],
    access_group: str,
    prisma_client: PrismaClient,
) -> tuple[tuple[str, Mapping[str, object]], ...]:
    """
    Update specific deployments (by model_id) to include the access group.

    Unlike update_deployments_with_access_group which tags ALL deployments sharing
    a model_name, this function only tags the specific deployments identified by
    their unique model_id. Returns the (model_id, updated model_info) pair of every
    deployment actually written.
    """
    verbose_proxy_logger.debug("Updating specific deployment model_ids: %s", model_ids)
    tagged: Final = [
        await _tag_deployment_with_access_group(
            model_id=model_id,
            model_info=(await _find_deployment_or_400(model_id=model_id, prisma_client=prisma_client)),
            access_group=access_group,
            prisma_client=prisma_client,
        )
        for model_id in model_ids
    ]
    return tuple(pair for pair in tagged if pair is not None)


def _selected_deployments_or_400(
    deployments: Sequence[_DeploymentRow], data: UpdateModelGroupRequest
) -> tuple[_DeploymentRow, ...]:
    if data.model_ids:
        known_model_ids: Final = frozenset(deployment.model_id for deployment in deployments)
        unknown_model_id: Final = next(
            (model_id for model_id in data.model_ids if model_id not in known_model_ids), None
        )
        if unknown_model_id is not None:
            raise HTTPException(
                status_code=400,
                detail={"error": f"Deployment with model_id '{unknown_model_id}' not found in Database."},
            )
        selected_model_ids: Final = frozenset(data.model_ids)
        return tuple(deployment for deployment in deployments if deployment.model_id in selected_model_ids)
    model_names: Final = data.model_names or ()
    known_model_names: Final = frozenset(deployment.model_name for deployment in deployments)
    unknown_model_name: Final = next((name for name in model_names if name not in known_model_names), None)
    if unknown_model_name is not None:
        raise HTTPException(
            status_code=400,
            detail={
                "error": f"Can't find model '{unknown_model_name}' in Database. Access group management is only supported for database models."
            },
        )
    selected_model_names: Final = frozenset(model_names)
    return tuple(deployment for deployment in deployments if deployment.model_name in selected_model_names)


def _model_names_of(deployments: Sequence[_DeploymentRow]) -> tuple[str, ...]:
    return tuple(sorted(frozenset(deployment.model_name for deployment in deployments)))


async def _find_deployment_or_400(model_id: str, prisma_client: PrismaClient) -> object:
    deployment: Final = await _model_table(prisma_client).find_unique(where={"model_id": model_id})
    if deployment is None:
        raise HTTPException(
            status_code=400,
            detail={"error": f"Deployment with model_id '{model_id}' not found in Database."},
        )
    return deployment.model_info


def remove_access_group_from_deployment(
    model_info: dict[str, object], access_group: str
) -> tuple[dict[str, object], bool]:
    """
    Remove an access group from a deployment's model_info.

    Args:
        model_info: The model_info dictionary from the deployment
        access_group: The access group name to remove

    Returns:
        tuple[dict[str, object], bool]: (updated_model_info, was_modified)
    """
    access_groups: Final = model_info.get("access_groups", [])

    # Check if access group exists
    if not json_contains(access_groups, access_group):
        return model_info, False

    # Remove the access group
    require_attributes(access_groups, _RemovableAccessGroups, "remove").remove(access_group)
    model_info["access_groups"] = access_groups

    return model_info, True


async def get_all_access_groups_from_db(
    prisma_client: PrismaClient,
) -> dict[str, AccessGroupInfo]:
    """
    Get all access groups from the database.

    Returns:
        Dict[str, AccessGroupInfo]: Dictionary mapping access_group name to info
    """
    return dict(_access_groups_of_deployments(await ModelRepository(prisma_client).table.find_many()))


@dataclass(frozen=True, slots=True)
class _ConfigMembership:
    model_id: str
    model_name: str
    model_info: Mapping[str, object]


def _config_memberships(router: "Router") -> Iterator[_ConfigMembership]:
    for row in router.registry().deployments(source="config"):
        if not (info := model_info_as_mapping(row.get("model_info"))):
            continue
        if not isinstance(model_id := info.get("id"), str) or not isinstance(name := row.get("model_name"), str):
            continue
        if groups := as_object_list(info.get("access_groups")):
            yield _ConfigMembership(model_id, name, {"access_groups": tuple(g for g in groups if isinstance(g, str))})


def _router_in_scope(scope: str | None, caller: UserAPIKeyAuth, router: "Router | None") -> "Router | None":
    if scope is not None and scope != "expand":
        raise _http_error(400, f"Invalid scope parameter. Only 'expand' is currently supported. Received: {scope}")
    return router if scope == "expand" and user_api_key_has_admin_view(caller) else None


async def _access_groups_in_scope(
    prisma_client: PrismaClient, router: "Router | None"
) -> Mapping[str, AccessGroupInfo]:
    if router is None:
        return await get_all_access_groups_from_db(prisma_client)
    stored: Final = await ModelRepository(prisma_client).table.find_many()
    stored_ids: Final = frozenset(row.model_id for row in stored)
    config: Final = {row.model_id: row for row in _config_memberships(router) if row.model_id not in stored_ids}
    return _access_groups_of_deployments((*stored, *config.values()), stored_ids=stored_ids)


def _access_groups_of_deployments(
    deployments: Sequence[_DeploymentRow], *, stored_ids: frozenset[str] | None = None
) -> Mapping[str, AccessGroupInfo]:
    members_by_group: Final[dict[str, list[tuple[str, str]]]] = {}

    for deployment in deployments:
        model_info = deployment.model_info or {}
        access_groups = model_info.get(  # pyright: ignore[reportAttributeAccessIssue]  # Json reads back as a dict
            "access_groups", []
        )
        model_name = deployment.model_name

        for access_group in access_groups:
            if access_group not in members_by_group:
                members_by_group[access_group] = []

            members_by_group[access_group].append((deployment.model_id, model_name))

    # Convert to AccessGroupInfo objects
    return {
        access_group: AccessGroupInfo(
            access_group=access_group,
            model_names=sorted({name for _, name in members}),
            deployment_count=len(members) if stored_ids is None else len({model_id for model_id, _ in members}),
            budget_writable=stored_ids is None or any(model_id in stored_ids for model_id, _ in members),
        )
        for access_group, members in members_by_group.items()
    }


def _validate_access_group_name(access_group: str) -> None:
    if not access_group or not access_group.strip():
        raise HTTPException(
            status_code=400,
            detail={"error": "access_group is required and cannot be empty"},
        )
    if any(segment in {"", ".", ".."} for segment in access_group.split("/")):
        raise HTTPException(
            status_code=400,
            detail={
                "error": (
                    "access_group cannot start or end with '/', contain '//', or include '.' or '..' path segments"
                )
            },
        )


@router.post(
    "/access_group/new",
    dependencies=_AUTH_DEPENDENCIES,
    response_model=NewModelGroupResponse,
)
async def create_model_group(
    data: NewModelGroupRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
):
    """
    Create a new access group containing multiple model names.
    
    An access group is a named collection of model groups that can be referenced
    by teams/keys for simplified access control.
    
    Example:
    ```bash
    curl -X POST 'http://localhost:4000/access_group/new' \\
      -H "Authorization: Bearer $LITELLM_MASTER_KEY" \\
      -H 'Content-Type: application/json' \\
      -d '{
        "access_group": "production-models",
        "model_names": ["gpt-4", "claude-3-opus", "gemini-pro"]
      }'
    ```
    
    Parameters:
    - access_group: str - The access group name (e.g., "production-models")
    - model_names: List[str] - List of existing model groups to include
    
    Returns:
    - NewModelGroupResponse with the created access group details
    
    Raises:
    - HTTPException 400: If any model names don't exist
    - HTTPException 500: If database operations fail
    """
    from litellm.proxy.proxy_server import (
        llm_router,
        prisma_client,
    )

    verbose_proxy_logger.debug("Creating access group: %s with models: %s", data.access_group, data.model_names)

    _validate_access_group_name(data.access_group)

    # Validation: Check that at least one of model_names or model_ids is provided
    has_model_names: Final = data.model_names and len(data.model_names) > 0
    has_model_ids: Final = data.model_ids and len(data.model_ids) > 0

    if not has_model_names and not has_model_ids:
        raise HTTPException(
            status_code=400,
            detail={"error": "Either model_names or model_ids must be provided and non-empty"},
        )

    # If model_ids is provided, use it (more precise targeting)
    use_model_ids: Final = has_model_ids

    # Validate model_names exist in router (only if using model_names path)
    if not use_model_ids and has_model_names:
        assert data.model_names is not None
        missing_models: Final = await _missing_models_after_read_through(
            model_names=data.model_names,
            llm_router=llm_router,
        )

        if missing_models:
            raise HTTPException(
                status_code=400,
                detail={"error": f"Model(s) not found: {', '.join(missing_models)}"},
            )

    # Check if database is connected
    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": "Database not connected. Cannot create access group."},
        )

    try:
        # Check if access group already exists
        existing_access_groups: Final = await get_all_access_groups_from_db(prisma_client=prisma_client)

        if data.access_group in existing_access_groups:
            raise HTTPException(
                status_code=409,
                detail={
                    "error": f"Access group '{data.access_group}' already exists. Use PUT /access_group/{data.access_group}/update to modify it."
                },
            )

        applied_model_names: Final = (
            list(_model_names_of(await find_many_in(_model_table(prisma_client), "model_id", data.model_ids)))
            if data.model_ids
            else data.model_names
        )

        # Update deployments using the appropriate method
        if use_model_ids:
            assert data.model_ids is not None
            updated_pairs = await update_specific_deployments_with_access_group(
                model_ids=data.model_ids,
                access_group=data.access_group,
                prisma_client=prisma_client,
            )
        else:
            assert data.model_names is not None
            updated_pairs = await update_deployments_with_access_group(
                model_names=data.model_names,
                access_group=data.access_group,
                prisma_client=prisma_client,
            )
        models_updated: Final = len(updated_pairs)

        live_before_reload: Final = live_model_ids_snapshot()

        reload_outcome: Final = await clear_cache()
        _raise_http_if_reload_degraded_serving(
            before=live_before_reload,
            written_models=updated_pairs,
            access_group=data.access_group,
            still_desired=reload_outcome.still_desired,
            live_after=reload_outcome.live_after,
        )

        verbose_proxy_logger.info(
            "Successfully created access group '%s' with %s models updated", data.access_group, models_updated
        )

        return NewModelGroupResponse(
            access_group=data.access_group,
            model_names=applied_model_names,
            model_ids=data.model_ids,
            models_updated=models_updated,
        )

    except HTTPException:
        raise
    except Exception as e:
        verbose_proxy_logger.exception("Error creating access group '%s': %s", data.access_group, e)
        raise HTTPException(
            status_code=500,
            detail={"error": f"Failed to create access group: {e}"},
        )


@router.get(
    "/access_group/list",
    dependencies=_AUTH_DEPENDENCIES,
    response_model=ListAccessGroupsResponse,
)
async def list_access_groups(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    scope: str | None = None,
):
    """
    List all access groups.
    
    Returns a list of all access groups with their model names, deployment counts, shared budget
    and the spend drawn against it.
    
    Example:
    ```bash
    curl -X GET 'http://localhost:4000/access_group/list' \\
      -H "Authorization: Bearer $LITELLM_MASTER_KEY"
    ```
    
    Parameters:
    - scope: Optional[str] - Only 'expand' is supported. For proxy admins and view-only admins it adds the
      deployments defined in config.yaml, which are left out by default
    
    Returns:
    - ListAccessGroupsResponse with all access groups
    
    Raises:
    - HTTPException 400: If scope is anything other than 'expand'
    """
    from litellm.proxy.proxy_server import llm_router, prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": "Database not connected."},
        )

    router_in_scope: Final = _router_in_scope(scope, user_api_key_dict, llm_router)

    try:
        access_groups_map: Final = await _access_groups_in_scope(prisma_client, router_in_scope)
        budget_rows: Final = await _model_access_group_budget_rows(prisma_client)

        access_groups_list: Final = sorted(
            (_with_budget(info, budget_rows.get(info.access_group)) for info in access_groups_map.values()),
            key=lambda group: group.access_group,
        )

        return ListAccessGroupsResponse(access_groups=access_groups_list)

    except Exception as e:
        verbose_proxy_logger.exception("Error listing access groups: %s", e)
        raise HTTPException(
            status_code=500,
            detail={"error": f"Failed to list access groups: {e}"},
        )


@router.get(
    "/access_group/{access_group:path}/info",
    dependencies=_AUTH_DEPENDENCIES,
    response_model=AccessGroupInfo,
)
async def get_access_group_info(
    access_group: str,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    scope: str | None = None,
):
    """
    Get information about a specific access group.
    
    Example:
    ```bash
    curl -X GET 'http://localhost:4000/access_group/production-models/info' \\
      -H "Authorization: Bearer $LITELLM_MASTER_KEY"
    ```
    
    Parameters:
    - access_group: str - The access group name (URL path parameter)
    - scope: Optional[str] - Only 'expand' is supported. For proxy admins and view-only admins it adds the
      deployments defined in config.yaml, which are left out by default
    
    Returns:
    - AccessGroupInfo with the access group details, its shared budget and its spend
    
    Raises:
    - HTTPException 400: If scope is anything other than 'expand'
    - HTTPException 404: If access group not found
    """
    from litellm.proxy.proxy_server import llm_router, prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": "Database not connected."},
        )

    router_in_scope: Final = _router_in_scope(scope, user_api_key_dict, llm_router)

    try:
        access_groups_map: Final = await _access_groups_in_scope(prisma_client, router_in_scope)

        if access_group not in access_groups_map:
            raise HTTPException(
                status_code=404,
                detail={"error": f"Access group '{access_group}' not found"},
            )

        return _with_budget(
            access_groups_map[access_group],
            await _model_access_group_budget_row(access_group, prisma_client),
        )

    except HTTPException:
        raise
    except Exception as e:
        verbose_proxy_logger.exception("Error getting access group info for '%s': %s", access_group, e)
        raise HTTPException(
            status_code=500,
            detail={"error": f"Failed to get access group info: {e}"},
        )


@router.put(
    "/access_group/{access_group:path}/update",
    dependencies=_AUTH_DEPENDENCIES,
    response_model=NewModelGroupResponse,
)
async def update_access_group(
    access_group: str,
    data: UpdateModelGroupRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
):
    """
    Update an access group's model names.
    
    This will:
    1. Add the access group to all deployments for the new model_names list
    2. Remove the access group from every other deployment
    
    Example:
    ```bash
    curl -X PUT 'http://localhost:4000/access_group/production-models/update' \\
      -H "Authorization: Bearer $LITELLM_MASTER_KEY" \\
      -H 'Content-Type: application/json' \\
      -d '{
        "model_names": ["gpt-4", "claude-3-sonnet"]
      }'
    ```
    
    Parameters:
    - access_group: str - The access group name (URL path parameter)
    - model_names: List[str] - New list of model groups to include
    
    Returns:
    - NewModelGroupResponse with the updated access group details
    
    Raises:
    - HTTPException 400: If any model names don't exist
    - HTTPException 404: If access group not found
    - HTTPException 409: If another edit holds the group or one of its models for 30 s
    """
    from litellm.proxy.proxy_server import llm_router, prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": "Database not connected."},
        )

    verbose_proxy_logger.debug("Updating access group: %s with models: %s", access_group, data.model_names)

    # Validation: Check that at least one of model_names or model_ids is provided
    has_model_names: Final = data.model_names and len(data.model_names) > 0
    has_model_ids: Final = data.model_ids and len(data.model_ids) > 0

    if not has_model_names and not has_model_ids:
        raise HTTPException(
            status_code=400,
            detail={"error": "Either model_names or model_ids must be provided and non-empty"},
        )

    try:
        await _raise_404_unless_the_primary_carries(access_group=access_group, prisma_client=prisma_client)
    except HTTPException:
        raise
    except Exception as e:
        raise _http_error(500, f"Failed to check access group existence: {e}")

    if not has_model_ids and has_model_names:
        assert data.model_names is not None
        missing_models: Final = await _missing_models_after_read_through(
            model_names=data.model_names,
            llm_router=llm_router,
        )

        if missing_models:
            raise HTTPException(
                status_code=400,
                detail={"error": f"Model(s) not found: {', '.join(missing_models)}"},
            )

    try:
        selected_deployments, rewrites = await _rewrite_membership_once_unlocked(
            prisma_client=prisma_client, access_group=access_group, data=data
        )
        if rewrites:
            await publish_model_rows_written(tuple(model_id for model_id, _ in rewrites))
        models_updated: Final = len(selected_deployments)

        # Clear cache and reload models to pick up the access group changes
        live_before_reload: Final = live_model_ids_snapshot()
        reload_outcome: Final = await clear_cache()
        _raise_http_if_reload_degraded_serving(
            before=live_before_reload,
            written_models=rewrites,
            access_group=access_group,
            still_desired=reload_outcome.still_desired,
            live_after=reload_outcome.live_after,
        )

        verbose_proxy_logger.info(
            "Successfully updated access group '%s' with %s models updated", access_group, models_updated
        )

        return NewModelGroupResponse(
            access_group=access_group,
            model_names=list(_model_names_of(selected_deployments)) if has_model_ids else data.model_names,
            model_ids=data.model_ids,
            models_updated=models_updated,
        )

    except HTTPException:
        raise
    except Exception as e:
        verbose_proxy_logger.exception("Error updating access group '%s': %s", access_group, e)
        raise HTTPException(
            status_code=500,
            detail={"error": f"Failed to update access group: {e}"},
        )


@router.delete(
    "/access_group/{access_group:path}/delete",
    dependencies=_AUTH_DEPENDENCIES,
    response_model=DeleteModelGroupResponse,
)
async def delete_access_group(
    access_group: str,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    auth_cache: Annotated[UserApiKeyCache, Depends(_auth_cache)],
):
    """
    Delete an access group.
    
    Removes the access group from all deployments that have it.
    
    Example:
    ```bash
    curl -X DELETE 'http://localhost:4000/access_group/production-models/delete' \\
      -H "Authorization: Bearer $LITELLM_MASTER_KEY"
    ```
    
    Parameters:
    - access_group: str - The access group name (URL path parameter)
    
    Returns:
    - DeleteModelGroupResponse with deletion details
    
    Raises:
    - HTTPException 404: If access group not found
    """
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": "Database not connected."},
        )

    verbose_proxy_logger.debug("Deleting access group: %s", access_group)

    # Validation: Check if access group exists
    try:
        access_groups_map: Final = await get_all_access_groups_from_db(prisma_client=prisma_client)
        if access_group not in access_groups_map:
            raise HTTPException(
                status_code=404,
                detail={"error": f"Access group '{access_group}' not found"},
            )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail={"error": f"Failed to check access group existence: {e}"},
        )

    try:
        # Remove access group from all DB deployments (skip config models)
        all_deployments: Final = await _model_table(prisma_client).find_many()

        removed: Final = [
            await _strip_access_group_from_deployment(
                model_id=deployment.model_id,
                model_info=deployment.model_info,
                access_group=access_group,
                prisma_client=prisma_client,
            )
            for deployment in all_deployments
        ]
        removed_pairs: Final = tuple(pair for pair in removed if pair is not None)
        models_updated: Final = len(removed_pairs)

        # Budget last, deliberately: failing here strands a budget row for a group already on no
        # deployment (clutter), where the reverse order can leave a live group enforcing nothing.
        # The LiteLLM_BudgetTable row it linked is left alone, as /tag/delete leaves a tag's.
        await _delete_model_access_group_budget_row(
            access_group=access_group, prisma_client=prisma_client, auth_cache=auth_cache
        )

        # Clear cache and reload models to pick up the access group changes
        live_before_reload: Final = live_model_ids_snapshot()
        reload_outcome: Final = await clear_cache()
        _raise_http_if_reload_degraded_serving(
            before=live_before_reload,
            written_models=removed_pairs,
            access_group=access_group,
            still_desired=reload_outcome.still_desired,
            live_after=reload_outcome.live_after,
        )

        verbose_proxy_logger.info(
            "Successfully deleted access group '%s' from %s deployments", access_group, models_updated
        )

        return DeleteModelGroupResponse(
            access_group=access_group,
            models_updated=models_updated,
            message=f"Access group '{access_group}' deleted successfully",
        )

    except HTTPException:
        raise
    except Exception as e:
        verbose_proxy_logger.exception("Error deleting access group '%s': %s", access_group, e)
        raise HTTPException(
            status_code=500,
            detail={"error": f"Failed to delete access group: {e}"},
        )


@router.get(
    "/access_group/{access_group:path}/budget",
    dependencies=_AUTH_DEPENDENCIES,
    response_model=AccessGroupBudgetResponse,
)
async def get_access_group_budget(
    access_group: str,
) -> AccessGroupBudgetResponse:
    """
    Get the shared budget of an access group, and the spend drawn against it.

    Example:
    ```bash
    curl -X GET 'http://localhost:4000/access_group/production-models/budget' \\
      -H "Authorization: Bearer $LITELLM_MASTER_KEY"
    ```

    Parameters:
    - access_group: str - The access group name (URL path parameter)

    Returns:
    - AccessGroupBudgetResponse; budget is null when the group has no budget set

    Raises:
    - HTTPException 404: If access group not found
    """
    prisma_client: Final = _prisma_client_or_500()
    await _raise_404_if_model_access_group_missing(access_group=access_group, prisma_client=prisma_client)

    return _budget_response(
        access_group=access_group,
        row=await _model_access_group_budget_row(access_group, prisma_client),
    )


@router.put(
    "/access_group/{access_group:path}/budget",
    dependencies=_AUTH_DEPENDENCIES,
    response_model=AccessGroupBudgetResponse,
)
async def set_access_group_budget(
    access_group: str,
    data: AccessGroupBudgetRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    auth_cache: Annotated[UserApiKeyCache, Depends(_auth_cache)],
) -> AccessGroupBudgetResponse:
    """
    Set or replace the shared budget of an access group. Idempotent.

    Every key that can reach a model in the group draws from this one budget.

    Example:
    ```bash
    curl -X PUT 'http://localhost:4000/access_group/production-models/budget' \\
      -H "Authorization: Bearer $LITELLM_MASTER_KEY" \\
      -H 'Content-Type: application/json' \\
      -d '{
        "max_budget": 100.0,
        "budget_duration": "30d"
      }'
    ```

    Parameters:
    - access_group: str - The access group name (URL path parameter)
    - max_budget: Optional[float] - Requests fail once the group's shared spend exceeds this
    - soft_budget: Optional[float] - Fires an alert when reached; requests still succeed
    - budget_duration: Optional[str] - Frequency of resetting the group's spend (e.g. '30d')
    - budget_id: Optional[str] - Link an existing budget instead of creating one

    Returns:
    - AccessGroupBudgetResponse with the stored budget and current spend

    Raises:
    - HTTPException 400: If no budget field is given, or budget_duration cannot be parsed
    - HTTPException 404: If access group not found
    """
    from litellm.proxy.proxy_server import litellm_proxy_admin_name

    prisma_client: Final = _prisma_client_or_500()
    if not data.model_dump(exclude_none=True):
        raise _http_error(400, "One of max_budget, soft_budget, budget_duration or budget_id is required")
    validate_budget_duration(data.budget_duration)
    await _raise_404_if_model_access_group_missing(access_group=access_group, prisma_client=prisma_client)

    existing_row: Final = await _model_access_group_budget_row(access_group, prisma_client)
    budget_id: Final = await handle_budget_for_entity(
        data=data,
        existing_budget_id=existing_row.budget_id if existing_row is not None else None,
        user_api_key_dict=user_api_key_dict,
        prisma_client=prisma_client,
        litellm_proxy_admin_name=litellm_proxy_admin_name,
    )
    actor: Final = user_api_key_dict.user_id or litellm_proxy_admin_name
    upsert_data: Final[_ModelAccessGroupBudgetUpsert] = {
        "create": {
            "access_group_name": access_group,
            "budget_id": budget_id,
            "created_by": actor,
            "updated_by": actor,
        },
        "update": {"budget_id": budget_id, "updated_by": actor},
    }
    where: Final[_ModelAccessGroupWhere] = {"access_group_name": access_group}
    include: Final[_BudgetInclude] = {"litellm_budget_table": True}
    row: Final = await _model_access_group_budget_table(prisma_client).upsert(
        where=where, data=upsert_data, include=include
    )
    await _evict_model_access_group_cache_keys(access_group, auth_cache)

    verbose_proxy_logger.info("Set budget %s on access group '%s'", budget_id, access_group)
    return _budget_response(access_group=access_group, row=row)


@router.delete(
    "/access_group/{access_group:path}/budget",
    dependencies=_AUTH_DEPENDENCIES,
    response_model=DeleteAccessGroupBudgetResponse,
)
async def delete_access_group_budget(
    access_group: str,
    auth_cache: Annotated[UserApiKeyCache, Depends(_auth_cache)],
) -> DeleteAccessGroupBudgetResponse:
    """
    Clear the shared budget of an access group, leaving the group itself in place.

    Example:
    ```bash
    curl -X DELETE 'http://localhost:4000/access_group/production-models/budget' \\
      -H "Authorization: Bearer $LITELLM_MASTER_KEY"
    ```

    Parameters:
    - access_group: str - The access group name (URL path parameter)

    Returns:
    - DeleteAccessGroupBudgetResponse; budget_deleted is false when there was nothing to clear

    Raises:
    - HTTPException 404: If access group not found
    """
    prisma_client: Final = _prisma_client_or_500()
    await _raise_404_if_model_access_group_missing(access_group=access_group, prisma_client=prisma_client)

    budget_deleted: Final = await _delete_model_access_group_budget_row(
        access_group=access_group,
        prisma_client=prisma_client,
        auth_cache=auth_cache,
    )
    return DeleteAccessGroupBudgetResponse(
        access_group=access_group,
        budget_deleted=budget_deleted,
        message=(
            f"Budget for access group '{access_group}' deleted successfully"
            if budget_deleted
            else f"Access group '{access_group}' has no budget to delete"
        ),
    )
