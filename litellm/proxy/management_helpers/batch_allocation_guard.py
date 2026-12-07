"""Refuses team or project per-model batch allocations that would add up past a model group's shared pool."""

from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Final, Literal, Protocol, TypeAlias

from fastapi import HTTPException
from pydantic import ConfigDict, Json, TypeAdapter

from litellm.constants import (
    BATCH_ENQUEUED_TOKEN_LIMIT_METADATA_KEY,
    EMPTY_MAPPING,
    MODEL_BATCH_ENQUEUED_TOKEN_LIMIT_METADATA_KEY,
)
from litellm.proxy.hooks.batch_enqueued_tokens import (
    batch_enqueued_token_overcommits,
    batch_enqueued_token_pools_raised,
    model_batch_enqueued_token_limits_are_valid,
    parse_model_batch_enqueued_token_limits,
    stored_model_batch_enqueued_token_limits,
)
from litellm.proxy.hooks.batch_rate_limiter import (
    batch_model_group_via_proxy_router,
    batch_pool_group_via_proxy_router,
    model_batch_enqueued_token_pools_via_proxy_router,
)
from litellm.types.llms.base_model import LiteLLMBaseModel

AllocationOwner: TypeAlias = Literal["team", "project"]


class RawQueryDatabase(Protocol):
    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]: ...


class _AllocationRow(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    allocations: Json[object]


_ALLOCATION_ROWS: Final = TypeAdapter(tuple[_AllocationRow, ...])
_OTHER_ALLOCATIONS_SQL: Final[Mapping[AllocationOwner, str]] = MappingProxyType(
    {
        "team": (
            'SELECT (metadata -> $1::text)::text AS allocations FROM "LiteLLM_TeamTable" '
            "WHERE metadata -> $1::text IS NOT NULL AND team_id <> $2"
        ),
        "project": (
            'SELECT (metadata -> $1::text)::text AS allocations FROM "LiteLLM_ProjectTable" '
            "WHERE metadata -> $1::text IS NOT NULL AND project_id <> $2"
        ),
    }
)


async def _other_allocations(
    db: RawQueryDatabase, owner: AllocationOwner, owner_id: str | None
) -> tuple[Mapping[str, int], ...]:
    rows: Final = _ALLOCATION_ROWS.validate_python(
        await db.query_raw(_OTHER_ALLOCATIONS_SQL[owner], MODEL_BATCH_ENQUEUED_TOKEN_LIMIT_METADATA_KEY, owner_id or "")
    )
    return tuple(parse_model_batch_enqueued_token_limits(row.allocations) for row in rows)


async def reject_batch_allocations_over_pools(
    requested_metadata: Mapping[str, object] | None,
    stored_metadata: Mapping[str, object] | None,
    owner: AllocationOwner,
    owner_id: str | None,
    db: RawQueryDatabase,
    pools: Mapping[str, int],
    model_group_of: Callable[[str], str],
    pool_group_of: Callable[[str], str],
) -> None:
    """Answer 400 for a changed allocation map that is malformed, or that overcommits a pool with every other owner's.

    Resending the stored map is a no-op, so an update that leaves it alone never fails on it.
    """
    requested_raw: Final = (requested_metadata or EMPTY_MAPPING).get(MODEL_BATCH_ENQUEUED_TOKEN_LIMIT_METADATA_KEY)
    if requested_raw == (stored_metadata or EMPTY_MAPPING).get(MODEL_BATCH_ENQUEUED_TOKEN_LIMIT_METADATA_KEY):
        return
    if not model_batch_enqueued_token_limits_are_valid(requested_metadata):
        raise HTTPException(
            status_code=400,
            detail=f"{MODEL_BATCH_ENQUEUED_TOKEN_LIMIT_METADATA_KEY} must map each model name to a positive integer",
        )
    if not pools:
        return
    requested: Final = parse_model_batch_enqueued_token_limits(requested_raw)
    stored: Final = stored_model_batch_enqueued_token_limits(stored_metadata)
    if not batch_enqueued_token_pools_raised(requested, stored, pools, model_group_of, pool_group_of):
        return
    overcommits: Final = batch_enqueued_token_overcommits(
        requested, stored, await _other_allocations(db, owner, owner_id), pools, model_group_of, pool_group_of
    )
    if not overcommits:
        return
    first: Final = overcommits[0]
    raise HTTPException(
        status_code=400,
        detail=(
            f"{owner.capitalize()} allocations in {MODEL_BATCH_ENQUEUED_TOKEN_LIMIT_METADATA_KEY} for model "
            f"{first.group} would add up to {first.allocated} enqueued tokens, over the model's "
            f"model_info.{BATCH_ENQUEUED_TOKEN_LIMIT_METADATA_KEY} pool of {first.pool}. "
            f"Lower this {owner}'s allocation or another {owner}'s first."
        ),
    )


async def reject_batch_allocations_over_proxy_pools(
    requested_metadata: Mapping[str, object] | None,
    stored_metadata: Mapping[str, object] | None,
    owner: AllocationOwner,
    owner_id: str | None,
    db: RawQueryDatabase,
) -> None:
    await reject_batch_allocations_over_pools(
        requested_metadata,
        stored_metadata,
        owner,
        owner_id,
        db,
        pools=model_batch_enqueued_token_pools_via_proxy_router(),
        model_group_of=batch_model_group_via_proxy_router,
        pool_group_of=batch_pool_group_via_proxy_router,
    )
