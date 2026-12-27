"""
Keep the `models` allowlists on keys, teams, organizations, projects and users pointing at
deployment names that still exist.

Those allowlists store public model names, not ids, so a deployment rename that leaves them
alone denies the new name while the old entry grants a name nothing serves any more.
"""

from collections.abc import Sequence
from types import MappingProxyType
from typing import Final

from pydantic import ConfigDict

from litellm.proxy.common_utils.cache_invalidation_pubsub import evict_and_broadcast
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.management_helpers.access_group_model_sync import still_backed
from litellm.repositories import rows as database_rows
from litellm.repositories import transactions
from litellm.router import Router
from litellm.types.llms.base import LiteLLMBaseModel


class _ListingTeam(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    team_id: str


class _TouchedRow(LiteLLMBaseModel):
    kind: str
    object_id: str
    team_alias: str | None = None


def _team_cache_keys(row: _TouchedRow) -> tuple[str, ...]:
    return (f"team_id:{row.object_id}", *((f"team_alias:{row.team_alias}",) if row.team_alias else ()))


def _key_cache_keys(row: _TouchedRow) -> tuple[str, ...]:
    return (row.object_id,)


def _org_cache_keys(row: _TouchedRow) -> tuple[str, ...]:
    return (f"org_id:{row.object_id}", f"org_id:{row.object_id}:with_budget")


def _project_cache_keys(row: _TouchedRow) -> tuple[str, ...]:
    return (f"project_id:{row.object_id}",)


def _user_cache_keys(row: _TouchedRow) -> tuple[str, ...]:
    return (row.object_id,)


_CACHE_KEYS_BY_KIND: Final = MappingProxyType(
    {
        "team": _team_cache_keys,
        "key": _key_cache_keys,
        "org": _org_cache_keys,
        "project": _project_cache_keys,
        "user": _user_cache_keys,
    }
)


def _team_ids(rows: Sequence[object]) -> frozenset[str]:
    return frozenset(_ListingTeam.model_validate(row).team_id for row in rows)


async def _rewrite_allowlists(
    prisma_client: object, old_name: str, new_name: str, *, append: bool, attempts: int
) -> Sequence[object]:
    """Team advisory locks come from a snapshot, so a team that starts listing the name before its row lock would
    be locked without one. That attempt commits having written nothing, and the next one locks the fresh set."""
    async with transactions.transaction(prisma_client) as transaction:
        listed: Final = _team_ids(await database_rows.TeamRowsRepository(transaction).teams_listing_model(old_name))
        for team_id in sorted(listed):
            _ = await database_rows.TeamRowsRepository(transaction).lock_team_allowlist(team_id)
        _ = await database_rows.OrganizationRowsRepository(transaction).lock_org_allowlists(old_name)
        locked: Final = _team_ids(await database_rows.TeamRowsRepository(transaction).lock_team_allowlists(old_name))
        retry: Final = attempts > 1 and not locked <= listed
        if not retry:
            _ = await database_rows.UserRowsRepository(transaction).lock_user_allowlists(old_name)
            _ = await database_rows.KeyLookupRowsRepository(transaction).lock_key_allowlists(old_name)
            _ = await database_rows.ProjectRowsRepository(transaction).lock_project_allowlists(old_name)
            models: Final = database_rows.ProxyModelRowsRepository(transaction)
            return (
                await models.extend_model_allowlists(old_name, new_name)
                if append
                else await models.replace_model_allowlists(old_name, new_name)
            )
    return await _rewrite_allowlists(prisma_client, old_name, new_name, append=append, attempts=attempts - 1)


async def sync_model_allowlists_for_renamed_model(
    prisma_client: object,
    *,
    model_id: str,
    old_name: str,
    new_name: str,
    llm_router: Router | None,
    user_api_key_cache: UserApiKeyCache,
) -> None:
    if old_name == new_name:
        return
    old_name_still_backed: Final = await still_backed(prisma_client, llm_router, old_name, model_id)
    touched_rows: Final = await _rewrite_allowlists(
        prisma_client, old_name, new_name, append=old_name_still_backed, attempts=3
    )
    touched: Final = tuple(_TouchedRow.model_validate(row) for row in touched_rows)
    await evict_and_broadcast(
        tuple(cache_key for row in touched for cache_key in _CACHE_KEYS_BY_KIND[row.kind](row)),
        user_api_key_cache,
    )
