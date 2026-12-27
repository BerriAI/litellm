"""
Reverse sync for the team side of the team <-> access group relationship.

`litellm_accessgrouptable.assigned_team_ids` and `litellm_teamtable.access_group_ids`
are two copies of the same relationship, and both are read: the access group's
attached-teams view reads the former, and so does the key-side grant check in
`auth_checks.get_authorized_resources_from_key_access_groups`. The access-group
endpoints maintain both copies already; this module is what the team write paths
call so an edit from that side is mirrored back.

It deliberately lives outside `access_group_endpoints`, which is a lazily
registered feature router (see `_lazy_features.LAZY_FEATURES`). Importing that
module eagerly from `team_endpoints` would put it in `sys.modules` without its
router ever being included, which drops its routes from the OpenAPI schema.
"""

from collections.abc import Sequence
from typing import Final

from pydantic import TypeAdapter

from litellm.proxy.auth.auth_checks import (  # noqa: F401  # legacy module exports
    _delete_cache_access_object,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    delete_cache_access_object,  # pyright: ignore[reportUnusedImport]  # backwards-compatible package export
)
from litellm.proxy.common_utils.cache_invalidation_pubsub import broadcast_evictions, evict_local, evict_shared
from litellm.proxy.db.db_span import db_span
from litellm.redis.stores.auth_cache import AuthObject
from litellm.repositories import rows as database_rows
from litellm.repositories import transactions as database_transactions
from litellm.repositories.prisma_protocols import DatabaseClient
from litellm.types.llms.base import LiteLLMBaseModel


class _AffectedGroup(LiteLLMBaseModel):
    access_group_id: str
    attached: bool


class _TeamGroups(LiteLLMBaseModel):
    access_group_ids: tuple[str, ...] | None = None


_AffectedGroups: Final = TypeAdapter(tuple[_AffectedGroup, ...])
_TeamRows: Final = TypeAdapter(tuple[_TeamGroups, ...])


async def invalidate_access_group_caches(access_group_ids: Sequence[str]) -> None:
    """One pipelined broadcast, so a write touching many groups cannot pass the publisher's pending cap."""
    from litellm.proxy.proxy_server import user_api_key_cache

    cache_keys: Final = tuple(AuthObject.access_group(access_group_id).key for access_group_id in access_group_ids)
    if not cache_keys:
        return
    evict_local(cache_keys=cache_keys, user_api_key_cache=user_api_key_cache)
    await evict_shared(cache_keys=cache_keys, cache=user_api_key_cache)
    await broadcast_evictions(cache_keys=cache_keys)


async def reconcile_team_access_group_membership(
    tx: database_transactions.QueryTransaction, team_id: str
) -> tuple[str, ...]:
    """
    Reconcile every access group's `assigned_team_ids` against the team's own
    `access_group_ids`, and return the groups whose cache the caller has to drop once the
    transaction commits.

    Call this inside the transaction that writes the team row, or after that row is
    written or deleted: a team with no row reconciles to an empty set, which detaches it
    from every group.

    The team row is read here rather than passed in, under an advisory lock held for the
    rest of the transaction. That is what makes concurrent writes to the same team
    converge, since each mirror reconciles against the row as the transaction sees it
    instead of against the snapshot its own caller happened to see. It also means a retry
    heals a sync that failed partway, where a before/after delta would compute nothing.

    Both mirror statements are set-based and mutate the array inside the statement, so a
    concurrent write for a different team cannot be lost the way a read-modify-write of
    the whole array can, and the pair commits together or not at all.
    """
    await database_rows.TeamMembershipRowsRepository(tx).lock_team(team_id)
    team_rows: Final = _TeamRows.validate_python(
        await database_rows.TeamRowsRepository(tx).lock_team_access_groups(team_id)
    )
    desired: Final = (team_rows[0].access_group_ids or ()) if team_rows else ()
    affected: Final = _AffectedGroups.validate_python(
        await database_rows.AccessGroupRowsRepository(tx).affected_team_groups(team_id, desired)
    )
    wanted: Final = frozenset(desired)
    additions: Final = tuple(group.access_group_id for group in affected if not group.attached)
    removals: Final = tuple(group.access_group_id for group in affected if group.access_group_id not in wanted)
    if additions or removals:
        await database_rows.AccessGroupRowsRepository(tx).lock_changed_groups((*additions, *removals))
    if additions:
        await database_rows.AccessGroupRowsRepository(tx).attach_team(team_id, additions)
    if removals:
        await database_rows.AccessGroupRowsRepository(tx).detach_group_team(team_id, removals)
    return tuple(group.access_group_id for group in affected)


async def sync_team_access_group_membership(prisma_client: DatabaseClient, team_id: str) -> None:
    """Reconcile the mirror for an already committed team write, in its own transaction."""
    async with (
        db_span("sync_team_access_group_membership", "LiteLLM_AccessGroupTable"),
        database_transactions.transaction(prisma_client.db) as tx,
    ):
        affected: Final = await reconcile_team_access_group_membership(tx, team_id)

    await invalidate_access_group_caches(affected)
