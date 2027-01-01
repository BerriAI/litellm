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

from collections.abc import Mapping, Sequence
from typing import Final, Protocol

from pydantic import TypeAdapter

from litellm.proxy.auth.auth_checks import (  # noqa: F401  # legacy module exports
    _delete_cache_access_object,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    delete_cache_access_object,  # pyright: ignore[reportUnusedImport]  # backwards-compatible package export
)
from litellm.proxy.common_utils.cache_invalidation_pubsub import broadcast_evictions, evict_local, evict_shared
from litellm.proxy.db.db_span import db_span
from litellm.redis.stores.auth_cache import AuthObject
from litellm.types.llms.base import LiteLLMBaseModel

# Team-side writers take this advisory lock before reconciling. Both assignment routes
# lock team rows before group rows, in ID order within each set.
TEAM_ADVISORY_LOCK_SQL: Final = "SELECT pg_advisory_xact_lock(hashtext($1)) IS NULL AS locked"

# Every transaction that writes several user rows locks them through this first, so all of
# them take user row locks in one shared order and none can wait on another in a cycle.
USER_ROWS_LOCK_SQL: Final = (
    'SELECT user_id FROM "LiteLLM_UserTable" WHERE user_id = ANY($1::text[]) ORDER BY user_id COLLATE "C" FOR UPDATE'
)

# The same rows in the same order, for a transaction that also adds organization memberships. FOR UPDATE would
# hold up the foreign key check of anyone else inserting the same membership, while this transaction's own insert
# waits for that row to commit. This lock lets the check through and still keeps other writers of the row waiting.
USER_ROWS_LOCK_ALLOWING_REFERENCES_SQL: Final = (
    'SELECT user_id FROM "LiteLLM_UserTable" WHERE user_id = ANY($1::text[])'
    ' ORDER BY user_id COLLATE "C" FOR NO KEY UPDATE'
)

# USER_ROWS_LOCK_SQL can only lock rows that already exist. A member add also creates the rows
# that are missing, so it takes these per-user-id advisory locks first, in key order: a second
# add naming the same new user then waits here until the first has committed the row, and its
# row lock sees it. The class id keeps these keys apart from the team advisory locks.
USER_IDS_ADVISORY_LOCK_SQL: Final = (
    "SELECT pg_advisory_xact_lock(1970496882, key) IS NULL AS locked"
    " FROM (SELECT DISTINCT hashtext(user_id) AS key FROM unnest($1::text[]) AS user_id ORDER BY key) AS keys"
)

DETACH_TEAM_FROM_USERS_SQL: Final = (
    "UPDATE \"LiteLLM_UserTable\" SET teams = array_remove(teams, $1), updated_at = (NOW() AT TIME ZONE 'UTC')"
    " WHERE user_id = ANY($2::text[])"
)

_READ_TEAM_SQL: Final = 'SELECT access_group_ids FROM "LiteLLM_TeamTable" WHERE team_id = $1 FOR UPDATE'

# The groups the team is on either side of the reconcile, so the cache step is driven by
# desired state rather than by which rows this attempt happened to change. A retry after a
# failed invalidation finds the same set even though its statements are already no-ops.
_AFFECTED_SQL: Final = """
SELECT access_group_id, ($1 = ANY(COALESCE(assigned_team_ids, ARRAY[]::TEXT[]))) IS TRUE AS attached
FROM "LiteLLM_AccessGroupTable"
WHERE access_group_id = ANY($2::TEXT[])
   OR $1 = ANY(COALESCE(assigned_team_ids, ARRAY[]::TEXT[]))
"""

_LOCK_GROUPS_SQL: Final = """
SELECT access_group_id FROM "LiteLLM_AccessGroupTable"
WHERE access_group_id = ANY($1::TEXT[])
ORDER BY access_group_id COLLATE "C" FOR UPDATE
"""

_ATTACH_SQL: Final = """
UPDATE "LiteLLM_AccessGroupTable"
SET assigned_team_ids = array_append(COALESCE(assigned_team_ids, ARRAY[]::TEXT[]), $1)
WHERE access_group_id = ANY($2::TEXT[])
  AND NOT ($1 = ANY(COALESCE(assigned_team_ids, ARRAY[]::TEXT[])))
RETURNING access_group_id
"""

_DETACH_SQL: Final = """
UPDATE "LiteLLM_AccessGroupTable"
SET assigned_team_ids = array_remove(assigned_team_ids, $1)
WHERE $1 = ANY(COALESCE(assigned_team_ids, ARRAY[]::TEXT[]))
  AND access_group_id = ANY($2::TEXT[])
RETURNING access_group_id
"""


class _AffectedGroup(LiteLLMBaseModel):
    access_group_id: str
    attached: bool


class _TeamGroups(LiteLLMBaseModel):
    access_group_ids: tuple[str, ...] | None = None


_AffectedGroups: Final = TypeAdapter(tuple[_AffectedGroup, ...])
_TeamRows: Final = TypeAdapter(tuple[_TeamGroups, ...])


class AccessGroupSyncTx(Protocol):
    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]: ...


class _Transaction(Protocol):
    async def __aenter__(self) -> AccessGroupSyncTx: ...

    async def __aexit__(self, *exc_info: object) -> None: ...


class _PrismaDb(Protocol):
    def tx(self) -> _Transaction: ...


class _PrismaClient(Protocol):
    @property
    def db(self) -> _PrismaDb: ...


async def invalidate_access_group_caches(access_group_ids: Sequence[str]) -> None:
    """One pipelined broadcast, so a write touching many groups cannot pass the publisher's pending cap."""
    from litellm.proxy.proxy_server import user_api_key_cache

    cache_keys: Final = tuple(AuthObject.access_group(access_group_id).key for access_group_id in access_group_ids)
    if not cache_keys:
        return
    evict_local(cache_keys=cache_keys, user_api_key_cache=user_api_key_cache)
    await evict_shared(cache_keys=cache_keys, cache=user_api_key_cache)
    await broadcast_evictions(cache_keys=cache_keys)


async def reconcile_team_access_group_membership(tx: AccessGroupSyncTx, team_id: str) -> tuple[str, ...]:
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
    await tx.query_raw(TEAM_ADVISORY_LOCK_SQL, team_id)
    team_rows: Final = _TeamRows.validate_python(await tx.query_raw(_READ_TEAM_SQL, team_id))
    desired: Final = (team_rows[0].access_group_ids or ()) if team_rows else ()
    affected: Final = _AffectedGroups.validate_python(await tx.query_raw(_AFFECTED_SQL, team_id, desired))
    wanted: Final = frozenset(desired)
    additions: Final = tuple(group.access_group_id for group in affected if not group.attached)
    removals: Final = tuple(group.access_group_id for group in affected if group.access_group_id not in wanted)
    if additions or removals:
        await tx.query_raw(_LOCK_GROUPS_SQL, (*additions, *removals))
    if additions:
        await tx.query_raw(_ATTACH_SQL, team_id, additions)
    if removals:
        await tx.query_raw(_DETACH_SQL, team_id, removals)
    return tuple(group.access_group_id for group in affected)


async def sync_team_access_group_membership(prisma_client: _PrismaClient, team_id: str) -> None:
    """Reconcile the mirror for an already committed team write, in its own transaction."""
    async with db_span("sync_team_access_group_membership", "LiteLLM_AccessGroupTable"), prisma_client.db.tx() as tx:
        affected: Final = await reconcile_team_access_group_membership(tx, team_id)

    await invalidate_access_group_caches(affected)
