import asyncio
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from types import MappingProxyType, TracebackType
from typing import TYPE_CHECKING, Final, Protocol

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import ConfigDict, TypeAdapter
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm._internal_context import with_service_target
from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import iter_items
from litellm.proxy._types import (
    CommonProxyErrors,
    LiteLLM_AccessGroupTable,
    LitellmUserRoles,
    UserAPIKeyAuth,
)
from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry
from litellm.proxy.auth.auth_checks import (  # noqa: F401  # legacy module exports
    _cache_access_object,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    _cache_key_object,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    _cache_team_object,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    _get_team_object_from_cache,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    cache_access_object,
    cache_key_object,
    cache_team_object,
    get_team_object_from_cache,
)
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.user_api_key_cache import AUTH_OBJECTS_TARGET, UserApiKeyCache
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler
from litellm.proxy.management_helpers.access_group_team_sync import AccessGroupSyncTx, invalidate_access_group_cache
from litellm.proxy.management_helpers.resource_display_names import (
    agent_display_names,
    key_display_names,
    mcp_server_display_names,
    vector_store_display_names,
)
from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
from litellm.proxy.utils import PrismaClient, ProxyLogging, get_prisma_client_or_throw, hash_token_if_needed
from litellm.redis.stores.auth_cache import AuthObject
from litellm.repositories.access_group_repository import AccessGroupRepository
from litellm.repositories.table_repositories import TeamRepository
from litellm.types.access_group import (
    AccessGroupCreateRequest,
    AccessGroupResource,
    AccessGroupResponse,
    AccessGroupUpdateRequest,
)
from litellm.types.llms.base import LiteLLMBaseModel

if TYPE_CHECKING:
    from prisma import Json

router: Final = APIRouter(
    tags=["access group management"],
)


class _AccessGroupRecord(Protocol):
    @property
    def access_group_id(self) -> str: ...

    @property
    def access_mcp_server_ids(self) -> Sequence[str] | None: ...

    @property
    def mcp_tool_permissions(self) -> "Mapping[str, Sequence[str]] | Json | None": ...

    @property
    def access_agent_ids(self) -> Sequence[str] | None: ...

    @property
    def access_vector_store_ids(self) -> Sequence[str] | None: ...

    @property
    def assigned_team_ids(self) -> Sequence[str] | None: ...

    @property
    def assigned_key_ids(self) -> Sequence[str] | None: ...

    def dict(self) -> Mapping[str, object]: ...


class _TeamRecord(Protocol):
    @property
    def team_id(self) -> str: ...

    @property
    def team_alias(self) -> str | None: ...

    @property
    def access_group_ids(self) -> Sequence[str] | None: ...


class _KeyRecord(Protocol):
    @property
    def token(self) -> str: ...

    @property
    def access_group_ids(self) -> Sequence[str] | None: ...


class _AccessGroupTable(Protocol):
    async def find_unique(self, where: Mapping[str, object]) -> _AccessGroupRecord | None: ...

    async def find_many(self, *, order: Mapping[str, object]) -> Sequence[_AccessGroupRecord]: ...

    async def create(self, data: Mapping[str, object]) -> _AccessGroupRecord: ...

    async def update(self, *, where: Mapping[str, object], data: Mapping[str, object]) -> _AccessGroupRecord | None: ...

    async def delete(self, where: Mapping[str, object]) -> object: ...


class _TeamTable(Protocol):
    async def find_unique(self, *, where: Mapping[str, object]) -> _TeamRecord | None: ...

    async def find_many(self, *, where: Mapping[str, object]) -> Sequence[_TeamRecord]: ...

    async def update(self, *, where: Mapping[str, object], data: Mapping[str, object]) -> object: ...


class _KeyTable(Protocol):
    async def find_unique(self, where: Mapping[str, object]) -> _KeyRecord | None: ...

    async def find_many(self, *, where: Mapping[str, object]) -> Sequence[_KeyRecord]: ...

    async def update(self, *, where: Mapping[str, object], data: Mapping[str, object]) -> object: ...


class _AgentRecord(Protocol):
    @property
    def agent_id(self) -> str: ...

    @property
    def access_group_ids(self) -> Sequence[str] | None: ...


class _AgentTable(Protocol):
    async def find_many(self, *, where: Mapping[str, object]) -> Sequence[_AgentRecord]: ...

    async def update(self, *, where: Mapping[str, object], data: Mapping[str, object]) -> object: ...


class _HasSomeFilter(TypedDict):
    hasSome: ReadOnly[Sequence[str]]


class _AgentAccessGroupsWhere(TypedDict):
    access_group_ids: ReadOnly[_HasSomeFilter]


class _AgentIdWhere(TypedDict):
    agent_id: ReadOnly[str]


class _AgentAccessGroupsData(TypedDict):
    access_group_ids: ReadOnly[Sequence[str]]


class _AccessGroupTx(AccessGroupSyncTx, Protocol):
    @property
    def litellm_accessgrouptable(self) -> _AccessGroupTable: ...

    @property
    def litellm_teamtable(self) -> _TeamTable: ...

    @property
    def litellm_verificationtoken(self) -> _KeyTable: ...

    @property
    def litellm_agentstable(self) -> _AgentTable: ...


class _AccessGroupTransaction(Protocol):
    async def __aenter__(self) -> _AccessGroupTx: ...

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
        /,
    ) -> None: ...


def _access_group_transaction(prisma_client: PrismaClient) -> _AccessGroupTransaction:
    return prisma_client.db.tx()


class _PinnedAssignments(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)
    assigned_team_ids: tuple[str, ...] | None
    assigned_key_ids: tuple[str, ...] | None


class _TeamMembership(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)
    team_id: str
    attached: bool


_TeamMemberships: Final = TypeAdapter(tuple[_TeamMembership, ...])


_CHANGED_TEAMS: Final = """
WITH attached AS (
    SELECT unnest(assigned_team_ids) AS team_id FROM "LiteLLM_AccessGroupTable" WHERE access_group_id = $2
    UNION
    SELECT team_id FROM "LiteLLM_TeamTable" WHERE access_group_ids @> ARRAY[$2]::text[]
)
SELECT t.team_id FROM "LiteLLM_TeamTable" t
WHERE EXISTS (SELECT 1 FROM "LiteLLM_AccessGroupTable" WHERE access_group_id = $2)
  AND (t.team_id = ANY($1::text[])) <> (t.team_id IN (SELECT team_id FROM attached WHERE team_id IS NOT NULL))
ORDER BY t.team_id COLLATE "C" FOR UPDATE OF t
"""


async def _pin_assignment(
    tx: _AccessGroupTx,
    group_id: str,
    requested: Sequence[str] | None,
    requested_keys: Sequence[str] | None,
    new_name: str | None,
) -> tuple[_PinnedAssignments, frozenset[str]] | None:
    if requested:
        await _require_teams_exist(tx, requested, group_id=group_id)
    if requested_keys:
        await _require_keys_exist(tx, requested_keys, group_id=group_id)
    if (requested is not None or requested_keys is not None) and new_name is not None:
        conflict: Final = await tx.query_raw(
            'SELECT 1 FROM "LiteLLM_AccessGroupTable" target '
            'JOIN "LiteLLM_AccessGroupTable" owner ON owner.access_group_id <> target.access_group_id '
            "WHERE target.access_group_id = $1 AND owner.access_group_name = $2",
            group_id,
            new_name,
        )
        if conflict:
            raise HTTPException(status_code=409, detail=f"Access group '{new_name}' already exists")
    rows: Final = await tx.query_raw(_CHANGED_TEAMS, requested, group_id) if requested is not None else ()
    pinned: Final = await tx.query_raw(
        "SELECT array_remove(assigned_team_ids, NULL) AS assigned_team_ids, "
        'array_remove(assigned_key_ids, NULL) AS assigned_key_ids FROM "LiteLLM_AccessGroupTable" '
        "WHERE access_group_id = $1 FOR UPDATE",
        group_id,
    )
    if not pinned:
        raise HTTPException(status_code=404, detail=f"Access group '{group_id}' not found")
    existing: Final = _PinnedAssignments.model_validate(pinned[0])
    if requested is None:
        return existing, frozenset()
    attached: Final = await _checked_team_membership(tx, group_id, existing.assigned_team_ids or (), requested)
    locked: Final = frozenset(row["team_id"] for row in rows)
    return (existing, attached) if (attached ^ frozenset(requested)).issubset(locked) else None


@asynccontextmanager
async def _locked_assignment(
    client: PrismaClient,
    group_id: str,
    requested: Sequence[str] | None,
    *,
    requested_keys: Sequence[str] | None = None,
    new_name: str | None = None,
) -> AsyncGenerator[tuple[_AccessGroupTx, _PinnedAssignments, frozenset[str]], None]:
    """Lock changed teams before the group. Retry if the pinned group requires another team lock."""
    for _ in range(3):
        async with _access_group_transaction(client) as tx:
            if (assignment := await _pin_assignment(tx, group_id, requested, requested_keys, new_name)) is not None:
                yield tx, *assignment
                return
    raise HTTPException(status_code=409, detail="Team assignments changed concurrently. Retry the request.")


def _require_proxy_admin(user_api_key_dict: UserAPIKeyAuth) -> None:
    if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"error": CommonProxyErrors.not_allowed_access.value},
        )


def _require_admin_view(user_api_key_dict: UserAPIKeyAuth) -> None:
    """Admin Viewer parity: PROXY_ADMIN or PROXY_ADMIN_VIEW_ONLY may read."""
    from litellm.proxy.management_endpoints.common_utils import user_api_key_has_admin_view

    if not user_api_key_has_admin_view(user_api_key_dict):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"error": CommonProxyErrors.not_allowed_access.value},
        )


def _tool_permissions_json(value: Mapping[str, Sequence[str]] | None) -> "Json":
    from prisma import Json  # noqa: PLC0415  # local import: prisma may be ungenerated at module load in some tools

    return Json(None) if value is None else Json({server: list(tools) for server, tools in value.items()})


def _explicitly_set_fields(data: AccessGroupUpdateRequest) -> Mapping[str, object]:
    return data.model_dump(exclude_unset=True)


@dataclass(frozen=True, slots=True)
class _ResourceNames:
    mcp_servers: Mapping[str, str]
    agents: Mapping[str, str]
    vector_stores: Mapping[str, str]
    teams: Mapping[str, str | None]
    keys: Mapping[str, str]


def _label(ids: Sequence[str], names: Mapping[str, str | None]) -> tuple[AccessGroupResource, ...]:
    return tuple(AccessGroupResource(id=resource_id, name=names.get(resource_id)) for resource_id in ids)


def _record_to_response(
    record: _AccessGroupRecord, *, assigned_team_ids: Sequence[str], names: _ResourceNames
) -> AccessGroupResponse:
    payload: Final = MappingProxyType(
        {
            **record.dict(),
            "assigned_team_ids": assigned_team_ids,
            "access_mcp_servers": _label(record.access_mcp_server_ids or (), names.mcp_servers),
            "access_agents": _label(record.access_agent_ids or (), names.agents),
            "access_vector_stores": _label(record.access_vector_store_ids or (), names.vector_stores),
            "assigned_teams": _label(assigned_team_ids, names.teams),
            "assigned_keys": _label(record.assigned_key_ids or (), names.keys),
        }
    )
    return AccessGroupResponse.model_validate(payload)


def _ids_across(
    records: Sequence[_AccessGroupRecord], pick: Callable[[_AccessGroupRecord], Sequence[str] | None]
) -> tuple[str, ...]:
    return tuple(dict.fromkeys(resource_id for record in records for resource_id in (pick(record) or ())))


async def _responses_for(
    prisma_client: PrismaClient, records: Sequence[_AccessGroupRecord]
) -> tuple[AccessGroupResponse, ...]:
    if not records:
        return ()
    teams: Final = await _teams_touching(TeamRepository(prisma_client).table, records)
    mcp_servers, agents, vector_stores, keys = await asyncio.gather(
        mcp_server_display_names(
            prisma_client,
            _ids_across(records, lambda record: record.access_mcp_server_ids),
            global_mcp_server_manager.config_mcp_servers,
        ),
        agent_display_names(
            prisma_client, _ids_across(records, lambda record: record.access_agent_ids), global_agent_registry
        ),
        vector_store_display_names(
            prisma_client,
            _ids_across(records, lambda record: record.access_vector_store_ids),
            litellm.vector_store_registry.vector_stores if litellm.vector_store_registry is not None else (),
        ),
        key_display_names(prisma_client, _ids_across(records, lambda record: record.assigned_key_ids)),
    )
    names: Final = _ResourceNames(
        mcp_servers=mcp_servers,
        agents=agents,
        vector_stores=vector_stores,
        teams=MappingProxyType({team.team_id: team.team_alias for team in teams}),
        keys=keys,
    )
    attached: Final = _attached_team_ids_by_group(records, teams)
    return tuple(
        _record_to_response(record, assigned_team_ids=attached[record.access_group_id], names=names)
        for record in records
    )


async def _response_for(prisma_client: PrismaClient, record: _AccessGroupRecord) -> AccessGroupResponse:
    (response,) = await _responses_for(prisma_client, (record,))
    return response


def _attached_team_ids_by_group(
    records: Sequence[_AccessGroupRecord], teams: Sequence[_TeamRecord]
) -> Mapping[str, tuple[str, ...]]:
    """Teams really attached to each group: the stored column minus ghosts, plus teams the mirror missed."""
    real_team_ids: Final = frozenset(team.team_id for team in teams)

    def attached(record: _AccessGroupRecord) -> tuple[str, ...]:
        stored: Final = (team_id for team_id in (record.assigned_team_ids or ()) if team_id in real_team_ids)
        carrying: Final = (team.team_id for team in teams if record.access_group_id in (team.access_group_ids or ()))
        return tuple(dict.fromkeys((*stored, *carrying)))

    return MappingProxyType({record.access_group_id: attached(record) for record in records})


async def _teams_touching(team_table: _TeamTable, records: Sequence[_AccessGroupRecord]) -> Sequence[_TeamRecord]:
    """Team rows listed on any of the groups or carrying any of them in access_group_ids."""
    group_ids: Final = tuple(record.access_group_id for record in records)
    stored_team_ids: Final = _ids_across(records, lambda record: record.assigned_team_ids)
    carrying: Final = {"access_group_ids": {"hasSome": group_ids}}
    listed: Final = {"team_id": {"in": stored_team_ids}}
    return await team_table.find_many(where={"OR": (carrying, listed)})


async def _checked_team_membership(
    tx: _AccessGroupTx, group_id: str, stored: Sequence[str], requested: Sequence[str]
) -> frozenset[str]:
    rows: Final = _TeamMemberships.validate_python(
        await tx.query_raw(
            "SELECT team_id, (team_id = ANY($2::text[]) OR access_group_ids @> ARRAY[$1]::text[]) IS TRUE AS attached "
            'FROM "LiteLLM_TeamTable" WHERE team_id = ANY($3::text[]) OR access_group_ids @> ARRAY[$1]::text[]',
            group_id,
            stored,
            (*stored, *requested),
        )
    )
    _reject_missing_teams(frozenset(requested).difference(row.team_id for row in rows))
    return frozenset(row.team_id for row in rows if row.attached)


def _reject_missing_teams(missing: frozenset[str]) -> None:
    if missing:
        raise HTTPException(status_code=400, detail=f"Unknown team ids: {', '.join(sorted(missing))}")


async def _require_teams_exist(
    tx: _AccessGroupTx, team_ids: Sequence[str], *, lock: bool = False, group_id: str | None = None
) -> None:
    if not team_ids:
        return
    query: Final = 'SELECT team_id FROM "LiteLLM_TeamTable" WHERE team_id = ANY($1::text[])'
    rows: Final = await tx.query_raw(query + (' ORDER BY team_id COLLATE "C" FOR UPDATE' if lock else ""), team_ids)
    missing: Final = frozenset(team_ids).difference(row["team_id"] for row in rows)
    if (
        missing
        and group_id is not None
        and not await tx.litellm_accessgrouptable.find_unique(where={"access_group_id": group_id})
    ):
        raise HTTPException(status_code=404, detail=f"Access group '{group_id}' not found")
    _reject_missing_teams(missing)


def _normalize_key_ids(key_ids: Sequence[str] | None) -> tuple[str, ...]:
    return tuple(dict.fromkeys(hash_token_if_needed(key_id) for key_id in (key_ids or ())))


def _reject_missing_keys(missing: frozenset[str]) -> None:
    if missing:
        raise HTTPException(status_code=400, detail=f"Unknown key ids: {', '.join(sorted(missing))}")


async def _require_keys_exist(
    tx: _AccessGroupTx, key_ids: Sequence[str], *, lock: bool = False, group_id: str | None = None
) -> None:
    if not key_ids:
        return
    query: Final = 'SELECT token FROM "LiteLLM_VerificationToken" WHERE token = ANY($1::text[])'
    rows: Final = await tx.query_raw(query + (' ORDER BY token COLLATE "C" FOR UPDATE' if lock else ""), key_ids)
    missing: Final = frozenset(key_ids).difference(row["token"] for row in rows)
    if (
        missing
        and group_id is not None
        and not await tx.litellm_accessgrouptable.find_unique(where={"access_group_id": group_id})
    ):
        raise HTTPException(status_code=404, detail=f"Access group '{group_id}' not found")
    _reject_missing_keys(missing)


async def _lock_and_require_keys(
    tx: _AccessGroupTx,
    *,
    required: Sequence[str],
    also_lock: Sequence[str] = (),
) -> None:
    to_lock: Final = tuple(dict.fromkeys((*required, *also_lock)))
    if not to_lock:
        return
    rows: Final = await tx.query_raw(
        'SELECT token FROM "LiteLLM_VerificationToken" WHERE token = ANY($1::text[]) ORDER BY token COLLATE "C" FOR UPDATE',
        to_lock,
    )
    _reject_missing_keys(frozenset(required).difference(row["token"] for row in rows))


def _record_to_access_group_table(record: _AccessGroupRecord) -> LiteLLM_AccessGroupTable:
    """Convert a Prisma record to a LiteLLM_AccessGroupTable pydantic object for caching."""
    return LiteLLM_AccessGroupTable.model_validate(record.dict())


async def _cache_access_group_record(record: _AccessGroupRecord) -> None:
    """
    Cache an access group Prisma record in the user_api_key_cache.

    Uses a lazy import of user_api_key_cache and proxy_logging_obj from proxy_server
    to avoid circular imports, following the same pattern as key_management_endpoints.
    """
    from litellm.proxy.proxy_server import proxy_logging_obj, user_api_key_cache

    access_group_table: Final = _record_to_access_group_table(record)
    await cache_access_object(
        access_group_id=record.access_group_id,
        access_group_table=access_group_table,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )


# ---------------------------------------------------------------------------
# DB sync helpers (called inside a Prisma transaction)
# ---------------------------------------------------------------------------


async def _sync_access_group_on_teams(
    tx: _AccessGroupTx, add: Sequence[str], remove: Sequence[str], access_group_id: str
) -> None:
    """Rows are locked in sorted team_id order, the order every spend writer locks team rows in, so this
    cannot deadlock with them."""
    to_add: Final = frozenset(add)
    for team_id in sorted(to_add | frozenset(remove)):
        team = await tx.litellm_teamtable.find_unique(where={"team_id": team_id})
        if team is None:
            continue
        current = list(team.access_group_ids or [])
        if team_id in to_add and access_group_id not in current:
            await tx.litellm_teamtable.update(
                where={"team_id": team_id}, data={"access_group_ids": [*current, access_group_id]}
            )
        elif team_id not in to_add and access_group_id in current:
            await tx.litellm_teamtable.update(
                where={"team_id": team_id},
                data={"access_group_ids": list(_without_access_group(current, access_group_id))},
            )


async def _sync_access_group_on_keys(
    tx: _AccessGroupTx, add: Sequence[str], remove: Sequence[str], access_group_id: str
) -> None:
    """Rows are locked in sorted token order, the order every spend writer locks key rows in."""
    to_add: Final = frozenset(add)
    for token in sorted(to_add | frozenset(remove)):
        key = await tx.litellm_verificationtoken.find_unique(where={"token": token})
        if key is None:
            continue
        current = list(key.access_group_ids or [])
        if token in to_add and access_group_id not in current:
            await tx.litellm_verificationtoken.update(
                where={"token": token}, data={"access_group_ids": [*current, access_group_id]}
            )
        elif token not in to_add and access_group_id in current:
            await tx.litellm_verificationtoken.update(
                where={"token": token}, data={"access_group_ids": list(_without_access_group(current, access_group_id))}
            )


def _without_access_group(access_group_ids: Sequence[str] | None, access_group_id: str) -> tuple[str, ...]:
    return tuple(ag for ag in (access_group_ids or ()) if ag != access_group_id)


async def _detach_access_group_from_agents(tx: _AccessGroupTx, access_group_id: str) -> tuple[str, ...]:
    agents_with_group: Final = await tx.litellm_agentstable.find_many(
        where=_AgentAccessGroupsWhere(access_group_ids=_HasSomeFilter(hasSome=(access_group_id,)))
    )
    for agent in agents_with_group:
        await tx.litellm_agentstable.update(
            where=_AgentIdWhere(agent_id=agent.agent_id),
            data=_AgentAccessGroupsData(
                access_group_ids=_without_access_group(agent.access_group_ids, access_group_id)
            ),
        )
    return tuple(agent.agent_id for agent in agents_with_group)


def _detach_access_group_from_agent_registry(agent_ids: Sequence[str], access_group_id: str) -> None:
    registered: Final = tuple(
        agent
        for agent in (global_agent_registry.get_agent_by_id(agent_id) for agent_id in agent_ids)
        if agent is not None
    )
    for agent in registered:
        global_agent_registry.deregister_agent(agent_name=agent.agent_name)
        global_agent_registry.register_agent(
            agent_config=agent.model_copy(
                update=_AgentAccessGroupsData(
                    access_group_ids=_without_access_group(agent.access_group_ids, access_group_id)
                )
            )
        )


# ---------------------------------------------------------------------------
# Cache patch helpers
# ---------------------------------------------------------------------------


async def _patch_team_caches_add_access_group(
    team_ids: list[str],
    access_group_id: str,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
) -> None:
    """Patch cached team objects to include access_group_id."""
    for team_id in team_ids:
        cached_team = await get_team_object_from_cache(
            key=AuthObject.team(team_id),
            user_api_key_cache=user_api_key_cache,
            parent_otel_span=None,
        )
        if cached_team is None:
            continue
        if cached_team.access_group_ids is None:
            cached_team.access_group_ids = [access_group_id]
        elif access_group_id not in cached_team.access_group_ids:
            cached_team.access_group_ids = list(cached_team.access_group_ids) + [access_group_id]
        else:
            continue
        await cache_team_object(
            team_id=team_id,
            team_table=cached_team,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )


async def _patch_team_caches_remove_access_group(
    team_ids: list[str],
    access_group_id: str,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
) -> None:
    """Patch cached team objects to remove access_group_id."""
    for team_id in team_ids:
        cached_team = await get_team_object_from_cache(
            key=AuthObject.team(team_id),
            user_api_key_cache=user_api_key_cache,
            parent_otel_span=None,
        )
        if cached_team is not None and cached_team.access_group_ids:
            cached_team.access_group_ids = [ag for ag in cached_team.access_group_ids if ag != access_group_id]
            await cache_team_object(
                team_id=team_id,
                team_table=cached_team,
                user_api_key_cache=user_api_key_cache,
                proxy_logging_obj=proxy_logging_obj,
            )


@with_service_target(AUTH_OBJECTS_TARGET)
async def _patch_key_caches_add_access_group(
    key_tokens: list[str],
    access_group_id: str,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
) -> None:
    """Patch cached key objects to include access_group_id."""
    for token in key_tokens:
        cached_key = await user_api_key_cache.async_get_cache(
            key=AuthObject.virtual_key(token),
            model_type=UserAPIKeyAuth,
        )
        if cached_key is None:
            continue
        if cached_key.access_group_ids is None:
            cached_key.access_group_ids = [access_group_id]
        elif access_group_id not in cached_key.access_group_ids:
            cached_key.access_group_ids = list(cached_key.access_group_ids) + [access_group_id]
        else:
            continue
        await cache_key_object(
            hashed_token=token,
            user_api_key_obj=cached_key,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )


@with_service_target(AUTH_OBJECTS_TARGET)
async def _patch_key_caches_remove_access_group(
    key_tokens: list[str],
    access_group_id: str,
    user_api_key_cache: UserApiKeyCache,
    proxy_logging_obj: ProxyLogging,
) -> None:
    """Patch cached key objects to remove access_group_id."""
    for token in key_tokens:
        cached_key = await user_api_key_cache.async_get_cache(
            key=AuthObject.virtual_key(token),
            model_type=UserAPIKeyAuth,
        )
        if cached_key is not None and cached_key.access_group_ids:
            cached_key.access_group_ids = [ag for ag in cached_key.access_group_ids if ag != access_group_id]
            await cache_key_object(
                hashed_token=token,
                user_api_key_obj=cached_key,
                user_api_key_cache=user_api_key_cache,
                proxy_logging_obj=proxy_logging_obj,
            )


# ---------------------------------------------------------------------------
# CRUD endpoints
# ---------------------------------------------------------------------------


@router.post(
    "/v1/access_group",
    response_model=AccessGroupResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_access_group(
    data: AccessGroupCreateRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
) -> AccessGroupResponse:
    _require_proxy_admin(user_api_key_dict)
    prisma_client: Final = get_prisma_client_or_throw(CommonProxyErrors.db_not_connected_error.value)

    normalized_key_ids: Final = _normalize_key_ids(data.assigned_key_ids)

    try:
        tx: _AccessGroupTx
        async with _access_group_transaction(prisma_client) as tx:
            existing: Final = await tx.litellm_accessgrouptable.find_unique(
                where={"access_group_name": data.access_group_name}
            )
            if existing is not None:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Access group '{data.access_group_name}' already exists",
                )
            # Report unknown teams and keys before waiting on busy rows
            await _require_teams_exist(tx, data.assigned_team_ids or ())
            await _require_keys_exist(tx, normalized_key_ids)
            await _require_teams_exist(tx, data.assigned_team_ids or (), lock=True)
            await _require_keys_exist(tx, normalized_key_ids, lock=True)

            record: Final = await tx.litellm_accessgrouptable.create(
                data={
                    "access_group_name": data.access_group_name,
                    "description": data.description,
                    "access_model_names": data.access_model_names or [],
                    "access_mcp_server_ids": data.access_mcp_server_ids or [],
                    "mcp_tool_permissions": _tool_permissions_json(data.mcp_tool_permissions),
                    "access_agent_ids": data.access_agent_ids or [],
                    "access_skill_names": list(data.access_skill_names or ()),
                    "access_vector_store_ids": list(data.access_vector_store_ids or ()),
                    "assigned_team_ids": data.assigned_team_ids or [],
                    "assigned_key_ids": list(normalized_key_ids),
                    "created_by": user_api_key_dict.user_id,
                    "updated_by": user_api_key_dict.user_id,
                }
            )

            # Sync team and key tables to reference the new access group
            await _sync_access_group_on_teams(tx, data.assigned_team_ids or [], (), record.access_group_id)
            await _sync_access_group_on_keys(tx, normalized_key_ids, (), record.access_group_id)
    except HTTPException:
        raise
    except Exception as e:
        # Race condition: another request created the same name between find_unique and create.
        if "unique constraint" in str(e).lower() or "P2002" in str(e):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Access group '{data.access_group_name}' already exists",
            )
        raise

    from litellm.proxy.proxy_server import proxy_logging_obj, user_api_key_cache

    await _cache_access_group_record(record)
    await _patch_team_caches_add_access_group(
        data.assigned_team_ids or [],
        record.access_group_id,
        user_api_key_cache,
        proxy_logging_obj,
    )
    await _patch_key_caches_add_access_group(
        list(normalized_key_ids),
        record.access_group_id,
        user_api_key_cache,
        proxy_logging_obj,
    )

    return await _response_for(prisma_client, record)


@router.get(
    "/v1/access_group",
    response_model=list[AccessGroupResponse],
)
async def list_access_groups(
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
) -> Sequence[AccessGroupResponse]:
    _require_admin_view(user_api_key_dict)
    prisma_client: Final = get_prisma_client_or_throw(CommonProxyErrors.db_not_connected_error.value)

    table: Final = AccessGroupRepository(prisma_client).table
    records: Final = await table.find_many(order={"created_at": "desc"})
    return await _responses_for(prisma_client, records)


@router.get(
    "/v1/access_group/{access_group_id}",
    response_model=AccessGroupResponse,
)
async def get_access_group(
    access_group_id: str,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
) -> AccessGroupResponse:
    _require_admin_view(user_api_key_dict)
    prisma_client: Final = get_prisma_client_or_throw(CommonProxyErrors.db_not_connected_error.value)

    table: Final = AccessGroupRepository(prisma_client).table
    record: Final = await table.find_unique(where={"access_group_id": access_group_id})
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Access group '{access_group_id}' not found",
        )
    return await _response_for(prisma_client, record)


@router.put(
    "/v1/access_group/{access_group_id}",
    response_model=AccessGroupResponse,
)
async def update_access_group(
    access_group_id: str,
    data: AccessGroupUpdateRequest,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
) -> AccessGroupResponse:
    _require_proxy_admin(user_api_key_dict)
    prisma_client: Final = get_prisma_client_or_throw(CommonProxyErrors.db_not_connected_error.value)

    update_fields: Final = _explicitly_set_fields(data)
    update_data: Final[dict[str, object]] = {"updated_by": user_api_key_dict.user_id}
    for field, value in update_fields.items():
        if field in (
            "assigned_team_ids",
            "assigned_key_ids",
            "access_model_names",
            "access_mcp_server_ids",
            "access_agent_ids",
            "access_skill_names",
            "access_vector_store_ids",
        ):
            value = list(iter_items(value or ()))
        update_data[field] = (
            _tool_permissions_json(data.mcp_tool_permissions) if field == "mcp_tool_permissions" else value
        )

    requested_keys: Final = _normalize_key_ids(data.assigned_key_ids) if "assigned_key_ids" in update_fields else None
    if requested_keys is not None:
        update_data["assigned_key_ids"] = list(requested_keys)

    # Initialize delta lists before the try block so they remain accessible
    # for cache updates after the transaction, even if an error path is added later.
    teams_to_add: list[str] = []
    teams_to_remove: list[str] = []
    keys_to_add: list[str] = []
    keys_to_remove: list[str] = []

    try:
        tx: _AccessGroupTx
        requested: Final = (data.assigned_team_ids or ()) if "assigned_team_ids" in update_fields else None
        locked: Final = _locked_assignment(
            prisma_client,
            access_group_id,
            requested,
            requested_keys=requested_keys,
            new_name=data.access_group_name,
        )
        async with locked as (tx, existing, old_team_ids):
            old_key_ids: Final[set[str]] = set(existing.assigned_key_ids or [])
            new_team_ids: Final = frozenset(requested or ())
            new_key_ids: Final[set[str]] = set(requested_keys) if requested_keys is not None else old_key_ids

            teams_to_add = list(new_team_ids - old_team_ids)
            teams_to_remove = list(old_team_ids - new_team_ids)
            keys_to_add = list(new_key_ids - old_key_ids)
            keys_to_remove = list(old_key_ids - new_key_ids)
            if requested_keys is not None:
                await _lock_and_require_keys(tx, required=requested_keys, also_lock=keys_to_remove)

            record: Final = await tx.litellm_accessgrouptable.update(
                where={"access_group_id": access_group_id},
                data=update_data,
            )

            await _sync_access_group_on_teams(tx, teams_to_add, teams_to_remove, access_group_id)
            await _sync_access_group_on_keys(tx, keys_to_add, keys_to_remove, access_group_id)
    except HTTPException:
        raise
    except Exception as e:
        # Unique constraint violation (e.g. access_group_name already exists).
        if "unique constraint" in str(e).lower() or "P2002" in str(e):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Access group '{update_data.get('access_group_name', '')}' already exists",
            )
        raise

    from litellm.proxy.proxy_server import proxy_logging_obj, user_api_key_cache

    if record is None:
        raise AttributeError("'NoneType' object has no attribute 'dict'", name="dict", obj=None)
    await _cache_access_group_record(record)
    await _patch_team_caches_add_access_group(teams_to_add, access_group_id, user_api_key_cache, proxy_logging_obj)
    await _patch_team_caches_remove_access_group(
        teams_to_remove, access_group_id, user_api_key_cache, proxy_logging_obj
    )
    await _patch_key_caches_add_access_group(keys_to_add, access_group_id, user_api_key_cache, proxy_logging_obj)
    await _patch_key_caches_remove_access_group(keys_to_remove, access_group_id, user_api_key_cache, proxy_logging_obj)

    return await _response_for(prisma_client, record)


@router.delete(
    "/v1/access_group/{access_group_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_access_group(
    access_group_id: str,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
) -> None:
    _require_proxy_admin(user_api_key_dict)
    prisma_client: Final = get_prisma_client_or_throw(CommonProxyErrors.db_not_connected_error.value)

    try:
        affected_key_tokens: list[str] = []

        tx: _AccessGroupTx
        async with _locked_assignment(prisma_client, access_group_id, ()) as (tx, existing, attached):
            affected_team_ids: Final = list(attached.union(existing.assigned_team_ids or ()))

            # Union of: keys that have this access_group_id in their own access_group_ids
            # AND keys listed in assigned_key_ids (handles out-of-sync data)
            keys_with_group: Final = await tx.litellm_verificationtoken.find_many(
                where={"access_group_ids": {"hasSome": [access_group_id]}}
            )
            all_affected_key_tokens: Final[set[str]] = {key.token for key in keys_with_group} | set(
                existing.assigned_key_ids or []
            )
            affected_key_tokens = list(all_affected_key_tokens)

            await _sync_access_group_on_teams(tx, (), tuple(attached), access_group_id)
            await _sync_access_group_on_keys(tx, (), affected_key_tokens, access_group_id)

            detached_agent_ids: Final = await _detach_access_group_from_agents(tx, access_group_id)

            await tx.litellm_accessgrouptable.delete(where={"access_group_id": access_group_id})

        from litellm.proxy.proxy_server import proxy_logging_obj, user_api_key_cache

        await invalidate_access_group_cache(access_group_id)
        _detach_access_group_from_agent_registry(detached_agent_ids, access_group_id)
        await _patch_team_caches_remove_access_group(
            affected_team_ids, access_group_id, user_api_key_cache, proxy_logging_obj
        )
        await _patch_key_caches_remove_access_group(
            affected_key_tokens, access_group_id, user_api_key_cache, proxy_logging_obj
        )

    except HTTPException:
        raise
    except Exception as e:
        verbose_proxy_logger.exception(
            "delete_access_group failed: access_group_id=%s error=%s",
            access_group_id,
            e,
        )
        if PrismaDBExceptionHandler.is_database_infrastructure_error(e):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=CommonProxyErrors.db_not_connected_error.value,
            )
        if "P2025" in str(e) or ("record" in str(e).lower() and "not found" in str(e).lower()):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Access group '{access_group_id}' not found",
            )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete access group. Please try again.",
        )


# Alias routes for /v1/unified_access_group
router.add_api_route(
    "/v1/unified_access_group",
    create_access_group,
    methods=["POST"],
    response_model=AccessGroupResponse,
    status_code=status.HTTP_201_CREATED,
)
router.add_api_route(
    "/v1/unified_access_group",
    list_access_groups,
    methods=["GET"],
    response_model=list[AccessGroupResponse],
)
router.add_api_route(
    "/v1/unified_access_group/{access_group_id}",
    get_access_group,
    methods=["GET"],
    response_model=AccessGroupResponse,
)
router.add_api_route(
    "/v1/unified_access_group/{access_group_id}",
    update_access_group,
    methods=["PUT"],
    response_model=AccessGroupResponse,
)
router.add_api_route(
    "/v1/unified_access_group/{access_group_id}",
    delete_access_group,
    methods=["DELETE"],
    status_code=status.HTTP_204_NO_CONTENT,
)
