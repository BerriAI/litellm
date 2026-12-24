"""Numbered versions of an agent, kept around the registry's own saves."""

from __future__ import annotations

import contextlib
import json
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Final, Literal, TypeAlias, TypeVar, cast  # noqa: TID251  # _InTransaction

from fastapi import HTTPException
from pydantic import TypeAdapter

from litellm._logging import verbose_proxy_logger
from litellm.proxy.agent_endpoints.agent_registry import agents_table, announced_when_committed, global_agent_registry
from litellm.proxy.agent_endpoints.agent_snapshot import AgentSnapshot, canonical_json_bytes, seal, unseal
from litellm.proxy.agent_endpoints.agent_transaction import transaction
from litellm.proxy.agent_endpoints.change_refusal import ALREADY_DECIDED, Refused, UnreadableRevision
from litellm.proxy.agent_endpoints.change_request_flag import change_requests_enabled
from litellm.proxy.common_utils.cache_invalidation_pubsub import evict_and_broadcast
from litellm.proxy.management_helpers.holder_permissions import (
    PermissionEdit,
    save_new_accounts,
    save_permission_edit,
)
from litellm.proxy.management_helpers.object_permission_utils import invalidate_cached_object_permissions
from litellm.proxy.utils import PrismaClient
from litellm.redis.stores.auth_cache import AuthObject
from litellm.repositories.table_repositories import AgentsRepository
from litellm.types.agents import AgentResponse

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction

T = TypeVar("T", bound="AgentResponse | Mapping[str, object]")
_Kind: TypeAlias = Literal["baseline", "admin_create", "admin_edit", "delete", "rollback"]

_BASELINE_ACTOR: Final = "system:legacy-capture"
# One save of an agent at a time. A statement of its own, so the next read sees what the last holder committed.
_TAKE_TURN: Final = "SELECT pg_advisory_xact_lock(hashtext('litellm_agent'), hashtext($1)) IS NULL AS locked"
_SELECT_AGENTS: Final = (
    f"SELECT {', '.join(column.name for column in fields(AgentSnapshot))}, agent_id, version, created_by, updated_by, "
    "identity_managed, (updated_at AT TIME ZONE 'UTC')::text AS updated_at "
    'FROM "LiteLLM_AgentsTable"'
)
_READ: Final = f"{_SELECT_AGENTS} WHERE agent_id = $1"
_READ_ALL: Final = f"{_SELECT_AGENTS} ORDER BY agent_name"
_CONFIG_AT: Final = (
    "SELECT config FROM \"LiteLLM_AgentRevision\" WHERE resource_type = 'agent' AND resource_id = $1 AND version = $2"
)
_APPEND: Final = (
    'INSERT INTO "LiteLLM_AgentRevision" (id, resource_id, kind, made_from, version, status, created_by, created_at, '
    "decided_by, decided_at, config, restored_from) VALUES ($1, $2, $3, $4, $5, 'deployed', $6, "
    "COALESCE($7::text::timestamptz, NOW()), $8, GREATEST(clock_timestamp(), $7::text::timestamptz), $9, $10)"
)
_SET_VERSION: Final = 'UPDATE "LiteLLM_AgentsTable" SET version = $2 WHERE agent_id = $1'
_DEPLOY: Final = (
    "UPDATE \"LiteLLM_AgentRevision\" SET status = 'deployed', version = $2, decided_by = $3, "
    "decided_at = GREATEST(clock_timestamp(), created_at), note = $4 WHERE id = $1 AND status = 'proposed'"
)
_PLAIN: Final = TypeAdapter(dict[str, object])


@dataclass(frozen=True, slots=True)
class _InTransaction:
    """Stands in for the client in the registry's saves, so that every query they make joins one transaction."""

    db: PrismaTransaction

    @property
    def writer_db(self) -> PrismaTransaction:
        return self.db

    @contextlib.asynccontextmanager
    async def tx(self) -> AsyncGenerator[PrismaTransaction]:
        """The transaction already open: leaving this neither commits nor rolls back."""
        yield self.db


@dataclass(frozen=True, slots=True)
class _Row:
    agent_id: str
    version: int
    created_by: str
    updated_by: str
    updated_at: str
    identity_managed: bool
    columns: Mapping[str, object] = field(repr=False)

    def snapshot(self) -> AgentSnapshot:
        try:
            return AgentSnapshot.from_mapping(self.columns).normalized()
        except (TypeError, ValueError):
            raise UnreadableRevision("The stored agent configuration has an unexpected shape.") from None


_ROW: Final = TypeAdapter(_Row)


@dataclass(frozen=True, slots=True)
class LiveAgent:
    """An agent as it is now. History holds this configuration under this version."""

    version: int
    snapshot: AgentSnapshot = field(repr=False)


@dataclass(frozen=True, slots=True)
class Approval:
    """The proposal whose own row becomes the version."""

    proposal_id: str
    note: str | None = field(repr=False)


async def _read(tx: PrismaTransaction, agent_id: str, lock: Literal["", " FOR NO KEY UPDATE"] = "") -> _Row | None:
    raw: Final = next(iter(await tx.query_raw(_READ + lock, agent_id)), None)
    return None if raw is None else _ROW.validate_python({**raw, "columns": raw})


async def _read_in_turn(
    tx: PrismaTransaction, agent_id: str, lock: Literal["", " FOR NO KEY UPDATE"] = ""
) -> _Row | None:
    await tx.query_raw(_TAKE_TURN, agent_id)
    return await _read(tx, agent_id, lock)


async def _append(
    tx: PrismaTransaction,
    agent_id: str,
    version: int,
    kind: _Kind,
    actor: str,
    snapshot: AgentSnapshot | None,
    *,
    saved_at: str | None = None,
    restored_from: int | None = None,
) -> None:
    await tx.execute_raw(
        _APPEND,
        str(uuid.uuid4()),
        agent_id,
        kind,
        None if kind in ("baseline", "admin_create") else version - 1,
        version,
        actor,
        saved_at,
        _BASELINE_ACTOR if kind == "baseline" else actor,
        None if snapshot is None else seal(snapshot),
        restored_from,
    )


def _holds(config: object, live: AgentSnapshot, agent_id: str) -> bool:
    if not isinstance(config, str):
        return False
    try:
        return unseal(config) == live
    except UnreadableRevision:
        verbose_proxy_logger.warning("A stored version of agent %s cannot be read, so it is recorded again", agent_id)
        return False


async def _recorded_version(tx: PrismaTransaction, row: _Row) -> int:
    """The version under which history holds the agent's live configuration, adding it first when it does not.

    A save made with change requests off, or by an older server, leaves one behind. Only inserts, so that a save
    still locks rows in the registry's own order.
    """
    try:
        live: Final = row.snapshot()
    except UnreadableRevision:  # an admin still has to be able to repair the agent
        verbose_proxy_logger.warning("History omits what agent %s was, because it cannot be read", row.agent_id)
        return row.version
    stored: Final = next(iter(await tx.query_raw(_CONFIG_AT, row.agent_id, row.version)), None)
    if stored is not None and _holds(stored["config"], live, row.agent_id):
        return row.version
    baseline: Final = stored is None and row.version <= 1
    version: Final = row.version if baseline else row.version + 1
    actor: Final = next((name for name in (row.updated_by, row.created_by) if name.strip()), _BASELINE_ACTOR)
    kind: Final[_Kind] = "baseline" if baseline else "admin_edit"
    await _append(tx, row.agent_id, version, kind, actor, live, saved_at=row.updated_at)
    return version


async def hold_live(tx: PrismaTransaction, agent_id: str) -> LiveAgent | None:
    """The agent as it is now, with no save able to move it until the transaction ends. None when there is none.

    Records what history is missing and moves the version there, so commit even when the answer is used to refuse.
    Raises UnreadableRevision for an agent whose configuration cannot be read.
    """
    row: Final = await _read_in_turn(tx, agent_id, " FOR NO KEY UPDATE")
    if row is None:
        return None
    snapshot: Final = row.snapshot()
    version: Final = await _recorded_version(tx, row)
    if version != row.version:
        await tx.execute_raw(_SET_VERSION, agent_id, version)
    return LiveAgent(version, snapshot)


@dataclass(frozen=True, slots=True)
class StoredAgent:
    """An agent's row. Its configuration is read with its version, but history may not hold it yet."""

    agent_id: str
    version: int
    identity_managed: bool
    snapshot: AgentSnapshot = field(repr=False)


def _stored(raw: Mapping[str, object]) -> StoredAgent | None:
    try:
        row: Final = _ROW.validate_python({**raw, "columns": raw})
        return StoredAgent(row.agent_id, row.version, row.identity_managed, row.snapshot())
    except UnreadableRevision:
        verbose_proxy_logger.warning("Agent %s cannot be read, so it is not listed", raw.get("agent_id"))
        return None


async def stored_agents(client: PrismaClient) -> tuple[StoredAgent, ...] | Refused:
    """Every agent the primary holds, by name. One that cannot be read is left out, as no change to it can be made."""
    rows: Final = await transaction(client, lambda tx: tx.query_raw(_READ_ALL))
    return rows if isinstance(rows, Refused) else tuple(agent for row in rows if (agent := _stored(row)) is not None)


async def config_at(tx: PrismaTransaction, agent_id: str, version: int) -> AgentSnapshot | None:
    """The configuration history holds under ``version``. None for one it never held, or for a deletion."""
    stored: Final = next(iter(await tx.query_raw(_CONFIG_AT, agent_id, version)), None)
    return None if stored is None or stored["config"] is None else unseal(str(stored["config"]))


async def _write(
    tx: PrismaTransaction, agent_id: str, live: LiveAgent | None, reviewed: AgentSnapshot, actor: str
) -> AgentResponse:
    """Store what a member can propose, so that every other column keeps what it holds."""
    bound: Final = cast("PrismaClient", _InTransaction(tx))  # cast-ok: the table is read from db alone
    values: Final = _PLAIN.validate_json(canonical_json_bytes(reviewed))
    columns: Final = {
        "agent_card_params": json.dumps(values["agent_card_params"] or {}),
        "litellm_params": json.dumps(values["litellm_params"] or {}),
        "static_headers": json.dumps(values["static_headers"] or {}),
        "extra_headers": list(reviewed.extra_headers or ()),
        "updated_by": actor,
        "updated_at": datetime.now(timezone.utc),
    }
    include: Final = {"object_permission": True, "identity": True}
    row: Final = (
        await agents_table(bound).create(
            data={**columns, "agent_id": agent_id, "agent_name": reviewed.agent_name, "created_by": actor},
            include=include,
        )
        if live is None
        else await agents_table(bound).update(where={"agent_id": agent_id}, data=columns, include=include)
    )
    if row is None:
        raise UnreadableRevision("The agent disappeared while it was locked.")
    return AgentResponse.model_validate(row.model_dump())


@dataclass(frozen=True, slots=True)
class Rollback:
    """The earlier version an admin brought back."""

    version: int


async def save_reviewed(
    tx: PrismaTransaction,
    agent_id: str,
    live: LiveAgent | None,
    reviewed: AgentSnapshot,
    actor: str,
    reason: Approval | Rollback,
) -> AgentResponse | Refused:
    """Save exactly ``reviewed`` as the version after ``live``, for ``reason``.

    An approval closes its proposal at that version, and a rollback adds a row for it.

    ``live`` is what ``hold_live`` answered in this transaction, and None creates the agent. Whether it is still the
    version that was reviewed is the caller's to check. Keep nothing of the transaction after a refusal.
    """
    if live is None and global_agent_registry.get_agent_by_name(reviewed.agent_name) is not None:
        return Refused("name_conflict", "An agent with this name or ID already exists.")
    saved: Final = await _write(tx, agent_id, live, reviewed, actor)
    version: Final = 1 if live is None else live.version + 1
    await tx.execute_raw(_SET_VERSION, agent_id, version)
    stored: Final = await _read(tx, agent_id)
    if stored is None or stored.snapshot() != reviewed:
        return Refused("review_required", "The saved configuration would differ. Submit it for review again.")
    if isinstance(reason, Rollback):
        await _append(tx, agent_id, version, "rollback", actor, reviewed, restored_from=reason.version)
        return saved
    deployed: Final = await tx.execute_raw(_DEPLOY, reason.proposal_id, version, actor, reason.note)
    return saved if deployed else ALREADY_DECIDED


def announce(saved: AgentResponse) -> None:
    """Serve a saved agent from this server's memory. Call it once the save has committed."""
    try:
        global_agent_registry.deregister_agent(agent_name=saved.agent_name)
        global_agent_registry.register_agent(agent_config=saved)
    except Exception as exc:  # noqa: BLE001  # the agent is saved, and the next reload from the database serves it
        verbose_proxy_logger.warning("Agent %s was saved but not refreshed: %s", saved.agent_id, type(exc).__name__)


async def save_version(
    client: PrismaClient,
    agent_id: str | None,
    actor: str,
    write: Callable[[PrismaClient], Awaitable[T]],
) -> T:
    """Run one of the registry's saves, and keep what it leaves live as the agent's next version.

    While change requests are off this only calls ``write``. While they are on, ``write`` gets a client bound to one
    transaction, so the save and its version are stored together or not at all. ``agent_id`` is None when the save
    makes up the ID. A refusal of this function's own is an HTTPException; what ``write`` raises comes out unchanged.
    Turn change requests on only after every server runs this release: an older one records nothing.
    """
    if not change_requests_enabled():
        return await write(client)

    async def save(tx: PrismaTransaction) -> T:
        bound: Final = cast("PrismaClient", _InTransaction(tx))  # cast-ok: the saves use only db, writer_db and tx
        before: Final = None if agent_id is None else await _read_in_turn(tx, agent_id)
        version: Final = 0 if before is None else await _recorded_version(tx, before)
        result: Final = await write(bound)
        saved_id: Final = result.agent_id if isinstance(result, AgentResponse) else str(result["agent_id"])
        await tx.execute_raw(_SET_VERSION, saved_id, version + 1)
        after: Final = await _read(tx, saved_id)
        kind: Final[_Kind] = "delete" if after is None else "admin_create" if before is None else "admin_edit"
        await _append(tx, saved_id, version + 1, kind, actor, None if after is None else after.snapshot())
        return result

    return await _committed(client, save)


async def _committed(client: PrismaClient, save: Callable[[PrismaTransaction], Awaitable[T]]) -> T:
    """``save`` in one transaction, announced after it."""
    async with announced_when_committed():
        outcome: Final = await transaction(client, save)
    if isinstance(outcome, Refused):
        raise HTTPException(status_code=outcome.status, detail=outcome.detail)
    return outcome


async def _agent_is_gone(client: PrismaClient, agent_id: str | None) -> bool:
    """False when the lookup itself fails, so the write's own error is the answer."""
    try:
        agents: Final = AgentsRepository(client, use_writer=True).table
        return await agents.find_unique(where={"agent_id": agent_id}) is None
    except Exception:  # noqa: BLE001  # only a proven absence turns a failed write into a 404
        return False


async def save_version_and_permission(
    client: PrismaClient,
    agent_id: str | None,
    actor: str,
    write: Callable[[PrismaClient], Awaitable[AgentResponse]],
    permission: PermissionEdit | None,
    new_accounts: Mapping[str, str] | None = None,
) -> AgentResponse:
    """``save_version`` of a save that also writes the agent's permission, in one transaction either way.

    ``permission`` edits the row of an existing agent. ``new_accounts`` is the map of the row a new agent's save makes.
    """
    if permission is None and new_accounts is None:
        return await save_version(client, agent_id, actor, write)

    async def save_both(bound: PrismaClient) -> AgentResponse:
        if permission is not None:  # first, so what ``write`` returns already shows it
            async with bound.tx() as tx:
                await save_permission_edit(cast("PrismaTransaction", tx), permission)  # cast-ok: an open transaction
        saved: Final = await write(bound)
        async with bound.tx() as tx:
            made: Final = (saved.object_permission or {}).get("object_permission_id")
            await save_new_accounts(cast("PrismaTransaction", tx), made, new_accounts)  # cast-ok: an open transaction
        return saved

    try:
        result: Final = await (
            save_version(client, agent_id, actor, save_both)
            if change_requests_enabled()
            else _committed(client, lambda tx: save_both(cast("PrismaClient", _InTransaction(tx))))  # cast-ok: as above
        )
    except Exception as failure:  # an agent deleted before a map's write is a 404
        unavailable: Final = isinstance(failure, HTTPException) and failure.status_code == 503
        named: Final = permission is not None and permission.names_accounts
        if named and not unavailable and await _agent_is_gone(client, agent_id):
            raise HTTPException(status_code=404, detail=f"Agent with ID {agent_id} not found") from None
        raise

    from litellm.proxy.proxy_server import user_api_key_cache

    await invalidate_cached_object_permissions(  # the permission first
        (
            None if permission is None else permission.holder.permission_id,
            (result.object_permission or {}).get("object_permission_id"),
        ),
        user_api_key_cache,
    )
    await evict_and_broadcast((AuthObject.agent_object_permission(result.agent_id).key,), user_api_key_cache)
    return result
