from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import timedelta
from typing import TYPE_CHECKING, Final, TypeAlias, TypeVar

from pydantic import BaseModel, TypeAdapter
from typing_extensions import assert_never

from litellm._logging import verbose_proxy_logger
from litellm.proxy.agent_endpoints import agent_history
from litellm.proxy.agent_endpoints.agent_history import Revision, SaveKind, Version
from litellm.proxy.agent_endpoints.agent_snapshot import (
    AgentSnapshot,
    HistoryKeyUnavailable,
    UnreadableRevision,
    canonical_json_bytes,
    configured_history_key,
    same_configuration,
)
from litellm.proxy.agent_endpoints.change_refusal import Refused, stale
from litellm.proxy.agent_endpoints.change_request_flag import change_requests_enabled
from litellm.proxy.agent_endpoints.identity_store import evict_cached_bindings
from litellm.proxy.common_utils.cache_invalidation_pubsub import evict_and_broadcast
from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler
from litellm.proxy.management_helpers.access_group_member_sync import drop_agent_from_access_groups
from litellm.proxy.management_helpers.access_group_team_sync import invalidate_access_group_caches
from litellm.proxy.utils import PrismaClient
from litellm.repositories.base_repository import is_unique_violation
from litellm.repositories.table_repositories import AgentsRepository
from litellm.types.agents import AgentConfig, AgentResponse, PatchAgentRequest

if TYPE_CHECKING:
    from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry
    from litellm.proxy.db.prisma_client import PrismaTransaction

T = TypeVar("T")
BindingKeys: TypeAlias = tuple[tuple[str, str, str], ...]

_LOCK_TIMEOUT_MS: Final = 3_000
_SAVE_RETRY_DELAY_SECONDS: Final = 0.2
_STATEMENT_TIMEOUT_MS: Final = 10_000
_TRANSACTION_TIMEOUT: Final = timedelta(seconds=15)
_DEADLINE_SECONDS: Final = 20
_UNIQUE_VIOLATION: Final = "23505"
_BAD_VALUE_STATES: Final = ("22", "23")  # data exceptions and broken constraints
_AGENT: Final = '"LiteLLM_AgentsTable"'
_CURRENT: Final = f"FROM {_AGENT} WHERE agent_id = $1"
_STATE: Final = f"SELECT version, identity_managed, object_permission_id {_CURRENT}"
# A retry waits for edits already in flight. A new edit never waits on this advisory lock.
_EDIT_STATE: Final = f"SELECT version, object_permission_id, pg_try_advisory_xact_lock_shared(hashtext($1)) {_CURRENT}"
_CLAIM: Final = (
    f"UPDATE {_AGENT} SET version = version + 1 "
    "WHERE agent_id = $1 AND version = COALESCE($2::int, version) RETURNING version"
)
_LOCK_KEYS: Final = (
    'SELECT 1 FROM "LiteLLM_VerificationToken" WHERE agent_id = $1 ORDER BY token COLLATE "C" FOR UPDATE'
)
_TAKE_TURN: Final = "SELECT pg_advisory_xact_lock(hashtext($1))"
_LOCK_PERMISSION: Final = 'SELECT 1 FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id = $1 FOR UPDATE'
_VERSION: Final[TypeAdapter[int]] = TypeAdapter(Version)
_OBJECT: Final = TypeAdapter(dict[str, object])
_STORED_JSON: Final[TypeAdapter[object]] = TypeAdapter(object)
_STORED_JSON_COLUMNS: Final = frozenset(
    ("agent_card_params", "litellm_params", "static_headers", "kill_switch", "object_permission", "identity")
)


@dataclass(frozen=True, slots=True)
class Create:
    agent_id: str
    agent: AgentConfig = field(repr=False)


@dataclass(frozen=True, slots=True)
class Replace:
    agent_id: str
    agent: AgentConfig = field(repr=False)
    validate: Callable[[AgentResponse], None] | None = None


@dataclass(frozen=True, slots=True)
class Patch:
    agent_id: str
    agent: PatchAgentRequest = field(repr=False)
    validate: Callable[[AgentResponse], None] | None = None


@dataclass(frozen=True, slots=True)
class Delete:
    agent_id: str


@dataclass(frozen=True, slots=True)
class Reviewed:
    """A configuration someone approved against ``made_from``, or against no agent at all when that is None."""

    agent_id: str
    made_from: int | None
    snapshot: AgentSnapshot = field(repr=False)


AdminChange: TypeAlias = Create | Replace | Patch | Delete
Record: TypeAlias = Callable[["PrismaTransaction", int], Awaitable[Revision | Refused]]


@dataclass(frozen=True, slots=True)
class LiveAgent:
    version: int
    _row: Mapping[str, object] = field(repr=False)

    def snapshot(self) -> AgentSnapshot:
        return _snapshot_of(self._row)


@dataclass(frozen=True, slots=True)
class Saved:
    """One agent change and the version it became. Call ``publish`` once its transaction has committed."""

    agent_id: str
    version: int
    row: AgentResponse | Mapping[str, object] = field(repr=False)
    stale_bindings: BindingKeys = ()
    detached_groups: tuple[str, ...] = ()

    async def publish(
        self, client: PrismaClient, registry: AgentRegistry, *, team_cache_keys: tuple[str, ...] = ()
    ) -> None:
        from litellm.proxy.proxy_server import user_api_key_cache

        if self.detached_groups:
            await _attempt("access group eviction", invalidate_access_group_caches(self.detached_groups))
        if isinstance(self.row, AgentResponse):
            await _attempt("config sync", publish_config_change_for_object_type(AgentsRepository.table_name))
        await _attempt("identity eviction", evict_cached_bindings(user_api_key_cache, self.stale_bindings))
        if team_cache_keys:
            await _attempt("team eviction", evict_and_broadcast(team_cache_keys, user_api_key_cache))
        committed: Final = self.row if isinstance(self.row, AgentResponse) else None
        await _attempt("registry refresh", registry.apply_committed_agent(client, self.agent_id, committed))


async def _attempt(step: str, effect: Awaitable[object]) -> None:
    try:
        await effect
    except Exception as exc:  # noqa: BLE001  # the change is already committed, and periodic syncs repair a missed step
        verbose_proxy_logger.warning("Agent change %s failed: %s", step, type(exc).__name__)


class _RollBack(Exception):
    def __init__(self, refusal: Refused) -> None:
        super().__init__(refusal.code)
        self.refusal: Final = refusal


def _refusal_for(error: Exception) -> Refused | None:
    """The refusal for a failure this module expects. None for a bug, which has to surface as one."""
    if isinstance(error, _RollBack):
        return error.refusal
    if isinstance(error, HistoryKeyUnavailable):
        return Refused("history_key_unavailable", "History encryption key is unavailable.")
    if isinstance(error, UnreadableRevision):
        return Refused("unreadable_version", "Stored revision cannot be read.")
    if is_contention(error):
        return Refused("retry_transaction", "Another change holds this agent. Try again.")
    if is_unique_violation(error) or PrismaDBExceptionHandler.postgres_sqlstate(error) == _UNIQUE_VIOLATION:
        return Refused("name_conflict", "An agent with this name or ID already exists.")
    if is_outage(error):
        verbose_proxy_logger.warning("Agent change transaction failed: %s", type(error).__name__)
        return Refused("store_unavailable", "The database is unavailable. Try again.")
    return None


def is_contention(error: Exception) -> bool:
    return PrismaDBExceptionHandler.is_deadlock_error(error) or PrismaDBExceptionHandler.is_lock_timeout_error(error)


def _is_bad_value(error: Exception) -> bool:
    """The database works but rejected what it was sent, such as a number too large for its column."""
    state: Final = PrismaDBExceptionHandler.postgres_sqlstate(error)
    if state is not None:
        return state[:2] in _BAD_VALUE_STATES
    return PrismaDBExceptionHandler.is_prisma_data_error(
        error
    ) and not PrismaDBExceptionHandler.is_database_service_unavailable_error(error)


def is_outage(error: Exception) -> bool:
    return (
        isinstance(error, asyncio.TimeoutError)
        or PrismaDBExceptionHandler.is_database_infrastructure_error(error)
        or (PrismaDBExceptionHandler.is_prisma_error(error) and not _is_bad_value(error))
    )


async def transaction(client: PrismaClient, work: Callable[[PrismaTransaction], Awaitable[T | Refused]]) -> T | Refused:
    """Run ``work`` on the primary. Nothing it wrote is kept when it returns a refusal or fails."""

    async def run() -> T:
        async with client.writer_db.tx(timeout=_TRANSACTION_TIMEOUT) as tx:
            await tx.execute_raw(f"SET LOCAL lock_timeout = '{_LOCK_TIMEOUT_MS}ms'")
            await tx.execute_raw(f"SET LOCAL statement_timeout = '{_STATEMENT_TIMEOUT_MS}ms'")
            result: Final = await work(tx)
            if isinstance(result, Refused):
                raise _RollBack(result)
            return result

    try:
        return await asyncio.wait_for(run(), timeout=_DEADLINE_SECONDS)
    except Exception as exc:  # noqa: BLE001  # re-raised below unless it is an expected failure
        refusal: Final = _refusal_for(exc)
        if refusal is None:
            raise
        return refusal


def with_decoded_json(row: Mapping[str, object]) -> Mapping[str, object]:
    """``row`` with the agent's JSON columns as values, since a raw query may return them as text."""

    def decoded(name: str, value: object) -> object:
        if name in _STORED_JSON_COLUMNS and isinstance(value, str):
            return _STORED_JSON.validate_json(value)
        return value

    return {name: decoded(name, value) for name, value in row.items()}


def _snapshot_of(row: AgentResponse | Mapping[str, object]) -> AgentSnapshot:
    columns: Final = row.model_dump() if isinstance(row, BaseModel) else row
    try:
        return AgentSnapshot.from_mapping(with_decoded_json(columns)).normalized()
    except (TypeError, ValueError):
        raise UnreadableRevision("The stored agent configuration has an unexpected shape.") from None


async def read_live(tx: PrismaTransaction, agent_id: str) -> LiveAgent | None:
    row: Final = await tx.query_first(f"SELECT * FROM {_AGENT} WHERE agent_id = $1", agent_id)
    return None if row is None else LiveAgent(_VERSION.validate_python(row["version"]), row)


async def _claim_version(tx: PrismaTransaction, agent_id: str, version: int | None) -> int | Refused:
    """Advance an agent past ``version``, or past whichever it has when that is None. Returns the new version."""
    claimed: Final = await tx.query_first(_CLAIM, agent_id, version)
    if claimed is not None:
        return _VERSION.validate_python(claimed["version"])
    current: Final = await tx.query_first(_STATE, agent_id)
    return stale(None if current is None else _VERSION.validate_python(current["version"]))


def _skips_history() -> bool:
    """History is encrypted. A proxy without a key saves agents as it always has, unless change requests are on."""
    return configured_history_key() is None and not change_requests_enabled()


async def _record_previous(tx: PrismaTransaction, agent_id: str, version: int) -> None:
    """Keep what an agent was before this change, if it is older than history or was saved without a key."""
    if _skips_history() or await agent_history.is_recorded(tx, agent_id, version):
        return
    row: Final = await tx.litellm_agentstable.find_unique(where={"agent_id": agent_id})
    if row is None:
        raise UnreadableRevision("The agent disappeared while its version was locked.")
    actor: Final = row.updated_by if version else row.created_by
    await agent_history.record(
        tx,
        agent_id=agent_id,
        kind="baseline" if version <= 1 else "admin_edit",
        saved_at=row.updated_at,
        version=version,
        actor=actor if actor.strip() else agent_history.BASELINE_ACTOR,
        snapshot=_snapshot_of(row.model_dump()),
    )


async def _advance(tx: PrismaTransaction, change: Replace | Patch | Delete | Reviewed) -> int | Refused:
    query: Final = _EDIT_STATE if isinstance(change, (Replace, Patch)) else _STATE
    state: Final = await tx.query_first(query, change.agent_id)
    if state is None:
        return stale(None) if isinstance(change, Reviewed) else Refused("not_found", "Agent not found.")
    version: Final = _VERSION.validate_python(state["version"])
    if isinstance(change, Reviewed) and version != change.made_from:
        return stale(version)
    # Other writers lock keys and permissions before the agent row, so this has to as well.
    if isinstance(change, Delete) and state["identity_managed"]:
        await tx.query_raw(_LOCK_KEYS, change.agent_id)
    if isinstance(change, (Replace, Patch)) and change.agent.get("object_permission") is not None:
        await tx.query_raw(_LOCK_PERMISSION, state["object_permission_id"])
    # A deletion builds on nothing it read, so a save that lands first does not stand in its way.
    claimed: Final = await _claim_version(tx, change.agent_id, None if isinstance(change, Delete) else version)
    if isinstance(claimed, Refused):
        return claimed
    try:
        await _record_previous(tx, change.agent_id, claimed - 1)
    except UnreadableRevision:
        if isinstance(change, Reviewed):
            raise
        verbose_proxy_logger.warning("History omits what agent %s was, because it cannot be read", change.agent_id)
    return claimed


async def _write_reviewed(tx: PrismaTransaction, reviewed: Reviewed, actor: str) -> AgentResponse:
    values: Final = _OBJECT.validate_json(canonical_json_bytes(reviewed.snapshot))
    columns: Final = {
        "agent_card_params": json.dumps(values["agent_card_params"] or {}),
        "litellm_params": json.dumps(values["litellm_params"]),
        "static_headers": json.dumps(values["static_headers"] or {}),
        "extra_headers": reviewed.snapshot.extra_headers or (),
        "updated_by": actor,
    }
    include: Final = {"object_permission": True, "identity": True}
    row: Final = (
        await tx.litellm_agentstable.create(
            data={
                **columns,
                "agent_id": reviewed.agent_id,
                "agent_name": reviewed.snapshot.agent_name,
                "kill_switch": json.dumps(None),
                "created_by": actor,
            },
            include=include,
        )
        if reviewed.made_from is None
        else await tx.litellm_agentstable.update(where={"agent_id": reviewed.agent_id}, data=columns, include=include)
    )
    if row is None:
        raise UnreadableRevision("The agent disappeared while its version was locked.")
    return AgentResponse.model_validate(row.model_dump())


async def _create(tx: PrismaTransaction, registry: AgentRegistry, change: Create, actor: str) -> Saved | Refused:
    row, bindings = await registry.add_agent_in_transaction(change.agent, tx, actor, change.agent_id)
    version: Final = await _claim_version(tx, change.agent_id, 0)
    return version if isinstance(version, Refused) else Saved(change.agent_id, version, row, bindings)


async def _delete(tx: PrismaTransaction, registry: AgentRegistry, change: Delete) -> Saved | Refused:
    # Access group writes lock groups before agents, so a deletion has to as well.
    groups: Final = await drop_agent_from_access_groups(tx, change.agent_id)
    version: Final = await _advance(tx, change)
    if isinstance(version, Refused):
        return version
    row, bindings = await registry.delete_agent_in_transaction(change.agent_id, tx)
    return Saved(change.agent_id, version, row, bindings, groups)


async def _update(
    tx: PrismaTransaction, registry: AgentRegistry, change: Replace | Patch, actor: str
) -> Saved | Refused:
    version: Final = await _advance(tx, change)
    if isinstance(version, Refused):
        return version
    row, bindings = (
        await registry.update_agent_in_transaction(change.agent_id, change.agent, tx, actor, validate=change.validate)
        if isinstance(change, Replace)
        else await registry.patch_agent_in_transaction(
            change.agent_id, change.agent, tx, actor, validate=change.validate
        )
    )
    return Saved(change.agent_id, version, row, bindings)


async def _save(
    tx: PrismaTransaction, registry: AgentRegistry, change: AdminChange, actor: str
) -> tuple[SaveKind, Saved | Refused]:
    match change:
        case Create():
            return "admin_create", await _create(tx, registry, change, actor)
        case Replace() | Patch():
            return "admin_edit", await _update(tx, registry, change, actor)
        case Delete():
            return "delete", await _delete(tx, registry, change)
        case _:
            assert_never(change)


def _versioned(saved: Saved) -> Saved:
    if not isinstance(saved.row, AgentResponse):
        return saved
    return replace(saved, row=saved.row.model_copy(update={"version": saved.version}))


async def commit(client: PrismaClient, registry: AgentRegistry, change: AdminChange, actor: str) -> Saved | Refused:
    """Make an administrator's change, record the version it produced, and publish it to every cache."""

    async def save(tx: PrismaTransaction) -> Saved | Refused:
        kind, saved = await _save(tx, registry, change, actor)
        if isinstance(saved, Saved) and not _skips_history():
            await agent_history.record(
                tx,
                agent_id=saved.agent_id,
                kind=kind,
                version=saved.version,
                actor=actor,
                snapshot=_snapshot_of(saved.row) if isinstance(saved.row, AgentResponse) else None,
            )
        return saved

    async def save_in_turn(tx: PrismaTransaction) -> Saved | Refused:
        # Saves that lost together would otherwise retry together, and make each other lose again.
        await tx.execute_raw(_TAKE_TURN, change.agent_id)
        return await save(tx)

    first: Final = await transaction(client, save)
    # An administrator's save applies to a newer version just as well, so losing one race is not a conflict.
    raced: Final = isinstance(first, Refused) and first.code == "stale_version"
    if raced:
        # Let the initial burst finish before queuing retries, without holding a database connection.
        await asyncio.sleep(_SAVE_RETRY_DELAY_SECONDS)
    outcome: Final = await transaction(client, save_in_turn) if raced else first
    if isinstance(outcome, Saved):
        await outcome.publish(client, registry)
        return _versioned(outcome)
    if raced and outcome.code == "stale_version":
        return Refused(
            "save_conflict", "This agent changed again. Reload and retry.", current_version=outcome.current_version
        )
    return outcome


async def deploy(
    tx: PrismaTransaction, registry: AgentRegistry, reviewed: Reviewed, actor: str, record: Record
) -> tuple[Saved, Revision] | Refused:
    """Save exactly what was reviewed, in the caller's transaction, with ``record`` writing its history row."""
    if reviewed.made_from is None and registry.has_configured_name(reviewed.snapshot.agent_name):
        return Refused("name_conflict", "This agent name is already configured.")
    version: Final = 1 if reviewed.made_from is None else await _advance(tx, reviewed)
    if isinstance(version, Refused):
        return version
    row: Final = await _write_reviewed(tx, reviewed, actor)
    if reviewed.made_from is None:
        claimed: Final = await _claim_version(tx, reviewed.agent_id, 0)
        if isinstance(claimed, Refused):
            return claimed
    if not same_configuration(_snapshot_of(row), reviewed.snapshot):
        return Refused("review_required", "The saved configuration would differ. Submit it for review again.")
    revision: Final = await record(tx, version)
    if isinstance(revision, Refused):
        return revision
    return Saved(reviewed.agent_id, version, row), revision
