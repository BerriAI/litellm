"""Numbered versions of an agent, kept around the registry's own saves."""

from __future__ import annotations

import json
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Final, Literal, TypeAlias, TypeVar

from fastapi import HTTPException
from pydantic import TypeAdapter

from litellm._logging import verbose_proxy_logger
from litellm.proxy.agent_endpoints.agent_registry import (
    announced_when_committed,
    global_agent_registry,
    save_agent_record,
)
from litellm.proxy.agent_endpoints.agent_snapshot import AgentSnapshot, canonical_json_bytes, seal, unseal
from litellm.proxy.agent_endpoints.agent_transaction import transaction
from litellm.proxy.agent_endpoints.change_refusal import ALREADY_DECIDED, Refused, UnreadableRevision
from litellm.proxy.agent_endpoints.change_request_flag import change_requests_enabled
from litellm.proxy.utils import PrismaClient
from litellm.repositories import rows as database_rows
from litellm.repositories import transactions
from litellm.types.agents import AgentResponse

T = TypeVar("T", bound="AgentResponse | Mapping[str, object]")
_Kind: TypeAlias = Literal["baseline", "admin_create", "admin_edit", "delete", "rollback"]

_BASELINE_ACTOR: Final = "system:legacy-capture"

_PLAIN: Final = TypeAdapter(dict[str, object])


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


async def _read(
    tx: transactions.QueryTransaction, agent_id: str, lock: Literal["", " FOR NO KEY UPDATE"] = ""
) -> _Row | None:
    agents: Final = database_rows.AgentRowsRepository(tx)
    records: Final = await agents.lock_agent_version(agent_id) if lock else await agents.read_agent_version(agent_id)
    raw: Final = next(iter(records), None)
    return None if raw is None else _ROW.validate_python({**raw, "columns": raw})


async def _read_in_turn(
    tx: transactions.QueryTransaction, agent_id: str, lock: Literal["", " FOR NO KEY UPDATE"] = ""
) -> _Row | None:
    await database_rows.AgentRowsRepository(tx).lock_agent_id(agent_id)
    return await _read(tx, agent_id, lock)


async def _append(
    tx: transactions.QueryTransaction,
    agent_id: str,
    version: int,
    kind: _Kind,
    actor: str,
    snapshot: AgentSnapshot | None,
    *,
    saved_at: str | None = None,
    restored_from: int | None = None,
) -> None:
    await database_rows.AgentRevisionRowsRepository(tx).append_agent_version(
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


async def _recorded_version(tx: transactions.QueryTransaction, row: _Row) -> int:
    """The version under which history holds the agent's live configuration, adding it first when it does not.

    A save made with change requests off, or by an older server, leaves one behind. Only inserts, so that a save
    still locks rows in the registry's own order.
    """
    try:
        live: Final = row.snapshot()
    except UnreadableRevision:  # an admin still has to be able to repair the agent
        verbose_proxy_logger.warning("History omits what agent %s was, because it cannot be read", row.agent_id)
        return row.version
    stored: Final = next(
        iter(await database_rows.AgentRevisionRowsRepository(tx).version_config(row.agent_id, row.version)), None
    )
    if stored is not None and _holds(stored["config"], live, row.agent_id):
        return row.version
    baseline: Final = stored is None and row.version <= 1
    version: Final = row.version if baseline else row.version + 1
    actor: Final = next((name for name in (row.updated_by, row.created_by) if name.strip()), _BASELINE_ACTOR)
    kind: Final[_Kind] = "baseline" if baseline else "admin_edit"
    await _append(tx, row.agent_id, version, kind, actor, live, saved_at=row.updated_at)
    return version


async def hold_live(tx: transactions.QueryTransaction, agent_id: str) -> LiveAgent | None:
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
        await database_rows.AgentRowsRepository(tx).set_agent_version(agent_id, version)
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
    rows: Final = await transaction(client, lambda tx: database_rows.AgentRowsRepository(tx).stored_agent_versions())
    return rows if isinstance(rows, Refused) else tuple(agent for row in rows if (agent := _stored(row)) is not None)


async def config_at(tx: transactions.QueryTransaction, agent_id: str, version: int) -> AgentSnapshot | None:
    """The configuration history holds under ``version``. None for one it never held, or for a deletion."""
    stored: Final = next(
        iter(await database_rows.AgentRevisionRowsRepository(tx).version_config(agent_id, version)), None
    )
    return None if stored is None or stored["config"] is None else unseal(str(stored["config"]))


async def _write(
    tx: transactions.QueryTransaction, agent_id: str, live: LiveAgent | None, reviewed: AgentSnapshot, actor: str
) -> AgentResponse:
    """Store what a member can propose, so that every other column keeps what it holds."""
    values: Final = _PLAIN.validate_json(canonical_json_bytes(reviewed))
    columns: Final = {
        "agent_card_params": json.dumps(values["agent_card_params"] or {}),
        "litellm_params": json.dumps(values["litellm_params"] or {}),
        "static_headers": json.dumps(values["static_headers"] or {}),
        "extra_headers": list(reviewed.extra_headers or ()),
        "updated_by": actor,
        "updated_at": datetime.now(timezone.utc),
    }
    return AgentResponse.model_validate(
        (
            await save_agent_record(
                tx,
                None if live is None else agent_id,
                {**columns, "agent_id": agent_id, "agent_name": reviewed.agent_name, "created_by": actor}
                if live is None
                else columns,
                None,
                {},
            )
        ).model_dump()
    )


@dataclass(frozen=True, slots=True)
class Rollback:
    """The earlier version an admin brought back."""

    version: int


async def save_reviewed(
    tx: transactions.QueryTransaction,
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
    await database_rows.AgentRowsRepository(tx).set_agent_version(agent_id, version)
    stored: Final = await _read(tx, agent_id)
    if stored is None or stored.snapshot() != reviewed:
        return Refused("review_required", "The saved configuration would differ. Submit it for review again.")
    if isinstance(reason, Rollback):
        await _append(tx, agent_id, version, "rollback", actor, reviewed, restored_from=reason.version)
        return saved
    deployed: Final = await database_rows.AgentRevisionRowsRepository(tx).deploy_proposal(
        reason.proposal_id, version, actor, reason.note
    )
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
    write: Callable[[PrismaClient | transactions.QueryTransaction], Awaitable[T]],
) -> T:
    """Run one of the registry's saves, and keep what it leaves live as the agent's next version.

    While change requests are off this only calls ``write``. While they are on, ``write`` gets a client bound to one
    transaction, so the save and its version are stored together or not at all. ``agent_id`` is None when the save
    makes up the ID. A refusal of this function's own is an HTTPException; what ``write`` raises comes out unchanged.
    Turn change requests on only after every server runs this release: an older one records nothing.
    """
    if not change_requests_enabled():
        async with announced_when_committed():
            return await write(client)

    async def save(tx: transactions.QueryTransaction) -> T:

        before: Final = None if agent_id is None else await _read_in_turn(tx, agent_id)
        version: Final = 0 if before is None else await _recorded_version(tx, before)
        result: Final = await write(tx)
        saved_id: Final = result.agent_id if isinstance(result, AgentResponse) else str(result["agent_id"])
        await database_rows.AgentRowsRepository(tx).set_agent_version(saved_id, version + 1)
        after: Final = await _read(tx, saved_id)
        kind: Final[_Kind] = "delete" if after is None else "admin_create" if before is None else "admin_edit"
        await _append(tx, saved_id, version + 1, kind, actor, None if after is None else after.snapshot())
        return result

    async with announced_when_committed():
        outcome: Final = await transaction(client, save)
    if isinstance(outcome, Refused):
        raise HTTPException(status_code=outcome.status, detail=outcome.detail)
    return outcome
