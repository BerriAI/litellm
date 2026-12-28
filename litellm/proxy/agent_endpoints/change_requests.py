"""The life of a proposed change to an agent: what a request may hold, who may see it, and what is stored."""

from __future__ import annotations

import asyncio
import base64
import uuid
from collections.abc import Coroutine, Mapping
from dataclasses import dataclass, field, fields, replace
from datetime import timedelta, timezone
from functools import partial
from itertools import accumulate, chain
from typing import TYPE_CHECKING, Annotated, Final, Literal, TypeAlias, TypeVar, get_args

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictStr,
    TypeAdapter,
    ValidationError,
    ValidationInfo,
    field_validator,
)
from pydantic_core import PydanticCustomError

from litellm._logging import verbose_proxy_logger
from litellm.proxy._types import LitellmUserRoles
from litellm.proxy.agent_endpoints.agent_destinations import refused_address
from litellm.proxy.agent_endpoints.agent_registry import (
    announced_when_committed,
    forget_when_committed,
    global_agent_registry,
)
from litellm.proxy.agent_endpoints.agent_review import (
    displayed,
    displayed_to_author,
    restored,
    review_diff,
    suggested_change,
)
from litellm.proxy.agent_endpoints.agent_snapshot import (
    AgentSnapshot,
    FrozenJsonObject,
    canonical_json_bytes,
    seal,
    unseal,
)
from litellm.proxy.agent_endpoints.agent_transaction import transaction
from litellm.proxy.agent_endpoints.agent_versions import (
    Approval,
    LiveAgent,
    Rollback,
    announce,
    config_at,
    hold_live,
    save_reviewed,
    stored_agents,
)
from litellm.proxy.agent_endpoints.change_refusal import ALREADY_DECIDED, NOT_FOUND, Refused, UnreadableRevision
from litellm.proxy.agent_endpoints.proposal_config import proposed
from litellm.proxy.agent_endpoints.team_grant import (
    TEAM_CHANGED,
    TeamIdentity,
    access_at_review,
    access_of_author,
    editable,
    grant,
)
from litellm.types.integrations.slack_alerting import AgentChangeAlertType, AgentChangeEvent

if TYPE_CHECKING:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.db.prisma_client import PrismaTransaction
    from litellm.proxy.utils import PrismaClient
    from litellm.types.agents import AgentResponse

_Answer = TypeVar("_Answer")
# The message of a validation error of this type is shown to the caller.
_EXPLAINED: Final = "explained"
_READ_ONLY: Final = Refused("read_only_agent", "Edit this agent in the proxy configuration.", "resource_id")
_WRONG_ACTOR: Final = Refused("wrong_actor", "Only the author can withdraw. A different full proxy admin must review.")
_INVALID_SOURCE: Final = Refused("invalid_source", "Select an earlier deployed configuration.", "version")
_PROPOSALS: Final = ("proposal_create", "proposal_edit")
_COLUMNS: Final = (
    "id, resource_type, resource_id, team_id, team_created_at, kind, made_from, version, restored_from, status, "
    "created_by, created_at, decided_by, decided_at, note, config"
)
_INSERT: Final = (
    'INSERT INTO "LiteLLM_AgentRevision" (id, resource_id, kind, made_from, team_id, team_created_at, status, '
    "created_by, config) VALUES ($1, $2, $3, $4, $5, $6::text::timestamptz, 'proposed', $7, $8) "
    f"RETURNING {_COLUMNS}"
)
_FIND: Final = f'SELECT {_COLUMNS} FROM "LiteLLM_AgentRevision" WHERE id = $1'
# A user ID can be given out again after a deletion, and the new holder must not see the old one's proposals.
_OWN: Final = (
    " AND kind IN ('proposal_create', 'proposal_edit') AND created_by = $2 AND created_at >= COALESCE("
    "(SELECT u.created_at AT TIME ZONE 'UTC' FROM \"LiteLLM_UserTable\" u WHERE u.user_id = $2), "
    "'-infinity'::timestamptz)"
)
_CLOSE: Final = (
    'UPDATE "LiteLLM_AgentRevision" SET status = $3, decided_by = $2, note = $4, '
    "decided_at = GREATEST(clock_timestamp(), created_at) WHERE id = $1 AND status = 'proposed' "
    f"RETURNING {_COLUMNS}"
)
_AT_VERSION: Final = (
    f'SELECT {_COLUMNS} FROM "LiteLLM_AgentRevision" '
    "WHERE resource_type = 'agent' AND resource_id = $1 AND version = $2"
)
# A save goes on when its caller stops waiting, so something has to keep it alive until it is done.
_SAVING: Final[set[asyncio.Task[object]]] = set()  # mutable-ok: each task removes itself
_VERSION_OF: Final = 'SELECT version FROM "LiteLLM_AgentsTable" WHERE agent_id = $1'


def _explained(message: str) -> PydanticCustomError:
    return PydanticCustomError(_EXPLAINED, "{reason}", {"reason": message})


def _storable(value: str) -> str:
    """Postgres cannot store a NUL character, so a request that holds one is a mistake and not an outage."""
    if "\x00" in value:
        raise _explained("Remove the NUL character.")
    return value


_Text: TypeAlias = Annotated[StrictStr, AfterValidator(_storable)]
_Version: TypeAlias = Annotated[int, Field(strict=True, ge=0, le=2_147_483_647)]


class Submit(BaseModel):
    """A member's change to an agent, or to a new one when ``resource_id`` is left out."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    resource_type: Literal["agent"]
    team_id: _Text
    resource_id: _Text | None = None
    made_from: Annotated[_Version | None, Field(validate_default=True)] = None
    change: Mapping[str, object] = Field(repr=False)

    @field_validator("team_id")
    @classmethod
    def _named_team(cls, value: str) -> str:
        if not value.strip():
            raise _explained("Select a team.")
        return value

    @field_validator("resource_id")
    @classmethod
    def _named_agent(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise _explained("Select an agent.")
        return value

    @field_validator("made_from")
    @classmethod
    def _base_of_edit(cls, value: int | None, info: ValidationInfo) -> int | None:
        if info.data.get("resource_id") is None and value is not None:
            raise _explained("Creates have no base version.")
        if info.data.get("resource_id") is not None and value is None:
            raise _explained("Specify the version you reviewed.")
        return value


class Restore(BaseModel):
    """Which earlier version an admin brings back, and the version they were looking at."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    version: _Version
    expected_version: _Version


class Decision(BaseModel):
    """An admin's answer to a proposal. A rejection says why."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    deploy: StrictBool
    note: Annotated[_Text | None, Field(max_length=2000, validate_default=True)] = None

    @field_validator("note")
    @classmethod
    def _reason(cls, value: str | None, info: ValidationInfo) -> str | None:
        if info.data.get("deploy") is False and not (value or "").strip():
            raise _explained("Enter a reason for rejection.")
        return value


@dataclass(frozen=True, slots=True)
class Actor:
    """Who reads or closes a change. An admin sees every change, anyone else their own proposals.

    Someone who can only view is offered no action.
    """

    user_id: str
    admin: bool
    view_only: bool = False


_Kind: TypeAlias = Literal[
    "baseline", "admin_create", "admin_edit", "delete", "rollback", "proposal_create", "proposal_edit"
]
_Status: TypeAlias = Literal["proposed", "withdrawn", "deployed", "rejected"]


@dataclass(frozen=True, slots=True, kw_only=True)
class AgentChangeSummary:
    id: str
    resource_type: Literal["agent"]
    resource_id: str
    team_id: str | None
    kind: _Kind
    made_from: int | None
    version: int | None
    restored_from: int | None
    status: _Status
    created_by: str
    created_at: AwareDatetime
    decided_by: str | None
    decided_at: AwareDatetime | None


@dataclass(frozen=True, slots=True, kw_only=True)
class AgentChangeDetail(AgentChangeSummary):
    """One change as the caller may see it. Only an admin gets the comparison."""

    note: str | None
    config: Mapping[str, object] | None
    diff: Mapping[str, object] | None
    suggested_change: Mapping[str, object] | None
    current_version: int | None
    actions: tuple[Literal["deploy", "reject", "withdraw"], ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class _Change(AgentChangeSummary):
    team_created_at: AwareDatetime | None
    note: str | None = field(repr=False)
    config: str | None = field(repr=False)


_CHANGE: Final = TypeAdapter(_Change)
_DETAIL: Final = TypeAdapter(AgentChangeDetail)
_PLAIN: Final = TypeAdapter(dict[str, object])


def invalid_field(error: ValidationError) -> Refused:
    """The first thing wrong with a request body, without repeating what was sent there."""
    first: Final = error.errors(include_input=False)[0]
    name: Final = ".".join(map(str, first["loc"])) or "body"
    explained: Final = first["msg"] if first["type"] == _EXPLAINED else None
    if error.title == Decision.__name__ and name == "note":
        return Refused("invalid_note", explained or "Enter a note of at most 2,000 characters.", name)
    return Refused("invalid_field", explained or "Check this field and try again.", name)


def _stale(current_version: int | None) -> Refused:
    message: Final = "This agent changed. Reload it and review the changes."
    return Refused("stale_version", message, current_version=current_version)


async def _base_of(client: PrismaClient, agent_id: str, made_from: int | None) -> LiveAgent | Refused:
    """The agent an edit is made to, as long as it is still at the version its author read."""
    # Commits whatever is answered: history that had to catch up stays caught up, so the next proposal can succeed.
    live: Final = await transaction(client, lambda tx: hold_live(tx, agent_id))
    if isinstance(live, Refused):
        return live
    if live is None:
        return _READ_ONLY if global_agent_registry.is_config_agent(agent_id) else NOT_FOUND
    return live if live.version == made_from else _stale(live.version)


async def _store(
    tx: PrismaTransaction,
    agent_id: str,
    base: LiveAgent | None,
    team: TeamIdentity,
    actor: Actor,
    candidate: AgentSnapshot,
) -> AgentChangeDetail | Refused:
    if base is not None:
        live: Final = await hold_live(tx, agent_id)
        if live is None or live.version != base.version:
            return _stale(None if live is None else live.version)
    # A save writes an empty object for no settings, so the proposal holds what will be read back.
    stored: Final = replace(candidate, litellm_params=candidate.litellm_params or {})
    rows: Final = await tx.query_raw(
        _INSERT,
        str(uuid.uuid4()),
        agent_id,
        "proposal_create" if base is None else "proposal_edit",
        None if base is None else base.version,
        team.team_id,
        team.created_at.isoformat(),
        actor.user_id,
        seal(stored),
    )
    return await _detail(tx, actor, _CHANGE.validate_python(next(iter(rows))))


def _alert(actor: Actor, change: AgentChangeDetail, stored: AgentSnapshot | None) -> None:
    """Report a change that is now saved to the alert receivers. Never waits for them, and never raises."""
    from litellm.proxy.proxy_server import proxy_logging_obj

    try:
        event: Final = AgentChangeEvent(
            event=AgentChangeAlertType.agent_change_proposed
            if change.status == "proposed"
            else AgentChangeAlertType.agent_change_decided,
            proposal_id=uuid.UUID(change.id),
            agent_name=change.resource_id if stored is None else stored.agent_name,
            actor=actor.user_id,
            status=change.status,
            version=change.version,
        )
        proxy_logging_obj.slack_alerting_instance.change_alerts.enqueue(event)
    except Exception as exc:  # noqa: BLE001  # the change is saved, so an alert must not report it as failed
        verbose_proxy_logger.warning("Agent change alert failed: %s", type(exc).__name__)


async def propose(
    client: PrismaClient, auth: UserAPIKeyAuth, request: Submit, *, proxy_url: str
) -> AgentChangeDetail | Refused:
    """Store a change for review. The live agent keeps its configuration.

    Never raises for a refusal. It reads the team and resolves new addresses outside any transaction.
    """
    creating: Final = request.resource_id is None
    agent_id: Final = request.resource_id or str(uuid.uuid4())
    team: Final = await access_of_author(client, auth, request.team_id, agent_id, creating=creating)
    if isinstance(team, Refused):
        return team
    base: Final = None if creating else await _base_of(client, agent_id, request.made_from)
    if isinstance(base, Refused):
        return base
    live: Final = None if base is None else base.snapshot
    candidate: Final = proposed(live, request.change, agent_id=agent_id, proxy_url=proxy_url)
    if isinstance(candidate, Refused):
        return candidate
    refused: Final = await refused_address(live, candidate)
    if refused is not None:
        return refused
    # The address check waits on the network, long enough for the author to lose the team or the agent.
    current: Final = await access_of_author(client, auth, request.team_id, agent_id, creating=creating)
    if isinstance(current, Refused):
        return current
    # access_of_author refuses a key without a user.
    actor: Final = Actor(str(auth.user_id), admin=auth.user_role == LitellmUserRoles.PROXY_ADMIN)
    stored: Final = await transaction(client, lambda tx: _store(tx, agent_id, base, current, actor, candidate))
    if not isinstance(stored, Refused):
        _alert(actor, stored, candidate)
    return stored


async def _find(
    tx: PrismaTransaction, change_id: str, actor: Actor, lock: Literal["", " FOR UPDATE"] = ""
) -> _Change | None:
    scope: Final = () if actor.admin else (actor.user_id,)
    query: Final = _FIND + ("" if actor.admin else _OWN) + lock
    row: Final = next(iter(await tx.query_raw(query, change_id, *scope)), None)
    return None if row is None else _CHANGE.validate_python(row)


def _readable(change: _Change) -> AgentSnapshot | None:
    try:
        return None if change.config is None else unseal(change.config)
    except UnreadableRevision:
        return None


@dataclass(frozen=True, slots=True)
class _Comparison:
    base: AgentSnapshot | None
    proposed: AgentSnapshot


async def _comparison(tx: PrismaTransaction, change: _Change, proposal: AgentSnapshot | None) -> _Comparison | None:
    """What a proposal changes. None once either side cannot be read, so that it can still be closed."""
    if change.kind not in _PROPOSALS or proposal is None:
        return None
    if change.made_from is None:
        return _Comparison(None, proposal)
    try:
        base: Final = await config_at(tx, change.resource_id, change.made_from)
    except UnreadableRevision:
        return None
    return None if base is None else _Comparison(base, proposal)


def _plain(value: FrozenJsonObject | None) -> Mapping[str, object] | None:
    return None if value is None else _PLAIN.validate_json(canonical_json_bytes(value))


def _config(actor: Actor, snapshot: AgentSnapshot | None, compared: _Comparison | None) -> FrozenJsonObject | None:
    if actor.admin:
        return None if snapshot is None else displayed(snapshot)
    return None if compared is None else displayed_to_author(compared.base, compared.proposed)


def _actions(change: _Change, actor: Actor, *, deployable: bool) -> tuple[Literal["deploy", "reject", "withdraw"], ...]:
    if change.status != "proposed" or actor.view_only:
        return ()
    if change.created_by == actor.user_id:
        return ("withdraw",)
    return ("deploy", "reject") if deployable else ("reject",)


async def _detail(tx: PrismaTransaction, actor: Actor, change: _Change) -> AgentChangeDetail:
    proposal: Final = change.kind in _PROPOSALS
    live: Final = next(iter(await tx.query_raw(_VERSION_OF, change.resource_id)), None) if proposal else None
    current_version: Final = None if live is None else live["version"]
    outdated: Final = change.status == "proposed" and current_version != change.made_from
    revisable: Final = change.created_by == actor.user_id and (change.status == "rejected" or outdated)
    snapshot: Final = _readable(change)
    compared: Final = await _comparison(tx, change, snapshot)
    return _DETAIL.validate_python(
        {
            **{column.name: getattr(change, column.name) for column in fields(AgentChangeSummary)},
            "note": change.note,
            "config": _plain(_config(actor, snapshot, compared)),
            "diff": _plain(review_diff(compared.base, compared.proposed)) if compared and actor.admin else None,
            "suggested_change": _plain(suggested_change(compared.base, compared.proposed))
            if compared and revisable
            else None,
            "current_version": current_version,
            "actions": _actions(change, actor, deployable=compared is not None and not outdated),
        }
    )


async def read(client: PrismaClient, actor: Actor, change_id: str) -> AgentChangeDetail | Refused:
    """The change ``change_id`` as ``actor`` may see it. One they may not see is not found."""

    async def work(tx: PrismaTransaction) -> AgentChangeDetail | Refused:
        change: Final = await _find(tx, change_id, actor)
        return NOT_FOUND if change is None else await _detail(tx, actor, change)

    return await transaction(client, work)


@dataclass(frozen=True, slots=True, kw_only=True)
class ListedAgentChange(AgentChangeSummary):
    """A row of a list. ``agent_name`` is None while the agent does not exist, before approval or after deletion."""

    agent_name: str | None


@dataclass(frozen=True, slots=True)
class AgentChangePage:
    items: tuple[ListedAgentChange, ...]
    next_cursor: str | None


class ListQuery(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True)
    status: _Status | None = None
    resource_id: _Text | None = None
    cursor: str | None = None


def _in_utc(value: AwareDatetime) -> AwareDatetime:
    """Postgres refuses some offsets that Python takes, and no cursor made here carries one."""
    if value.utcoffset() != timedelta(0):
        raise _explained("Use a cursor from an earlier page.")
    return value


class _Older(BaseModel):
    """Where a page of changes ended, newest first by when each was made."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    created_at: Annotated[AwareDatetime, AfterValidator(_in_utc)]
    id: _Text


class _Earlier(BaseModel):
    """Where a page of one agent's versions ended."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    version: _Version


_Position = TypeVar("_Position", _Older, _Earlier)
_BAD_CURSOR: Final = Refused("invalid_field", "Use a cursor from an earlier page.", "cursor")
_PAGE_SIZE: Final = 50
_LISTED: Final = TypeAdapter(ListedAgentChange)
_SUMMARY: Final = ", ".join(column.name for column in fields(AgentChangeSummary))
_NAMED: Final = 'LEFT JOIN "LiteLLM_AgentsTable" a ON a.agent_id = c.resource_id'


def _position(cursor: str, shape: type[_Position]) -> _Position | Refused:
    try:
        return shape.model_validate_json(base64.urlsafe_b64decode(cursor.encode()))
    except ValueError:
        return _BAD_CURSOR


def _cursor_after(last: ListedAgentChange, *, by_version: bool) -> str:
    position: Final = (
        _Earlier(version=last.version or 0)
        if by_version
        else _Older(created_at=last.created_at.astimezone(timezone.utc), id=last.id)
    )
    return base64.urlsafe_b64encode(position.model_dump_json().encode()).decode()


def _conditions(fixed: tuple[object, ...], *optional: tuple[str, tuple[object, ...]]) -> tuple[str, tuple[object, ...]]:
    """The conditions that have values, their parameters numbered after the ``fixed`` ones."""
    kept: Final = tuple((condition, values) for condition, values in optional if values)
    firsts: Final = accumulate((len(values) for _, values in kept), initial=len(fixed) + 1)
    numbered: Final = (
        condition.format(*(f"${first + offset}" for offset in range(len(values))))
        for (condition, values), first in zip(kept, firsts)
    )
    bound: Final = tuple(chain.from_iterable(values for _, values in kept))
    return "".join(f" AND {condition}" for condition in numbered), (*fixed, *bound)


def _versions(actor: Actor, agent_id: str, after: _Earlier | None) -> tuple[str, tuple[object, ...]]:
    """The conditions and parameters for one agent's saved versions."""
    scope: Final = () if actor.admin else (actor.user_id,)
    return _conditions((agent_id, *scope), ("version < {}", () if after is None else (after.version,)))


def _versions_sql(actor: Actor, conditions: str) -> str:
    """Newest version first: an old proposal can be the latest one approved."""
    return (
        f'SELECT c.*, a.agent_name FROM (SELECT {_SUMMARY} FROM "LiteLLM_AgentRevision" '
        f"WHERE resource_type = 'agent' AND resource_id = $1 AND status = 'deployed'"
        f"{'' if actor.admin else _OWN}{conditions} "
        f"ORDER BY version DESC LIMIT {_PAGE_SIZE + 1}) c {_NAMED} ORDER BY c.version DESC"
    )


def _newest(actor: Actor, query: ListQuery, after: _Older | None) -> tuple[str, tuple[object, ...]]:
    """The conditions and parameters for changes by when they were made."""
    kinds: Final = get_args(_Kind) if actor.admin else _PROPOSALS
    scope: Final = () if actor.admin else (actor.user_id,)
    return _conditions(
        (list(kinds), *scope),
        ("status = {}", () if query.status is None else (query.status,)),
        ("resource_id = {}", () if query.resource_id is None else (query.resource_id,)),
        (
            "(created_at, id) < ({}::text::timestamptz, {})",
            () if after is None else (after.created_at.isoformat(), after.id),
        ),
    )


def _newest_sql(actor: Actor, conditions: str) -> str:
    """Each kind is read through its own index, then the pages are merged."""
    newest: Final = f"ORDER BY created_at DESC, id DESC LIMIT {_PAGE_SIZE + 1}"
    return (
        "SELECT c.*, a.agent_name FROM (SELECT page.* FROM unnest($1::text[]) AS wanted(of_kind) "
        f'CROSS JOIN LATERAL (SELECT {_SUMMARY} FROM "LiteLLM_AgentRevision" '
        f"WHERE kind = wanted.of_kind{'' if actor.admin else _OWN}{conditions} {newest}) page {newest}) c "
        f"{_NAMED} ORDER BY c.created_at DESC, c.id DESC"
    )


def _selected(actor: Actor, query: ListQuery) -> tuple[str, tuple[object, ...], bool] | Refused:
    """The conditions and parameters for one page, and whether it walks the versions of one agent."""
    if query.status == "deployed" and query.resource_id is not None:
        earlier: Final = None if query.cursor is None else _position(query.cursor, _Earlier)
        if isinstance(earlier, Refused):
            return earlier
        return (*_versions(actor, query.resource_id, earlier), True)
    older: Final = None if query.cursor is None else _position(query.cursor, _Older)
    if isinstance(older, Refused):
        return older
    return (*_newest(actor, query, older), False)


async def page(client: PrismaClient, actor: Actor, query: ListQuery) -> AgentChangePage | Refused:
    """The changes ``read`` would show ``actor``, a page at a time and without their configurations."""
    selected: Final = _selected(actor, query)
    if isinstance(selected, Refused):
        return selected
    conditions, values, by_version = selected
    listing_sql: Final = _versions_sql(actor, conditions) if by_version else _newest_sql(actor, conditions)
    rows: Final = await transaction(client, lambda tx: tx.query_raw(listing_sql, *values))
    if isinstance(rows, Refused):
        return rows
    items: Final = tuple(_LISTED.validate_python(row) for row in rows[:_PAGE_SIZE])
    more: Final = len(rows) > _PAGE_SIZE
    return AgentChangePage(items, _cursor_after(items[-1], by_version=by_version) if more else None)


def _decidable(change: _Change | None, actor: Actor, *, withdrawing: bool) -> _Change | Refused:
    """The proposal, if ``actor`` may close it now. Its author may withdraw it, and another admin may decide it."""
    if change is None or change.kind not in _PROPOSALS:
        return NOT_FOUND
    # For a proxy admin, an equal ID is the author even if it was deleted and made again. Otherwise recreating an
    # account would let an admin approve their own change, and withdrawing gives nothing a rejection does not.
    own: Final = change.created_by == actor.user_id
    if not (own if withdrawing else actor.admin and not own):
        return _WRONG_ACTOR
    return change if change.status == "proposed" else ALREADY_DECIDED


async def _close(
    client: PrismaClient, actor: Actor, proposal_id: str, status: Literal["withdrawn", "rejected"], note: str | None
) -> AgentChangeDetail | Refused:
    async def work(tx: PrismaTransaction) -> tuple[AgentChangeDetail, AgentSnapshot | None] | Refused:
        held: Final = await _find(tx, proposal_id, actor, " FOR UPDATE")
        pending: Final = _decidable(held, actor, withdrawing=status == "withdrawn")
        if isinstance(pending, Refused):
            return pending
        row: Final = next(iter(await tx.query_raw(_CLOSE, proposal_id, actor.user_id, status, note)), None)
        if row is None:
            return ALREADY_DECIDED
        return await _detail(tx, actor, _CHANGE.validate_python(row)), _readable(pending)

    closed: Final = await transaction(client, work)
    if isinstance(closed, Refused):
        return closed
    _alert(actor, *closed)
    return closed[0]


async def withdraw(client: PrismaClient, actor: Actor, proposal_id: str) -> AgentChangeDetail | Refused:
    """Close a proposal its author no longer wants. It leaves ``proposed`` at most once."""
    return await _close(client, actor, proposal_id, "withdrawn", None)


@dataclass(frozen=True, slots=True)
class _Proposal:
    change: _Change
    team: TeamIdentity
    candidate: AgentSnapshot = field(repr=False)


async def _proposal_of(tx: PrismaTransaction, actor: Actor, proposal_id: str) -> _Proposal | Refused:
    pending: Final = _decidable(await _find(tx, proposal_id, actor), actor, withdrawing=False)
    if isinstance(pending, Refused):
        return pending
    if pending.team_id is None or pending.team_created_at is None:
        return TEAM_CHANGED
    if pending.config is None:
        return Refused("unreadable_version", "Stored revision cannot be read.")
    return _Proposal(pending, TeamIdentity(pending.team_id, pending.team_created_at), unseal(pending.config))


def _moved_on(live: LiveAgent | None, made_from: int | None) -> Refused | None:
    """Why a proposal made from ``made_from`` no longer applies to ``live``."""
    version: Final = None if live is None else live.version
    return None if version == made_from else _stale(version)


async def _save_approved(
    tx: PrismaTransaction, actor: Actor, proposal: _Proposal, note: str | None
) -> tuple[AgentChangeDetail, AgentResponse] | Refused:
    change: Final = proposal.change
    held: Final = _decidable(await _find(tx, change.id, actor, " FOR UPDATE"), actor, withdrawing=False)
    if isinstance(held, Refused):
        return held
    live: Final = await hold_live(tx, change.resource_id)
    moved: Final = _moved_on(live, change.made_from)
    if moved is not None:
        return moved
    approval: Final = Approval(change.id, note)
    saved: Final = await save_reviewed(tx, change.resource_id, live, proposal.candidate, actor.user_id, approval)
    if isinstance(saved, Refused):
        return saved
    granted: Final = await grant(tx, proposal.team, change.created_by, change.resource_id) if live is None else ()
    if isinstance(granted, Refused):
        return granted
    await forget_when_committed(saved, *granted)
    deployed: Final = await _find(tx, change.id, actor)
    return NOT_FOUND if deployed is None else (await _detail(tx, actor, deployed), saved)


async def _approve(
    client: PrismaClient, actor: Actor, proposal_id: str, note: str | None
) -> AgentChangeDetail | Refused:
    proposal: Final = await transaction(client, lambda tx: _proposal_of(tx, actor, proposal_id))
    if isinstance(proposal, Refused):
        return proposal
    change: Final = proposal.change
    # Commits whatever is answered, as reading the agent for a proposal does.
    live: Final = await transaction(client, lambda tx: hold_live(tx, change.resource_id))
    if isinstance(live, Refused):
        return live
    moved: Final = _moved_on(live, change.made_from)
    if moved is not None:
        return moved
    refused: Final = await refused_address(None if live is None else live.snapshot, proposal.candidate)
    if refused is not None:
        # The reviewer did not write the configuration, so a problem in it is not a mistake in their request.
        return replace(refused, code="review_required") if refused.code == "invalid_field" else refused
    # Last, so that only moments pass between this check and the save.
    lost: Final = await access_at_review(
        client, proposal.team, change.created_by, change.resource_id, creating=live is None
    )
    if lost is not None:
        return lost
    async with announced_when_committed():
        outcome: Final = await transaction(client, lambda tx: _save_approved(tx, actor, proposal, note))
        if not isinstance(outcome, Refused):
            # Before anything is awaited, so that a later save is not served first and then overwritten by this one.
            announce(outcome[1])
            _alert(actor, outcome[0], proposal.candidate)
    return outcome if isinstance(outcome, Refused) else outcome[0]


async def _to_the_end(saving: Coroutine[object, object, _Answer]) -> _Answer:
    """Finish a save that has started, even if the caller stops waiting."""
    task: Final = asyncio.create_task(saving)
    _SAVING.add(task)
    task.add_done_callback(_SAVING.discard)
    return await asyncio.shield(task)


async def decide(
    client: PrismaClient, actor: Actor, proposal_id: str, decision: Decision
) -> AgentChangeDetail | Refused:
    """Reject a proposal, or save exactly the configuration it holds if the agent is still the one it was made from.

    Never raises for a refusal. An approval that has started finishes even if the caller stops waiting.
    """
    if not decision.deploy:
        return await _close(client, actor, proposal_id, "rejected", decision.note)
    return await _to_the_end(_approve(client, actor, proposal_id, decision.note))


@dataclass(frozen=True, slots=True, kw_only=True)
class EditableAgent:
    """An agent a member may propose a change to. ``version`` is what an edit of it names as ``made_from``."""

    agent_id: str
    agent_name: str
    version: int
    agent_card_params: Mapping[str, object] | None
    litellm_params: Mapping[str, object] | None


_EDITABLE: Final = TypeAdapter(EditableAgent)


async def editable_agents(
    client: PrismaClient, auth: UserAPIKeyAuth, team_id: str
) -> tuple[EditableAgent, ...] | Refused:
    """The agents this key may propose changes to for the team, with the values a member may not see left out."""
    allowed: Final = await editable(client, auth, team_id, partial(stored_agents, client))
    if isinstance(allowed, Refused):
        return allowed
    shown: Final = (
        (agent, _PLAIN.validate_json(canonical_json_bytes(displayed_to_author(agent.snapshot, agent.snapshot))))
        for agent in allowed
    )
    return tuple(
        _EDITABLE.validate_python(
            {
                "agent_id": agent.agent_id,
                "agent_name": agent.snapshot.agent_name,
                "version": agent.version,
                "agent_card_params": config.get("agent_card_params"),
                "litellm_params": config.get("litellm_params"),
            }
        )
        for agent, config in shown
    )


async def _expected(tx: PrismaTransaction, agent_id: str, version: int) -> LiveAgent | Refused:
    """The agent, as long as it is still at the version the caller was looking at."""
    live: Final = await hold_live(tx, agent_id)
    if live is None:
        return _READ_ONLY if global_agent_registry.is_config_agent(agent_id) else NOT_FOUND
    return live if live.version == version else _stale(live.version)


async def _source_of(
    tx: PrismaTransaction, agent_id: str, request: Restore
) -> tuple[AgentSnapshot, AgentSnapshot] | Refused:
    """The agent as it is and as it was at the version to bring back."""
    live: Final = await _expected(tx, agent_id, request.expected_version)
    if isinstance(live, Refused):
        return live
    earlier: Final = request.version < live.version
    source: Final = await config_at(tx, agent_id, request.version) if earlier else None
    return _INVALID_SOURCE if source is None else (live.snapshot, source)


async def _save_restored(
    tx: PrismaTransaction, actor: Actor, agent_id: str, request: Restore, candidate: AgentSnapshot
) -> tuple[AgentChangeDetail, AgentResponse] | Refused:
    live: Final = await _expected(tx, agent_id, request.expected_version)
    if isinstance(live, Refused):
        return live
    rollback: Final = Rollback(request.version)
    saved: Final = await save_reviewed(tx, agent_id, live, candidate, actor.user_id, rollback)
    if isinstance(saved, Refused):
        return saved
    await forget_when_committed(saved)
    row: Final = next(iter(await tx.query_raw(_AT_VERSION, agent_id, live.version + 1)))
    return await _detail(tx, actor, _CHANGE.validate_python(row)), saved


async def _restore(client: PrismaClient, actor: Actor, agent_id: str, request: Restore) -> AgentChangeDetail | Refused:
    # Commits whatever is answered, as reading the agent for a proposal does.
    found: Final = await transaction(client, lambda tx: _source_of(tx, agent_id, request))
    if isinstance(found, Refused):
        return found
    live, source = found
    candidate: Final = restored(live, source)
    if isinstance(candidate, Refused):
        return candidate
    refused: Final = await refused_address(live, candidate, source)
    if refused is not None:
        return replace(refused, code="review_required") if refused.code == "invalid_field" else refused
    async with announced_when_committed():
        outcome: Final = await transaction(client, lambda tx: _save_restored(tx, actor, agent_id, request, candidate))
        if not isinstance(outcome, Refused):
            announce(outcome[1])  # before anything is awaited, as after an approval
    return outcome if isinstance(outcome, Refused) else outcome[0]


async def restore(client: PrismaClient, actor: Actor, agent_id: str, request: Restore) -> AgentChangeDetail | Refused:
    """Save an earlier version of an agent as its newest one, keeping the credentials it has now. Admins only.

    Never raises for a refusal. A restore that has started finishes even if the caller stops waiting.
    """
    if not actor.admin:
        return NOT_FOUND
    return await _to_the_end(_restore(client, actor, agent_id, request))
