from __future__ import annotations

import binascii
import hmac
import json
from base64 import urlsafe_b64decode, urlsafe_b64encode
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Annotated, Final, Literal

from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from litellm.proxy.agent_endpoints import agent_history
from litellm.proxy.agent_endpoints.agent_commit import read_live
from litellm.proxy.agent_endpoints.agent_history import AgentChangeSummary, QueuePosition, Revision, Status, Version
from litellm.proxy.agent_endpoints.agent_review import displayed, displayed_to_author, review_diff, suggested_change
from litellm.proxy.agent_endpoints.agent_snapshot import (
    FrozenJsonObject,
    HistoryKeyUnavailable,
    UnreadableRevision,
    canonical_json_bytes,
)
from litellm.proxy.agent_endpoints.change_refusal import Refused, storable
from litellm.proxy.common_utils.encrypt_decrypt_utils import get_salt_key

if TYPE_CHECKING:
    from litellm.proxy.agent_endpoints.agent_commit import LiveAgent
    from litellm.proxy.agent_endpoints.agent_snapshot import AgentSnapshot
    from litellm.proxy.db.prisma_client import PrismaTransaction

NOT_FOUND: Final = Refused("not_found", "Not Found")
_BAD_CURSOR: Final = Refused("invalid_page", "Reload the list to start again.", "cursor")
_SIGNATURE_BYTES: Final = 32


@dataclass(frozen=True, slots=True)
class Actor:
    user_id: str
    admin: bool

    @property
    def author_scope(self) -> str | None:
        """Administrators see every change. Everyone else sees the changes they proposed."""
        return None if self.admin else self.user_id


@dataclass(frozen=True, slots=True, kw_only=True)
class AgentChangeDetail(AgentChangeSummary):
    note: str | None
    config: Mapping[str, object] | None
    diff: Mapping[str, object] | None
    suggested_change: Mapping[str, object] | None
    current_version: Version | None
    actions: tuple[Literal["deploy", "reject", "withdraw"], ...]


@dataclass(frozen=True, slots=True)
class AgentChangePage:
    items: tuple[AgentChangeSummary, ...]
    next_cursor: str | None


class Filters(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    status: Status | None = None
    resource_id: Annotated[str, Field(min_length=1), AfterValidator(storable)] | None = None
    limit: Annotated[int, Field(ge=1, le=100)] = 50
    cursor: Annotated[str, Field(min_length=1, max_length=2048)] | None = None


class _Position(BaseModel):
    model_config = ConfigDict(frozen=True)
    id: str
    created_at: AwareDatetime
    version: Version | None


_DETAIL: Final = TypeAdapter(AgentChangeDetail)
_PLAIN: Final = TypeAdapter(dict[str, object])


def _plain(value: FrozenJsonObject | None) -> Mapping[str, object] | None:
    return None if value is None else _PLAIN.validate_json(canonical_json_bytes(value))


async def _base(tx: PrismaTransaction, revision: Revision, live: LiveAgent | None) -> AgentSnapshot | None:
    """What a proposal was made from. An agent saved before history existed has no record until its first change."""
    if revision.made_from is None:
        return None
    if live is not None and live.version == revision.made_from:
        return live.snapshot()
    previous: Final = await agent_history.deployed(tx, revision.resource_id, revision.made_from)
    if previous is None:
        raise UnreadableRevision("The version a proposal was made from is missing.")
    return previous.snapshot()


@dataclass(frozen=True, slots=True)
class _Comparison:
    base: AgentSnapshot | None
    proposed: AgentSnapshot


def _readable(revision: Revision) -> AgentSnapshot | None:
    try:
        return None if revision.kind == "delete" else revision.snapshot()
    except UnreadableRevision:
        return None


async def _comparison(
    tx: PrismaTransaction, revision: Revision, live: LiveAgent | None, proposed: AgentSnapshot | None
) -> _Comparison | None:
    """What a proposal changes. None once either side cannot be read, so that the proposal can still be closed."""
    if not revision.is_proposal or proposed is None:
        return None
    try:
        return _Comparison(await _base(tx, revision, live), proposed)
    except UnreadableRevision:
        return None


def _config(actor: Actor, snapshot: AgentSnapshot | None, compared: _Comparison | None) -> FrozenJsonObject | None:
    if actor.admin:
        return None if snapshot is None else displayed(snapshot)
    return None if compared is None else displayed_to_author(compared.base, compared.proposed)


def _actions(
    revision: Revision, actor: Actor, *, deployable: bool
) -> tuple[Literal["deploy", "reject", "withdraw"], ...]:
    if revision.status != "proposed":
        return ()
    if revision.created_by == actor.user_id:
        return ("withdraw",)
    return ("deploy", "reject") if deployable else ("reject",)


async def detail(tx: PrismaTransaction, actor: Actor, revision: Revision) -> AgentChangeDetail:
    """One change as ``actor`` may see it. Only administrators get a comparison with the version it was made from."""
    live: Final = await read_live(tx, revision.resource_id) if revision.is_proposal else None
    current_version: Final = None if live is None else live.version
    outdated: Final = revision.status == "proposed" and current_version != revision.made_from
    revisable: Final = (
        revision.is_proposal and revision.created_by == actor.user_id and (revision.status == "rejected" or outdated)
    )
    snapshot: Final = _readable(revision)
    compared: Final = await _comparison(tx, revision, live, snapshot)
    return _DETAIL.validate_python(
        {
            **{column.name: getattr(revision, column.name) for column in fields(AgentChangeSummary)},
            "note": revision.note,
            "config": _plain(_config(actor, snapshot, compared)),
            "diff": _plain(review_diff(compared.base, compared.proposed)) if compared and actor.admin else None,
            "suggested_change": _plain(suggested_change(compared.base, compared.proposed))
            if compared and revisable
            else None,
            "current_version": current_version,
            "actions": _actions(revision, actor, deployable=compared is not None and not outdated),
        }
    )


async def read(tx: PrismaTransaction, actor: Actor, revision_id: str) -> AgentChangeDetail | Refused:
    revision: Final = await agent_history.find(tx, revision_id, author=actor.author_scope)
    return NOT_FOUND if revision is None else await detail(tx, actor, revision)


def _signature(actor: Actor, filters: Filters, data: bytes) -> bytes:
    """A cursor only continues the list it came from, for the person it was given to."""
    key: Final = get_salt_key()
    if not key:
        raise HistoryKeyUnavailable("Encryption key is unavailable.")
    scope: Final = json.dumps(("acr-page-v1", actor.user_id, actor.admin, filters.status, filters.resource_id))
    return hmac.digest(key.encode(), scope.encode() + data, "sha256")


def _cursor(actor: Actor, filters: Filters, last: AgentChangeSummary) -> str:
    data: Final = _Position(id=last.id, created_at=last.created_at, version=last.version).model_dump_json().encode()
    return urlsafe_b64encode(_signature(actor, filters, data) + data).decode()


def _position(actor: Actor, filters: Filters, cursor: str) -> _Position | Refused:
    try:
        raw: Final = urlsafe_b64decode(cursor)
    except (ValueError, binascii.Error):
        return _BAD_CURSOR
    signature, data = raw[:_SIGNATURE_BYTES], raw[_SIGNATURE_BYTES:]
    if not hmac.compare_digest(signature, _signature(actor, filters, data)):
        return _BAD_CURSOR
    try:
        return _Position.model_validate_json(data)
    except ValidationError:
        return _BAD_CURSOR


async def page(tx: PrismaTransaction, actor: Actor, filters: Filters) -> AgentChangePage | Refused:
    """Proposals, newest first. For administrators, an agent's deployed changes are its version history instead."""
    history_of: Final = filters.resource_id if filters.status == "deployed" else None
    if history_of is not None and not actor.admin:
        return NOT_FOUND
    position: Final = None if filters.cursor is None else _position(actor, filters, filters.cursor)
    if isinstance(position, Refused):
        return position
    # One row more than asked for tells whether another page follows.
    wanted: Final = filters.limit + 1
    rows: Final = (
        await agent_history.proposals(
            tx,
            author=actor.author_scope,
            status=filters.status,
            agent_id=filters.resource_id,
            after=None if position is None else QueuePosition(position.created_at, position.id),
            limit=wanted,
        )
        if history_of is None
        else await agent_history.versions(
            tx, history_of, before=None if position is None else position.version, limit=wanted
        )
    )
    items: Final = rows[: filters.limit]
    return AgentChangePage(items, _cursor(actor, filters, items[-1]) if len(rows) > filters.limit else None)
