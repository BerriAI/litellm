from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Final, Literal

from pydantic import TypeAdapter

from litellm.proxy.agent_endpoints import agent_history
from litellm.proxy.agent_endpoints.agent_commit import read_live
from litellm.proxy.agent_endpoints.agent_history import AgentChangeSummary, Revision, Version
from litellm.proxy.agent_endpoints.agent_review import displayed, displayed_to_author, review_diff, suggested_change
from litellm.proxy.agent_endpoints.agent_snapshot import (
    FrozenJsonObject,
    UnreadableRevision,
    canonical_json_bytes,
)
from litellm.proxy.agent_endpoints.change_refusal import Refused

if TYPE_CHECKING:
    from litellm.proxy.agent_endpoints.agent_commit import LiveAgent
    from litellm.proxy.agent_endpoints.agent_snapshot import AgentSnapshot
    from litellm.proxy.db.prisma_client import PrismaTransaction

NOT_FOUND: Final = Refused("not_found", "Not Found")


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
