from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from datetime import datetime
from typing import TYPE_CHECKING, Annotated, Final, Literal, TypeAlias

from pydantic import AwareDatetime, Field, StrictInt, StrictStr, TypeAdapter, ValidationError

from litellm.proxy.agent_endpoints.agent_snapshot import AgentSnapshot, UnreadableRevision, seal, unseal

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction

Version: TypeAlias = Annotated[StrictInt, Field(ge=0, le=2_147_483_647)]
Status: TypeAlias = Literal["proposed", "withdrawn", "deployed", "rejected"]
ProposalKind: TypeAlias = Literal["proposal_create", "proposal_edit"]
SaveKind: TypeAlias = Literal["baseline", "admin_create", "admin_edit", "delete", "rollback"]
PROPOSAL_KINDS: Final[tuple[ProposalKind, ...]] = ("proposal_create", "proposal_edit")
BASELINE_ACTOR: Final = "system:legacy-capture"


@dataclass(frozen=True, slots=True, kw_only=True)
class AgentChangeSummary:
    id: StrictStr
    resource_type: Literal["agent"]
    resource_id: StrictStr
    team_id: StrictStr | None
    kind: ProposalKind | SaveKind
    made_from: Version | None
    version: Version | None
    restored_from: Version | None
    status: Status
    created_by: StrictStr
    created_at: AwareDatetime
    decided_by: StrictStr | None
    decided_at: AwareDatetime | None


@dataclass(frozen=True, slots=True, kw_only=True)
class Revision(AgentChangeSummary):
    """One row of agent history: a deployed version, or a proposal in any state."""

    team_created_at: AwareDatetime | None
    note: StrictStr | None = field(repr=False)
    config: StrictStr | None = field(repr=False)

    @property
    def is_proposal(self) -> bool:
        return self.kind in PROPOSAL_KINDS

    def snapshot(self) -> AgentSnapshot:
        if self.config is None:
            raise UnreadableRevision("A deletion has no configuration.")
        return unseal(self.config)


@dataclass(frozen=True, slots=True)
class TeamIdentity:
    """A team's ID can be reused after a deletion. Its creation time tells the two teams apart."""

    team_id: str
    created_at: datetime


@dataclass(frozen=True, slots=True)
class QueuePosition:
    created_at: datetime
    id: str


_REVISION: Final = TypeAdapter(Revision)
_SUMMARIES: Final = TypeAdapter(tuple[AgentChangeSummary, ...])
_TABLE: Final = '"LiteLLM_AgentRevision"'
_SUMMARY_COLUMNS: Final = ", ".join(column.name for column in fields(AgentChangeSummary))
_COLUMNS: Final = ", ".join(column.name for column in fields(Revision))
_OF_AGENT: Final = "resource_type = 'agent' AND resource_id = $1"
_PROPOSE: Final = (
    f"INSERT INTO {_TABLE} (id, resource_type, resource_id, kind, made_from, team_id, team_created_at, status, "
    "created_by, config) VALUES ($1, 'agent', $2, $3, $4, $5, $6::text::timestamptz, 'proposed', $7, $8) "
    f"RETURNING {_COLUMNS}"
)
_RECORD: Final = (
    f"INSERT INTO {_TABLE} (id, resource_type, resource_id, kind, made_from, version, restored_from, status, "
    "created_by, created_at, decided_by, decided_at, config) "
    "VALUES ($1, 'agent', $2, $3, $4, $5, $6, 'deployed', $7, COALESCE($10::text::timestamptz, NOW()), "
    "$8, GREATEST(NOW(), clock_timestamp(), $10::text::timestamptz), $9) "
    f"RETURNING {_COLUMNS}"
)
_DECIDE: Final = (
    f"UPDATE {_TABLE} SET status = $2, version = $3, decided_by = $4, "
    "decided_at = GREATEST(clock_timestamp(), created_at), note = $5 "
    f"WHERE id = $1 AND status = 'proposed' RETURNING {_COLUMNS}"
)
_CURRENT_AUTHOR: Final = (
    " AND created_at >= COALESCE((SELECT u.created_at AT TIME ZONE 'UTC' FROM \"LiteLLM_UserTable\" u "
    "WHERE u.user_id = $2), '-infinity'::timestamptz)"
)
_QUEUE_ORDER: Final = "ORDER BY created_at DESC, id DESC LIMIT $1"


def _loaded(raw: Mapping[str, object] | None) -> Revision | None:
    if raw is None:
        return None
    try:
        return _REVISION.validate_python(raw)
    except ValidationError:
        raise UnreadableRevision("A stored revision has an unexpected shape.") from None


def _written(raw: Mapping[str, object] | None) -> Revision:
    revision: Final = _loaded(raw)
    if revision is None:
        raise UnreadableRevision("The database returned no row for a saved revision.")
    return revision


def _summaries(rows: Sequence[Mapping[str, object]]) -> tuple[AgentChangeSummary, ...]:
    try:
        return _SUMMARIES.validate_python(rows)
    except ValidationError:
        raise UnreadableRevision("A stored revision has an unexpected shape.") from None


async def propose(
    tx: PrismaTransaction,
    *,
    agent_id: str,
    made_from: int | None,
    team: TeamIdentity,
    author: str,
    snapshot: AgentSnapshot,
) -> Revision:
    kind: Final[ProposalKind] = "proposal_create" if made_from is None else "proposal_edit"
    return _written(
        await tx.query_first(
            _PROPOSE,
            str(uuid.uuid4()),
            agent_id,
            kind,
            made_from,
            team.team_id,
            team.created_at.isoformat(),
            author,
            seal(snapshot),
        )
    )


async def record(
    tx: PrismaTransaction,
    *,
    agent_id: str,
    kind: SaveKind,
    version: int,
    actor: str,
    snapshot: AgentSnapshot | None,
    restored_from: int | None = None,
    saved_at: datetime | None = None,
) -> Revision:
    """Append the version an administrator just saved, or the version an agent already had before its first save."""
    created: Final = kind in ("baseline", "admin_create")
    return _written(
        await tx.query_first(
            _RECORD,
            str(uuid.uuid4()),
            agent_id,
            kind,
            None if created else version - 1,
            version,
            restored_from,
            actor,
            BASELINE_ACTOR if kind == "baseline" else actor,
            None if snapshot is None else seal(snapshot),
            saved_at.isoformat() if saved_at else None,
        )
    )


async def promote(
    tx: PrismaTransaction, proposal_id: str, *, version: int, reviewer: str, note: str | None
) -> Revision | None:
    """Turn a pending proposal into the deployed ``version``. None when it is no longer pending."""
    return _loaded(await tx.query_first(_DECIDE, proposal_id, "deployed", version, reviewer, note))


async def close(
    tx: PrismaTransaction, proposal_id: str, *, status: Literal["rejected", "withdrawn"], actor: str, note: str | None
) -> Revision | None:
    """End a pending proposal without deploying it. A rejection must say why. None when it is no longer pending."""
    return _loaded(await tx.query_first(_DECIDE, proposal_id, status, None, actor, note))


def _lookup(author: str | None) -> str:
    owned: Final = (
        ""
        if author is None
        else " AND kind IN ('proposal_create', 'proposal_edit') AND created_by = $2" + _CURRENT_AUTHOR
    )
    return f"SELECT {_COLUMNS} FROM {_TABLE} WHERE id = $1{owned}"


async def find(tx: PrismaTransaction, revision_id: str, *, author: str | None) -> Revision | None:
    """Any revision, or only a proposal by ``author`` when one is given."""
    scope: Final = () if author is None else (author,)
    return _loaded(await tx.query_first(_lookup(author), revision_id, *scope))


async def hold(tx: PrismaTransaction, revision_id: str, *, author: str | None) -> Revision | None:
    """``find``, and keep everyone else from deciding the revision until this transaction ends."""
    scope: Final = () if author is None else (author,)
    return _loaded(await tx.query_first(f"{_lookup(author)} FOR UPDATE", revision_id, *scope))


async def is_recorded(tx: PrismaTransaction, agent_id: str, version: int) -> bool:
    return (
        await tx.query_first(f"SELECT 1 FROM {_TABLE} WHERE {_OF_AGENT} AND version = $2", agent_id, version)
        is not None
    )


async def deployed(tx: PrismaTransaction, agent_id: str, version: int) -> Revision | None:
    return _loaded(
        await tx.query_first(f"SELECT {_COLUMNS} FROM {_TABLE} WHERE {_OF_AGENT} AND version = $2", agent_id, version)
    )


async def versions(
    tx: PrismaTransaction, agent_id: str, *, before: int | None, limit: int
) -> tuple[AgentChangeSummary, ...]:
    """An agent's deployed versions, newest first."""
    seek, position = ("", ()) if before is None else (" AND version < $3", (before,))
    return _summaries(
        await tx.query_raw(
            f"SELECT {_SUMMARY_COLUMNS} FROM {_TABLE} WHERE {_OF_AGENT} AND version IS NOT NULL{seek} "
            "ORDER BY version DESC LIMIT $2",
            agent_id,
            limit,
            *position,
        )
    )


async def proposals(
    tx: PrismaTransaction,
    *,
    author: str | None,
    status: Status | None,
    agent_id: str | None,
    after: QueuePosition | None,
    limit: int,
) -> tuple[AgentChangeSummary, ...]:
    """Proposals matching every given filter, newest first."""
    scope: Final = (("created_by", author), ("status", status), ("resource_id", agent_id))
    filters: Final = tuple((name, value) for name, value in scope if value is not None)
    clauses: Final = "".join(f" AND {name} = ${index}" for index, (name, _) in enumerate(filters, start=2))
    where: Final = clauses if author is None else clauses + _CURRENT_AUTHOR
    start: Final = len(filters) + 2
    seek: Final = f" AND (created_at, id) < (${start}::text::timestamptz, ${start + 1})" if after else ""
    position: Final = (after.created_at.isoformat(), after.id) if after else ()
    # Each kind walks an index in order. One agent with another filter also passes over that agent's other proposals.
    arms: Final = " UNION ALL ".join(
        f"(SELECT {_SUMMARY_COLUMNS} FROM {_TABLE} WHERE kind = '{kind}'{where}{seek} {_QUEUE_ORDER})"
        for kind in PROPOSAL_KINDS
    )
    return _summaries(
        await tx.query_raw(
            f"SELECT {_SUMMARY_COLUMNS} FROM ({arms}) AS proposals {_QUEUE_ORDER}",
            limit,
            *(value for _, value in filters),
            *position,
        )
    )
