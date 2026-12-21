from __future__ import annotations

import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from datetime import datetime
from typing import TYPE_CHECKING, Annotated, Final, Literal, TypeAlias

from pydantic import AwareDatetime, Field, StrictInt, StrictStr, TypeAdapter, ValidationError

from litellm.proxy.agent_endpoints.agent_snapshot import AgentSnapshot, UnreadableRevision, seal

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction

Version: TypeAlias = Annotated[StrictInt, Field(ge=0, le=2_147_483_647)]
Status: TypeAlias = Literal["proposed", "withdrawn", "deployed", "rejected"]
ProposalKind: TypeAlias = Literal["proposal_create", "proposal_edit"]
SaveKind: TypeAlias = Literal["baseline", "admin_create", "admin_edit", "delete", "rollback"]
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


@dataclass(frozen=True, slots=True)
class TeamIdentity:
    """A team's ID can be reused after a deletion. Its creation time tells the two teams apart."""

    team_id: str
    created_at: datetime


_REVISION: Final = TypeAdapter(Revision)
_TABLE: Final = '"LiteLLM_AgentRevision"'
_COLUMNS: Final = ", ".join(column.name for column in fields(Revision))
_OF_AGENT: Final = "resource_type = 'agent' AND resource_id = $1"
_RECORD: Final = (
    f"INSERT INTO {_TABLE} (id, resource_type, resource_id, kind, made_from, version, restored_from, status, "
    "created_by, created_at, decided_by, decided_at, config) "
    "VALUES ($1, 'agent', $2, $3, $4, $5, $6, 'deployed', $7, COALESCE($10::text::timestamptz, NOW()), "
    "$8, GREATEST(NOW(), clock_timestamp(), $10::text::timestamptz), $9) "
    f"RETURNING {_COLUMNS}"
)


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


async def is_recorded(tx: PrismaTransaction, agent_id: str, version: int) -> bool:
    return (
        await tx.query_first(f"SELECT 1 FROM {_TABLE} WHERE {_OF_AGENT} AND version = $2", agent_id, version)
        is not None
    )
