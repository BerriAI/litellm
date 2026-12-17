from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Annotated, Final, Literal, TypeAlias

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StrictInt, StrictStr, field_validator

from litellm.proxy.agent_endpoints.agent_revision import (
    FrozenJsonValue,
    ManagedAgentSnapshot,
    Refused,
    UnreadableRevision,
    decrypt_snapshot,
)
from litellm.proxy.agent_endpoints.revision_review import build_review_diff, present_snapshot, suggested_change
from litellm.proxy.agent_endpoints.revision_shape import PROPOSAL_KINDS, RevisionRow, load_revision_row
from litellm.proxy.agent_endpoints.store_transaction import project_agent_snapshot, require_version

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction

NOT_FOUND: Final = Refused(404, "not_found", "Not Found")
FORBIDDEN: Final = Refused(403, "forbidden", "You do not have permission to perform this action.")
AGENT_REVISIONS: Final = """FROM "LiteLLM_AgentRevision" WHERE resource_type='agent'"""
_LIVE: Final = 'SELECT * FROM "LiteLLM_AgentsTable" WHERE agent_id=$1'
Status: TypeAlias = Literal["proposed", "withdrawn", "deployed", "rejected"]
Version: TypeAlias = Annotated[StrictInt, Field(ge=0, le=2147483647)]


@dataclass(frozen=True, slots=True)
class Actor:
    user_id: str
    admin: bool

    def can_view(self, row: RevisionRow) -> bool:
        return self.admin or (row.kind in PROPOSAL_KINDS and row.created_by == self.user_id)


class AgentChangeSummary(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)
    id: StrictStr
    resource_type: Literal["agent"]
    resource_id: StrictStr
    team_id: StrictStr | None
    kind: StrictStr
    made_from: Version | None
    version: Version | None
    restored_from: Version | None
    status: Status
    created_by: StrictStr
    created_at: AwareDatetime
    decided_by: StrictStr | None
    decided_at: AwareDatetime | None

    @field_validator("created_at", "decided_at")
    @classmethod
    def utc(cls, value: datetime | None) -> datetime | None:
        return value.astimezone(timezone.utc) if value is not None else None


class AgentChangeDetail(AgentChangeSummary):
    note: str | None
    config: Mapping[str, object] | None
    diff: Mapping[str, object] | None
    suggested_change: Mapping[str, object] | None
    current_version: Version | None
    actions: tuple[Literal["deploy", "reject", "withdraw"], ...]


@dataclass(frozen=True, slots=True)
class Current:
    version: int
    snapshot: ManagedAgentSnapshot


async def current(tx: PrismaTransaction, resource_id: str, *, lock: bool = False) -> Current | None:
    raw: Final = await tx.query_first(_LIVE + (" FOR UPDATE" if lock else ""), resource_id)
    return Current(require_version(raw, resource_id), project_agent_snapshot(raw)) if raw else None


def checked_row(raw: Mapping[str, object] | None) -> RevisionRow | Refused:
    if raw is None:
        return NOT_FOUND
    row: Final = load_revision_row(raw)
    if isinstance(row, Refused):
        raise UnreadableRevision
    return row


async def visible(
    tx: PrismaTransaction, actor: Actor, revision_id: str, *, lock: bool = False
) -> RevisionRow | Refused:
    scope: Final = "" if actor.admin else " AND kind IN ('proposal_create','proposal_edit') AND created_by=$2"
    where: Final = f"SELECT * {AGENT_REVISIONS} AND id=$1{scope}"
    args: Final = (revision_id,) if actor.admin else (revision_id, actor.user_id)
    raw: Final = await tx.query_first(where + (" FOR UPDATE" if lock else ""), *args)
    row: Final = checked_row(raw)
    return row if isinstance(row, RevisionRow) and actor.can_view(row) else NOT_FOUND


async def historical(tx: PrismaTransaction, resource_id: str, version: int) -> RevisionRow | Refused:
    return checked_row(
        await tx.query_first(
            f"SELECT * {AGENT_REVISIONS} AND resource_id=$1 AND version=$2 AND status='deployed'", resource_id, version
        )
    )


def read_config(row: RevisionRow) -> ManagedAgentSnapshot:
    if row.config is None:
        raise UnreadableRevision
    return decrypt_snapshot(row.config)


async def _base(tx: PrismaTransaction, row: RevisionRow, live: Current | None) -> ManagedAgentSnapshot | None:
    if row.made_from is None:
        return None
    if live is not None and live.version == row.made_from:
        return live.snapshot
    previous: Final = await historical(tx, row.resource_id, row.made_from)
    if isinstance(previous, Refused):
        raise UnreadableRevision
    return read_config(previous)


def _wire(value: FrozenJsonValue) -> object:
    if isinstance(value, Mapping):
        return {key: _wire(child) for key, child in value.items()}
    if isinstance(value, tuple):
        return tuple(_wire(child) for child in value)
    return value


async def detail(tx: PrismaTransaction, actor: Actor, row: RevisionRow) -> AgentChangeDetail:
    snapshot: Final = read_config(row) if row.kind != "delete" else None
    live: Final = await current(tx, row.resource_id) if row.kind in PROPOSAL_KINDS else None
    version: Final = live.version if live else None
    proposal: Final = row.kind in PROPOSAL_KINDS
    can_revise: Final = (
        proposal
        and actor.user_id == row.created_by
        and (row.status == "rejected" or (row.status == "proposed" and version != row.made_from))
    )
    base: Final = await _base(tx, row, live) if proposal and (actor.admin or can_revise) else None
    diff: Final = build_review_diff(base, snapshot) if proposal and actor.admin and snapshot else None
    return AgentChangeDetail.model_validate(
        {
            **{
                column.name: getattr(row, column.name)
                for column in fields(row)
                if column.name in AgentChangeSummary.model_fields
            },
            "note": row.note,
            "config": _wire(present_snapshot(snapshot, "reviewer" if actor.admin else "owner")) if snapshot else None,
            "diff": _wire(diff),
            "suggested_change": _wire(suggested_change(base, snapshot)) if can_revise and snapshot else None,
            "current_version": version,
            "actions": ()
            if row.status != "proposed"
            else ("withdraw",)
            if actor.user_id == row.created_by
            else ("deploy", "reject")
            if version == row.made_from
            else ("reject",),
        }
    )
