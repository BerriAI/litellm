from collections.abc import Mapping
from datetime import datetime
from typing import Literal, NamedTuple, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, JsonValue

SnapshotConfig: TypeAlias = Mapping[str, JsonValue]
ProposalStatus: TypeAlias = Literal["proposed", "deployed", "rejected", "withdrawn"]


class Refusal(BaseModel):
    model_config = ConfigDict(frozen=True)

    status_code: int
    detail: str


class ToDeploy(NamedTuple):
    proposal_id: str
    resource_id: str
    config: SnapshotConfig | None
    team_id: str | None
    is_create: bool
    note: str | None
    decided_at: datetime
    team_reviewer: str | None = None


# interface-ok: the OpenAPI description of the POST /v1/change_requests body
class ProposeRequest(BaseModel):
    """Dashboard sessions specify a team_id they belong to. Other keys use their own team."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    resource_type: Literal["agent"]
    resource_id: str | None = None
    team_id: str | None = None
    change: Mapping[str, JsonValue] | None
    expected_version: int | None = Field(default=None, strict=True, ge=0, lt=2**31)


# interface-ok: the OpenAPI description of the POST /v1/change_requests/rollback body
class RollbackRequest(BaseModel):
    """A proxy admin's request to write a stored version of a resource back as its newest version."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    resource_type: Literal["agent"]
    resource_id: str
    version: int


# interface-ok: the OpenAPI description of every change request response
class Proposal(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    resource_type: str
    resource_id: str
    made_from: int
    is_create: bool
    out_of_date: bool
    status: ProposalStatus
    version: int | None
    restored_from: int | None = None
    config: SnapshotConfig | None
    live_config: SnapshotConfig | None = None
    hidden_changes: tuple[str, ...] = ()
    team_id: str | None
    created_by: str
    decided_by: str | None
    note: str | None
    created_at: datetime
    decided_at: datetime | None
