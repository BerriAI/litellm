from collections.abc import Mapping
from datetime import datetime
from typing import Literal, NamedTuple, TypeAlias

from pydantic import BaseModel, ConfigDict, JsonValue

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


class ProposeRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    resource_type: Literal["agent"]
    resource_id: str | None = None
    change: Mapping[str, JsonValue] | None = None


class Proposal(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    resource_type: str
    resource_id: str
    made_from: int
    out_of_date: bool
    status: ProposalStatus
    version: int | None
    config: SnapshotConfig | None
    team_id: str | None
    created_by: str
    decided_by: str | None
    note: str | None
    created_at: datetime
    decided_at: datetime | None
