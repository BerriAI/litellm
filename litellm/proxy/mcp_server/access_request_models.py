from datetime import datetime
from typing import Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field

MCPAccessRequestStatus: TypeAlias = Literal["pending", "approved", "denied"]
MCPAccessRequestTarget: TypeAlias = Literal["user", "team"]
MCPCatalogAccessStatus: TypeAlias = Literal["granted", "pending", "not_granted"]


class MCPCatalogServerItem(BaseModel):
    model_config = ConfigDict(frozen=True)

    server_id: str
    server_name: str
    alias: str | None
    description: str | None
    owner: str | None
    tool_names: tuple[str, ...]
    transport: str
    auth_type: str | None
    access_status: MCPCatalogAccessStatus
    pending_request_id: str | None
    personal_request_pending: bool = False
    pending_request_team_ids: tuple[str, ...] = ()


class MCPCatalogResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    servers: tuple[MCPCatalogServerItem, ...]
    team_id: str | None
    total: int


class CreateMCPAccessRequestBody(BaseModel):
    model_config = ConfigDict(frozen=True)

    server_id: str = Field(min_length=1, max_length=256)
    team_id: str | None = Field(default=None, min_length=1, max_length=256)
    reason: str | None = Field(default=None, max_length=4000)


class ReviewMCPAccessRequestBody(BaseModel):
    model_config = ConfigDict(frozen=True)

    review_notes: str | None = Field(default=None, max_length=4000)


class MCPAccessRequestRecord(BaseModel):
    model_config = ConfigDict(from_attributes=True, frozen=True)

    request_id: str
    server_id: str
    server_name: str | None
    target_type: MCPAccessRequestTarget
    target_user_id: str | None
    team_id: str | None
    team_alias: str | None
    requested_by: str
    requested_by_email: str | None
    reason: str | None
    status: MCPAccessRequestStatus
    reviewed_by: str | None
    reviewed_at: datetime | None
    review_notes: str | None
    created_at: datetime
    updated_at: datetime
    can_review: bool = False


class MCPAccessRequestListResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    requests: tuple[MCPAccessRequestRecord, ...]
    total: int
    pending_count: int
    approved_count: int
    denied_count: int
