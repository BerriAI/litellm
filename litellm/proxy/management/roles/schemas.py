from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class RoleResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    role_id: str
    name: str
    description: str
    permissions: tuple[str, ...]
    built_in: bool


class RolesResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    roles: tuple[RoleResponse, ...]


class AssignedRoleResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    role_id: str
    name: str | None
    known: bool = Field(description="False when the role was deleted or ships with another version. It grants nothing")
    assigned_by: str
    created_at: datetime


class AssignedRolesResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    roles: tuple[AssignedRoleResponse, ...]


class MyPermissionsResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    permissions: tuple[str, ...]
