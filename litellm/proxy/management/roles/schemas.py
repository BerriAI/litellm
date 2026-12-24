from datetime import datetime
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

# Postgres cannot store a NUL, so an id with one is refused here rather than failing at the database.
STORABLE: Final = r"^[^\x00]*$"


class PermissionResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    description: str
    trusted: bool = Field(description="Gives real power over the gateway, so grant it with care")


class RoleResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    role_id: str
    name: str
    description: str
    permissions: tuple[str, ...]
    unknown_permissions: tuple[str, ...] = Field(
        default=(),
        description="Stored by a newer LiteLLM version. They grant nothing here. Send them in `permissions` to keep them",
    )
    built_in: bool
    version: int | None = Field(default=None, description="Send it back to change the role. Built-in roles have none")


class RolesResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    roles: tuple[RoleResponse, ...]
    permissions: tuple[PermissionResponse, ...]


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
