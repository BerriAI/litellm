from datetime import datetime
from typing import Annotated, Final, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

# Postgres cannot store a NUL, so an id or a text with one is refused here rather than failing at the database.
STORABLE: Final = r"^[^\x00]*$"
RoleName: TypeAlias = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100, pattern=STORABLE)
]
RoleDescription: TypeAlias = Annotated[str, StringConstraints(max_length=500, pattern=STORABLE)]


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
    version: int = Field(description="Send it back to change the role")


class RoleTemplateResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    description: str
    permissions: tuple[str, ...]


class RolesResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    roles: tuple[RoleResponse, ...]
    templates: tuple[RoleTemplateResponse, ...] = Field(
        description="Starting points for a new role. They grant nothing"
    )
    permissions: tuple[PermissionResponse, ...]


class CreateRoleRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: RoleName
    description: RoleDescription = ""
    permissions: frozenset[str] = Field(min_length=1)


class UpdateRoleRequest(CreateRoleRequest):
    version: int


class AssignedRoleResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    role_id: str
    name: str | None
    known: bool = Field(description="False when no role has this id. It grants nothing")
    assigned_by: str
    created_at: datetime


class AssignedRolesResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    roles: tuple[AssignedRoleResponse, ...]


class MyPermissionsResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    permissions: tuple[str, ...]
