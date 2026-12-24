from datetime import datetime

from pydantic import BaseModel, ConfigDict


class HeldRole(BaseModel):
    """One role a user holds. ``permissions`` is None when the role has no row: it is built in, or was deleted."""

    model_config = ConfigDict(frozen=True)

    role_id: str
    permissions: tuple[str, ...] | None


class StoredRole(BaseModel):
    model_config = ConfigDict(frozen=True)

    role_id: str
    name: str
    description: str
    permissions: tuple[str, ...]
    version: int


class RoleAssignment(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: str
    role_id: str
    assigned_by: str
    created_at: datetime
