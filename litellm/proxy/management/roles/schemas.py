from pydantic import BaseModel, ConfigDict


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


class MyPermissionsResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    permissions: tuple[str, ...]
