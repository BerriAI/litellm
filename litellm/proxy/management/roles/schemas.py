from pydantic import BaseModel, ConfigDict


class MyPermissionsResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    permissions: tuple[str, ...]
