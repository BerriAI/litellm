from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, Field, JsonValue


class StoredService(BaseModel):
    """A service row as it is stored. ``settings`` is what only its type has. All of it is checked where it is used."""

    model_config = ConfigDict(frozen=True)

    service_id: str
    name: str
    type: str
    settings: Mapping[str, JsonValue]
    source: str
    auth: JsonValue
    how_to_use: str
    enabled: bool


class PersonServices(BaseModel):
    """What the teams of one person are given. ``usable`` says whether an agent may act for them at all."""

    model_config = ConfigDict(frozen=True)

    usable: bool
    person_services: tuple[str, ...]
    team_services: tuple[str, ...]
    stored_services: tuple[StoredService, ...]


class StoredConnection(BaseModel):
    model_config = ConfigDict(frozen=True)

    credential_name: str
    credential_b64: str = Field(repr=False)
