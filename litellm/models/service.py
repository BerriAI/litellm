from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, JsonValue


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
