from datetime import datetime
from typing import Final

from pydantic import BaseModel, Json, JsonValue

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustConfigOverridesRepository


class ConfigOverrideRow(BaseModel, frozen=True):
    config_type: str
    config_value: Json[JsonValue]
    created_at: datetime
    updated_at: datetime


class ConfigOverridesRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustConfigOverridesRepository, client)

    async def record_by_config_type(self, config_type: str, *, use_writer: bool = False) -> ConfigOverrideRow | None:

        row: Final = await self._repository.record_by_config_type(config_type, use_writer=use_writer)
        return rust_database.decode(ConfigOverrideRow, row)
