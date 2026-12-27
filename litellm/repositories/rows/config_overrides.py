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
        row: Final = await self._repository.record_by_config_type(
            config_type, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(ConfigOverrideRow, row)

    async def upsert_config_type_and_config_value(self, config_type: str, config_value: str) -> ConfigOverrideRow:
        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.upsert_config_type_and_config_value(config_type, config_value)
        result: Final = ConfigOverrideRow.model_validate_json(stored)
        await publish_config_change_for_object_type("litellm_configoverrides")
        return result

    async def delete_by_config_type(self, config_type: str) -> ConfigOverrideRow | None:
        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.delete_by_config_type(config_type)
        result: Final = rust_database.decode(ConfigOverrideRow, stored)
        await publish_config_change_for_object_type("litellm_configoverrides")
        return result
