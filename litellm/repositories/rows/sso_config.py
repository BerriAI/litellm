from datetime import datetime
from typing import Final

from pydantic import BaseModel, Json, JsonValue

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustSsoConfigRepository


class SsoConfigRow(BaseModel, frozen=True):
    id: str
    sso_settings: Json[JsonValue]
    created_at: datetime
    updated_at: datetime


class SsoConfigRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustSsoConfigRepository, client)

    async def record_by_id(self, id_value: str, *, use_writer: bool = False) -> SsoConfigRow | None:
        row: Final = await self._repository.record_by_id(
            id_value, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(SsoConfigRow, row)

    async def update_sso_settings_by_id(self, id_value: str, sso_settings: str) -> SsoConfigRow | None:
        stored: Final = await self._repository.update_sso_settings_by_id(id_value, sso_settings)
        return rust_database.decode(SsoConfigRow, stored)

    async def upsert_id_and_sso_settings_with_replacement(
        self, id_value: str, sso_settings: str, new_sso_settings: str
    ) -> SsoConfigRow:
        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.upsert_id_and_sso_settings_with_replacement(
            id_value, sso_settings, new_sso_settings
        )
        result: Final = SsoConfigRow.model_validate_json(stored)
        await publish_config_change_for_object_type("litellm_ssoconfig")
        return result
