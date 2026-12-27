from datetime import datetime
from typing import Final

from pydantic import BaseModel, Json, JsonValue, TypeAdapter

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustUiSettingsRepository

_JSON: Final = TypeAdapter(JsonValue)


class UiSettingsRow(BaseModel, frozen=True):
    id: str
    ui_settings: Json[JsonValue]
    created_at: datetime
    updated_at: datetime


class UiSettingsRowsRepository:
    def __init__(self, client: object) -> None:
        self._publish: Final = not isinstance(client, rust_database.QueryTransaction)
        self._repository: Final = rust_database.connected_repository(RustUiSettingsRepository, client)

    async def find(self, *, use_writer: bool = False) -> JsonValue:
        stored: Final = await self._repository.find(use_writer=rust_database.read_from_writer(use_writer))
        return _JSON.validate_json(stored) if stored is not None else None

    async def record_by_id(self, id_value: str, *, use_writer: bool = False) -> UiSettingsRow | None:
        row: Final = await self._repository.record_by_id(
            id_value, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(UiSettingsRow, row)

    async def upsert_id_and_ui_settings_with_replacement(
        self, id_value: str, ui_settings: str, new_ui_settings: str
    ) -> UiSettingsRow:
        from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

        stored: Final = await self._repository.upsert_id_and_ui_settings_with_replacement(
            id_value, ui_settings, new_ui_settings
        )
        result: Final = UiSettingsRow.model_validate_json(stored)
        if self._publish:
            await publish_config_change_for_object_type("litellm_uisettings")
        return result
