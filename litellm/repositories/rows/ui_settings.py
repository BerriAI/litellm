from typing import TYPE_CHECKING, Final

from pydantic import JsonValue, TypeAdapter

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustUiSettingsRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_UISettings


_JSON: Final = TypeAdapter(JsonValue)


class UiSettingsRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustUiSettingsRepository, client)

    async def find(self, *, use_writer: bool = False) -> JsonValue:
        stored: Final = await self._repository.find(use_writer=use_writer)
        return _JSON.validate_json(stored) if stored is not None else None

    async def record_by_id(self, id_value: str, *, use_writer: bool = False) -> "LiteLLM_UISettings | None":
        from prisma.models import LiteLLM_UISettings

        row: Final = await self._repository.record_by_id(id_value, use_writer=use_writer)
        return rust_database.decode(LiteLLM_UISettings, row)
