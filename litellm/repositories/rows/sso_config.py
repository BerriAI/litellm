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

        row: Final = await self._repository.record_by_id(id_value, use_writer=use_writer)
        return rust_database.decode(SsoConfigRow, row)
