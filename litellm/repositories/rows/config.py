import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Final

from pydantic import BaseModel, Json, JsonValue

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustConfigRepository


class ConfigRow(BaseModel, frozen=True):
    param_name: str
    param_value: Json[JsonValue] | None
    last_run_at: datetime | None
    reload_revision: int


@dataclass(frozen=True, slots=True)
class PrefetchedConfig:
    param_name: str
    param_value: object
    reload_revision: int


class ConfigRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustConfigRepository, client)

    async def record_by_param_name(self, param_name: str, *, use_writer: bool = False) -> ConfigRow | None:

        row: Final = await self._repository.record_by_param_name(param_name, use_writer=use_writer)
        return rust_database.decode(ConfigRow, row)

    async def records(self, *, use_writer: bool = False) -> Sequence[ConfigRow]:

        rows: Final = await self._repository.records(use_writer=use_writer)
        return [ConfigRow.model_validate_json(row) for row in rows]

    async def first_record_by_param_name(self, param_name: str, *, use_writer: bool = False) -> ConfigRow | None:

        row: Final = await self._repository.first_record_by_param_name(param_name, use_writer=use_writer)
        return rust_database.decode(ConfigRow, row)

    async def find_many(self, param_names: Sequence[str]) -> Sequence[PrefetchedConfig]:
        rows: Final = await self._repository.find_many(list(param_names))
        return tuple(
            PrefetchedConfig(name, json.loads(value) if value is not None else None, revision)
            for name, value, revision in rows
        )
