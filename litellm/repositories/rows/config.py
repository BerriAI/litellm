import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Final

from pydantic import BaseModel, Json, JsonValue

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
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
        row: Final = await self._repository.record_by_param_name(
            param_name, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(ConfigRow, row)

    async def records(self, *, use_writer: bool = False) -> Sequence[ConfigRow]:
        rows: Final = await self._repository.records(use_writer=rust_database.read_from_writer(use_writer))
        return [ConfigRow.model_validate_json(row) for row in rows]

    async def first_record_by_param_name(self, param_name: str, *, use_writer: bool = False) -> ConfigRow | None:
        row: Final = await self._repository.first_record_by_param_name(
            param_name, use_writer=rust_database.read_from_writer(use_writer)
        )
        return rust_database.decode(ConfigRow, row)

    async def find_many(self, param_names: Sequence[str]) -> Sequence[PrefetchedConfig]:
        rows: Final = await self._repository.find_many(list(param_names))
        return tuple(
            PrefetchedConfig(name, json.loads(value) if value is not None else None, revision)
            for name, value, revision in rows
        )

    async def upsert_setting(self, param_name: str, param_value: str | None) -> ConfigRow:
        stored: Final = await self._repository.upsert_setting(param_name, param_value)
        return ConfigRow.model_validate_json(stored)

    async def claim_reload_if_unchanged(
        self, param_name: str, last_run_at: datetime | None, param_value: str | None, new_last_run_at: datetime | None
    ) -> int:
        return await self._repository.claim_reload_if_unchanged(
            param_name,
            rust_database.utc(last_run_at) if last_run_at is not None else None,
            param_value,
            rust_database.utc(new_last_run_at) if new_last_run_at is not None else None,
        )

    async def update_rows_param_value_by_param_name(self, param_name: str, param_value: str | None) -> int:
        return await self._repository.update_rows_param_value_by_param_name(param_name, param_value)

    async def advance_reload_revision(
        self, param_name: str, last_run_at: datetime | None, reload_revision: int, new_reload_revision: int
    ) -> ConfigRow:
        stored: Final = await self._repository.advance_reload_revision(
            param_name,
            rust_database.utc(last_run_at) if last_run_at is not None else None,
            reload_revision,
            new_reload_revision,
        )
        return ConfigRow.model_validate_json(stored)

    async def update_rows_last_run_at_by_param_name(self, param_name: str, last_run_at: datetime | None) -> int:
        return await self._repository.update_rows_last_run_at_by_param_name(
            param_name, rust_database.utc(last_run_at) if last_run_at is not None else None
        )

    async def update_param_value_by_param_name(self, param_name: str, param_value: str | None) -> ConfigRow | None:
        stored: Final = await self._repository.update_param_value_by_param_name(param_name, param_value)
        return rust_database.decode(ConfigRow, stored)

    async def insert_if_absent(self, param_name: str, param_value: str | None) -> ConfigRow | None:
        stored: Final = await self._repository.insert_if_absent(param_name, param_value)
        return rust_database.decode(ConfigRow, stored)

    async def upsert_setting_with_replacement(
        self, param_name: str, param_value: str | None, new_param_value: str | None
    ) -> ConfigRow:
        stored: Final = await self._repository.upsert_setting_with_replacement(param_name, param_value, new_param_value)
        return ConfigRow.model_validate_json(stored)

    async def delete_by_param_name(self, param_name: str) -> ConfigRow | None:
        stored: Final = await self._repository.delete_by_param_name(param_name)
        return rust_database.decode(ConfigRow, stored)

    async def lock_app_definition(
        self, insert_values: Mapping[str, object], changes: Mapping[str, object]
    ) -> ConfigRow:
        stored: Final = await self._repository.lock_app_definition(
            encode_fields(insert_values, ("param_name", "param_value"), ("param_value",)),
            encode_fields(changes, ("last_run_at",)),
        )
        return ConfigRow.model_validate_json(stored)
