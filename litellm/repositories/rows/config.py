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

    async def collection_settings(self, param_name: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.collection_settings(param_name)
        return rust_database.raw_rows(stored)

    async def clear_collection_rule(self, param_name: str, rule: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.clear_collection_rule(param_name, rule)
        return rust_database.raw_rows(stored)

    async def save_collection_rule(
        self, param_name: str, rule: str, enabled: bool, capacity: int
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.save_collection_rule(param_name, rule, enabled, capacity)
        return rust_database.raw_rows(stored)

    async def merge_collection_settings(self, param_name: str, change: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.merge_collection_settings(param_name, change)
        return rust_database.raw_rows(stored)

    async def remove_expired_roi_states(self, prefix: str) -> int:
        return await self._repository.remove_expired_roi_states(prefix)

    async def consume_roi_state(self, param_name: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.consume_roi_state(param_name)
        return rust_database.raw_rows(stored)

    async def acquire_roi_sync(self, sync_key: str, initial: str, interval: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.acquire_roi_sync(sync_key, initial, interval)
        return rust_database.raw_rows(stored)

    async def cancel_roi_sync(self, sync_key: str) -> int:
        return await self._repository.cancel_roi_sync(sync_key)

    async def remove_roi_report(self, report_key: str) -> int:
        return await self._repository.remove_roi_report(report_key)

    async def finish_roi_sync(
        self, sync_key: str, owner: str, status: str, report: str | None, report_key: str
    ) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.finish_roi_sync(sync_key, owner, status, report, report_key)
        return rust_database.raw_rows(stored)

    async def heartbeat_roi_sync(self, sync_key: str, owner: str, status: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.heartbeat_roi_sync(sync_key, owner, status)
        return rust_database.raw_rows(stored)

    async def roi_sync_status(self, sync_key: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.roi_sync_status(sync_key)
        return rust_database.raw_rows(stored)

    async def insert_instance_setting(self, param_name: str, candidate: str) -> int:
        return await self._repository.insert_instance_setting(param_name, candidate)

    async def instance_setting(self, param_name: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.instance_setting(param_name)
        return rust_database.raw_rows(stored)

    async def save_telemetry_settings(self, param_name: str, payload: str) -> int:
        return await self._repository.save_telemetry_settings(param_name, payload)

    async def telemetry_settings(self, param_name: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.telemetry_settings(param_name)
        return rust_database.raw_rows(stored)

    async def external_budget_reference(self, budget_id: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.external_budget_reference(budget_id)
        return rust_database.raw_rows(stored)

    async def lock_config_param(self, param_name: str) -> Sequence[Mapping[str, object]]:
        stored: Final = await self._repository.lock_config_param(param_name)
        return rust_database.raw_rows(stored)

    async def delete_stale_params(self, prefix: str, before: datetime) -> int:
        return await self._repository.delete_stale_params(prefix, rust_database.utc(before))

    async def initialize_revision(self, param_name: str, value: str, revision: int) -> int:
        return await self._repository.initialize_revision(param_name, value, revision)

    async def change_revision(self, param_name: str, value: str, revision: int) -> int:
        return await self._repository.change_revision(param_name, value, revision)

    async def first_matching_record(
        self, criteria: Mapping[str, object], *, use_writer: bool = False
    ) -> ConfigRow | None:
        stored: Final = await self._repository.first_matching_record(
            encode_fields(criteria, ("param_name", "param_value", "last_run_at", "reload_revision")),
            use_writer=rust_database.read_from_writer(use_writer),
        )
        return rust_database.decode(ConfigRow, stored)
