"""Config repository for database operations on LiteLLM_Config."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Final, Protocol, TypeVar, cast

from pydantic import JsonValue, TypeAdapter, ValidationError

from litellm import repositories
from litellm.models.fallback import STORED_FALLBACKS, FallbackRulesEdit, FallbackRulesEditor, SavedFallbackRule
from litellm.repositories import transactions as database_transactions

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient


EditedT = TypeVar("EditedT")


def _decoded_json(raw: str) -> object:
    """Decode a JSON-encoded config row value into an opaque object."""
    return cast(object, json.loads(raw))


class _ConfigRow(Protocol):
    @property
    def param_name(self) -> str: ...

    @property
    def param_value(self) -> object: ...

    @property
    def reload_revision(self) -> int | None: ...


class _ConfigTable(Protocol):
    async def find_unique(self, *, where: Mapping[str, str]) -> _ConfigRow | None: ...

    async def find_many(self) -> Sequence[_ConfigRow]: ...

    async def upsert(self, *, where: Mapping[str, str], data: Mapping[str, Mapping[str, str]]) -> _ConfigRow: ...

    async def delete(self, *, where: Mapping[str, str]) -> _ConfigRow | None: ...

    async def delete_many(self, *, where: Mapping[str, object]) -> int: ...


ROUTER_SETTINGS_PARAM: Final = "router_settings"
_JSON_VALUE: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)
_JSON_RULES: Final = TypeAdapter(list[JsonValue])
_ROUTER_SETTINGS: Final = TypeAdapter(dict[str, JsonValue])
_BOOL: Final = TypeAdapter(bool)


def _stored_router_settings(param_value: object) -> Mapping[str, JsonValue]:
    try:
        decoded: Final[object] = _JSON_VALUE.validate_json(param_value) if isinstance(param_value, str) else param_value
    except ValidationError:
        return {}
    if not isinstance(decoded, Mapping):
        return {}
    return _ROUTER_SETTINGS.validate_python(decoded)


def _edited_router_settings(
    param_value: object, fallback_key: str, edit: FallbackRulesEditor
) -> tuple[Mapping[str, JsonValue], FallbackRulesEdit]:
    router_settings: Final = _stored_router_settings(param_value)
    edited: Final = edit(STORED_FALLBACKS.validate_python(router_settings.get(fallback_key) or []))
    return {**router_settings, fallback_key: _JSON_RULES.validate_python(edited.rules)}, edited


class ConfigParam:
    """Simple wrapper for config parameter from DB."""

    def __init__(self, param_name: str, param_value: object):
        self.param_name = param_name
        self.param_value = param_value


class ConfigRepository:
    """Repository for config database operations."""

    def __init__(self, prisma_client: PrismaClient | None, *, use_writer: bool = False):
        self._prisma_client: Final = prisma_client
        self._use_writer: Final = use_writer

    @property
    def use_writer(self) -> bool:
        return self._use_writer

    @property
    def prisma_client(self) -> PrismaClient:
        if self._prisma_client is None:
            raise RuntimeError("No DB Connected. See - https://docs.litellm.ai/docs/proxy/virtual_keys")
        return self._prisma_client

    @property
    def _config_table(self) -> _ConfigTable:
        database: Final = self.prisma_client.writer_db if self._use_writer else self.prisma_client.db
        return cast(_ConfigTable, database.litellm_config)

    @property
    def table(self) -> _ConfigTable:
        return self._config_table

    async def get_param(self, param_name: str) -> ConfigParam | None:
        """Get a config parameter from the database."""
        record: Final = await repositories.rows.ConfigRowsRepository(self.prisma_client).record_by_param_name(
            param_name, use_writer=self._use_writer
        )
        if record is None:
            return None
        param_value: object = record.param_value
        if isinstance(param_value, str):
            param_value = _decoded_json(param_value)
        return ConfigParam(param_name=param_name, param_value=param_value)

    async def set_param(self, param_name: str, param_value: object) -> ConfigParam:
        """Set a config parameter in the database."""
        value_json: Final = json.dumps(param_value) if not isinstance(param_value, str) else param_value
        await repositories.rows.ConfigRowsRepository(self._prisma_client).upsert_setting(param_name, value_json)
        return ConfigParam(param_name=param_name, param_value=param_value)

    async def model_deprecations_enabled(self) -> bool:
        record: Final = await self.get_param("model_deprecation_alerts_enabled")
        return True if record is None else _BOOL.validate_python(record.param_value, strict=True)

    async def set_model_deprecations_enabled(self, enabled: bool) -> None:
        await self.set_param("model_deprecation_alerts_enabled", enabled)

    async def prompt_cache_alerts_enabled(self) -> bool | None:
        record: Final = await self.get_param("prompt_cache_alerts_enabled")
        return None if record is None else _BOOL.validate_python(record.param_value, strict=True)

    async def set_prompt_cache_alerts_enabled(self, enabled: bool) -> None:
        await self.set_param("prompt_cache_alerts_enabled", enabled)

    async def set_param_if_revision(self, param_name: str, param_value: object, revision: int) -> bool:
        repository: Final = repositories.rows.ConfigRowsRepository(self.prisma_client)
        change: Final = repository.initialize_revision if revision == 0 else repository.change_revision
        return bool(await change(param_name, json.dumps(param_value), revision))

    async def saved_rules(self, fallback_key: str) -> Sequence[SavedFallbackRule] | None:
        row: Final = await repositories.rows.ConfigRowsRepository(self.prisma_client).record_by_param_name(
            ROUTER_SETTINGS_PARAM, use_writer=self._use_writer
        )
        if row is None:
            return None
        rules: Final = _stored_router_settings(row.param_value).get(fallback_key)
        if rules is None:
            return None
        return rules if isinstance(rules, list) else ()

    async def edit_rules(self, fallback_key: str, edit: FallbackRulesEditor) -> FallbackRulesEdit:
        param_name: Final = ROUTER_SETTINGS_PARAM
        async with database_transactions.transaction(self.prisma_client) as transaction:
            settings: Final = repositories.rows.ConfigRowsRepository(transaction)
            await settings.lock_config_param(param_name)
            row: Final = await settings.record_by_param_name(param_name)
            value, result = _edited_router_settings(None if row is None else row.param_value, fallback_key, edit)
            value_json: Final = json.dumps(dict(value))
            await settings.upsert_setting(param_name, value_json)
        return result

    async def edit_param(self, param_name: str, edit: Callable[[object], tuple[object, EditedT]]) -> EditedT:
        """Change one parameter with other edits of it held off until this one commits, so two at once both
        land. ``edit`` is given its value, None while it is not set, and returns the value to save, or None to
        save nothing, with what to answer."""
        async with database_transactions.transaction(self.prisma_client) as transaction:
            settings: Final = repositories.rows.ConfigRowsRepository(transaction)
            await settings.lock_config_param(param_name)
            row: Final = await settings.record_by_param_name(param_name)
            stored: Final = None if row is None else row.param_value
            value, answer = edit(_decoded_json(stored) if isinstance(stored, str) else stored)
            if value is not None:
                value_json: Final = json.dumps(value)
                await settings.upsert_setting(param_name, value_json)
        return answer

    async def delete_params_older_than(self, prefix: str, before: datetime) -> int:
        """Expire operational config records using the timestamp written by revision claims."""
        return await repositories.rows.ConfigRowsRepository(self.prisma_client).delete_stale_params(prefix, before)
