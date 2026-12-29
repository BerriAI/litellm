from __future__ import annotations

from collections.abc import Iterator, Mapping, MutableMapping
from types import MappingProxyType
from typing import Final

from litellm.litellm_core_utils.core_helpers import apply_best_effort_alias
from litellm.proxy.config_resolvers._descriptors import FieldSource
from litellm.proxy.config_resolvers.settings_rules import (
    ABSENT,
    Absent,
    DbRow,
    JsonValue,
    Resolved,
    Section,
    SettingValue,
    is_resource_list,
    resolve,
    rule_for,
)


class ConfigOwnedKeyError(RuntimeError):
    def __init__(self, section: Section, key: str, *, shadows_db_value: bool = False) -> None:
        super().__init__(config_ownership_message(section=section, key=key, shadows_db_value=shadows_db_value))
        self.section: Final = section
        self.key: Final = key
        self.shadows_db_value: Final = shadows_db_value


def config_ownership_message(*, section: Section, key: str, shadows_db_value: bool) -> str:
    stored: Final = (
        " The value stored in the database for it is ignored and will never be applied." if shadows_db_value else ""
    )
    return (
        f"{section}.{key} is set in the config file, so the config file owns it and it cannot be changed "
        f"here.{stored} Edit the config file to change it, or remove it from the file to let the database own it."
    )


_EMPTY_VALUES: Final[Mapping[str, JsonValue]] = MappingProxyType({})
_EMPTY_ROWS: Final[Mapping[DbRow, Mapping[str, JsonValue]]] = MappingProxyType({})


class _SettingsSnapshot:
    """A writer replaces the holder so an in-flight reader can only populate its own generation."""

    def __init__(self) -> None:
        self.values: Mapping[str, JsonValue] | None = None


class SettingsStore(MutableMapping[str, JsonValue]):
    def __init__(self, section: Section, *, managed_db_keys: frozenset[str] | None = None) -> None:
        self._section: Final = section
        self._managed_db_keys: Final = managed_db_keys
        self._yaml_values: Mapping[str, JsonValue] = _EMPTY_VALUES
        self._database_rows: Mapping[DbRow, Mapping[str, JsonValue]] = _EMPTY_ROWS
        self._unmanaged_db_keys: frozenset[str] = frozenset()
        self._runtime_values: Mapping[str, JsonValue] = _EMPTY_VALUES
        self._deleted_runtime_keys: frozenset[str] = frozenset()
        self._snapshot = _SettingsSnapshot()

    def load_yaml(self, mapping: Mapping[str, JsonValue]) -> None:
        values: Final = {key: value for key, value in mapping.items() if not is_resource_list(self._section, key)}
        if self._section == "litellm_settings":
            apply_best_effort_alias(values)
        self._yaml_values = MappingProxyType(values)
        self._runtime_values = MappingProxyType(
            {key: value for key, value in self._runtime_values.items() if is_resource_list(self._section, key)}
        )
        self._deleted_runtime_keys = frozenset()
        self._snapshot = _SettingsSnapshot()

    def config_value(self, key: str) -> JsonValue:
        return self._yaml_values.get(key)

    def owned_by_config(self, key: str) -> bool:
        return key in self._yaml_values

    def rejected_writes(self, incoming: Mapping[str, JsonValue]) -> tuple[str, ...]:
        return tuple(
            sorted(key for key, value in incoming.items() if self.owned_by_config(key) and value != self.get(key))
        )

    def shadowed_db_keys(self) -> tuple[str, ...]:
        """Keys the config file owns whose stored value differs, so the stored one never reaches a reader."""
        return tuple(sorted(key for key in self._yaml_values if self._db_value_is_shadowed(key)))

    def shadows_db_value(self, key: str) -> bool:
        return self.owned_by_config(key) and self._db_value_is_shadowed(key)

    def apply_db_row(self, row: DbRow, db_row: Mapping[str, JsonValue]) -> None:
        applied_row: Final = MappingProxyType({key: db_row[key] for key in db_row if self._db_manages(row, key)})
        previous_row: Final = self._database_rows.get(row, _EMPTY_VALUES)
        changed: Final = frozenset(
            key
            for key in (*previous_row, *applied_row)
            if previous_row.get(key, ABSENT) != applied_row.get(key, ABSENT)  # pyright: ignore[reportUnknownArgumentType]  # JsonValue vs Absent compare
        )
        self._database_rows = MappingProxyType({**self._database_rows, row: applied_row})
        if row == self._section:
            self._unmanaged_db_keys = frozenset(key for key in db_row if key not in applied_row)
        self._clear_runtime_keys(changed)
        self._snapshot = _SettingsSnapshot()

    def unmanaged_db_keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._unmanaged_db_keys))

    def _db_manages(self, row: DbRow, key: str) -> bool:
        return row != self._section or self._managed_db_keys is None or key in self._managed_db_keys

    def resolved(self) -> Mapping[str, JsonValue]:
        snapshot: Final = self._snapshot
        if snapshot.values is None:
            snapshot.values = MappingProxyType(dict(self))
        return snapshot.values

    def apply_runtime_values(self, values: Mapping[str, JsonValue]) -> None:
        self._runtime_values = MappingProxyType(dict(values))
        self._deleted_runtime_keys = frozenset()
        self._snapshot = _SettingsSnapshot()

    def source(self, key: str) -> FieldSource:
        return self._resolution_for(key).source

    def __getitem__(self, key: str) -> JsonValue:
        if key in self._deleted_runtime_keys:
            raise KeyError(key)
        if key in self._runtime_values:
            return self._runtime_values[key]
        resolved: Final = self._resolution_for(key)
        if isinstance(resolved.value, Absent):
            raise KeyError(key)
        return resolved.value

    def __setitem__(self, key: str, value: JsonValue) -> None:
        if self.owned_by_config(key) and value != self.get(key):
            raise ConfigOwnedKeyError(self._section, key, shadows_db_value=self._db_value_is_shadowed(key))
        self._runtime_values = MappingProxyType({**self._runtime_values, key: value})
        self._deleted_runtime_keys = self._deleted_runtime_keys - frozenset((key,))
        self._snapshot = _SettingsSnapshot()

    def __delitem__(self, key: str) -> None:
        if key not in self:
            raise KeyError(key)
        if self.owned_by_config(key):
            raise ConfigOwnedKeyError(self._section, key, shadows_db_value=self._db_value_is_shadowed(key))
        self._runtime_values = MappingProxyType(
            {key_: value for key_, value in self._runtime_values.items() if key_ != key}
        )
        self._deleted_runtime_keys = self._deleted_runtime_keys | frozenset((key,))
        self._snapshot = _SettingsSnapshot()

    def clear(self) -> None:
        self._deleted_runtime_keys = frozenset(key for key in self._keys() if not self.owned_by_config(key))
        self._runtime_values = MappingProxyType(
            {key: value for key, value in self._runtime_values.items() if self.owned_by_config(key)}
        )
        self._snapshot = _SettingsSnapshot()

    def __iter__(self) -> Iterator[str]:
        return iter(
            key
            for key in self._keys()
            if key not in self._deleted_runtime_keys
            and (key in self._runtime_values or not isinstance(self._resolution_for(key).value, Absent))
        )

    def __len__(self) -> int:
        return sum(1 for _ in self)

    def __bool__(self) -> bool:
        return any(True for _ in self)

    def _clear_runtime_keys(self, keys: frozenset[str]) -> None:
        stale: Final = frozenset(key for key in keys if not self.owned_by_config(key))
        if not stale:
            return
        self._runtime_values = MappingProxyType(
            {key: value for key, value in self._runtime_values.items() if key not in stale}
        )
        self._deleted_runtime_keys = self._deleted_runtime_keys - stale

    def _keys(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                (
                    *self._yaml_values,
                    *(key for row in self._database_rows.values() for key in row),
                    *self._runtime_values,
                )
            )
        )

    def db_value(self, key: str) -> SettingValue:
        return self._db_value(key) if is_resource_list(self._section, key) else ABSENT

    def _db_value(self, key: str) -> SettingValue:
        rule: Final = rule_for(self._section, key)
        return self._database_rows.get(rule.db_row, _EMPTY_VALUES).get(key, ABSENT)

    def _db_value_is_shadowed(self, key: str) -> bool:
        db_value: Final = self._db_value(key)
        return (
            not isinstance(db_value, Absent)
            and db_value is not None
            and db_value != self.get(key)
            and db_value != self.config_value(key)
        )

    def _resolution_for(self, key: str) -> Resolved:
        yaml_value: Final[SettingValue] = self._yaml_values.get(key, ABSENT)
        return resolve(yaml_value, self._db_value(key))


def source_for(settings: SettingsStore, key: str, default: object = None) -> FieldSource:
    source: Final = settings.source(key)
    if source == "unset":
        return "default" if default is not None else "unset"
    return source
