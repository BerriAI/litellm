from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Protocol

from litellm.integrations.custom_logger_v3.keys import Key, RecordKey


class SurfaceSource(Protocol):
    def get(self, key: Key) -> object: ...


@dataclass(frozen=True, slots=True)
class MappingSource:
    values: Mapping[Key, object]

    def get(self, key: Key) -> object:
        return self.values.get(key)


@dataclass(frozen=True, slots=True)
class Values:
    source: SurfaceSource
    changed: Mapping[Key, object] = MappingProxyType({})

    def get(self, key: Key) -> object:
        return self.changed[key] if key in self.changed else self.source.get(key)

    def with_changes(self, changes: Mapping[Key, object]) -> "Values":
        if not changes:
            return self
        return Values(self.source, MappingProxyType({**self.changed, **changes}))


@dataclass(frozen=True, slots=True)
class UndeclaredRead:
    callback: str
    key: Key


class UndeclaredReadError(LookupError):
    def __init__(self, failure: UndeclaredRead) -> None:
        super().__init__(f"{failure.callback} read {failure.key!r} without declaring it")
        self.failure: Final = failure


@dataclass(frozen=True, slots=True)
class View:
    callback: str
    values: Values
    readable: frozenset[Key] | None

    def can_read(self, key: Key) -> bool:
        return self.readable is None or isinstance(key, RecordKey) or key in self.readable

    def get(self, key: Key) -> object | UndeclaredRead:
        if not self.can_read(key):
            return UndeclaredRead(self.callback, key)
        return self.values.get(key)

    def __getitem__(self, key: Key) -> object:
        value: Final = self.get(key)
        if isinstance(value, UndeclaredRead):
            raise UndeclaredReadError(value)
        return value
