from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Final, TypeAlias

from litellm.integrations.custom_logger_v3.contract import HOOK_SPECS, CapabilityKind, Record, Surface


@dataclass(frozen=True, slots=True)
class SurfaceKey:
    surface: Surface


@dataclass(frozen=True, slots=True)
class RecordKey:
    record: Record


@dataclass(frozen=True, slots=True)
class HookValueKey:
    name: str


@dataclass(frozen=True, slots=True)
class OutputKey:
    callback: str
    name: str


@dataclass(frozen=True, slots=True)
class NamespaceKey:
    capability: CapabilityKind
    namespace: str


Key: TypeAlias = SurfaceKey | RecordKey | HookValueKey | OutputKey | NamespaceKey


class KeyParseFault(str, Enum):
    empty_part = "empty_part"
    unknown_capability = "unknown_capability"
    unknown_name = "unknown_name"


@dataclass(frozen=True, slots=True)
class KeyParseError:
    text: str
    fault: KeyParseFault


_SURFACES: Final = MappingProxyType({surface.value: surface for surface in Surface})
_RECORDS: Final = MappingProxyType({record.value: record for record in Record})
_CAPABILITIES: Final = MappingProxyType({kind.value: kind for kind in CapabilityKind})
_HOOK_VALUES: Final = frozenset(spec.hook_value.name for spec in HOOK_SPECS.values() if spec.hook_value is not None)


def parse_key(text: str) -> Key | KeyParseError:
    if text in _SURFACES:
        return SurfaceKey(_SURFACES[text])
    if text in _RECORDS:
        return RecordKey(_RECORDS[text])
    kind, colon, namespace = text.partition(":")
    if colon:
        return _namespace_key(text, kind, namespace)
    callback, dot, name = text.partition(".")
    if dot:
        return OutputKey(callback, name) if callback and name else KeyParseError(text, KeyParseFault.empty_part)
    return HookValueKey(text) if text in _HOOK_VALUES else KeyParseError(text, KeyParseFault.unknown_name)


def _namespace_key(text: str, kind: str, namespace: str) -> NamespaceKey | KeyParseError:
    if not kind or not namespace:
        return KeyParseError(text, KeyParseFault.empty_part)
    capability: Final = _CAPABILITIES.get(kind)
    if capability is None:
        return KeyParseError(text, KeyParseFault.unknown_capability)
    return NamespaceKey(capability, namespace)


def format_key(key: Key) -> str:
    match key:
        case SurfaceKey(surface):
            return surface.value
        case RecordKey(record):
            return record.value
        case HookValueKey(name):
            return name
        case OutputKey(callback, name):
            return f"{callback}.{name}"
        case NamespaceKey(capability, namespace):
            return f"{capability.value}:{namespace}"
