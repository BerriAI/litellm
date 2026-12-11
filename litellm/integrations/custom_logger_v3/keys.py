from dataclasses import dataclass
from typing import TypeAlias

from litellm.integrations.custom_logger_v3.contract import CapabilityKind, Record, Surface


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
