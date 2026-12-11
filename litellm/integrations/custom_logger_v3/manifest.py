from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Final, TypeAlias

from pydantic import PlainSerializer, TypeAdapter

from litellm.integrations.custom_logger_v3.contract import Activation, CapabilityKind, FailPolicy, Hook
from litellm.integrations.custom_logger_v3.keys import HookValueKey, Key, NamespaceKey, OutputKey, RecordKey, SurfaceKey


def key_to_wire(key: Key) -> Mapping[str, str]:
    match key:
        case SurfaceKey(surface):
            return {"kind": "surface", "surface": surface.value}
        case RecordKey(record):
            return {"kind": "record", "record": record.value}
        case HookValueKey(name):
            return {"kind": "hook_value", "name": name}
        case OutputKey(callback, name):
            return {"kind": "output", "callback": callback, "name": name}
        case NamespaceKey(capability, namespace):
            return {"kind": "namespace", "capability": capability.value, "namespace": namespace}


WireKey: TypeAlias = Annotated[Key, PlainSerializer(key_to_wire)]


@dataclass(frozen=True, slots=True)
class Subscription:
    hook: Hook
    handler: str
    reads: tuple[WireKey, ...] | None
    writes: tuple[WireKey, ...]
    may_abort: bool = False
    parallel: bool = False
    awaited: bool = False


@dataclass(frozen=True, slots=True)
class OutputDecl:
    name: str
    type_name: str


@dataclass(frozen=True, slots=True)
class CapabilityDecl:
    kind: CapabilityKind
    name: str
    namespace: str | None
    fail_policy: FailPolicy
    deadline_ms: int
    hosts: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Selection:
    name: str
    activation: Activation = Activation.default_on


@dataclass(frozen=True, slots=True)
class Manifest:
    selection: Selection
    subscriptions: tuple[Subscription, ...]
    outputs: tuple[OutputDecl, ...] = ()
    capabilities: tuple[CapabilityDecl, ...] = ()


@dataclass(frozen=True, slots=True)
class Grant:
    callback: str
    kind: CapabilityKind
    namespace: str | None


@dataclass(frozen=True, slots=True)
class Grants:
    granted: tuple[Grant, ...] = ()


_MANIFEST: Final = TypeAdapter(Manifest)
_GRANTS: Final = TypeAdapter(Grants)


def manifest_to_wire(manifest: Manifest) -> str:
    return _MANIFEST.dump_json(manifest).decode()


def grants_to_wire(grants: Grants) -> str:
    return _GRANTS.dump_json(grants).decode()
