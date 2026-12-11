from dataclasses import dataclass

from litellm.integrations.custom_logger_v3.contract import Activation, CapabilityKind, FailPolicy, Hook
from litellm.integrations.custom_logger_v3.keys import Key


@dataclass(frozen=True, slots=True)
class Subscription:
    hook: Hook
    handler: str
    reads: tuple[Key, ...] | None
    writes: tuple[Key, ...]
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
