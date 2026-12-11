from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, TypeAlias

from litellm.integrations.custom_logger_v3.capabilities.results import CapabilityFailed, Resolvable
from litellm.integrations.custom_logger_v3.keys import Key, SurfaceKey


@dataclass(frozen=True, slots=True)
class SetValue:
    key: Key
    value: object


@dataclass(frozen=True, slots=True)
class MergeValue:
    key: SurfaceKey
    entries: Mapping[str, object]


PatchOp: TypeAlias = SetValue | MergeValue


@dataclass(frozen=True, slots=True)
class Patch:
    ops: tuple[PatchOp, ...] = ()

    def set(self, key: Key, value: object) -> "Patch":
        return Patch((*self.ops, SetValue(key, value)))

    def merge(self, key: SurfaceKey, entries: Mapping[str, object]) -> "Patch":
        return Patch((*self.ops, MergeValue(key, MappingProxyType(dict(entries)))))

    @property
    def keys(self) -> frozenset[Key]:
        return frozenset(op.key for op in self.ops)


@dataclass(frozen=True, slots=True)
class Abort:
    status: int
    message: str
    code: str | None = None
    headers: Mapping[str, str] | None = None
    exception: Exception | None = None


@dataclass(frozen=True, slots=True)
class Respond:
    response: object
    status: int = 200


@dataclass(frozen=True, slots=True)
class Reroute:
    model: str


Outcome: TypeAlias = Abort | Respond | Reroute
Result: TypeAlias = Patch | Outcome | None


@dataclass(frozen=True, slots=True, init=False)
class Ask:
    pending: tuple[Resolvable, ...]
    state: object

    def __init__(self, *pending: Resolvable, state: object = None) -> None:
        object.__setattr__(self, "pending", pending)
        object.__setattr__(self, "state", state)

    @property
    def outcomes(self) -> tuple[object | CapabilityFailed, ...]:
        return tuple(item.outcome for item in self.pending)


Step: TypeAlias = Result | Ask

EMPTY_PATCH: Final = Patch()


@dataclass(frozen=True, slots=True)
class CallSucceeded:
    response: object


@dataclass(frozen=True, slots=True)
class CallFailed:
    error: Exception


CallResult: TypeAlias = CallSucceeded | CallFailed
