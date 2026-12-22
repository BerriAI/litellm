from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from json import dumps
from math import isfinite
from types import MappingProxyType
from typing import Final, TypeAlias

from pydantic import TypeAdapter

# Deeper than the proxy itself stores, so an agent that saves today never fails to be recorded.
MAX_NESTING_DEPTH: Final = 128
_MAP: Final = TypeAdapter(dict[object, object])
_SEQUENCE: Final = TypeAdapter(list[object])
_Scalar: TypeAlias = None | bool | int | float | str
FrozenJsonValue: TypeAlias = _Scalar | tuple["FrozenJsonValue", ...] | Mapping[str, "FrozenJsonValue"]
FrozenJsonObject: TypeAlias = Mapping[str, FrozenJsonValue]


def _text(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("Expected a string.")
    return value.encode("utf-8").decode("utf-8")


def _enabled(value: object) -> bool:
    if type(value) is not bool:
        raise TypeError("enabled must be a bool.")
    return value


def _limit(value: object) -> int | None:
    if value is not None and type(value) is not int:
        raise TypeError("Expected an integer or None.")
    return value


def _frozen(value: object, depth: int = 0) -> FrozenJsonValue:
    if depth > MAX_NESTING_DEPTH:
        raise ValueError("Snapshot nesting exceeds maximum depth.")
    if isinstance(value, Mapping):
        return MappingProxyType(
            {_text(key): _frozen(item, depth + 1) for key, item in _MAP.validate_python(value).items()}
        )
    if isinstance(value, (list, tuple)):
        return tuple(_frozen(item, depth + 1) for item in _SEQUENCE.validate_python(value))
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, str):
        return _text(value)
    if isinstance(value, float) and isfinite(value):
        return value
    raise ValueError(f"Unsupported snapshot value: {type(value).__name__}")


def _frozen_object(value: object) -> FrozenJsonObject | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError("Expected a mapping.")
    return MappingProxyType({_text(key): _frozen(item) for key, item in _MAP.validate_python(value).items()})


def _frozen_headers(value: object) -> Mapping[str, str] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError("static_headers must be a mapping.")
    return MappingProxyType({_text(key): _text(item) for key, item in _MAP.validate_python(value).items()})


def _frozen_names(value: object) -> tuple[str, ...] | None:
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError("extra_headers must be a sequence of strings.")
    return tuple(_text(item) for item in _SEQUENCE.validate_python(value))


@dataclass(frozen=True, slots=True, repr=False)
class AgentSnapshot:
    """An agent's configuration, deeply immutable and compared by canonical JSON. It prints no values, since some are credentials."""

    agent_name: str
    agent_card_params: FrozenJsonObject | None = None
    litellm_params: FrozenJsonObject | None = None
    static_headers: Mapping[str, str] | None = None
    extra_headers: tuple[str, ...] | None = None
    kill_switch: FrozenJsonObject | None = None
    enabled: bool = True
    execution_mode: str = "autonomous"
    tpm_limit: int | None = None
    rpm_limit: int | None = None
    session_tpm_limit: int | None = None
    session_rpm_limit: int | None = None

    def __post_init__(self) -> None:
        _text(self.agent_name)
        _text(self.execution_mode)
        _enabled(self.enabled)
        for limit in (self.tpm_limit, self.rpm_limit, self.session_tpm_limit, self.session_rpm_limit):
            _limit(limit)
        object.__setattr__(self, "agent_card_params", _frozen_object(self.agent_card_params))
        object.__setattr__(self, "litellm_params", _frozen_object(self.litellm_params))
        object.__setattr__(self, "static_headers", _frozen_headers(self.static_headers))
        object.__setattr__(self, "extra_headers", _frozen_names(self.extra_headers))
        object.__setattr__(self, "kill_switch", _frozen_object(self.kill_switch))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AgentSnapshot):
            return NotImplemented
        return same_configuration(self, other)

    def __hash__(self) -> int:
        return hash(canonical_json_bytes(self.normalized()))

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> "AgentSnapshot":
        return cls(
            agent_name=_text(raw.get("agent_name")),
            agent_card_params=_frozen_object(raw.get("agent_card_params")),
            litellm_params=_frozen_object(raw.get("litellm_params")),
            static_headers=_frozen_headers(raw.get("static_headers")),
            extra_headers=_frozen_names(raw.get("extra_headers")),
            kill_switch=_frozen_object(raw.get("kill_switch")),
            enabled=_enabled(raw.get("enabled", True)),
            execution_mode=_text(raw.get("execution_mode", "autonomous")),
            tpm_limit=_limit(raw.get("tpm_limit")),
            rpm_limit=_limit(raw.get("rpm_limit")),
            session_tpm_limit=_limit(raw.get("session_tpm_limit")),
            session_rpm_limit=_limit(raw.get("session_rpm_limit")),
        )

    def columns(self) -> FrozenJsonObject:
        return MappingProxyType({column.name: getattr(self, column.name) for column in fields(self)})

    def normalized(self) -> "AgentSnapshot":
        """The agents table cannot tell empty headers from absent ones, so neither does a comparison."""
        return replace(self, static_headers=self.static_headers or None, extra_headers=self.extra_headers or None)


def canonical_json_bytes(value: AgentSnapshot | FrozenJsonValue) -> bytes:
    def plain(item: object) -> object:
        if isinstance(item, MappingProxyType):
            return _MAP.validate_python(item)
        raise TypeError(f"Unsupported type: {type(item).__name__}")

    body: Final = value.columns() if isinstance(value, AgentSnapshot) else value
    return dumps(
        body, default=plain, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False
    ).encode()


def same_configuration(left: AgentSnapshot, right: AgentSnapshot) -> bool:
    return canonical_json_bytes(left.normalized()) == canonical_json_bytes(right.normalized())
