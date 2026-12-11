from dataclasses import dataclass
from typing import Final, TypeAlias

from litellm.integrations.custom_logger_v3.contract import CapabilityKind, FailPolicy
from litellm.integrations.custom_logger_v3.manifest import CapabilityDecl

DEFAULT_DEADLINE_MS: Final = 50


@dataclass(frozen=True, slots=True)
class Counters:
    namespace: str | None = None
    fail_policy: FailPolicy = FailPolicy.fail_closed
    deadline_ms: int = DEFAULT_DEADLINE_MS

    def decl(self, attribute_name: str) -> CapabilityDecl:
        return CapabilityDecl(
            CapabilityKind.counters, attribute_name, self.namespace, self.fail_policy, self.deadline_ms
        )


@dataclass(frozen=True, slots=True)
class Kv:
    namespace: str | None = None
    fail_policy: FailPolicy = FailPolicy.fail_closed
    deadline_ms: int = DEFAULT_DEADLINE_MS

    def decl(self, attribute_name: str) -> CapabilityDecl:
        return CapabilityDecl(CapabilityKind.kv, attribute_name, self.namespace, self.fail_policy, self.deadline_ms)


@dataclass(frozen=True, slots=True)
class Lookup:
    namespace: str | None = None
    fail_policy: FailPolicy = FailPolicy.fail_closed
    deadline_ms: int = DEFAULT_DEADLINE_MS

    def decl(self, attribute_name: str) -> CapabilityDecl:
        return CapabilityDecl(CapabilityKind.lookup, attribute_name, self.namespace, self.fail_policy, self.deadline_ms)


@dataclass(frozen=True, slots=True)
class Sink:
    namespace: str | None = None
    fail_policy: FailPolicy = FailPolicy.fail_open
    deadline_ms: int = DEFAULT_DEADLINE_MS

    def decl(self, attribute_name: str) -> CapabilityDecl:
        return CapabilityDecl(CapabilityKind.sink, attribute_name, self.namespace, self.fail_policy, self.deadline_ms)


@dataclass(frozen=True, slots=True)
class Http:
    hosts: tuple[str, ...]
    namespace: str | None = None
    fail_policy: FailPolicy = FailPolicy.fail_closed
    deadline_ms: int = DEFAULT_DEADLINE_MS

    def decl(self, attribute_name: str) -> CapabilityDecl:
        return CapabilityDecl(
            CapabilityKind.http, attribute_name, self.namespace, self.fail_policy, self.deadline_ms, self.hosts
        )


@dataclass(frozen=True, slots=True)
class Secrets:
    namespace: str | None = None
    fail_policy: FailPolicy = FailPolicy.fail_closed
    deadline_ms: int = DEFAULT_DEADLINE_MS

    def decl(self, attribute_name: str) -> CapabilityDecl:
        return CapabilityDecl(
            CapabilityKind.secrets, attribute_name, self.namespace, self.fail_policy, self.deadline_ms
        )


CapabilityDeclaration: TypeAlias = Counters | Kv | Lookup | Sink | Http | Secrets
