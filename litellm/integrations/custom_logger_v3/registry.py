from collections.abc import Callable, Mapping, Sequence
from dataclasses import astuple, dataclass, field
from itertools import chain
from types import MappingProxyType
from typing import Final, TypeAlias

from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.custom_logger_v3.authoring import CallbackV3
from litellm.integrations.custom_logger_v3.capabilities import CapabilityHost
from litellm.integrations.custom_logger_v3.contract import Hook
from litellm.integrations.custom_logger_v3.executor import (
    DEFAULT_BACKGROUND,
    DEFAULT_MAX_ROUNDS,
    BackgroundTasks,
    HookOutcome,
    Participant,
    run_hook,
)
from litellm.integrations.custom_logger_v3.legacy import LegacyArgs, LegacyCallback, adapt
from litellm.integrations.custom_logger_v3.manifest import Grant, Grants, Manifest
from litellm.integrations.custom_logger_v3.planner import InvalidManifest, PlanSet, plan_callbacks
from litellm.integrations.custom_logger_v3.view import SurfaceSource, Values

Callback: TypeAlias = CallbackV3 | LegacyCallback
Planner: TypeAlias = Callable[[Sequence[Manifest], Grants], PlanSet | InvalidManifest]

_NO_LEGACY_ARGS: Final = LegacyArgs()


def _participant(callback: Callback, hook: Hook, args: LegacyArgs) -> Participant | None:
    match callback:
        case CallbackV3():
            return callback.participant(hook)
        case LegacyCallback():
            return callback.participant(hook, args)


def declared_grants(callbacks: Sequence[Callback]) -> Grants:
    v3: Final = tuple(callback for callback in callbacks if isinstance(callback, CallbackV3))
    declared: Final = chain.from_iterable(((cb.name, decl) for decl in cb.capabilities.values()) for cb in v3)
    return Grants(tuple(Grant(name, decl.kind, decl.namespace) for name, decl in declared))


@dataclass(frozen=True, slots=True)
class Registry:
    callbacks: tuple[Callback, ...]
    plans: PlanSet
    host: CapabilityHost
    max_rounds: int = DEFAULT_MAX_ROUNDS
    background: BackgroundTasks = field(default=DEFAULT_BACKGROUND)

    def subscribes(self, hook: Hook) -> bool:
        plan: Final = self.plans.plans.get(hook)
        return plan is not None and any(astuple(plan))

    def participants(self, hook: Hook, args: LegacyArgs = _NO_LEGACY_ARGS) -> Mapping[int, Participant]:
        return MappingProxyType(
            {
                position: participant
                for position, callback in enumerate(self.callbacks)
                if (participant := _participant(callback, hook, args)) is not None
            }
        )

    async def run(self, hook: Hook, source: SurfaceSource, args: LegacyArgs = _NO_LEGACY_ARGS) -> HookOutcome:
        plan: Final = self.plans.plans.get(hook)
        if plan is None or not self.subscribes(hook):
            return HookOutcome(values=Values(source))
        return await run_hook(
            hook, plan, self.participants(hook, args), source, self.host, self.max_rounds, self.background
        )


def load_registry(
    entries: Sequence[CallbackV3 | CustomLogger],
    host: CapabilityHost,
    grants: Grants | None = None,
    planner: Planner = plan_callbacks,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
) -> Registry | InvalidManifest:
    callbacks: Final = tuple(entry if isinstance(entry, CallbackV3) else adapt(entry) for entry in entries)
    planned: Final = planner(
        tuple(callback.manifest() for callback in callbacks),
        declared_grants(callbacks) if grants is None else grants,
    )
    if isinstance(planned, InvalidManifest):
        return planned
    return Registry(callbacks=callbacks, plans=planned, host=host, max_rounds=max_rounds)
