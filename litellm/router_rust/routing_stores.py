from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated, Final, Literal, Protocol, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter
from typing_extensions import assert_never

from litellm._logging import verbose_router_logger
from litellm.constants import HEALTH_CHECKS_TARGET
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.redis.stores.deployment_health import DeploymentHealthStates
from litellm.redis.stores.router_cooldowns import ROUTER_COOLDOWNS_TARGET
from litellm.redis.stores.router_usage import ROUTER_USAGE_TARGET, CounterIncrement, RouterUsage, UsageCounter
from litellm.redis.stores.router_usage.types import CounterKind
from litellm.router_utils import routing_prefetch
from litellm.router_utils.cooldown_cache import CooldownCache, CooldownCacheValue
from litellm.router_utils.health_state_cache import health_states_of

__all__ = (
    "CACHE_STEP",
    "AddLimitUsageStep",
    "AddLimitUsagesStep",
    "CacheStep",
    "CooldownsStep",
    "CountFailureStep",
    "CountSuccessStep",
    "LocalStep",
    "OutcomesStep",
    "RoutingStores",
    "StoreStep",
    "service_target_of",
)

_COOLDOWN_VALUE: Final = TypeAdapter(CooldownCacheValue)
_REQUEST_COUNTER_TTL_SECONDS: Final = 60


def _cooldown_value(value: JsonValue) -> CooldownCacheValue:
    """The cooldown router-core wrote, its whole-second ``cooldown_time`` kept an ``int`` as it serialized it."""
    validated: Final = _COOLDOWN_VALUE.validate_python(value)
    written: Final = as_str_mapping(value)
    cooldown_time: Final = None if written is None else written.get("cooldown_time")
    if isinstance(cooldown_time, int) and not isinstance(cooldown_time, bool):
        return {**validated, "cooldown_time": cooldown_time}
    return validated


class _Step(BaseModel):
    model_config = ConfigDict(frozen=True)


class UsageWindow(_Step):
    deployment_id: str
    model: str
    minute: str

    def counter(self, kind: CounterKind) -> UsageCounter:
        return UsageCounter("global_router", self.deployment_id, self.model, self.minute, kind)


class CooldownsStep(_Step):
    op: Literal["cooldowns"]
    ids: tuple[str, ...]


class PutCooldownStep(_Step):
    op: Literal["put_cooldown"]
    id: str
    cooldown: JsonValue
    ttl: float


class IncrementAllowedFailsStep(_Step):
    op: Literal["increment_allowed_fails"]
    id: str
    suffix: str | None
    ttl: float


class AddUsageStep(_Step):
    op: Literal["add_usage"]
    window: UsageWindow
    tokens: int | float
    requests: int | float


class AddRequestStep(_Step):
    op: Literal["add_request"]
    window: UsageWindow


class UsageStep(_Step):
    op: Literal["usage"]
    window: UsageWindow


class HealthStatesStep(_Step):
    op: Literal["health_states"]


class OutcomesStep(_Step):
    op: Literal["outcomes"]
    id: str


class CountSuccessStep(_Step):
    op: Literal["count_success"]
    id: str


class CountFailureStep(_Step):
    op: Literal["count_failure"]
    id: str


class LimitCounter(_Step):
    """A counter router-core's ``enforce_model_rate_limits`` reads."""

    deployment_id: str
    model: str
    kind: Literal["tpm", "rpm", "tpd", "rpd", "itpm", "otpm"]
    window: str

    def counter(self) -> UsageCounter:
        """The usage store counter: itpm and otpm are the router's own ``global_router`` ones."""
        if self.kind in ("itpm", "otpm"):
            return UsageCounter("global_router", self.deployment_id, self.model, self.window, self.kind)
        return UsageCounter.for_deployment(self.deployment_id, self.model, self.kind, self.window)


class LimitIncrement(_Step):
    counter: LimitCounter
    amount: int
    ttl: float

    def increment(self) -> CounterIncrement:
        return CounterIncrement(counter=self.counter.counter(), amount=self.amount, ttl=self.ttl)


class LimitUsageStep(_Step):
    op: Literal["limit_usage"]
    counter: LimitCounter
    limit: float


class SharedLimitUsageStep(_Step):
    op: Literal["shared_limit_usage"]
    counter: LimitCounter


class AddLimitUsageStep(_Step):
    op: Literal["add_limit_usage"]
    counter: LimitCounter
    amount: int
    ttl: float


class AddLimitUsagesStep(_Step):
    op: Literal["add_limit_usages"]
    increments: tuple[LimitIncrement, ...]


LimitStep: TypeAlias = LimitUsageStep | SharedLimitUsageStep | AddLimitUsageStep | AddLimitUsagesStep
StoreStep: TypeAlias = (
    CooldownsStep
    | PutCooldownStep
    | IncrementAllowedFailsStep
    | AddUsageStep
    | AddRequestStep
    | UsageStep
    | HealthStatesStep
    | LimitUsageStep
    | SharedLimitUsageStep
    | AddLimitUsageStep
    | AddLimitUsagesStep
)
LocalStep: TypeAlias = OutcomesStep | CountSuccessStep | CountFailureStep
CacheStep: TypeAlias = Annotated[StoreStep | LocalStep, Field(discriminator="op")]
CACHE_STEP: Final[TypeAdapter[CacheStep]] = TypeAdapter(CacheStep)


def service_target_of(step: StoreStep | LocalStep) -> str:
    """The service target a cache step is attributed to, as the Python core's."""
    match step:
        case CooldownsStep() | PutCooldownStep() | IncrementAllowedFailsStep():
            return ROUTER_COOLDOWNS_TARGET
        case HealthStatesStep():
            return HEALTH_CHECKS_TARGET
        case (
            AddUsageStep()
            | AddRequestStep()
            | UsageStep()
            | OutcomesStep()
            | CountSuccessStep()
            | CountFailureStep()
            | LimitUsageStep()
            | SharedLimitUsageStep()
            | AddLimitUsageStep()
            | AddLimitUsagesStep()
        ):
            return ROUTER_USAGE_TARGET
        case _:
            assert_never(step)


class HealthStates(Protocol):
    async def async_get_states(self) -> DeploymentHealthStates | None: ...
    def get_states(self) -> DeploymentHealthStates | None: ...


def _aligned(model_ids: Sequence[str], active: Sequence[tuple[str, CooldownCacheValue]]) -> tuple[object, ...]:
    found: Final = dict(active)
    return tuple(found.get(model_id) for model_id in model_ids)


def _sync_counts(counts: tuple[float | None, ...]) -> tuple[float, ...] | None:
    """Every count, or ``None`` when one was not recorded, as the pipelined increment answers."""
    recorded: Final = tuple(count for count in counts if count is not None)
    return recorded if len(recorded) == len(counts) else None


def _usage_counters(window: UsageWindow) -> tuple[UsageCounter, UsageCounter]:
    return window.counter("tpm"), window.counter("rpm")


@dataclass(frozen=True, slots=True)
class RoutingStores:
    """Router-core's cache steps answered by the stores the Python core uses. The stores own every key."""

    cooldowns: CooldownCache
    usage: RouterUsage
    health: HealthStates

    async def answer(self, step: StoreStep) -> object:
        store: Final = self.cooldowns.cooldown_store
        match step:
            case CooldownsStep(ids=ids):
                return _aligned(ids, await routing_prefetch.read_cooldowns(store, ids, None))
            case PutCooldownStep(id=model_id, cooldown=cooldown, ttl=ttl):
                await store.async_put(model_id, _cooldown_value(cooldown), ttl)
                return None
            case IncrementAllowedFailsStep(id=model_id, suffix=suffix, ttl=ttl):
                return await store.async_increment_allowed_fails(model_id, suffix, ttl)
            case AddUsageStep(window=window, tokens=tokens, requests=requests):
                try:
                    await self.usage.increment_deployment(
                        window.deployment_id, window.model, window.minute, tokens, int(requests)
                    )
                except Exception as e:  # noqa: BLE001  # usage that cannot be written never fails the call, as on the Python router
                    verbose_router_logger.debug("_increment_deployment_usage: usage was not recorded. Got - %s", e)
                return None
            case AddRequestStep(window=window):
                await self.usage.increment(window.counter("rpm"), 1, _REQUEST_COUNTER_TTL_SECONDS)
                return None
            case UsageStep(window=window):
                return tuple(await self.usage.get_many(_usage_counters(window)))
            case HealthStatesStep():
                return health_states_of(await self.health.async_get_states())
            case LimitUsageStep() | SharedLimitUsageStep() | AddLimitUsageStep() | AddLimitUsagesStep():
                return await self._answer_limit(step)
            case _:
                assert_never(step)

    async def _answer_limit(self, step: LimitStep) -> object:
        """A step of router-core's ``enforce_model_rate_limits`` counters."""
        match step:
            case LimitUsageStep(counter=counter, limit=limit):
                return await self.usage.current(counter.counter(), limit)
            case SharedLimitUsageStep(counter=counter):
                return await self.usage.shared_or_local(counter.counter())
            case AddLimitUsageStep(counter=counter, amount=amount, ttl=ttl):
                return await self.usage.increment(counter.counter(), amount, int(ttl))
            case AddLimitUsagesStep(increments=increments):
                counts: Final = await self.usage.increment_pipeline(tuple(i.increment() for i in increments))
                return None if counts is None else tuple(counts)
            case _:
                assert_never(step)

    def answer_sync(self, step: StoreStep) -> object:
        store: Final = self.cooldowns.cooldown_store
        match step:
            case CooldownsStep(ids=ids):
                return _aligned(ids, store.active_sync(ids))
            case PutCooldownStep(id=model_id, cooldown=cooldown, ttl=ttl):
                store.put(model_id, _cooldown_value(cooldown), ttl)
                return None
            case IncrementAllowedFailsStep(id=model_id, suffix=suffix, ttl=ttl):
                return store.increment_allowed_fails(model_id, suffix, ttl)
            case AddUsageStep(window=window, tokens=tokens, requests=requests):
                self.usage.increment_deployment_sync(
                    window.deployment_id, window.model, window.minute, tokens, int(requests)
                )
                return None
            case AddRequestStep(window=window):
                self.usage.increment_sync(window.counter("rpm"), 1, _REQUEST_COUNTER_TTL_SECONDS)
                return None
            case UsageStep(window=window):
                return tuple(self.usage.get_many_sync(_usage_counters(window)))
            case HealthStatesStep():
                return health_states_of(self.health.get_states())
            case LimitUsageStep() | SharedLimitUsageStep() | AddLimitUsageStep() | AddLimitUsagesStep():
                return self._answer_limit_sync(step)
            case _:
                assert_never(step)

    def _answer_limit_sync(self, step: LimitStep) -> object:
        """``_answer_limit`` on a sync call."""
        match step:
            case LimitUsageStep(counter=counter, limit=limit):
                return self.usage.current_sync(counter.counter(), limit)
            case SharedLimitUsageStep(counter=counter):
                return self.usage.get_local(counter.counter())
            case AddLimitUsageStep(counter=counter, amount=amount, ttl=ttl):
                return self.usage.increment_sync(counter.counter(), amount, int(ttl))
            case AddLimitUsagesStep(increments=increments):
                return _sync_counts(
                    tuple(self.usage.increment_sync(i.counter.counter(), i.amount, int(i.ttl)) for i in increments)
                )
            case _:
                assert_never(step)
