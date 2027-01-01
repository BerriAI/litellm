from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence
from contextvars import ContextVar
from typing import TYPE_CHECKING, Final, TypeVar

if TYPE_CHECKING:
    from opentelemetry.trace import Span

from litellm._logging import verbose_router_logger
from litellm.caching.redis_batch import Batch
from litellm.litellm_core_utils.sensitive_data_masker import SensitiveDataMasker
from litellm.redis.stores.router_cooldowns import CooldownCacheValue, RouterCooldowns

__all__: Final = ("CooldownCache", "CooldownCacheValue", "ProbeClaims", "current_probe_claims", "half_open_id")

_T = TypeVar("_T")

_PROBE_CLAIMS: Final[ContextVar[ProbeClaims | None]] = ContextVar("cooldown_probe_claims", default=None)


PROBE_HOLD: Final = "probe_hold"  # read by `CooldownValue::is_probe_hold` in router-core
KUBERNETES_POD_ID_PREFIX: Final = "kubernetes_pod:"


def half_open_id(model_id: str) -> str:
    return f"{model_id}:half_open"


def current_probe_claims() -> ProbeClaims | None:
    return _PROBE_CLAIMS.get()


_PROBE_DEADLINE_FLOOR: Final = 60.0
_PROBE_DEADLINE_CEILING: Final = 600.0


def _window(cooldown: CooldownCacheValue, opens: float, length: float) -> CooldownCacheValue:
    return CooldownCacheValue(
        exception_received=cooldown["exception_received"],
        status_code=cooldown["status_code"],
        timestamp=opens,
        cooldown_time=length,
    )


async def _quietly(write: Awaitable[_T], what: str, model_id: str) -> tuple[_T] | None:
    try:
        return (await write,)
    except Exception as e:  # noqa: BLE001  # a probe claim or release that fails routes as if no cooldown had ended
        verbose_router_logger.debug("half-open probe %s failed for %s: %s", what, model_id, e)
        return None


class ProbeClaims:
    def __init__(self, store: RouterCooldowns, clock: Callable[[], float]) -> None:
        self._store: Final = store
        self._clock: Final = clock
        self._held: Mapping[str, int] = {}

    @property
    def holds_any(self) -> bool:
        return bool(self._held)

    async def gate(
        self, model_ids: Sequence[str], found: Mapping[str, CooldownCacheValue]
    ) -> Mapping[str, CooldownCacheValue]:
        now: Final = self._clock()
        cooling: Final = {
            model_id: found[model_id]
            for model_id in model_ids
            if model_id in found and found[model_id]["timestamp"] + found[model_id]["cooldown_time"] > now
        }
        windows: Final = {
            model_id: found[half_open_id(model_id)] for model_id in model_ids if half_open_id(model_id) in found
        }
        half_open: Final = {model_id: window for model_id, window in windows.items() if model_id not in cooling}
        if not half_open or all(model_id in cooling or model_id in half_open for model_id in model_ids):
            return cooling
        refused: Final = {
            model_id: CooldownCacheValue(
                exception_received=window["exception_received"],
                status_code=PROBE_HOLD,
                timestamp=window["timestamp"],
                cooldown_time=window["cooldown_time"],
            )
            for model_id, window in half_open.items()
            if not await self._claim(model_id, window)
        }
        return {**cooling, **refused}

    async def _claim(self, model_id: str, window: CooldownCacheValue) -> bool:
        if model_id in self._held:
            return True
        deadline: Final = min(float(window["cooldown_time"]) / 2, _PROBE_DEADLINE_CEILING)
        claimed: Final = await _quietly(self._store.async_claim_probe(model_id, deadline), "claim", model_id)
        if claimed is None:
            return True
        token: Final = claimed[0]
        if token is None:
            return False
        self._held = {**self._held, model_id: token}
        return True

    def _drop(self, model_id: str) -> int:
        token: Final = self._held[model_id]
        self._held = {held: kept for held, kept in self._held.items() if held != model_id}
        return token

    async def served(self, model_id: str) -> None:
        if model_id not in self._held:
            return
        token: Final = self._drop(model_id)
        cleared: Final = CooldownCacheValue(
            exception_received="", status_code="", timestamp=self._clock(), cooldown_time=0
        )
        _ = await _quietly(self._store.async_put(half_open_id(model_id), cleared, 1.0), "restore", model_id)
        _ = await _quietly(self._store.async_release_probe(model_id, token), "release", model_id)

    async def release(self) -> None:
        released: Final = self._held
        self._held = {}
        _ = await asyncio.gather(
            *(
                _quietly(self._store.async_release_probe(model_id, token), "release", model_id)
                for model_id, token in released.items()
            )
        )


class CooldownCache:
    def __init__(
        self,
        store: RouterCooldowns,
        default_cooldown_time: float,
        *,
        clock: Callable[[], float] | None = None,
        probe_deadline: float = _PROBE_DEADLINE_FLOOR,
    ) -> None:
        self.cooldown_store: Final = store
        self._probe_deadline: Final = probe_deadline
        self._clock: Final = clock if clock is not None else lambda: time.time()
        self.default_cooldown_time: Final = default_cooldown_time
        self.exception_masker: Final = SensitiveDataMasker(
            visible_prefix=50, visible_suffix=0, mask_char="*", mask_short_values=False
        )

    def add_deployment_to_cooldown(
        self, model_id: str, original_exception: Exception, exception_status: int, cooldown_time: float | None
    ) -> None:
        ttl: Final = self.default_cooldown_time if cooldown_time is None else cooldown_time
        value: Final = CooldownCacheValue(
            exception_received=self.exception_masker.mask_value(str(original_exception)),
            status_code=str(exception_status),
            timestamp=self._clock(),
            cooldown_time=ttl,
        )
        self.cooldown_store.put(model_id, value, ttl)
        self.cooldown_store.put(half_open_id(model_id), *self._half_open(value, ttl))

    async def async_put(self, model_id: str, value: CooldownCacheValue, ttl: float) -> None:
        await self.cooldown_store.async_put(model_id, value, ttl)
        if not model_id.startswith(KUBERNETES_POD_ID_PREFIX):
            await self.cooldown_store.async_put(half_open_id(model_id), *self._half_open(value, ttl))

    def _half_open(self, cooldown: CooldownCacheValue, ttl: float) -> tuple[CooldownCacheValue, float]:
        length: Final = 2 * max(ttl, self._probe_deadline)
        return _window(cooldown, cooldown["timestamp"] + ttl, length), ttl + length

    @contextlib.asynccontextmanager
    async def probing(self) -> AsyncGenerator[ProbeClaims]:
        claims: Final = ProbeClaims(self.cooldown_store, self._clock)
        token: Final = _PROBE_CLAIMS.set(claims)
        try:
            yield claims
        finally:
            _PROBE_CLAIMS.reset(token)
            if claims.holds_any:
                await asyncio.shield(claims.release())

    async def async_get_active_cooldowns(
        self, model_ids: Sequence[str], parent_otel_span: Span | None
    ) -> list[tuple[str, CooldownCacheValue]]:
        return list(await self.cooldown_store.active(model_ids, batch=Batch.NONE))

    def get_min_cooldown(self, model_ids: Sequence[str], parent_otel_span: Span | None) -> float:
        return self.cooldown_store.minimum(model_ids, self.default_cooldown_time)

    def get_active_cooldowns(
        self, model_ids: Sequence[str], parent_otel_span: Span | None
    ) -> list[tuple[str, CooldownCacheValue]]:
        return list(self.cooldown_store.active_sync(model_ids))
