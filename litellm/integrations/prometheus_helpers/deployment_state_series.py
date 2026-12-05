from __future__ import annotations

import math
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from enum import IntEnum
from threading import Lock
from typing import Final, TypeAlias

from typing_extensions import assert_never

MAX_TRACKED_DEPLOYMENTS: Final = 10_000
MAX_SERIES_PER_DEPLOYMENT: Final = 8


class DeploymentState(IntEnum):
    HEALTHY = 0
    PARTIAL_OUTAGE = 1
    COMPLETE_OUTAGE = 2


@dataclass(frozen=True, slots=True)
class DeploymentStateSeries:
    litellm_model_name: object
    model_id: object
    api_base: object
    api_provider: object


@dataclass(frozen=True, slots=True)
class Serving:
    written: tuple[DeploymentStateSeries, ...] = ()


@dataclass(frozen=True, slots=True)
class CoolingDown:
    written: tuple[DeploymentStateSeries, ...]
    ends_at: float


SeriesHistory: TypeAlias = Serving | CoolingDown


def monotonic_seconds() -> float:
    return time.monotonic()


def including(
    written: tuple[DeploymentStateSeries, ...], series: DeploymentStateSeries
) -> tuple[DeploymentStateSeries, ...]:
    return (*(known for known in written if known != series), series)


def marked_by_cooldown(history: SeriesHistory) -> tuple[DeploymentStateSeries, ...]:
    match history:
        case Serving():
            return ()
        case CoolingDown(written):
            return written
        case _:
            assert_never(history)


def known_cooldown_running(history: SeriesHistory, now: float) -> bool:
    match history:
        case Serving():
            return False
        case CoolingDown(ends_at=ends_at):
            return now < ends_at < math.inf
        case _:
            assert_never(history)


class DeploymentStateSeriesTracker:
    """
    A cooldown marks the series it is reported on, labeled from the config with the model group name, and each
    series written since the last success, as the request labels can differ from the config labels. Until the
    cooldown's known length has passed, a success leaves them at 2 and a failure reads 2. After it, a failure reads
    1 and the next success clears them. A cooldown reported again while its known length runs keeps its end, as
    the router's in-memory cooldown keeps its first deadline. A cooldown with no known length lasts until the next
    success. A series pushed out of a cooldown's marks reads 1, like a failure outside one. Serving deployments are
    capped, and a cooling deployment is kept until its next success.
    """

    def __init__(
        self,
        write: Callable[[DeploymentState, object, object, object, object], None],
        lock: AbstractContextManager[object] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._write = write
        self._clock: Final = monotonic_seconds if clock is None else clock
        self._serving: OrderedDict[object, Serving] = OrderedDict()  # mutable-ok: O(1) LRU
        self._cooling: dict[object, CoolingDown] = {}  # mutable-ok: emptied by each deployment's next success
        self._lock: AbstractContextManager[object] = Lock() if lock is None else lock

    def healthy(self, series: DeploymentStateSeries) -> None:
        with self._lock:
            history: Final = self._history(series.model_id)
            if known_cooldown_running(history, self._clock()):
                return
            self._write_all(DeploymentState.HEALTHY, including(marked_by_cooldown(history), series))
            self._remember(series.model_id, Serving(written=(series,)))

    def partial_outage(self, series: DeploymentStateSeries) -> None:
        with self._lock:
            history: Final = self._history(series.model_id)
            listed: Final = including(history.written, series)
            tracked: Final = listed[-MAX_SERIES_PER_DEPLOYMENT:]
            match history:
                case Serving():
                    self._write_all(DeploymentState.PARTIAL_OUTAGE, (series,))
                    self._remember(series.model_id, Serving(written=tracked))
                case CoolingDown(ends_at=ends_at):
                    cooldown_running: Final = self._clock() < ends_at
                    self._write_all(DeploymentState.PARTIAL_OUTAGE, listed[:-MAX_SERIES_PER_DEPLOYMENT])
                    if cooldown_running:
                        self._write_all(DeploymentState.COMPLETE_OUTAGE, (series,))
                    else:
                        self._write_all(DeploymentState.PARTIAL_OUTAGE, tracked)
                    self._remember(series.model_id, CoolingDown(written=tracked, ends_at=ends_at))
                case _:
                    assert_never(history)

    def complete_outage(self, derived_from_config: DeploymentStateSeries) -> None:
        with self._lock:
            history: Final = self._history(derived_from_config.model_id)
            marked: Final = including(history.written, derived_from_config)
            ends_at: Final = (
                history.ends_at
                if isinstance(history, CoolingDown) and known_cooldown_running(history, self._clock())
                else math.inf
            )
            self._write_all(DeploymentState.COMPLETE_OUTAGE, marked)
            self._remember(derived_from_config.model_id, CoolingDown(written=marked, ends_at=ends_at))

    def cooldown_lasts(self, model_id: object, seconds: float) -> None:
        with self._lock:
            cooling: Final = self._cooling.get(model_id)
            if cooling is not None:
                ends_at: Final = min(cooling.ends_at, self._clock() + seconds)
                self._cooling[model_id] = CoolingDown(written=cooling.written, ends_at=ends_at)

    def _write_all(self, state: DeploymentState, series: Iterable[DeploymentStateSeries]) -> None:
        for item in series:
            self._write(state, item.litellm_model_name, item.model_id, item.api_base, item.api_provider)

    def _history(self, model_id: object) -> SeriesHistory:
        cooling: Final = self._cooling.get(model_id)
        return self._serving.get(model_id, Serving()) if cooling is None else cooling

    def _remember(self, model_id: object, history: SeriesHistory) -> None:
        match history:
            case Serving():
                self._cooling.pop(model_id, None)
                self._serving[model_id] = history
                self._serving.move_to_end(model_id)
                if len(self._serving) > MAX_TRACKED_DEPLOYMENTS:
                    self._serving.popitem(last=False)
            case CoolingDown():
                self._serving.pop(model_id, None)
                self._cooling[model_id] = history
            case _:
                assert_never(history)
