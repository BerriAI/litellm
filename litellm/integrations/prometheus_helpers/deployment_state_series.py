from __future__ import annotations

import math
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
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
    ends: tuple[float, ...]
    reported_at: float

    @property
    def ends_at(self) -> float:
        return min(self.ends, default=math.inf)


SeriesHistory: TypeAlias = Serving | CoolingDown


def monotonic_seconds() -> float:
    return time.monotonic()


def wall_seconds() -> float:
    return time.time()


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


def ends_still_running(history: SeriesHistory, now: float) -> tuple[float, ...]:
    match history:
        case Serving():
            return ()
        case CoolingDown(ends=ends):
            return tuple(end for end in ends if end > now)
        case _:
            assert_never(history)


def sent_after_report(history: SeriesHistory, sent_at: float | None) -> bool:
    match history:
        case Serving():
            return False
        case CoolingDown(reported_at=reported_at):
            return sent_at is not None and sent_at >= reported_at
        case _:
            assert_never(history)


class DeploymentStateSeriesTracker:
    """
    A cooldown marks the series it is reported on, labeled from the config with the model group name, and each
    series written since the last success, as the request labels can differ from the config labels. Until the
    cooldown's known length has passed, a success leaves them at 2 and a failure reads 2. After it, a failure reads
    1 and the next success clears them. A request sent after the latest report through the router's cooldown filter
    shows that the router's cooldown is over: its success clears them and its failure reads 1 and ends the cooldown. A
    cooldown reported again ends no later than the earlier ones that have not ended, as the router's in-memory
    cooldown keeps its first deadline. A cooldown with no known length lasts until the next success. A series pushed
    out of a cooldown's marks reads 1, like a failure outside one. Serving deployments are capped, and a cooling
    deployment is kept until its next success.
    """

    def __init__(
        self,
        write: Callable[[DeploymentState, object, object, object, object], None],
        lock: AbstractContextManager[object] | None = None,
        clock: Callable[[], float] | None = None,
        wall_clock: Callable[[], float] | None = None,
    ) -> None:
        self._write = write
        self._clock: Final = monotonic_seconds if clock is None else clock
        self._wall_clock: Final = wall_seconds if wall_clock is None else wall_clock
        self._serving: OrderedDict[object, Serving] = OrderedDict()  # mutable-ok: O(1) LRU
        self._cooling: dict[object, CoolingDown] = {}  # mutable-ok: emptied by each deployment's next success
        self._lock: AbstractContextManager[object] = Lock() if lock is None else lock

    def healthy(self, series: DeploymentStateSeries, sent_at: float | None = None) -> None:
        with self._lock:
            history: Final = self._history(series.model_id)
            if known_cooldown_running(history, self._clock()) and not sent_after_report(history, sent_at):
                return
            self._write_all(DeploymentState.HEALTHY, including(marked_by_cooldown(history), series))
            self._remember(series.model_id, Serving(written=(series,)))

    def partial_outage(self, series: DeploymentStateSeries, sent_at: float | None = None) -> None:
        with self._lock:
            history: Final = self._history(series.model_id)
            listed: Final = including(history.written, series)
            tracked: Final = listed[-MAX_SERIES_PER_DEPLOYMENT:]
            match history:
                case Serving():
                    self._write_all(DeploymentState.PARTIAL_OUTAGE, (series,))
                    self._remember(series.model_id, Serving(written=tracked))
                case CoolingDown():
                    now: Final = self._clock()
                    let_through: Final = sent_after_report(history, sent_at)
                    self._write_all(DeploymentState.PARTIAL_OUTAGE, listed[:-MAX_SERIES_PER_DEPLOYMENT])
                    if now < history.ends_at and not let_through:
                        self._write_all(DeploymentState.COMPLETE_OUTAGE, (series,))
                    else:
                        self._write_all(DeploymentState.PARTIAL_OUTAGE, tracked)
                    ends: Final = (now,) if let_through else history.ends
                    self._remember(series.model_id, replace(history, written=tracked, ends=ends))
                case _:
                    assert_never(history)

    def complete_outage(self, derived_from_config: DeploymentStateSeries) -> None:
        with self._lock:
            history: Final = self._history(derived_from_config.model_id)
            marked: Final = including(history.written, derived_from_config)
            cooling: Final = CoolingDown(
                written=marked, ends=ends_still_running(history, self._clock()), reported_at=self._wall_clock()
            )
            self._write_all(DeploymentState.COMPLETE_OUTAGE, marked)
            self._remember(derived_from_config.model_id, cooling)

    def cooldown_lasts(self, model_id: object, seconds: float) -> None:
        with self._lock:
            cooling: Final = self._cooling.get(model_id)
            if cooling is not None:
                self._cooling[model_id] = replace(cooling, ends=(*cooling.ends, self._clock() + seconds))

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
