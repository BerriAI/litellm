from __future__ import annotations

import math
import time
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterable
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
    reported: tuple[DeploymentStateSeries, ...]
    written: tuple[DeploymentStateSeries, ...]
    ends: tuple[float, ...]
    reported_at: float

    @property
    def ends_at(self) -> float:
        return min(self.ends, default=math.inf)


SeriesHistory: TypeAlias = Serving | CoolingDown
ExportedLine: TypeAlias = Callable[[DeploymentStateSeries], Hashable]


def monotonic_seconds() -> float:
    return time.monotonic()


def wall_seconds() -> float:
    return time.time()


def each_series_its_own_line(series: DeploymentStateSeries) -> Hashable:
    return series


def on_one_line(line: ExportedLine, series: DeploymentStateSeries, other: DeploymentStateSeries) -> bool:
    return series == other or line(series) == line(other)


def on_a_line_of(line: ExportedLine, series: DeploymentStateSeries, among: tuple[DeploymentStateSeries, ...]) -> bool:
    return any(on_one_line(line, series, known) for known in among)


def including(
    line: ExportedLine, written: tuple[DeploymentStateSeries, ...], series: DeploymentStateSeries
) -> tuple[DeploymentStateSeries, ...]:
    return (*(known for known in written if not on_one_line(line, known, series)), series)


def marked_by_cooldown(history: SeriesHistory) -> tuple[DeploymentStateSeries, ...]:
    match history:
        case Serving():
            return ()
        case CoolingDown(reported, written):
            return (*written, *reported)
        case _:
            assert_never(history)


def reported_series(history: SeriesHistory) -> tuple[DeploymentStateSeries, ...]:
    match history:
        case Serving():
            return ()
        case CoolingDown(reported):
            return reported
        case _:
            assert_never(history)


def latest(
    series: tuple[DeploymentStateSeries, ...], count: int
) -> tuple[tuple[DeploymentStateSeries, ...], tuple[DeploymentStateSeries, ...]]:
    """The series past the latest ``count``, then the latest ``count``."""
    cut: Final = max(len(series) - max(count, 0), 0)
    return series[:cut], series[cut:]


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


def written_by_request_sent_after_report(
    line: ExportedLine, history: SeriesHistory, series: DeploymentStateSeries, sent_at: float | None
) -> bool:
    match history:
        case Serving():
            return False
        case CoolingDown(reported=reported, reported_at=reported_at):
            return sent_at is not None and sent_at >= reported_at and not on_a_line_of(line, series, reported)
        case _:
            assert_never(history)


class DeploymentStateSeriesTracker:
    """
    A cooldown marks the series it is reported on, labeled from the config with the model group name, and each
    series written since the last success, as the request labels can differ from the config labels. Until the
    cooldown's known length has passed, a success leaves them at 2 and a failure reads 2. After it, a failure reads
    1 and the next success clears them. A request whose provider call started after the latest report writes its own
    request series as it would outside a cooldown, 0 on a success and 1 on a failure, and leaves the series the
    cooldown was reported on at 2. A cooldown reported again ends no later than the earlier ones that have not ended,
    as the router's in-memory cooldown keeps its first deadline, unless its length replaces the earlier ones, as the
    latest cooldown written to Redis does. A cooldown with no known length lasts until the next success. A series
    pushed out of a cooldown's marks reads 1, like a failure outside one. Serving deployments are capped, and a
    cooling deployment is kept until its next success. Series are told apart by ``exported_line``, the line the
    metric exports each one on, as a label filter can export several series on one line.
    """

    def __init__(
        self,
        write: Callable[[DeploymentState, object, object, object, object], None],
        lock: AbstractContextManager[object] | None = None,
        clock: Callable[[], float] | None = None,
        wall_clock: Callable[[], float] | None = None,
        exported_line: ExportedLine = each_series_its_own_line,
    ) -> None:
        self._write = write
        self._line: Final = exported_line
        self._clock: Final = monotonic_seconds if clock is None else clock
        self._wall_clock: Final = wall_seconds if wall_clock is None else wall_clock
        self._serving: OrderedDict[object, Serving] = OrderedDict()  # mutable-ok: O(1) LRU
        self._cooling: dict[object, CoolingDown] = {}  # mutable-ok: emptied by each deployment's next success
        self._lock: AbstractContextManager[object] = Lock() if lock is None else lock

    def healthy(self, series: DeploymentStateSeries, sent_at: float | None = None) -> None:
        with self._lock:
            history: Final = self._history(series.model_id)
            if known_cooldown_running(history, self._clock()):
                if written_by_request_sent_after_report(self._line, history, series, sent_at):
                    self._write_all(DeploymentState.HEALTHY, (series,))
                return
            self._write_all(DeploymentState.HEALTHY, including(self._line, marked_by_cooldown(history), series))
            self._remember(series.model_id, Serving(written=(series,)))

    def partial_outage(self, series: DeploymentStateSeries, sent_at: float | None = None) -> None:
        with self._lock:
            history: Final = self._history(series.model_id)
            reported: Final = reported_series(history)
            listed: Final = (
                history.written
                if on_a_line_of(self._line, series, reported)
                else including(self._line, history.written, series)
            )
            pushed_out, tracked = latest(listed, MAX_SERIES_PER_DEPLOYMENT - len(reported))
            match history:
                case Serving():
                    self._write_all(DeploymentState.PARTIAL_OUTAGE, (series,))
                    self._remember(series.model_id, Serving(written=tracked))
                case CoolingDown():
                    self._write_all(DeploymentState.PARTIAL_OUTAGE, pushed_out)
                    if self._clock() >= history.ends_at:
                        self._write_all(DeploymentState.PARTIAL_OUTAGE, (*tracked, *reported))
                    elif written_by_request_sent_after_report(self._line, history, series, sent_at):
                        self._write_all(DeploymentState.PARTIAL_OUTAGE, (series,))
                    else:
                        self._write_all(DeploymentState.COMPLETE_OUTAGE, (series,))
                    self._remember(series.model_id, replace(history, written=tracked))
                case _:
                    assert_never(history)

    def complete_outage(self, derived_from_config: DeploymentStateSeries) -> None:
        with self._lock:
            history: Final = self._history(derived_from_config.model_id)
            reported: Final = including(self._line, reported_series(history), derived_from_config)
            cooling: Final = CoolingDown(
                reported=reported,
                written=tuple(series for series in history.written if not on_a_line_of(self._line, series, reported)),
                ends=ends_still_running(history, self._clock()),
                reported_at=self._wall_clock(),
            )
            self._write_all(DeploymentState.COMPLETE_OUTAGE, marked_by_cooldown(cooling))
            self._remember(derived_from_config.model_id, cooling)

    def cooldown_lasts(self, model_id: object, seconds: float, *, replaces_earlier: bool = False) -> None:
        with self._lock:
            cooling: Final = self._cooling.get(model_id)
            if cooling is not None:
                end: Final = self._clock() + seconds
                self._cooling[model_id] = replace(cooling, ends=(end,) if replaces_earlier else (*cooling.ends, end))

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
