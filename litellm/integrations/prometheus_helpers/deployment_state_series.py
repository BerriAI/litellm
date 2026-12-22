from __future__ import annotations

import math
import time
from collections.abc import Callable, Hashable
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from enum import IntEnum
from threading import Lock
from typing import Final, TypeAlias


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


ExportedLine: TypeAlias = Callable[[DeploymentStateSeries], Hashable]


@dataclass(frozen=True, slots=True)
class GroupLineHeld:
    """A deployment's cooldown, holding the line of the series it was reported on at 2."""

    series: DeploymentStateSeries
    line: Hashable
    ends: tuple[float, ...]

    def running(self, now: float) -> bool:
        """Whether the cooldown has a known end that ``now`` has not reached."""
        return now < min(self.ends, default=-math.inf)


def monotonic_seconds() -> float:
    return time.monotonic()


def each_series_its_own_line(series: DeploymentStateSeries) -> Hashable:
    return series


class DeploymentStateSeriesTracker:
    """
    A cooldown writes 2 on the series it is reported on, the deployment's model group line, and holds it there until
    a success of that deployment after the cooldown's known end, which writes 0 on it. Failures never lower it. A
    cooldown reported again ends no later than the earlier ones still running, as the router's in-memory cooldown
    keeps its first deadline, unless its length replaces the earlier ones, as the latest cooldown written to Redis
    does. A cooldown with no known length lasts until the next success. Requests write their own series, 0 on a
    success and 1 on a failure, unless it is on a line a cooldown holds at 2. Series are told apart by
    ``exported_line``, the line the metric exports each one on: under a label filter several deployments can hold one
    line, which a success then clears only once none of them is inside its known cooldown.
    """

    def __init__(
        self,
        write: Callable[[DeploymentState, object, object, object, object], None],
        lock: AbstractContextManager[object] | None = None,
        clock: Callable[[], float] | None = None,
        exported_line: ExportedLine = each_series_its_own_line,
    ) -> None:
        self._write = write
        self._clock: Final = monotonic_seconds if clock is None else clock
        self._line: Final = exported_line
        self._held: dict[object, GroupLineHeld] = {}  # mutable-ok: emptied by each deployment's success after its end
        self._holders: dict[Hashable, frozenset[object]] = {}  # mutable-ok: the deployments holding each line
        self._lock: AbstractContextManager[object] = Lock() if lock is None else lock

    def healthy(self, series: DeploymentStateSeries) -> None:
        with self._lock:
            held: Final = self._held.get(series.model_id)
            if held is not None and not held.running(self._clock()):
                self._release(series.model_id, held)
            self._write_request(DeploymentState.HEALTHY, series)

    def partial_outage(self, series: DeploymentStateSeries) -> None:
        with self._lock:
            self._write_request(DeploymentState.PARTIAL_OUTAGE, series)

    def complete_outage(self, derived_from_config: DeploymentStateSeries) -> None:
        with self._lock:
            model_id: Final = derived_from_config.model_id
            earlier: Final = self._held.get(model_id)
            now: Final = self._clock()
            if earlier is not None:
                self._stop_holding(model_id, earlier.line)
            held: Final = GroupLineHeld(
                series=derived_from_config,
                line=self._line(derived_from_config),
                ends=() if earlier is None else tuple(end for end in earlier.ends if end > now),
            )
            self._held[model_id] = held
            self._holders[held.line] = self._holders.get(held.line, frozenset()) | {model_id}
            self._write_series(DeploymentState.COMPLETE_OUTAGE, derived_from_config)

    def cooldown_lasts(self, model_id: object, seconds: float, *, replaces_earlier: bool = False) -> None:
        with self._lock:
            held: Final = self._held.get(model_id)
            if held is not None:
                end: Final = self._clock() + seconds
                self._held[model_id] = replace(held, ends=(end,) if replaces_earlier else (*held.ends, end))

    def _release(self, model_id: object, held: GroupLineHeld) -> None:
        now: Final = self._clock()
        others: Final = self._holders[held.line] - {model_id}
        if any(self._held[other].running(now) for other in others):
            del self._held[model_id]
            self._holders[held.line] = others
            return
        for holder in (model_id, *others):
            del self._held[holder]
        del self._holders[held.line]
        self._write_series(DeploymentState.HEALTHY, held.series)

    def _stop_holding(self, model_id: object, line: Hashable) -> None:
        others: Final = self._holders[line] - {model_id}
        if others:
            self._holders[line] = others
        else:
            del self._holders[line]

    def _write_request(self, state: DeploymentState, series: DeploymentStateSeries) -> None:
        if not self._holders or self._line(series) not in self._holders:
            self._write_series(state, series)

    def _write_series(self, state: DeploymentState, series: DeploymentStateSeries) -> None:
        self._write(state, series.litellm_model_name, series.model_id, series.api_base, series.api_provider)
