from __future__ import annotations

import itertools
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
class CoolingDeployment:
    """A deployment's cooldown, and the lines it holds at 2: one per series its cooldowns were reported on."""

    lines: frozenset[Hashable]
    ends_at: float | None
    reported_at: float
    report: int
    served_while_cooling: bool = False
    recovered: bool = False

    def running(self, now: float) -> bool:
        """Whether the cooldown has a known end that ``now`` has not reached."""
        return self.ends_at is not None and now < self.ends_at

    def awaits_its_end(self, now: float) -> bool:
        """Whether the cooldown keeps its lines at 2 until its known end: it is running and the router sends the
        deployment no request before then."""
        return self.running(now) and not self.served_while_cooling

    def holds_until_its_end(self, now: float) -> bool:
        """Whether the cooldown still keeps its lines at 2: it is running and the deployment has not recovered inside
        it. A length given later for the same report leaves a recovery standing."""
        return self.running(now) and not self.recovered

    def sent_after_report(self, sent_at: float | None) -> bool:
        """Whether a request whose provider call started at ``sent_at`` was sent after the latest cooldown report."""
        return sent_at is not None and sent_at >= self.reported_at


@dataclass(frozen=True, slots=True)
class HeldLine:
    """A line held at 2, the series last reported on it, and the deployments holding it."""

    series: DeploymentStateSeries
    holders: frozenset[object]


def monotonic_seconds() -> float:
    return time.monotonic()


def wall_seconds() -> float:
    return time.time()


def each_series_its_own_line(series: DeploymentStateSeries) -> Hashable:
    return series


class DeploymentStateSeriesTracker:
    """
    A cooldown writes 2 on the series it is reported on, the deployment's model group line, and the deployment holds
    that line there until it recovers: its first success after the cooldown's known end whose provider call started
    after the latest report of every deployment holding the line, which writes 0 on it. A success with no provider call,
    as a cache hit, or sent before a report does not recover it. A cooldown with no known length ends at once. A
    deployment cooled down again under another line, as after its model group or api_base changed, holds both. A
    cooldown reported again ends at its own length, as the router's cooldown store, in memory and in Redis, keeps the
    latest cooldown written. A length counts only while no later cooldown of the deployment has been reported, as the
    store can answer for the earlier cooldown after the later one was written. Requests write their own series, 0 on a
    success and 1 on a failure. A request whose series is a held line writes nothing on it while a holder is inside its
    known cooldown, and after that writes as with no cooldown, a success clearing the line whenever it was sent. A cooldown reported as ``served_while_cooling``, as
    under health-check routing with an allowed fails policy, where the router still sends requests to a group whose
    deployments all cool down, recovers on its first success sent after the report, without waiting for its end, and
    its line clears once no other holder is inside its known cooldown. Series
    are told apart by ``exported_line``, the line the metric exports each one on: under a label filter several
    deployments can hold one line, and a recovered deployment keeps holding it while another holder is inside its known
    cooldown.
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
        self._clock: Final = monotonic_seconds if clock is None else clock
        self._wall_clock: Final = wall_seconds if wall_clock is None else wall_clock
        self._line: Final = exported_line
        self._cooling: dict[object, CoolingDeployment] = {}  # mutable-ok: emptied as each held line is cleared
        self._held: dict[Hashable, HeldLine] = {}  # mutable-ok: emptied as each held line is cleared
        self._reports: Final = itertools.count(1)
        self._lock: AbstractContextManager[object] = Lock() if lock is None else lock

    def healthy(self, series: DeploymentStateSeries, sent_at: float | None = None) -> None:
        with self._lock:
            cooling: Final = self._cooling.get(series.model_id)
            if cooling is not None and self._recovered(cooling, sent_at):
                self._recover(series.model_id, cooling, sent_at)
            self._write_request(DeploymentState.HEALTHY, series)

    def partial_outage(self, series: DeploymentStateSeries) -> None:
        with self._lock:
            self._write_request(DeploymentState.PARTIAL_OUTAGE, series)

    def complete_outage(self, derived_from_config: DeploymentStateSeries, served_while_cooling: bool = False) -> int:
        """Reports a cooldown on the series and returns the report, which ``cooldown_lasts`` takes.
        ``served_while_cooling`` says the router can still send the deployment requests before the cooldown ends."""
        with self._lock:
            model_id: Final = derived_from_config.model_id
            line: Final = self._line(derived_from_config)
            earlier: Final = self._cooling.get(model_id)
            now: Final = self._clock()
            self._cooling[model_id] = CoolingDeployment(
                lines=(frozenset[Hashable]() if earlier is None else earlier.lines) | {line},
                ends_at=earlier.ends_at if earlier is not None and earlier.running(now) else None,
                reported_at=self._wall_clock(),
                report=next(self._reports),
                served_while_cooling=served_while_cooling,
            )
            held: Final = self._held.get(line)
            self._held[line] = HeldLine(
                series=derived_from_config, holders=(frozenset[object]() if held is None else held.holders) | {model_id}
            )
            self._write_series(DeploymentState.COMPLETE_OUTAGE, derived_from_config)
            return self._cooling[model_id].report

    def cooldown_lasts(self, model_id: object, seconds: float, report: int | None = None) -> None:
        """Ends the deployment's cooldown ``seconds`` from now, unless ``report`` names a cooldown reported before the
        deployment's latest."""
        with self._lock:
            cooling: Final = self._cooling.get(model_id)
            if cooling is not None and report in (None, cooling.report):
                self._cooling[model_id] = replace(cooling, ends_at=self._clock() + seconds)

    def _recovered(self, cooling: CoolingDeployment, sent_at: float | None) -> bool:
        return not cooling.awaits_its_end(self._clock()) and cooling.sent_after_report(sent_at)

    def _recover(self, model_id: object, cooling: CoolingDeployment, sent_at: float | None) -> None:
        for line in cooling.lines:
            if self._clears(line, model_id, sent_at):
                self._clear(line)
        still_cooling: Final = self._cooling.get(model_id)
        if still_cooling is not None:
            self._cooling[model_id] = replace(still_cooling, recovered=True)

    def _clears(self, line: Hashable, recovered: object, sent_at: float | None) -> bool:
        """Whether the ``recovered`` deployment's success sent at ``sent_at`` clears the line: no other holder is inside
        its known cooldown and the request was sent after every holder's latest report."""
        holders: Final = self._held[line].holders
        return not any(
            self._cooling[holder].holds_until_its_end(self._clock()) for holder in holders if holder != recovered
        ) and all(self._cooling[holder].sent_after_report(sent_at) for holder in holders)

    def _clear(self, line: Hashable) -> None:
        held: Final = self._held.pop(line)
        for holder in held.holders:
            self._stop_holding(holder, line)
        self._write_series(DeploymentState.HEALTHY, held.series)

    def _stop_holding(self, model_id: object, line: Hashable) -> None:
        still_held: Final = self._cooling[model_id].lines - {line}
        if still_held:
            self._cooling[model_id] = replace(self._cooling[model_id], lines=still_held)
        else:
            del self._cooling[model_id]

    def _write_request(self, state: DeploymentState, series: DeploymentStateSeries) -> None:
        line: Final = self._line(series) if self._held else None
        held: Final = None if line is None else self._held.get(line)
        if held is None:
            self._write_series(state, series)
            return
        if any(self._cooling[holder].holds_until_its_end(self._clock()) for holder in held.holders):
            return
        if state == DeploymentState.HEALTHY:
            self._clear(line)
        self._write_series(state, series)

    def _write_series(self, state: DeploymentState, series: DeploymentStateSeries) -> None:
        self._write(state, series.litellm_model_name, series.model_id, series.api_base, series.api_provider)
