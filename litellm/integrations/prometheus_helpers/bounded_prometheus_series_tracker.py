from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from threading import RLock
from typing import Final, Protocol

from litellm.litellm_core_utils.core_helpers import has_attributes


class _RemovableMetric(Protocol):
    """The one prometheus-client metric method this tracker calls."""

    def remove(self, *labelvalues: object) -> None: ...


@dataclass(frozen=True, slots=True)
class PrometheusSeriesLimits:
    max_series: int | None
    ttl_seconds: float | None
    cleanup_interval_seconds: float | None

    @property
    def enabled(self) -> bool:
        return self.max_series is not None or self.ttl_seconds is not None


class BoundedPrometheusSeriesTracker:
    """
    Tracks Prometheus child series and removes stale/excess labelsets.

    The tracker is label-agnostic: callers decide which series should be tracked
    and pass the full label tuple used by the Prometheus metric.
    """

    def __init__(self) -> None:
        self._series: dict[str, OrderedDict[tuple[str | None, ...], float]] = {}
        self._last_ttl_cleanup: dict[str, float] = {}
        self.lock = RLock()

    def track_series(
        self,
        metric: object,
        metric_name: str,
        label_values: tuple[str | None, ...],
        max_series: int | None,
        ttl_seconds: float | None,
        cleanup_interval_seconds: float | None,
    ) -> None:
        if max_series is None and ttl_seconds is None:
            return

        now: Final = time.monotonic()

        with self.lock:
            series: Final = self._series.setdefault(metric_name, OrderedDict())
            series[label_values] = now
            series.move_to_end(label_values)

            if ttl_seconds is not None and self._should_run_ttl_cleanup(
                metric_name=metric_name,
                now=now,
                cleanup_interval_seconds=cleanup_interval_seconds,
            ):
                self._remove_expired_series(metric, series, now, ttl_seconds)

            # max_series <= 0 is treated as "unlimited" so a misconfigured zero
            # value cannot silently drop every emission for this metric.
            if max_series is not None and max_series > 0:
                while len(series) > max_series:
                    tracked_label_values = next(iter(series))
                    if not self._remove_metric_child(metric, tracked_label_values):
                        break
                    del series[tracked_label_values]

    def admit_series(
        self,
        metric: _RemovableMetric,
        metric_name: str,
        label_values: tuple[str | None, ...],
        limits: PrometheusSeriesLimits,
    ) -> bool:
        now: Final = time.monotonic()

        with self.lock:
            series: Final = self._series.setdefault(metric_name, OrderedDict())
            if limits.ttl_seconds is not None and self._should_run_ttl_cleanup(
                metric_name=metric_name,
                now=now,
                cleanup_interval_seconds=limits.cleanup_interval_seconds,
            ):
                self._remove_expired_series(metric, series, now, limits.ttl_seconds)

            if label_values not in series and limits.max_series is not None and len(series) >= limits.max_series:
                return False
            series[label_values] = now
            series.move_to_end(label_values)
            return True

    def forget_series(self, metric_name: str, label_values: tuple[str | None, ...]) -> None:
        with self.lock:
            self._series.get(metric_name, OrderedDict()).pop(label_values, None)

    def forget_metrics(self, metric_names: frozenset[str], admitted_before: float) -> None:
        """Start these metrics' series counts over, for metrics whose series are emptied on every OTLP push. A
        series admitted since the push emptied them is kept, because its value is already in the next push."""
        with self.lock:
            for metric_name in metric_names:
                series = self._series.get(metric_name)
                if series is not None:
                    for label_values in [labels for labels, at in series.items() if at < admitted_before]:
                        del series[label_values]

    def forget_expired(
        self, expired: Mapping[str, tuple[tuple[str | None, ...], ...]], idle_for_seconds: float
    ) -> None:
        """Give back the slots of series an OTLP push expired. A series admitted again since it expired is kept,
        because a request can refresh it between the push expiring it and this call."""
        now: Final = time.monotonic()
        with self.lock:
            for metric_name, expired_series in expired.items():
                for label_values in expired_series:
                    if now - self._series.get(metric_name, OrderedDict()).get(label_values, now) > idle_for_seconds:
                        del self._series[metric_name][label_values]

    def remove_series(self, metric: _RemovableMetric, label_values: tuple[str | None, ...]) -> bool:
        """Drop one child series, True when it is gone (removed or never existed)."""
        return self._remove_metric_child(metric, label_values)

    def _should_run_ttl_cleanup(
        self,
        metric_name: str,
        now: float,
        cleanup_interval_seconds: float | None,
    ) -> bool:
        if cleanup_interval_seconds is None or cleanup_interval_seconds <= 0:
            self._last_ttl_cleanup[metric_name] = now
            return True

        last_cleanup: Final = self._last_ttl_cleanup.get(metric_name)
        if last_cleanup is None or now - last_cleanup >= cleanup_interval_seconds:
            self._last_ttl_cleanup[metric_name] = now
            return True
        return False

    def _remove_expired_series(
        self,
        metric: object,
        series: OrderedDict[tuple[str | None, ...], float],
        now: float,
        ttl_seconds: float,
    ) -> None:
        expired_label_values: Final = [
            tracked_label_values for tracked_label_values, last_seen in series.items() if now - last_seen > ttl_seconds
        ]
        for tracked_label_values in expired_label_values:
            self._remove_metric_series(metric, series, tracked_label_values)

    def _remove_metric_series(
        self,
        metric: object,
        series: OrderedDict[tuple[str | None, ...], float],
        label_values: tuple[str | None, ...],
    ) -> None:
        if self._remove_metric_child(metric, label_values):
            series.pop(label_values, None)

    @staticmethod
    def _remove_metric_child(metric: object, label_values: tuple[str | None, ...]) -> bool:
        """
        Remove the Prometheus child for ``label_values`` and report whether the
        tracker should commit the matching state change.

        Returns ``True`` when the child is no longer present in Prometheus
        (either it was just removed or it was already gone), and ``False`` when
        ``metric.remove()`` raised an unexpected error and the child likely
        still exists.
        """
        try:
            if not has_attributes(metric, _RemovableMetric, "remove"):
                return False
            metric.remove(*label_values)
            return True
        except KeyError:
            return True
        except (AttributeError, ValueError):
            return False
