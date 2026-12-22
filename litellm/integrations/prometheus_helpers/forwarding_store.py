from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal, TypeAlias

from prometheus_client import Counter, Gauge, Histogram
from pydantic import TypeAdapter

from litellm.constants import PROMETHEUS_OVERFLOW_SERIES_LABEL_VALUE
from litellm.integrations.prometheus_helpers.bounded_prometheus_series_tracker import (
    BoundedPrometheusSeriesTracker,
    PrometheusSeriesLimits,
)
from litellm.integrations.prometheus_helpers.otlp_push_metrics import PushedMetricClasses
from litellm.integrations.prometheus_helpers.shared_prometheus_series_admissions import (
    SharedPrometheusSeriesAdmissions,
)

PrometheusKind: TypeAlias = Literal["counter", "gauge", "histogram"]
GaugeMode: TypeAlias = Literal[
    "all", "liveall", "min", "livemin", "max", "livemax", "sum", "livesum", "mostrecent", "livemostrecent"
]
ForwardedAction: TypeAlias = Literal["inc", "dec", "set", "observe", "remove", "clear"]
ForwardedOp: TypeAlias = tuple[str, list[str] | None, ForwardedAction, float]
ForwardedMetric: TypeAlias = Counter | Gauge | Histogram

_GAUGE_MODE: Final[TypeAdapter[GaugeMode]] = TypeAdapter(GaugeMode)


SCRAPED_CLASSES: Final = PushedMetricClasses(counter=Counter, gauge=Gauge, histogram=Histogram)


@dataclass(frozen=True, slots=True)
class _Forwarded:
    metric: ForwardedMetric
    limits: PrometheusSeriesLimits | None
    shares_overflow: bool


def _apply(target: ForwardedMetric, action: ForwardedAction, amount: float) -> None:
    match target, action:
        case Counter(), "inc":
            target.inc(amount)
        case Gauge(), "inc":
            target.inc(amount)
        case Gauge(), "dec":
            target.dec(amount)
        case Gauge(), "set":
            target.set(amount)
        case Histogram(), "observe":
            target.observe(amount)
        case _:
            raise AttributeError(f"'{type(target).__name__}' object has no attribute '{action}'")


def _drop(metric: ForwardedMetric, values: tuple[str, ...]) -> None:
    try:
        metric.remove(*values)
    except KeyError:
        pass


class ForwardingStore:
    """Records the crate's ops on prometheus_client metrics: multi-process ones, whose files a scrape merges, or
    ones an OTLP push reads. A family with limits gives a series of its own to the label sets ``tracker`` admits.
    A counter or histogram records every later label set on one series whose labels are all ``other``, and a gauge
    skips it."""

    __slots__ = ("_classes", "_gauge_limits", "_metrics", "_tracker", "_windowed_limits", "pushes")

    def __init__(
        self,
        tracker: BoundedPrometheusSeriesTracker | SharedPrometheusSeriesAdmissions,
        gauge_limits: PrometheusSeriesLimits,
        windowed_limits: PrometheusSeriesLimits,
        classes: PushedMetricClasses = SCRAPED_CLASSES,
    ) -> None:
        self._tracker: Final = tracker
        self._gauge_limits: Final = gauge_limits
        self._windowed_limits: Final = windowed_limits
        self._classes: Final = classes
        self.pushes: Final = classes is not SCRAPED_CLASSES
        self._metrics: Final[dict[str, _Forwarded]] = {}  # mutable-ok: one entry per metric, added at registration

    def add(
        self,
        kind: PrometheusKind,
        name: str,
        documentation: str,
        labelnames: Sequence[str],
        buckets: Sequence[float],
        multiprocess_mode: str,
        is_limited: bool,
        shares_overflow: bool,
    ) -> None:
        limits: Final = self._gauge_limits if kind == "gauge" else self._windowed_limits
        self._metrics[name] = _Forwarded(
            self._metric(kind, name, documentation, labelnames, buckets, multiprocess_mode),
            limits if is_limited else None,
            shares_overflow,
        )

    def _metric(
        self,
        kind: PrometheusKind,
        name: str,
        documentation: str,
        labelnames: Sequence[str],
        buckets: Sequence[float],
        multiprocess_mode: str,
    ) -> ForwardedMetric:
        match kind:
            case "counter":
                return self._classes.counter(name, documentation, labelnames=labelnames)
            case "gauge":
                return self._classes.gauge(
                    name,
                    documentation,
                    labelnames=labelnames,
                    multiprocess_mode=_GAUGE_MODE.validate_python(multiprocess_mode),
                )
            case "histogram":
                return self._classes.histogram(name, documentation, labelnames=labelnames, buckets=buckets)

    def __call__(self, ops: Sequence[ForwardedOp]) -> None:
        for name, values, action, amount in ops:
            forwarded = self._metrics[name]
            if action == "remove":
                self._remove(name, forwarded, tuple(values or ()))
            elif action == "clear":
                forwarded.metric.clear()
            else:
                target = forwarded.metric if values is None else self._child(name, forwarded, tuple(values))
                if target is not None:
                    _apply(target, action, amount)

    def _child(self, name: str, forwarded: _Forwarded, values: tuple[str, ...]) -> ForwardedMetric | None:
        if forwarded.limits is None or not forwarded.limits.enabled:
            return forwarded.metric.labels(*values)
        with self._tracker.lock:
            if self._admits(name, forwarded.metric, values, forwarded.limits):
                return forwarded.metric.labels(*values)
        if forwarded.shares_overflow:
            return forwarded.metric.labels(*(PROMETHEUS_OVERFLOW_SERIES_LABEL_VALUE,) * len(values))
        return None

    def _admits(
        self, name: str, metric: ForwardedMetric, values: tuple[str, ...], limits: PrometheusSeriesLimits
    ) -> bool:
        match self._tracker:
            case SharedPrometheusSeriesAdmissions():
                return limits.max_series is None or self._tracker.admit_series(name, values, limits.max_series)
            case BoundedPrometheusSeriesTracker():
                return self._tracker.admit_series(metric, name, values, limits)

    def _remove(self, name: str, forwarded: _Forwarded, values: tuple[str, ...]) -> None:
        match self._tracker:
            case SharedPrometheusSeriesAdmissions() if forwarded.limits is not None:
                pass  # the prometheus client cannot remove a series other workers may still write
            case SharedPrometheusSeriesAdmissions():
                _drop(forwarded.metric, values)
            case BoundedPrometheusSeriesTracker():
                with self._tracker.lock:
                    self._tracker.forget_series(name, values)
                    _drop(forwarded.metric, values)
