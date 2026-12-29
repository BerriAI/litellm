"""Push the Prometheus metrics the proxy creates outside its operational metrics callback.

The in-flight request gauge, the ``prometheus_system`` service metrics, admission control, spend log cleanup and
the other subsystems write plain prometheus-client collectors into the default registry. ``RegistryMetricsReader``
reads this worker's values of those collectors on every push and turns the cumulative counters and histograms
into the change since the previous push, so they leave the worker in the same shape as the callback's metrics.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from itertools import chain, groupby
from typing import TYPE_CHECKING, Final, TypeAlias, TypeVar

from litellm.integrations.prometheus_helpers.otlp_push_metrics import HistogramPoint, PushedMetric, RegistryMetrics

if TYPE_CHECKING:
    from prometheus_client import CollectorRegistry
    from prometheus_client.metrics_core import Metric
    from prometheus_client.registry import Collector
    from prometheus_client.samples import Sample

_LabelValues: TypeAlias = tuple[str, ...]
_HistogramTotals: TypeAlias = tuple[tuple[int, ...], float]
_Point = TypeVar("_Point", float, HistogramPoint)
_Totals = TypeVar("_Totals")
_PUSHED_KINDS: Final = frozenset({"counter", "gauge", "histogram"})

PUSHED_REGISTRY_METRIC_PREFIX: Final = "litellm_"


def _labelnames(family: Metric) -> tuple[str, ...]:
    names: Final = set(chain.from_iterable(sample.labels for sample in family.samples))
    return tuple(sorted(names - {"le"}))


def _label_values(sample: Sample, labelnames: tuple[str, ...]) -> _LabelValues:
    return tuple(sample.labels.get(name, "") for name in labelnames)


def _cumulative_values(family: Metric, labelnames: tuple[str, ...], suffix: str) -> Mapping[_LabelValues, float]:
    return {
        _label_values(sample, labelnames): sample.value
        for sample in family.samples
        if sample.name == family.name + suffix
    }


def _upper_bounds(family: Metric) -> tuple[float, ...]:
    bounds: Final = {float(sample.labels["le"]) for sample in family.samples if "le" in sample.labels}
    return tuple(sorted(bounds - {float("inf")}))


def _bucket_counts(cumulative: Mapping[float, float], upper_bounds: tuple[float, ...]) -> tuple[int, ...]:
    """Per-bucket counts from the running totals Prometheus keeps for every ``le``."""
    totals: Final = (*(cumulative.get(bound, 0.0) for bound in upper_bounds), cumulative.get(float("inf"), 0.0))
    return tuple(int(total - below) for total, below in zip(totals, (0.0, *totals)))


def _series_labels(bucket: tuple[_LabelValues, float, float]) -> _LabelValues:
    return bucket[0]


def _histogram_totals(
    family: Metric, labelnames: tuple[str, ...], upper_bounds: tuple[float, ...]
) -> Mapping[_LabelValues, _HistogramTotals]:
    sums: Final = _cumulative_values(family, labelnames, "_sum")
    buckets: Final = sorted(
        (_label_values(sample, labelnames), float(sample.labels["le"]), sample.value)
        for sample in family.samples
        if "le" in sample.labels
    )
    return {
        labels: (
            _bucket_counts({bound: value for _, bound, value in series}, upper_bounds),
            sums.get(labels, 0.0),
        )
        for labels, series in groupby(buckets, key=_series_labels)
    }


def _histogram_change(now: _HistogramTotals, before: _HistogramTotals | None) -> HistogramPoint:
    """The observations since ``before``. A series whose counts went down was removed and recreated, so
    everything it holds now is new."""
    continues: Final = (
        before is not None
        and len(before[0]) == len(now[0])
        and all(current >= earlier for current, earlier in zip(now[0], before[0]))
    )
    counts: Final = (
        tuple(current - earlier for current, earlier in zip(now[0], before[0]))
        if before is not None and continues
        else now[0]
    )
    return HistogramPoint(
        bucket_counts=counts,
        total=now[1] - before[1] if before is not None and continues else now[1],
        count=sum(counts),
        minimum=None,
        maximum=None,
    )


def _described(family: Metric) -> PushedMetric:
    return PushedMetric(
        name=family.name,
        kind=family.type,  # pyright: ignore[reportArgumentType]  # callers pass only counter, gauge and histogram
        documentation=family.documentation,
        labelnames=_labelnames(family),
        upper_bounds=_upper_bounds(family) if family.type == "histogram" else (),
    )


def _increase(value: float, earlier: float) -> float:
    """What a counter gained. A counter below its earlier value was removed and recreated, so its whole value
    is new."""
    return value - earlier if value >= earlier else value


def _increases(now: Mapping[_LabelValues, float], before: Mapping[_LabelValues, float]) -> Mapping[_LabelValues, float]:
    return {
        labels: _increase(value, before.get(labels, 0.0))
        for labels, value in now.items()
        if value != before.get(labels, 0.0)
    }


def _histogram_changes(
    now: Mapping[_LabelValues, _HistogramTotals], before: Mapping[_LabelValues, _HistogramTotals]
) -> Mapping[_LabelValues, HistogramPoint]:
    return {
        labels: _histogram_change(totals, before.get(labels))
        for labels, totals in now.items()
        if totals != before.get(labels)
    }


def _continued(
    before: Mapping[_LabelValues, _Totals],
    created: Mapping[_LabelValues, float],
    created_before: Mapping[_LabelValues, float],
) -> Mapping[_LabelValues, _Totals]:
    """The earlier totals of the series that are still the same series. A series whose creation time moved was
    removed and recreated, so it has no earlier totals even when it has climbed back past them."""
    return {labels: totals for labels, totals in before.items() if created.get(labels) == created_before.get(labels)}


def _values_outlive_removal() -> bool:
    """Whether a removed series keeps its value, as it does in the sample file of multiprocess mode."""
    from prometheus_client import values

    return values.ValueClass is not values.MutexValue


def _without_empty(metrics: Mapping[str, Mapping[_LabelValues, _Point]]) -> Mapping[str, Mapping[_LabelValues, _Point]]:
    return {name: series for name, series in metrics.items() if series}


@dataclass(slots=True)
class RegistryMetricsReader:
    """Reads this worker's values of the ``litellm_`` collectors in ``registry``, except the metrics
    ``not_read`` names: the ones the callback pushes itself and the ones excluded by configuration."""

    registry: CollectorRegistry
    not_read: Callable[[], Collection[str]]
    _counters: Mapping[str, Mapping[_LabelValues, float]] = field(
        default_factory=dict[str, Mapping[_LabelValues, float]]
    )
    _histograms: Mapping[str, Mapping[_LabelValues, _HistogramTotals]] = field(
        default_factory=dict[str, Mapping[_LabelValues, _HistogramTotals]]
    )

    _created: Mapping[str, Mapping[_LabelValues, float]] = field(
        default_factory=dict[str, Mapping[_LabelValues, float]]
    )

    def _families(self) -> tuple[Metric, ...]:
        """The metric families to push. The collectors not to read are skipped before they are collected,
        because in ``both`` mode they hold every high-cardinality series."""
        skipped: Final = {name.removesuffix("_total") for name in self.not_read()}
        names_to_collectors: Final[Mapping[str, Collector]] = self.registry._names_to_collectors  # pyright: ignore[reportPrivateUsage]  # Registry lookup has no public API
        skipped_collectors: Final = {
            id(collector) for name, collector in tuple(names_to_collectors.items()) if name in skipped
        }
        collectors: Final = {
            id(collector): collector
            for name, collector in tuple(names_to_collectors.items())
            if name.startswith(PUSHED_REGISTRY_METRIC_PREFIX) and id(collector) not in skipped_collectors
        }
        families: Final = chain.from_iterable(collector.collect() for collector in collectors.values())
        return tuple(family for family in families if family.type in _PUSHED_KINDS and family.name not in skipped)

    def _restartable(self) -> Collection[str]:
        """The metrics whose series start again from zero under a new creation time when removed and recreated.
        A collector of another kind may report any creation time, and in multiprocess mode a recreated series
        keeps its value, so neither is read as starting again."""
        from prometheus_client.metrics import MetricWrapperBase

        if _values_outlive_removal():
            return ()
        names_to_collectors: Final[Mapping[str, Collector]] = self.registry._names_to_collectors  # pyright: ignore[reportPrivateUsage]  # Registry lookup has no public API
        return {
            name for name, collector in tuple(names_to_collectors.items()) if isinstance(collector, MetricWrapperBase)
        }

    def read(self) -> RegistryMetrics:
        families: Final = self._families()
        counter_totals: Final = {
            family.name: _cumulative_values(family, _labelnames(family), "_total")
            for family in families
            if family.type == "counter"
        }
        histogram_totals: Final = {
            family.name: _histogram_totals(family, _labelnames(family), _upper_bounds(family))
            for family in families
            if family.type == "histogram"
        }
        restartable: Final = self._restartable()
        created: Final[Mapping[str, Mapping[_LabelValues, float]]] = {
            family.name: _cumulative_values(family, _labelnames(family), "_created")
            for family in families
            if family.name in restartable
        }
        counters: Final = {
            name: _increases(
                totals, _continued(self._counters.get(name, {}), created.get(name, {}), self._created.get(name, {}))
            )
            for name, totals in counter_totals.items()
        }
        histograms: Final = {
            name: _histogram_changes(
                totals, _continued(self._histograms.get(name, {}), created.get(name, {}), self._created.get(name, {}))
            )
            for name, totals in histogram_totals.items()
        }
        self._created = created
        self._counters = counter_totals
        self._histograms = histogram_totals
        return RegistryMetrics(
            metrics={family.name: _described(family) for family in families},
            counters=_without_empty(counters),
            histograms=_without_empty(histograms),
            gauges=_without_empty(
                {
                    family.name: _cumulative_values(family, _labelnames(family), "")
                    for family in families
                    if family.type == "gauge"
                }
            ),
        )
