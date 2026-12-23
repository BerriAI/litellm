from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Final

import pytest
from prometheus_client import CollectorRegistry, Counter, Enum, Gauge, Histogram, Info, Summary
from prometheus_client.exposition import generate_latest as library_text
from prometheus_client.metrics_core import HistogramMetricFamily
from prometheus_client.openmetrics.exposition import generate_latest as library_openmetrics
from prometheus_client.registry import Collector

from litellm.integrations.prometheus_fast_exposition import ExpositionFormat, iter_exposition

_NEEDS_ESCAPING: Final = 'quote " backslash \\ newline \n'
_FIXED_TIMESTAMP: Final = 1700000000.5


class _FixedCollector(Collector):
    """Families whose shape the instrument classes cannot produce: timestamps, repeated and reordered labels."""

    def collect(self) -> Iterator[HistogramMetricFamily]:
        stamped: Final = HistogramMetricFamily("stamped", "with timestamps", labels=("zone", "app"))
        stamped.add_metric(("z1", "a1"), [("1.0", 1.0), ("+Inf", 2.0)], 3.0, timestamp=_FIXED_TIMESTAMP)
        stamped.add_metric(("z1", "a2"), [("1.0", 4.0), ("+Inf", 5.0)], 6.0, timestamp=_FIXED_TIMESTAMP)
        stamped.add_sample("stamped_bucket", {"le": "9", "app": "a2", "zone": "z1"}, 7.0)
        stamped.add_sample("stamped_bucket", {"app": "a2", "zone": "z1", "le": "10"}, 8.0)
        stamped.add_sample("stamped_bucket", {"app": "a2", "le": "11"}, 9.0)
        stamped.add_sample("stamped_bucket", {"zone": "z1", "le": "12"}, 9.0)
        stamped.add_sample("stamped_bucket", {"le": "13"}, 9.0)
        stamped.add_sample("stamped_count", {}, 9.0)
        yield stamped


def _registry() -> CollectorRegistry:
    registry: Final = CollectorRegistry()
    latency: Final = Histogram(
        "latency", f"help {_NEEDS_ESCAPING}", ["api_key", "model", "team"], registry=registry, buckets=(0.5, 2.0)
    )
    latency.labels("key-1", "gpt", "team-a").observe(0.3, {"trace_id": "abc"})
    latency.labels("key-2", "gpt", "team-a").observe(1.0)
    latency.labels(_NEEDS_ESCAPING, "gpt", "team-b").observe(9.0)
    Histogram("unlabelled_latency", "no labels", registry=registry).observe(0.2)
    Histogram("le_sorts_first", "le before every label", ["zeta"], registry=registry).labels("z").observe(0.2)
    Histogram("le_sorts_last", "le after every label", ["alpha"], registry=registry).labels("a").observe(0.2)
    requests: Final = Counter("requests", "requests", ["api_key", "team"], registry=registry)
    requests.labels("key-1", "team-a").inc(3, {"trace_id": "abc"})
    requests.labels(_NEEDS_ESCAPING, "team-b").inc()
    Gauge("in_flight", "in flight", ["b_label", "a_label"], registry=registry).labels("b", "a").set(1e21)
    Gauge("plain", "no labels", registry=registry).set(float("inf"))
    Info("build", "build info", registry=registry).info({"version": "1.2.3"})
    Enum("state", "state", states=["up", "down"], registry=registry).state("up")
    Summary("le_named_label", "a summary labelled le", ["le"], registry=registry).labels("odd").observe(2)
    registry.register(_FixedCollector())
    return registry


@pytest.mark.parametrize(
    ("exposition_format", "library_encoder"),
    [("text", library_text), ("openmetrics", library_openmetrics)],
)
def test_exposition_matches_the_prometheus_client_encoder_byte_for_byte(
    exposition_format: ExpositionFormat, library_encoder: Callable[[CollectorRegistry], bytes]
) -> None:
    registry: Final = _registry()

    assert b"".join(iter_exposition(registry, exposition_format)) == library_encoder(registry)


def test_exposition_is_yielded_one_metric_family_at_a_time() -> None:
    registry: Final = CollectorRegistry()
    Gauge("first", "first", registry=registry).set(1)
    Gauge("second", "second", registry=registry).set(2)

    assert list(iter_exposition(registry, "text")) == [
        b"# HELP first first\n# TYPE first gauge\nfirst 1.0\n",
        b"# HELP second second\n# TYPE second gauge\nsecond 2.0\n",
    ]


def test_an_exemplar_on_a_gauge_is_rejected_in_openmetrics_as_the_library_does() -> None:
    registry: Final = CollectorRegistry()

    class _GaugeWithExemplar(Collector):
        def collect(self) -> Iterator[HistogramMetricFamily]:
            family: Final = HistogramMetricFamily("bad", "bad")
            family.add_sample("bad_sum", {}, 1.0, exemplar=_exemplar())
            yield family

    registry.register(_GaugeWithExemplar())

    with pytest.raises(ValueError, match="has exemplars"):
        list(iter_exposition(registry, "openmetrics"))


def _exemplar():
    from prometheus_client.samples import Exemplar

    return Exemplar({"trace_id": "abc"}, 1.0)
