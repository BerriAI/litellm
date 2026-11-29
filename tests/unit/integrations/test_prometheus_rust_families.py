"""The Rust gateway declares the metric families `PrometheusLogger` declares with its default
settings from `families.json`, which this checks against the logger as it is now."""

import json
import math
from collections.abc import Callable, Generator, Mapping, Sequence
from pathlib import Path
from typing import Final, get_args

import prometheus_client
import pytest
from prometheus_client import REGISTRY

import litellm
from litellm.integrations.prometheus import PrometheusLogger
from litellm.integrations.prometheus_helpers.forwarding_store import PrometheusKind
from litellm.integrations.prometheus_helpers.rust_store import RustStore
from litellm.types.integrations.prometheus import DEFINED_PROMETHEUS_METRICS, PrometheusMetricLabels

DEFAULT_BUCKETS: Final = prometheus_client.Histogram.DEFAULT_BUCKETS
FAMILIES: Final = Path(__file__).parents[3] / "litellm/rust/crates/callbacks-prometheus/families.json"


@pytest.fixture(autouse=True)
def fresh_registry() -> Generator[None]:
    for collector in list(REGISTRY._collector_to_names):  # pyright: ignore[reportPrivateUsage]  # the client keeps no public list
        REGISTRY.unregister(collector)
    yield
    for collector in list(REGISTRY._collector_to_names):  # pyright: ignore[reportPrivateUsage]  # the client keeps no public list
        REGISTRY.unregister(collector)


def _declared(monkeypatch: pytest.MonkeyPatch) -> Mapping[str, object]:
    probe: Final = "fixture_label"
    valid_labels: Final = sorted(
        PrometheusLogger._all_defined_labels()  # pyright: ignore[reportPrivateUsage]  # Python validates these names
    )
    monkeypatch.setattr(litellm, "custom_prometheus_metadata_labels", [probe])
    captured: Final[list[Mapping[str, object]]] = []

    original: Final = RustStore.factory

    def factory(self: RustStore, kind: PrometheusKind, logger: object, shares: bool) -> Callable[..., object]:
        made: Final = original(self, kind, logger, shares)  # pyright: ignore[reportArgumentType]  # the logger passes itself

        def construct(*args: object, **kwargs: object) -> object:
            labelnames: Final = kwargs.get("labelnames")
            names: Final = tuple(map(str, labelnames)) if isinstance(labelnames, Sequence) else ()
            entry: Final[dict[str, object]] = {
                "declared": str(args[0] if args else kwargs.get("name", "")),
                "documentation": str(args[1] if len(args) > 1 else kwargs.get("documentation", "")),
                "kind": kind,
                "labelnames": [name for name in names if name != probe],
            }
            if names and probe not in names:
                entry["fixed_labels"] = True
            if "multiprocess_mode" in kwargs:
                entry["multiprocess_mode"] = str(kwargs["multiprocess_mode"])
            if kind == "histogram":
                bounds: Final = kwargs.get("buckets", DEFAULT_BUCKETS)
                entry["buckets"] = [float(bound) for bound in bounds if not math.isinf(float(bound))]  # pyright: ignore[reportGeneralTypeIssues]  # buckets is iterable
            captured.append(entry)
            return made(*args, **kwargs)

        return construct

    monkeypatch.setattr(RustStore, "factory", factory)
    logger: Final = PrometheusLogger()
    metric_labels: Final[Mapping[str, Sequence[str]]] = {
        metric: [name for name in logger.get_labels_for_metric(metric) if name != probe]
        if hasattr(PrometheusMetricLabels, metric)
        else []
        for metric in get_args(DEFINED_PROMETHEUS_METRICS)
    }
    return {"families": captured, "metric_labels": metric_labels, "valid_labels": valid_labels}


def test_the_rust_family_table_is_what_the_logger_declares(monkeypatch: pytest.MonkeyPatch) -> None:
    assert json.loads(FAMILIES.read_text()) == _declared(monkeypatch)
