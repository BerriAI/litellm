"""The Rust gateway declares the metric families `PrometheusServicesLogger` declares from
`service_families.json`, which this checks against the logger as it is now."""

import json
import math
from collections.abc import Generator, Mapping
from pathlib import Path
from typing import Final

import prometheus_client
import pytest
from prometheus_client import REGISTRY, CollectorRegistry

from litellm.integrations import prometheus_services
from litellm.integrations.prometheus_services import PrometheusServicesLogger

SERVICE_FAMILIES: Final = Path(__file__).parents[3] / "litellm/rust/crates/callbacks-prometheus/service_families.json"


@pytest.fixture(autouse=True)
def fresh_registry() -> Generator[None]:
    for collector in list(REGISTRY._collector_to_names):  # pyright: ignore[reportPrivateUsage]  # the client keeps no public list
        REGISTRY.unregister(collector)
    prometheus_services._redis_breaker_collectors.cache_clear()  # pyright: ignore[reportPrivateUsage]  # the breaker families are built once per process
    yield
    prometheus_services._redis_breaker_collectors.cache_clear()  # pyright: ignore[reportPrivateUsage]  # the breaker families are built once per process
    for collector in list(REGISTRY._collector_to_names):  # pyright: ignore[reportPrivateUsage]  # the client keeps no public list
        REGISTRY.unregister(collector)


def _declared(monkeypatch: pytest.MonkeyPatch) -> Mapping[str, object]:
    captured: Final[list[Mapping[str, object]]] = []

    def recording(metric_class: type, kind: str) -> type:
        def construct(*args: object, **kwargs: object) -> object:
            labelnames: Final = kwargs.get("labelnames") or ()
            entry: Final[dict[str, object]] = {
                "declared": str(args[0] if args else kwargs.get("name", "")),
                "documentation": str(args[1] if len(args) > 1 else kwargs.get("documentation", "")),
                "kind": kind,
                "labelnames": [str(name) for name in labelnames],  # pyright: ignore[reportGeneralTypeIssues]  # labelnames is iterable
            }
            if "multiprocess_mode" in kwargs:
                entry["multiprocess_mode"] = str(kwargs["multiprocess_mode"])
            if kind == "histogram":
                bounds: Final = kwargs["buckets"]
                entry["buckets"] = [float(bound) for bound in bounds if not math.isinf(float(bound))]  # pyright: ignore[reportGeneralTypeIssues]  # buckets is iterable
            captured.append(entry)
            return metric_class(*args, **{**kwargs, "registry": CollectorRegistry()})

        return construct  # pyright: ignore[reportReturnType]  # stands in for the class at its call sites

    for name, kind in (("Counter", "counter"), ("Gauge", "gauge"), ("Histogram", "histogram")):
        monkeypatch.setattr(prometheus_client, name, recording(getattr(prometheus_client, name), kind))
    _ = PrometheusServicesLogger()
    return {"families": captured}


def test_the_rust_service_family_table_is_what_the_services_logger_declares(monkeypatch: pytest.MonkeyPatch) -> None:
    assert json.loads(SERVICE_FAMILIES.read_text()) == _declared(monkeypatch)
