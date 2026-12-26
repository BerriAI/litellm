from collections.abc import Iterator, Mapping
from datetime import datetime, timezone
from itertools import chain
from pathlib import Path
from typing import Final
from unittest.mock import Mock

import pytest
from prometheus_client import REGISTRY, CollectorRegistry, metrics, multiprocess, values
from prometheus_client.samples import Sample

import litellm
from litellm.integrations.prometheus import PrometheusLogger
from litellm.integrations.prometheus_helpers import PrometheusLabelFactoryContext
from litellm.types.integrations.prometheus import PrometheusMetricsConfig, UserAPIKeyLabelValues

_LIMIT: Final = "litellm_provider_ratelimit_limit"
_UTILIZATION: Final = "litellm_provider_ratelimit_utilization"
_TIME: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def isolated_registry(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    previous: Final = tuple(REGISTRY._collector_to_names)
    for collector in previous:
        REGISTRY.unregister(collector)
    monkeypatch.setattr(litellm, "prometheus_metrics_config", None)
    monkeypatch.setattr(litellm, "prometheus_exclude_metrics", None)
    monkeypatch.setattr(litellm, "prometheus_exclude_labels", None)
    yield
    for collector in tuple(REGISTRY._collector_to_names):
        REGISTRY.unregister(collector)
    for collector in previous:
        REGISTRY.register(collector)


def _record_response(
    logger: PrometheusLogger,
    headers: Mapping[str, object],
    *,
    cache_hit: bool = False,
    calling_key: str = "key-one",
) -> None:
    labels: Final = UserAPIKeyLabelValues(
        api_provider="openai",
        model="openai/quota-test-model",
        api_base="https://api.openai.com/v1",
        model_id="deployment-1",
        hashed_api_key=calling_key,
        api_key_alias=calling_key,
    )
    logger.set_llm_deployment_success_metrics(
        {
            "standard_logging_object": {
                "api_base": labels.api_base,
                "cache_hit": cache_hit,
                "hidden_params": {"additional_headers": headers},
            },
        },
        _TIME,
        _TIME,
        labels,
        label_context=PrometheusLabelFactoryContext(labels),
    )


def _samples(name: str, registry: CollectorRegistry = REGISTRY) -> tuple[Sample, ...]:
    families: Final = tuple(family for family in registry.collect() if family.name in (_LIMIT, _UTILIZATION))
    samples: Final = chain.from_iterable(family.samples for family in families)
    return tuple(sample for sample in samples if sample.name == name)


def test_provider_quota_keeps_peak_utilization_between_scrapes_and_combines_calling_keys() -> None:
    logger: Final = PrometheusLogger()
    _record_response(
        logger,
        {
            "llm_provider-x-ratelimit-limit-tokens": "125.5",
            "llm_provider-x-ratelimit-remaining-tokens": "0",
            "llm_provider-x-ratelimit-limit-requests": "10.5",
            "llm_provider-x-ratelimit-remaining-requests": "5.25",
        },
    )
    _record_response(
        logger,
        {
            "llm_provider-x-ratelimit-limit-tokens": "125.5",
            "llm_provider-x-ratelimit-remaining-tokens": "100.4",
        },
        calling_key="key-two",
    )
    scope: Final = {
        "api_provider": "openai",
        "model": "openai/quota-test-model",
        "api_base": "https://api.openai.com/v1",
        "model_id": "deployment-1",
    }
    assert tuple((sample.labels, sample.value) for sample in _samples(_LIMIT)) == (
        (scope | {"quota_type": "tokens"}, 125.5),
        (scope | {"quota_type": "requests"}, 10.5),
    )
    assert tuple((sample.labels, sample.value) for sample in _samples(f"{_UTILIZATION}_count")) == (
        (scope | {"quota_type": "tokens"}, 2),
        (scope | {"quota_type": "requests"}, 1),
    )
    buckets: Final = {
        sample.labels["le"]: sample.value
        for sample in _samples(f"{_UTILIZATION}_bucket")
        if sample.labels["quota_type"] == "tokens"
    }
    assert buckets == {"0.25": 1, "0.5": 1, "0.7": 1, "0.8": 1, "0.9": 1, "0.95": 1, "0.99": 1, "1.0": 2, "+Inf": 2}


@pytest.mark.parametrize(
    ("headers", "cache_hit", "limits"),
    (
        ({}, False, ()),
        ({"x_ratelimit_limit_tokens": 10, "x_ratelimit_remaining_tokens": 0}, False, ()),
        ({"llm_provider-x-ratelimit-remaining-tokens": "0"}, False, ()),
        ({"llm_provider-x-ratelimit-limit-tokens": "0", "llm_provider-x-ratelimit-remaining-tokens": "0"}, False, (0,)),
        (
            {
                "llm_provider-x-ratelimit-limit-tokens": "10",
                "llm_provider-x-ratelimit-remaining-requests": "0",
                "x_ratelimit_remaining_tokens": 0,
            },
            False,
            (10,),
        ),
        ({"llm_provider-x-ratelimit-limit-tokens": "10", "llm_provider-x-ratelimit-remaining-tokens": "0"}, True, ()),
        ({"llm_provider-x-ratelimit-limit-tokens": "nan", "llm_provider-x-ratelimit-remaining-tokens": "0"}, False, ()),
    ),
)
def test_provider_quota_does_not_observe_unpaired_or_non_provider_values(
    headers: Mapping[str, object], cache_hit: bool, limits: tuple[int, ...]
) -> None:
    logger: Final = PrometheusLogger()
    _record_response(logger, headers, cache_hit=cache_hit)
    assert tuple(sample.value for sample in _samples(_LIMIT)) == limits
    assert _samples(f"{_UTILIZATION}_count") == ()


def test_provider_quota_uses_native_anthropic_headers() -> None:
    logger: Final = PrometheusLogger()
    _record_response(
        logger,
        {
            "llm_provider-anthropic-ratelimit-requests-limit": "40",
            "llm_provider-anthropic-ratelimit-requests-remaining": "10",
        },
    )
    (limit,) = _samples(_LIMIT)
    (utilization,) = _samples(f"{_UTILIZATION}_sum")
    assert (limit.labels["quota_type"], limit.value) == ("requests", 40)
    assert (utilization.labels["quota_type"], utilization.value) == ("requests", 0.75)


@pytest.mark.parametrize("exclude_limit", (False, True))
def test_provider_quota_honors_metric_and_label_filters(monkeypatch: pytest.MonkeyPatch, exclude_limit: bool) -> None:
    config: Final = PrometheusMetricsConfig(group="provider quota", metrics=[_LIMIT], include_labels=["api_provider"])
    monkeypatch.setattr(litellm, "prometheus_metrics_config", [config])
    if exclude_limit:
        monkeypatch.setattr(litellm, "prometheus_exclude_metrics", [_LIMIT])
    logger: Final = PrometheusLogger()
    _record_response(
        logger,
        {
            "llm_provider-x-ratelimit-limit-requests": "10",
            "llm_provider-x-ratelimit-remaining-requests": "0",
        },
    )
    assert tuple((sample.labels, sample.value) for sample in _samples(_LIMIT)) == (
        () if exclude_limit else (({"api_provider": "openai"}, 10),)
    )
    assert _samples(f"{_UTILIZATION}_count") == ()


def test_provider_quota_multiprocess_keeps_latest_live_limit_and_merges_observations(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(tmp_path))
    clock: Final = Mock()
    clock.time.return_value = 100.0
    monkeypatch.setattr(metrics, "time", clock)
    worker: Final = Mock(return_value=101)
    monkeypatch.setattr(values, "ValueClass", values.MultiProcessValue(process_identifier=worker))
    logger: Final = PrometheusLogger()
    _record_response(
        logger,
        {
            "llm_provider-x-ratelimit-limit-requests": "200",
            "llm_provider-x-ratelimit-remaining-requests": "0",
        },
    )
    worker.return_value = 102
    clock.time.return_value = 101.0
    _record_response(
        logger,
        {
            "llm_provider-x-ratelimit-limit-requests": "100",
            "llm_provider-x-ratelimit-remaining-requests": "75",
        },
    )
    registry: Final = CollectorRegistry()
    multiprocess.MultiProcessCollector(registry)
    (limit,) = _samples(_LIMIT, registry)
    assert "pid" not in limit.labels
    assert limit.value == 100
    (count,) = _samples(f"{_UTILIZATION}_count", registry)
    (total,) = _samples(f"{_UTILIZATION}_sum", registry)
    assert (count.value, total.value) == (2, 1.25)
    multiprocess.mark_process_dead(102)
    (live_limit,) = _samples(_LIMIT, registry)
    assert live_limit.value == 200
    (live_count,) = _samples(f"{_UTILIZATION}_count", registry)
    assert live_count.value == 2
