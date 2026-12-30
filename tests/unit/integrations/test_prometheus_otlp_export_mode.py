"""PrometheusLogger with ``prometheus_metrics_export_mode`` set to push over OTLP."""

import asyncio
import json
import os
import shutil
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Final, TypeAlias

import pytest
from fastapi import FastAPI
from opentelemetry import metrics as otel_metrics
from opentelemetry.sdk.metrics.export import MetricExportResult, MetricsData
from prometheus_client import REGISTRY, CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from prometheus_client.metrics_core import Metric

import litellm
from litellm.integrations.otel.plumbing import export_metrics
from litellm.integrations.prometheus import PrometheusLogger
from litellm.integrations.prometheus_helpers.event_loop_lag import EVENT_LOOP_LAG_METRIC, sample_event_loop_lag
from litellm.integrations.prometheus_helpers.metrics_export_mode import store_prometheus_startup_settings
from litellm.integrations.prometheus_helpers.otlp_push_metrics import PushedSeriesStore, pushed_metric_classes
from litellm.proxy import proxy_server
from litellm.proxy.prometheus_cleanup import prometheus_scrape_configured
from litellm.proxy.proxy_cli import ProxyInitializationHelpers
from litellm.proxy.rust_forward.supervisor.prometheus import shared_multiproc_dir

SETTINGS: Final = (
    "prometheus_metrics_export_mode",
    "prometheus_metrics_max_series_per_metric",
    "prometheus_metrics_ttl_seconds",
    "prometheus_exclude_labels",
    "prometheus_exclude_metrics",
    "prometheus_metrics_config",
)


class RecordingExporter:
    def __init__(self) -> None:
        self.pushes: Final[list[dict]] = []

    def export(self, metrics_data: MetricsData) -> MetricExportResult:
        self.pushes.append(json.loads(metrics_data.to_json()))
        return MetricExportResult.SUCCESS

    def shutdown(self) -> None:
        pass


PushingLogger: TypeAlias = Callable[[str], tuple[PrometheusLogger, RecordingExporter]]


def _unregister_everything() -> None:
    for collector in list(REGISTRY._collector_to_names):
        REGISTRY.unregister(collector)


@pytest.fixture(autouse=True)
def isolated_registry_and_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    collectors_before: Final = tuple(REGISTRY._collector_to_names)
    _unregister_everything()
    monkeypatch.delenv("PROMETHEUS_MULTIPROC_DIR", raising=False)
    for setting in SETTINGS:
        monkeypatch.setattr(litellm, setting, getattr(litellm, setting))
    yield
    _unregister_everything()
    for collector in collectors_before:
        REGISTRY.register(collector)


@pytest.fixture
def pushing_logger(monkeypatch: pytest.MonkeyPatch) -> Iterator[PushingLogger]:
    loggers: Final[list[PrometheusLogger]] = []

    def build(mode: str) -> tuple[PrometheusLogger, RecordingExporter]:
        monkeypatch.setattr(litellm, "prometheus_metrics_export_mode", mode)
        exporter: Final = RecordingExporter()
        loggers.append(PrometheusLogger(otlp_metric_exporter=exporter))
        return loggers[-1], exporter

    yield build
    for logger in loggers:
        if logger.otlp_metrics_pusher is not None:
            logger.otlp_metrics_pusher.stop()


def _points(push: dict, name: str) -> list[tuple[dict, float]]:
    metrics: Final = {m["name"]: m["data"] for m in push["resource_metrics"][0]["scope_metrics"][0]["metrics"]}
    return [(point["attributes"], point["value"]) for point in metrics.get(name, {"data_points": []})["data_points"]]


def _label_values(logger: PrometheusLogger, metric_name: str, **overrides: str) -> dict[str, str]:
    return {name: overrides.get(name, f"{name}-value") for name in logger.get_labels_for_metric(metric_name)}


@pytest.mark.parametrize("mode", ["otlp", "both"])
async def test_closing_the_proxy_pushes_the_last_window_and_ends_the_push_thread(
    pushing_logger: PushingLogger, mode: str
) -> None:
    logger, exporter = pushing_logger(mode)
    name: Final = "litellm_proxy_total_requests_metric"
    logger.litellm_proxy_total_requests_metric.labels(**_label_values(logger, name)).inc(3)
    assert logger.otlp_metrics_pusher is not None
    assert logger.otlp_metrics_pusher.wait_until_stopped(timeout=0) is False, "the logger must start its push thread"

    await logger.async_close_proxy()

    assert [value for push in exporter.pushes for _, value in _points(push, name)] == [3]
    assert logger.otlp_metrics_pusher.wait_until_stopped(timeout=5)


def _lag_samplers() -> frozenset[asyncio.Task[object]]:
    return frozenset(
        task
        for task in asyncio.all_tasks()
        if getattr(task.get_coro(), "__name__", "") == sample_event_loop_lag.__name__
    )


async def test_otlp_mode_samples_the_event_loop_lag_for_every_logger_built_on_one_loop(
    pushing_logger: PushingLogger,
) -> None:
    before: Final = _lag_samplers()

    first, _ = pushing_logger("otlp")
    second, _ = pushing_logger("otlp")
    started: Final = _lag_samplers() - before
    await first.async_close_proxy()
    await second.async_close_proxy()
    await asyncio.sleep(0)

    assert len(started) == 2
    assert all(sampler.cancelled() for sampler in started)
    assert REGISTRY.get_sample_value(EVENT_LOOP_LAG_METRIC) is None


async def test_a_pushed_only_gauge_carries_the_sampled_event_loop_lag_to_the_next_push() -> None:
    store: Final = PushedSeriesStore(gauge_ttl_seconds=None)
    gauge: Final = pushed_metric_classes(store, keeps_prometheus=False).gauge(
        EVENT_LOOP_LAG_METRIC, "lag", multiprocess_mode="liveall"
    )
    clock: Final = iter((10.0, 13.5, 13.5))
    samples_left: Final = iter(range(1))

    async def sleep_until_the_readings_run_out(seconds: float) -> None:
        if next(samples_left, None) is None:
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await sample_event_loop_lag(
            gauge, interval_seconds=1.0, clock=lambda: next(clock), sleep=sleep_until_the_readings_run_out
        )

    assert store.drain().gauges == {EVENT_LOOP_LAG_METRIC: {(): 2.5}}
    assert REGISTRY.get_sample_value(EVENT_LOOP_LAG_METRIC) is None


def test_default_mode_creates_no_pusher_and_serves_the_scrape() -> None:
    logger: Final = PrometheusLogger()
    labels: Final = _label_values(logger, "litellm_proxy_total_requests_metric")

    logger.litellm_proxy_total_requests_metric.labels(**labels).inc()

    assert logger.otlp_metrics_pusher is None
    assert REGISTRY.get_sample_value("litellm_proxy_total_requests_metric_total", labels) == 1.0


def test_otlp_mode_pushes_the_operational_metrics_with_every_label_and_leaves_the_scrape_empty(
    pushing_logger: PushingLogger,
) -> None:
    logger, exporter = pushing_logger("otlp")
    labels: Final = _label_values(logger, "litellm_proxy_total_requests_metric", user="alice", hashed_api_key="key-a")
    budget_labels: Final = _label_values(logger, "litellm_remaining_api_key_budget_metric")

    logger.litellm_proxy_total_requests_metric.labels(**labels).inc(3)
    logger.litellm_remaining_api_key_budget_metric.labels(**budget_labels).set(41.5)
    logger.otlp_metrics_pusher.push()
    logger.otlp_metrics_pusher.push()

    assert {"user", "hashed_api_key", "team", "api_key_alias"} <= labels.keys(), "identity labels are in scope"
    assert _points(exporter.pushes[0], "litellm_proxy_total_requests_metric") == [(labels, 3.0)]
    assert _points(exporter.pushes[1], "litellm_proxy_total_requests_metric") == [], "counters are deltas"
    assert _points(exporter.pushes[1], "litellm_remaining_api_key_budget_metric") == [(budget_labels, 41.5)]
    assert b"litellm_proxy_total_requests_metric" not in generate_latest(REGISTRY)
    assert b"litellm_remaining_api_key_budget_metric" not in generate_latest(REGISTRY)


def test_both_mode_pushes_and_serves_the_same_count(pushing_logger: PushingLogger) -> None:
    logger, exporter = pushing_logger("both")
    labels: Final = _label_values(logger, "litellm_proxy_total_requests_metric")

    logger.litellm_proxy_total_requests_metric.labels(**labels).inc(2)
    logger.otlp_metrics_pusher.push()

    assert _points(exporter.pushes[0], "litellm_proxy_total_requests_metric") == [(labels, 2.0)]
    assert REGISTRY.get_sample_value("litellm_proxy_total_requests_metric_total", labels) == 2.0


def test_otlp_mode_series_cap_counts_one_push_window_and_overflow_keeps_totals_exact(
    monkeypatch: pytest.MonkeyPatch, pushing_logger: PushingLogger
) -> None:
    monkeypatch.setattr(litellm, "prometheus_metrics_max_series_per_metric", 2)
    logger, exporter = pushing_logger("otlp")
    name: Final = "litellm_proxy_total_requests_metric"

    def request(user: str) -> None:
        logger.litellm_proxy_total_requests_metric.labels(**_label_values(logger, name, user=user)).inc()

    for user in ("a", "b", "c", "d"):
        request(user)
    logger.otlp_metrics_pusher.push()
    request("e")
    logger.otlp_metrics_pusher.push()

    first: Final = _points(exporter.pushes[0], name)
    assert sorted(attributes["user"] for attributes, _ in first) == ["a", "b", "other"]
    assert sum(value for _, value in first) == 4.0
    assert [attributes["user"] for attributes, _ in _points(exporter.pushes[1], name)] == ["e"], (
        "series pushed and emptied in an earlier window must not use up the cap"
    )


def test_otlp_mode_series_cap_bounds_gauges_which_are_held_between_pushes(
    monkeypatch: pytest.MonkeyPatch, pushing_logger: PushingLogger
) -> None:
    monkeypatch.setattr(litellm, "prometheus_metrics_max_series_per_metric", 2)
    logger, exporter = pushing_logger("otlp")
    name: Final = "litellm_remaining_api_key_budget_metric"

    for key in ("a", "b", "c"):
        logger.litellm_remaining_api_key_budget_metric.labels(**_label_values(logger, name, hashed_api_key=key)).set(1)
        logger.otlp_metrics_pusher.push()

    assert sorted(attributes["hashed_api_key"] for attributes, _ in _points(exporter.pushes[-1], name)) == ["a", "b"]


def test_otlp_mode_honors_excluded_labels(monkeypatch: pytest.MonkeyPatch, pushing_logger: PushingLogger) -> None:
    monkeypatch.setattr(litellm, "prometheus_exclude_labels", ["user"])
    logger, exporter = pushing_logger("otlp")
    labels: Final = _label_values(logger, "litellm_proxy_total_requests_metric")

    logger.litellm_proxy_total_requests_metric.labels(**labels).inc()
    logger.otlp_metrics_pusher.push()

    ((attributes, value),) = _points(exporter.pushes[0], "litellm_proxy_total_requests_metric")
    assert "user" not in attributes and "hashed_api_key" in attributes
    assert (attributes, value) == (labels, 1.0)


def test_unknown_export_mode_fails_logger_startup_naming_the_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "prometheus_metrics_export_mode", "push")
    with pytest.raises(ValueError, match="prometheus_metrics_export_mode"):
        PrometheusLogger()


@pytest.mark.parametrize(("mode", "is_mounted"), [("prometheus", True), ("both", True), ("otlp", False)])
def test_metrics_endpoint_is_mounted_unless_metrics_are_only_pushed(
    monkeypatch: pytest.MonkeyPatch, mode: str, is_mounted: bool
) -> None:
    app: Final = FastAPI()
    monkeypatch.setattr(proxy_server, "app", app)
    monkeypatch.setattr(litellm, "prometheus_metrics_export_mode", mode)

    PrometheusLogger._mount_metrics_endpoint()

    assert any(getattr(route, "path", None) == "/metrics" for route in app.routes) is is_mounted


@pytest.mark.parametrize(
    ("litellm_settings", "is_scraped"),
    [
        ({"callbacks": ["prometheus"]}, True),
        ({"callbacks": ["prometheus"], "prometheus_metrics_export_mode": "both"}, True),
        ({"callbacks": ["prometheus"], "prometheus_metrics_export_mode": "otlp"}, False),
        ({"callbacks": ["langfuse"], "prometheus_metrics_export_mode": "both"}, False),
    ],
)
def test_multiprocess_directory_is_prepared_only_when_a_scrape_reads_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, litellm_settings: dict[str, object], is_scraped: bool
) -> None:
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    config: Final = tmp_path / "config.yaml"
    config.write_text(json.dumps({"litellm_settings": litellm_settings}))
    supervisor_environ: Final[dict[str, str]] = {}

    assert prometheus_scrape_configured(litellm_settings) is is_scraped
    cli_directory: Final = ProxyInitializationHelpers.maybe_setup_prometheus_multiproc_dir(
        num_workers=2, litellm_settings=litellm_settings
    )
    supervisor_directory: Final = shared_multiproc_dir(str(config), supervisor_environ)

    assert (cli_directory is not None) is is_scraped
    assert (supervisor_directory is not None) is is_scraped
    assert ("PROMETHEUS_MULTIPROC_DIR" in supervisor_environ) is is_scraped


@pytest.mark.parametrize(("mode", "is_scraped"), [("prometheus", True), ("both", True), ("otlp", False), (None, True)])
def test_an_export_mode_named_by_an_environment_reference_is_read_before_the_proxy_resolves_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str | None, is_scraped: bool
) -> None:
    litellm_settings: Final = {"callbacks": ["prometheus"], "prometheus_metrics_export_mode": "os.environ/METRICS_MODE"}
    config: Final = tmp_path / "config.yaml"
    config.write_text(json.dumps({"litellm_settings": litellm_settings}))
    monkeypatch.delenv("METRICS_MODE", raising=False)
    if mode is not None:
        monkeypatch.setenv("METRICS_MODE", mode)
    supervisor_environ: Final[dict[str, str]] = {}

    supervisor_directory: Final = shared_multiproc_dir(str(config), supervisor_environ)

    assert prometheus_scrape_configured(litellm_settings) is is_scraped
    assert (supervisor_directory is not None) is is_scraped
    if supervisor_directory is not None:
        shutil.rmtree(supervisor_directory)


@pytest.mark.parametrize("metrics_port", [None, 4001])
@pytest.mark.parametrize("spelling", ["PROMETHEUS_MULTIPROC_DIR", "prometheus_multiproc_dir"])
@pytest.mark.parametrize(("mode", "is_kept"), [("prometheus", True), ("both", True), ("otlp", False)])
def test_an_operator_set_multiprocess_directory_is_dropped_only_when_metrics_are_only_pushed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, spelling: str, mode: str, is_kept: bool, metrics_port: int | None
) -> None:
    litellm_settings: Final = {"callbacks": ["prometheus"], "prometheus_metrics_export_mode": mode}
    config: Final = tmp_path / "config.yaml"
    config.write_text(json.dumps({"litellm_settings": litellm_settings}))
    monkeypatch.delenv("PROMETHEUS_MULTIPROC_DIR", raising=False)
    monkeypatch.setenv(spelling, str(tmp_path))
    supervisor_environ: Final = {spelling: str(tmp_path)}

    ProxyInitializationHelpers.maybe_setup_prometheus_multiproc_dir(
        num_workers=2, litellm_settings=litellm_settings, prometheus_metrics_port=metrics_port
    )
    shared_multiproc_dir(str(config), supervisor_environ)

    assert (os.environ.get("PROMETHEUS_MULTIPROC_DIR") == str(tmp_path)) is is_kept
    assert (spelling in os.environ) is is_kept
    assert (supervisor_environ.get("PROMETHEUS_MULTIPROC_DIR") == str(tmp_path)) is is_kept
    assert (spelling in supervisor_environ) is is_kept


def test_export_mode_is_stored_before_callbacks_whatever_the_yaml_key_order(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "prometheus_metrics_export_mode", "prometheus")

    store_prometheus_startup_settings({"callbacks": ["prometheus"], "prometheus_metrics_export_mode": "otlp"})
    assert litellm.prometheus_metrics_export_mode == "otlp"

    store_prometheus_startup_settings({"callbacks": ["prometheus"]})
    assert litellm.prometheus_metrics_export_mode == "otlp"

    with pytest.raises(ValueError, match="prometheus_metrics_export_mode"):
        store_prometheus_startup_settings({"prometheus_metrics_export_mode": "push"})


@pytest.mark.parametrize("mode", ["otlp", "both"])
def test_end_user_series_evicted_by_the_end_user_cap_are_not_pushed(
    monkeypatch: pytest.MonkeyPatch, pushing_logger: PushingLogger, mode: str
) -> None:
    monkeypatch.setattr(litellm, "prometheus_end_user_metrics_max_series_per_metric", 2)
    logger, exporter = pushing_logger(mode)
    name: Final = "litellm_proxy_total_requests_metric"

    for index in range(50):
        labels: Final = _label_values(logger, name, end_user=f"end-user-{index}")
        logger.litellm_proxy_total_requests_metric.labels(**labels).inc()
        logger._track_end_user_metric_series(logger.litellm_proxy_total_requests_metric, name, labels)
    logger.otlp_metrics_pusher.push()

    assert sorted(attributes["end_user"] for attributes, _ in _points(exporter.pushes[0], name)) == [
        "end-user-48",
        "end-user-49",
    ]


@pytest.mark.parametrize(
    ("mode", "configured_ttl", "gauge_ttl"),
    [("otlp", None, 3600.0), ("otlp", 120, 120.0), ("both", None, None), ("both", 120, 120.0)],
)
def test_pushed_only_gauges_expire_by_default(
    monkeypatch: pytest.MonkeyPatch,
    pushing_logger: PushingLogger,
    mode: str,
    configured_ttl: int | None,
    gauge_ttl: float | None,
) -> None:
    """A pushed-only worker resends every gauge it holds, so without a TTL the budget gauges of every key it has
    ever seen would stay. ``both`` keeps the scrape's behavior, where nothing expires unless a TTL is set."""
    monkeypatch.setattr(litellm, "prometheus_metrics_ttl_seconds", configured_ttl)
    logger, _ = pushing_logger(mode)
    assert logger.otlp_metrics_pusher is not None

    assert logger.otlp_metrics_pusher._store.gauge_ttl_seconds == gauge_ttl


def test_a_gauge_expired_by_the_default_ttl_leaves_the_push_and_frees_its_series_slot(
    monkeypatch: pytest.MonkeyPatch, pushing_logger: PushingLogger
) -> None:
    """The series cap counts a gauge until its TTL passes, so the default TTL has to reach the cap as well, or the
    gauges that left the push would keep new keys out."""
    from litellm.integrations.prometheus_helpers import bounded_prometheus_series_tracker

    monkeypatch.setattr(litellm, "prometheus_metrics_max_series_per_metric", 2)
    monkeypatch.setattr(litellm, "prometheus_metrics_ttl_seconds", None)
    logger, exporter = pushing_logger("otlp")
    assert logger.otlp_metrics_pusher is not None
    name: Final = "litellm_remaining_api_key_budget_metric"
    now: Final = [time.monotonic()]
    monkeypatch.setattr(bounded_prometheus_series_tracker.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(logger.otlp_metrics_pusher._store, "clock", lambda: now[0])

    def pushed_keys() -> list[str]:
        assert logger.otlp_metrics_pusher is not None
        logger.otlp_metrics_pusher.push()
        return sorted(attributes["hashed_api_key"] for attributes, _ in _points(exporter.pushes[-1], name))

    for key in ("a", "b", "c"):
        logger.litellm_remaining_api_key_budget_metric.labels(**_label_values(logger, name, hashed_api_key=key)).set(1)
    assert pushed_keys() == ["a", "b"], "the cap keeps the third key out while the first two are live"

    now[0] += 7200.0
    logger.litellm_remaining_api_key_budget_metric.labels(**_label_values(logger, name, hashed_api_key="c")).set(1)

    assert pushed_keys() == ["c"]


def test_a_gauge_the_push_expired_frees_its_series_slot_before_the_next_idle_check(
    monkeypatch: pytest.MonkeyPatch, pushing_logger: PushingLogger
) -> None:
    """The series cap checks for idle series once per cleanup interval, so a gauge the push dropped has to give its
    slot back at that push, or a new key is refused while the push is under the cap."""
    from litellm.integrations.prometheus_helpers import bounded_prometheus_series_tracker

    monkeypatch.setattr(litellm, "prometheus_metrics_max_series_per_metric", 2)
    monkeypatch.setattr(litellm, "prometheus_metrics_ttl_seconds", 600)
    monkeypatch.setattr(litellm, "prometheus_metrics_cleanup_interval_seconds", 86400)
    logger, exporter = pushing_logger("otlp")
    assert logger.otlp_metrics_pusher is not None
    name: Final = "litellm_remaining_api_key_budget_metric"
    now: Final = [time.monotonic()]
    monkeypatch.setattr(bounded_prometheus_series_tracker.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(logger.otlp_metrics_pusher._store, "clock", lambda: now[0])

    def set_budget(key: str) -> None:
        logger.litellm_remaining_api_key_budget_metric.labels(**_label_values(logger, name, hashed_api_key=key)).set(1)

    set_budget("a")
    set_budget("b")
    now[0] += 1200.0
    logger.otlp_metrics_pusher.push()
    set_budget("c")
    logger.otlp_metrics_pusher.push()

    assert [attributes["hashed_api_key"] for attributes, _ in _points(exporter.pushes[-1], name)] == ["c"]


def test_a_gauge_refreshed_after_the_push_expired_it_keeps_its_series_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    """A request can set a gauge between the push expiring it and the push telling the series cap, so the cap keeps
    the slot of a series admitted again, or one more series than the cap gets in."""
    from litellm.integrations.prometheus_helpers import bounded_prometheus_series_tracker
    from litellm.integrations.prometheus_helpers.bounded_prometheus_series_tracker import (
        BoundedPrometheusSeriesTracker,
        PrometheusSeriesLimits,
    )

    now: Final = [1000.0]
    monkeypatch.setattr(bounded_prometheus_series_tracker.time, "monotonic", lambda: now[0])
    tracker: Final = BoundedPrometheusSeriesTracker()
    limits: Final = PrometheusSeriesLimits(max_series=2, ttl_seconds=600, cleanup_interval_seconds=86400)
    gauge: Final = Gauge("refreshed_gauge_series_slot", "test", ["key"], registry=CollectorRegistry())

    assert tracker.admit_series(gauge, "g", ("a",), limits)
    assert tracker.admit_series(gauge, "g", ("b",), limits)
    now[0] += 1200.0
    assert tracker.admit_series(gauge, "g", ("a",), limits)
    tracker.forget_expired({"g": (("a",), ("b",))}, idle_for_seconds=600)

    assert tracker.admit_series(gauge, "g", ("c",), limits)
    assert not tracker.admit_series(gauge, "g", ("d",), limits)


def test_a_counter_series_admitted_after_the_push_emptied_the_window_still_counts_toward_the_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A request can add a series between the push emptying the window and the push telling the series cap, and
    that series is already in the next window, so the cap has to keep counting it."""
    from litellm.integrations.prometheus_helpers import bounded_prometheus_series_tracker
    from litellm.integrations.prometheus_helpers.bounded_prometheus_series_tracker import (
        BoundedPrometheusSeriesTracker,
        PrometheusSeriesLimits,
    )

    now: Final = [1000.0]
    monkeypatch.setattr(bounded_prometheus_series_tracker.time, "monotonic", lambda: now[0])
    tracker: Final = BoundedPrometheusSeriesTracker()
    limits: Final = PrometheusSeriesLimits(max_series=2, ttl_seconds=None, cleanup_interval_seconds=None)
    counter: Final = Counter("admitted_after_window_emptied", "test", ["key"], registry=CollectorRegistry())

    assert tracker.admit_series(counter, "c", ("pushed",), limits)
    window_emptied_at: Final = 1001.0
    now[0] = 1002.0
    assert tracker.admit_series(counter, "c", ("in-next-window",), limits)
    tracker.forget_metrics(frozenset({"c"}), admitted_before=window_emptied_at)

    assert tracker.admit_series(counter, "c", ("second",), limits), "the pushed series must give its slot back"
    assert not tracker.admit_series(counter, "c", ("third",), limits), "the next window must hold only 2 series"


def test_a_counter_idle_past_the_gauge_ttl_is_still_pushed(
    monkeypatch: pytest.MonkeyPatch, pushing_logger: PushingLogger
) -> None:
    """A pushed-only counter series lives one push window, so the TTL that expires idle gauges must not drop a
    count that has not been pushed yet."""
    from litellm.integrations.prometheus_helpers import bounded_prometheus_series_tracker

    monkeypatch.setattr(litellm, "prometheus_metrics_max_series_per_metric", 5)
    monkeypatch.setattr(litellm, "prometheus_metrics_ttl_seconds", None)
    logger, exporter = pushing_logger("otlp")
    assert logger.otlp_metrics_pusher is not None
    name: Final = "litellm_proxy_total_requests_metric"
    started: Final = time.monotonic()

    logger.litellm_proxy_total_requests_metric.labels(**_label_values(logger, name, hashed_api_key="a")).inc()
    monkeypatch.setattr(bounded_prometheus_series_tracker.time, "monotonic", lambda: started + 7200.0)
    logger.litellm_proxy_total_requests_metric.labels(**_label_values(logger, name, hashed_api_key="b")).inc()
    logger.otlp_metrics_pusher.push()

    assert sorted(attributes["hashed_api_key"] for attributes, _ in _points(exporter.pushes[0], name)) == ["a", "b"]


@pytest.mark.parametrize("mode", ["otlp", "both"])
def test_metrics_created_outside_the_callback_are_pushed_as_deltas_and_current_values(
    mode: str, pushing_logger: PushingLogger
) -> None:
    logger, exporter = pushing_logger(mode)
    in_flight: Final = Gauge("litellm_in_flight_requests", "In flight")
    redis_failures: Final = Counter("litellm_redis_failed_requests", "Failures", ["redis", "error_class"])
    redis_latency: Final = Histogram("litellm_redis_latency", "Latency", ["redis"], buckets=(0.1, 1.0))
    labels: Final = _label_values(logger, "litellm_proxy_total_requests_metric")

    in_flight.set(7)
    redis_failures.labels("redis", "TimeoutError").inc(2)
    redis_latency.labels("redis").observe(0.5)
    logger.litellm_proxy_total_requests_metric.labels(**labels).inc()
    logger.otlp_metrics_pusher.push()
    redis_failures.labels("redis", "TimeoutError").inc()
    logger.otlp_metrics_pusher.push()

    first, second = (
        {m["name"]: m["data"] for m in push["resource_metrics"][0]["scope_metrics"][0]["metrics"]}
        for push in exporter.pushes
    )
    assert _points(exporter.pushes[0], "litellm_in_flight_requests") == [({}, 7.0)]
    assert _points(exporter.pushes[1], "litellm_in_flight_requests") == [({}, 7.0)]
    assert _points(exporter.pushes[0], "litellm_redis_failed_requests") == [
        ({"redis": "redis", "error_class": "TimeoutError"}, 2.0)
    ]
    assert _points(exporter.pushes[1], "litellm_redis_failed_requests") == [
        ({"redis": "redis", "error_class": "TimeoutError"}, 1.0)
    ]
    assert first["litellm_redis_failed_requests"]["aggregation_temporality"] == 1, "delta"
    (latency,) = first["litellm_redis_latency"]["data_points"]
    assert (latency["bucket_counts"], latency["explicit_bounds"], latency["count"]) == ([0, 1, 0], [0.1, 1.0], 1)
    assert first["litellm_redis_latency"]["aggregation_temporality"] == 1, "delta"
    assert "litellm_redis_latency" not in second, "nothing was observed in the second window"
    assert _points(exporter.pushes[0], "litellm_proxy_total_requests_metric") == [(labels, 1.0)], "pushed once"


def test_an_excluded_metric_created_outside_the_callback_is_not_pushed(
    monkeypatch: pytest.MonkeyPatch, pushing_logger: PushingLogger
) -> None:
    monkeypatch.setattr(litellm, "prometheus_exclude_metrics", ["litellm_in_flight_requests"])
    logger, exporter = pushing_logger("otlp")
    Gauge("litellm_in_flight_requests", "In flight").set(7)
    Gauge("litellm_redis_circuit_breaker_state", "State").set(1)
    logger.otlp_metrics_pusher.push()

    assert _points(exporter.pushes[0], "litellm_redis_circuit_breaker_state") == [({}, 1.0)]
    assert _points(exporter.pushes[0], "litellm_in_flight_requests") == []


def _asked_for_the_global_meter_provider() -> None:
    raise AssertionError("a push asked for the global meter provider, which loads and claims it")


@pytest.mark.parametrize(
    ("otel_v2_published_its_meter_provider", "pushed"),
    [(False, [({"destination": "arize", "scope": "tenant"}, 3.0)]), (True, [])],
    ids=["no-otel-v2-meter-exports-them", "the-otel-v2-meter-already-exports-them"],
)
def test_span_export_counters_reach_the_backend_once_whether_or_not_the_otel_v2_meter_exports_them(
    monkeypatch: pytest.MonkeyPatch,
    pushing_logger: PushingLogger,
    otel_v2_published_its_meter_provider: bool,
    pushed: list[tuple[dict, float]],
) -> None:
    monkeypatch.setattr(otel_metrics, "get_meter_provider", _asked_for_the_global_meter_provider)
    monkeypatch.setattr(export_metrics, "_OTEL_METER_EXPORTS_THE_COUNTERS", threading.Event())
    if otel_v2_published_its_meter_provider:
        export_metrics.otel_meter_exports_span_export_counters()
    logger, exporter = pushing_logger("otlp")
    counters: Final = export_metrics.prometheus_export_counters()
    assert counters is not None
    counters.exported.labels(destination="arize", scope="tenant").inc(3)
    Gauge("litellm_in_flight_requests", "In flight").set(7)
    logger.otlp_metrics_pusher.push()

    assert _points(exporter.pushes[0], "litellm_in_flight_requests") == [({}, 7.0)]
    assert _points(exporter.pushes[0], "litellm_otel_spans_exported") == pushed


def test_a_collector_that_fails_to_collect_does_not_stop_the_callback_metrics(pushing_logger: PushingLogger) -> None:
    class BrokenCollector:
        def describe(self) -> list[Metric]:
            return [Metric("litellm_broken", "Broken", "gauge")]

        def collect(self) -> list[Metric]:
            raise RuntimeError("collect failed")

    logger, exporter = pushing_logger("otlp")
    REGISTRY.register(BrokenCollector())
    labels: Final = _label_values(logger, "litellm_proxy_total_requests_metric")

    logger.litellm_proxy_total_requests_metric.labels(**labels).inc()

    assert logger.otlp_metrics_pusher.push()
    assert _points(exporter.pushes[0], "litellm_proxy_total_requests_metric") == [(labels, 1.0)]
