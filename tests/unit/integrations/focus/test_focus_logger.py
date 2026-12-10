from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

import litellm
from litellm import Router
from litellm.integrations.focus.destinations.base import FocusTimeWindow
from litellm.integrations.focus.focus_logger import (
    FocusLogger,
    aligned_windows,
    check_deployment_overrides,
    last_closed_window,
)
from litellm.integrations.focus.overrides import deployment_overrides, deployments_with_overrides
from litellm.integrations.focus.settings import FocusExportSettings
from litellm.integrations.focus.spend_logs_database import FocusSpendLogsDatabase
from litellm.litellm_core_utils import litellm_logging
from litellm.proxy import proxy_server

SPEND_LOGS: FocusExportSettings = FocusExportSettings(source="spend_logs")

FOCUS_LOCK = "cronjob_lock:focus_export_usage_data"
VANTAGE_LOCK = "cronjob_lock:vantage_export_usage_data"


class _InMemoryRedis:
    def __init__(self, locks: dict[str, str]) -> None:
        self.locks = locks
        self.granted: list[tuple[str, str]] = []

    async def async_set_cache(self, key: str, value: str, nx: bool, ttl: int) -> bool:
        if nx and key in self.locks:
            return False
        self.locks[key] = value
        self.granted.append((key, value))
        return True

    async def async_get_cache(self, key: str) -> str | None:
        return self.locks.get(key)

    async def async_delete_cache(self, key: str) -> int:
        return 1 if self.locks.pop(key, None) is not None else 0


@pytest.mark.asyncio
@pytest.mark.parametrize("proxy_logging_registered", [True, False])
async def test_scheduled_focus_export_without_a_redis_lock_runs_until_the_database_boundary(
    monkeypatch: pytest.MonkeyPatch, proxy_logging_registered: bool
) -> None:
    monkeypatch.setattr(proxy_server.proxy_logging_obj.db_spend_update_writer.pod_lock_manager, "redis_cache", None)
    if not proxy_logging_registered:
        monkeypatch.setattr(proxy_server, "proxy_logging_obj", None)
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    logger = FocusLogger(provider="s3", destination_config={"bucket_name": "focus-exports"})

    with pytest.raises(RuntimeError, match="Database not connected"):
        await logger.initialize_focus_export_job()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("locks_before", "locks_after", "granted"),
    [
        pytest.param({}, {}, [(FOCUS_LOCK, "this-pod")], id="lock-free"),
        pytest.param({FOCUS_LOCK: "this-pod"}, {}, [], id="lock-already-held-by-this-pod"),
        pytest.param(
            {VANTAGE_LOCK: "another-pod"},
            {VANTAGE_LOCK: "another-pod"},
            [(FOCUS_LOCK, "this-pod")],
            id="vantage-lock-held-by-another-pod",
        ),
    ],
)
async def test_scheduled_focus_export_runs_under_the_focus_pod_lock_and_releases_it_when_the_export_fails(
    monkeypatch: pytest.MonkeyPatch,
    locks_before: dict[str, str],
    locks_after: dict[str, str],
    granted: list[tuple[str, str]],
) -> None:
    lock_manager = proxy_server.proxy_logging_obj.db_spend_update_writer.pod_lock_manager
    redis = _InMemoryRedis(dict(locks_before))
    monkeypatch.setattr(lock_manager, "redis_cache", redis)
    monkeypatch.setattr(lock_manager, "pod_id", "this-pod")
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    logger = FocusLogger(provider="s3", destination_config={"bucket_name": "focus-exports"})

    with pytest.raises(RuntimeError, match="Database not connected"):
        await logger.initialize_focus_export_job()

    assert redis.locks == locks_after
    assert redis.granted == granted


@pytest.mark.asyncio
async def test_scheduled_focus_export_is_skipped_while_another_pod_holds_the_focus_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lock_manager = proxy_server.proxy_logging_obj.db_spend_update_writer.pod_lock_manager
    redis = _InMemoryRedis({FOCUS_LOCK: "another-pod"})
    monkeypatch.setattr(lock_manager, "redis_cache", redis)
    monkeypatch.setattr(lock_manager, "pod_id", "this-pod")
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    logger = FocusLogger(provider="s3", destination_config={"bucket_name": "focus-exports"})

    await logger.initialize_focus_export_job()

    assert redis.locks == {FOCUS_LOCK: "another-pod"}
    assert redis.granted == []


@pytest.mark.parametrize(("configured", "expected"), ((None, "hourly"), ("DAILY", "daily"), ("interval", "interval")))
def test_daily_source_keeps_the_configured_frequency(configured: str | None, expected: str) -> None:
    assert FocusLogger(frequency=configured).frequency == expected


@pytest.mark.parametrize("granularity", ("daily", "hourly"))
def test_spend_logs_writes_one_file_per_charge_period(monkeypatch: pytest.MonkeyPatch, granularity: str) -> None:
    monkeypatch.delenv("FOCUS_FREQUENCY", raising=False)

    logger = FocusLogger(settings=FocusExportSettings(source="spend_logs", data_granularity=granularity))

    assert logger.frequency == granularity


def test_spend_logs_rejects_a_frequency_that_differs_from_the_granularity() -> None:
    with pytest.raises(ValueError, match="FOCUS_FREQUENCY='hourly'"):
        FocusLogger(frequency="hourly", settings=SPEND_LOGS)


def test_spend_logs_engine_reads_spend_logs_at_the_configured_granularity() -> None:
    settings = FocusExportSettings(source="spend_logs", data_granularity="hourly")
    engine = FocusLogger(settings=settings, destination_config={"bucket_name": "focus-test"})._ensure_engine()

    assert isinstance(engine.database, FocusSpendLogsDatabase)
    assert engine.settings is settings


def test_the_focus_callback_is_configured_from_callback_settings_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm_logging, "_in_memory_loggers", [])
    monkeypatch.setattr(
        litellm, "callback_settings", {"focus": {"source": "spend_logs", "billing_account_id": "acct-1"}}
    )
    monkeypatch.setenv("FOCUS_DATA_GRANULARITY", "hourly")
    monkeypatch.delenv("FOCUS_FREQUENCY", raising=False)

    logger = litellm_logging.build_custom_logger_compatible_class("focus", internal_usage_cache=None, llm_router=None)

    assert isinstance(logger, FocusLogger)
    assert logger.settings.billing is not None
    assert (
        logger.settings.source,
        logger.settings.data_granularity,
        logger.settings.billing.billing_account_id,
        logger.frequency,
    ) == ("spend_logs", "hourly", "acct-1", "hourly")


def _at(day: int, hour: int = 0, minute: int = 0) -> datetime:
    return datetime(2026, 9, day, hour, minute, tzinfo=timezone.utc)


def _bounds(windows: tuple[FocusTimeWindow, ...]) -> list[tuple[datetime, datetime]]:
    return [(window.start_time, window.end_time) for window in windows]


def test_aligned_windows_widen_a_partial_range_to_whole_hours() -> None:
    windows = aligned_windows(
        start_time_utc=_at(10, 10, 30), end_time_utc=_at(10, 12, 15), frequency="hourly", now=_at(20)
    )

    assert _bounds(windows) == [(_at(10, 10), _at(10, 11)), (_at(10, 11), _at(10, 12)), (_at(10, 12), _at(10, 13))]
    assert {window.frequency for window in windows} == {"hourly"}


def test_aligned_windows_do_not_widen_an_end_already_on_a_boundary() -> None:
    windows = aligned_windows(start_time_utc=_at(10), end_time_utc=_at(12), frequency="daily", now=_at(20))

    assert _bounds(windows) == [(_at(10), _at(11)), (_at(11), _at(12))]


def test_aligned_windows_stop_before_the_bucket_still_in_progress() -> None:
    windows = aligned_windows(
        start_time_utc=_at(10, 9), end_time_utc=_at(10, 18), frequency="hourly", now=_at(10, 11, 20)
    )

    assert _bounds(windows) == [(_at(10, 9), _at(10, 10)), (_at(10, 10), _at(10, 11))]


def test_aligned_windows_treat_naive_times_as_utc_and_convert_offsets() -> None:
    windows = aligned_windows(
        start_time_utc=datetime(2026, 9, 10, 2, 0),
        end_time_utc=datetime(2026, 9, 10, 5, 0, tzinfo=timezone(timedelta(hours=2))),
        frequency="hourly",
        now=_at(20),
    )

    assert _bounds(windows) == [(_at(10, 2), _at(10, 3))]


def test_aligned_windows_are_empty_when_the_range_is_still_in_progress() -> None:
    assert (
        aligned_windows(start_time_utc=_at(10, 9), end_time_utc=_at(10, 10), frequency="hourly", now=_at(10, 9, 30))
        == ()
    )


def test_aligned_windows_reject_interval_frequency() -> None:
    with pytest.raises(ValueError, match="FOCUS_FREQUENCY=hourly or daily"):
        aligned_windows(start_time_utc=_at(10), end_time_utc=_at(11), frequency="interval", now=_at(20))


def test_aligned_windows_cap_the_span_at_31_days() -> None:
    with pytest.raises(ValueError, match="limit is 31 days"):
        aligned_windows(
            start_time_utc=datetime(2026, 1, 1, tzinfo=timezone.utc),
            end_time_utc=datetime(2026, 2, 2, tzinfo=timezone.utc),
            frequency="daily",
            now=_at(20),
        )


def test_aligned_windows_allow_a_full_31_day_span() -> None:
    windows = aligned_windows(
        start_time_utc=datetime(2026, 1, 1, tzinfo=timezone.utc),
        end_time_utc=datetime(2026, 2, 1, tzinfo=timezone.utc),
        frequency="daily",
        now=_at(20),
    )

    assert len(windows) == 31


@pytest.mark.parametrize(
    ("frequency", "start", "end"),
    (("hourly", _at(10, 9), _at(10, 10)), ("daily", _at(9), _at(10))),
)
def test_last_closed_window_is_the_bucket_before_now(frequency: str, start: datetime, end: datetime) -> None:
    window = last_closed_window(frequency=frequency, now=_at(10, 10, 20))

    assert (window.start_time, window.end_time, window.frequency) == (start, end, frequency)


class _RecordingFocusLogger(FocusLogger):
    def __init__(self) -> None:
        super().__init__(settings=SPEND_LOGS, destination_config={"bucket_name": "focus-test"})
        self.exported: list[tuple[FocusTimeWindow, int | None]] = []  # mutable-ok: records exports for assertions

    async def _upload_window(self, *, window: FocusTimeWindow, limit: int | None) -> int:
        self.exported.append((window, limit))
        return 0 if window.start_time.day == 11 else 4


@pytest.mark.asyncio
async def test_export_range_exports_each_aligned_window_in_order() -> None:
    logger = _RecordingFocusLogger()

    exports = await logger.export_range(start_time_utc=_at(10, 6), end_time_utc=_at(12, 6), limit=7, now=_at(20))
    windows = tuple(export.window for export in exports)

    assert logger.exported == [(window, 7) for window in windows]
    assert _bounds(windows) == [(_at(10), _at(11)), (_at(11), _at(12)), (_at(12), _at(13))]
    assert [export.rows for export in exports] == [4, 0, 4]


def _router(focus_block: dict[str, str], *, team_id: str | None = None) -> Router:
    return Router(
        model_list=[
            {
                "model_name": "spark",
                "litellm_params": {"model": "hosted_vllm/spark", "api_base": "http://localhost:1"},
                "model_info": {"id": "spark-1", "focus": focus_block, "team_id": team_id},
            }
        ]
    )


def test_a_broken_focus_block_is_ignored_and_does_not_stop_startup() -> None:
    router = _router({"region_id": "on-prem"})

    check_deployment_overrides(SPEND_LOGS, router)
    assert deployment_overrides(router, "spark-1") is None


def test_focus_blocks_without_the_spend_logs_source_are_logged_and_do_not_stop_startup(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level("WARNING", logger="LiteLLM"):
        check_deployment_overrides(FocusExportSettings(), _router({"billed_by": "vendor"}))

    assert "Ignoring model_info.focus on deployments spark-1" in caplog.text


def test_a_team_deployment_cannot_set_focus_columns() -> None:
    router = _router({"billed_by": "vendor", "billing_account_id": "elsewhere"}, team_id="team-1")

    assert (deployment_overrides(router, "spark-1"), deployments_with_overrides(router)) == (None, ())


def test_valid_focus_blocks_are_found_by_deployment() -> None:
    assert deployments_with_overrides(_router({"billed_by": "vendor"})) == ("spark-1",)
