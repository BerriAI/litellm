import csv
import io
from datetime import datetime, timezone
from typing import Final

import polars as pl
import pytest

from litellm.integrations.focus.destinations import FocusTimeWindow
from litellm.integrations.focus.focus_logger import FocusLogger
from litellm.proxy import proxy_server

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


class _DailySpendTable:
    """One running total per key and day, read the way FocusLiteLLMDatabase reads it."""

    def __init__(self) -> None:
        self.rows: dict[tuple[str, str], tuple[float, datetime]] = {}

    def spend(self, key: str, at: datetime, usd: float) -> None:
        identity: Final = (at.date().isoformat(), key)
        self.rows[identity] = (self.rows.get(identity, (0.0, at))[0] + usd, at)

    def total(self) -> float:
        return sum(spend for spend, _ in self.rows.values())

    async def get_usage_data(
        self,
        *,
        limit: int | None = None,
        start_time_utc: datetime | None = None,
        end_time_utc: datetime | None = None,
        whole_days: bool = False,
    ) -> pl.DataFrame:
        updated: Final = [
            identity
            for identity, (_, at) in self.rows.items()
            if (start_time_utc is None or at >= start_time_utc) and (end_time_utc is None or at <= end_time_utc)
        ]
        days: Final = {day for day, _ in updated}
        picked: Final = [identity for identity in self.rows if identity[0] in days] if whole_days else updated
        return pl.DataFrame(
            [
                {
                    "date": day,
                    "api_key": key,
                    "api_key_alias": key,
                    "team_id": None,
                    "team_alias": None,
                    "model": "gpt-4o",
                    "model_group": "gpt-4o",
                    "custom_llm_provider": "openai",
                    "spend": self.rows[(day, key)][0],
                    "api_requests": 1,
                }
                for day, key in picked[:limit]
            ]
        )


class _Bucket:
    """Keeps the last content written under each name, as S3, GCS, and Vantage do."""

    def __init__(self, refused_days: tuple[str, ...] = ()) -> None:
        self.files: dict[str, bytes] = {}
        self.refused_days = refused_days

    async def deliver(self, *, content: bytes, time_window: FocusTimeWindow, filename: str) -> None:
        if time_window.start_time.date().isoformat() in self.refused_days:
            raise RuntimeError("upload refused")
        self.files[filename] = content

    def billed(self) -> float:
        return sum(
            float(row["BilledCost"])
            for content in self.files.values()
            for row in csv.DictReader(io.StringIO(content.decode()))
        )


def _logger(table: _DailySpendTable, bucket: _Bucket, frequency: str) -> FocusLogger:
    logger: Final = FocusLogger(
        provider="s3",
        export_format="csv",
        frequency=frequency,
        interval_seconds=3600,
        destination_config={"bucket_name": "b"},
    )
    engine: Final = logger._ensure_engine()
    engine.database = table
    engine.destination = bucket
    return logger


def _at(day: int, hour: int, minute: int) -> datetime:
    return datetime(2026, 10, day, hour, minute, tzinfo=timezone.utc)


@pytest.mark.asyncio
@pytest.mark.parametrize("frequency", ["hourly", "interval"])
async def test_scheduled_exports_of_one_day_add_up_to_the_spend_of_that_day(frequency: str) -> None:
    table: Final = _DailySpendTable()
    bucket: Final = _Bucket()
    logger: Final = _logger(table, bucket, frequency)

    for hour, key in ((9, "quiet"), (9, "busy"), (10, "busy"), (11, "busy"), (12, "busy")):
        table.spend(key, _at(5, hour, 30), 1.0)
        await logger._export_window(window=logger._compute_time_window(_at(5, hour + 1, 5)), limit=None)
        assert bucket.billed() == table.total()


@pytest.mark.asyncio
async def test_spend_written_after_midnight_updates_the_file_of_the_day_it_belongs_to() -> None:
    table: Final = _DailySpendTable()
    bucket: Final = _Bucket()
    logger: Final = _logger(table, bucket, "hourly")

    table.spend("early", _at(5, 9, 30), 1.0)
    await logger._export_window(window=logger._compute_time_window(_at(5, 10, 5)), limit=None)
    table.rows[("2026-10-05", "late")] = (2.0, _at(6, 0, 1))
    table.spend("next-day", _at(6, 0, 30), 4.0)
    await logger._export_window(window=logger._compute_time_window(_at(6, 1, 5)), limit=None)

    assert set(bucket.files) == {
        "usage_20261005T000000Z_20261006T000000Z.csv",
        "usage_20261006T000000Z_20261007T000000Z.csv",
    }
    assert bucket.billed() == 7.0


@pytest.mark.asyncio
async def test_a_full_export_replaces_the_files_of_the_scheduled_exports() -> None:
    table: Final = _DailySpendTable()
    bucket: Final = _Bucket()
    logger: Final = _logger(table, bucket, "hourly")

    for day in (5, 6):
        table.spend("key", _at(day, 9, 30), 1.0)
        await logger._export_window(window=logger._compute_time_window(_at(day, 10, 5)), limit=None)
    await logger.export_usage_data()

    assert bucket.billed() == table.total()


@pytest.mark.asyncio
async def test_a_limited_export_leaves_the_full_day_files_alone() -> None:
    table: Final = _DailySpendTable()
    bucket: Final = _Bucket()
    logger: Final = _logger(table, bucket, "hourly")

    table.spend("a", _at(5, 9, 10), 1.0)
    table.spend("b", _at(5, 9, 20), 2.0)
    await logger._export_window(window=logger._compute_time_window(_at(5, 10, 5)), limit=None)
    full_day: Final = dict(bucket.files)
    await logger.export_usage_data(limit=1)
    await logger.export_usage_data(limit=1, start_time_utc=_at(5, 9, 0), end_time_utc=_at(5, 10, 0))

    assert {name: bucket.files[name] for name in full_day} == full_day


@pytest.mark.asyncio
async def test_a_day_that_fails_to_upload_is_reported_without_blocking_the_other_days() -> None:
    table: Final = _DailySpendTable()
    bucket: Final = _Bucket(refused_days=("2026-10-05",))
    logger: Final = _logger(table, bucket, "hourly")

    table.spend("key", _at(5, 9, 30), 1.0)
    table.spend("key", _at(6, 9, 30), 2.0)
    with pytest.raises(RuntimeError, match="upload refused"):
        await logger.export_usage_data()

    assert bucket.billed() == 2.0
