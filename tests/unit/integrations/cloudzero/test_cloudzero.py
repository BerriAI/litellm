import asyncio
import hashlib
import json
import threading
from collections.abc import Callable
from contextlib import suppress
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import polars as pl
import pytest

from litellm.integrations.cloudzero.cloudzero import CloudZeroLogger
from litellm.integrations.cloudzero.cz_stream_api import CloudZeroStreamer
from litellm.integrations.cloudzero.database import LiteLLMDatabase
from litellm.integrations.cloudzero.transform import CBFTransformer


class TestCloudZeroHourlyExport:
    @pytest.mark.asyncio
    async def test_hourly_export(self):
        spend_mock_data = pl.LazyFrame(
            {
                "id": [
                    "09327a4f-fa99-4613-86c5-23efb03640b1",
                    "c7bcec65-0d76-4126-93b6-50fea1cdd2b",
                ],
                "user_id": [
                    "069e8205-8f55-44fd-870b-0c036cab600c",
                    "069e8205-8f55-44fd-870b-0c036cab600c",
                ],
                "date": ["2025-11-01", "2025-11-01"],
                "api_key": [
                    "c1465c9a821f420927b3d81972323fb516745bc93a4a54ceca0ce6ddf6100c39",
                    "c1465c9a821f420927b3d81972323fb516745bc93a4a54ceca0ce6ddf6100c39",
                ],
                "model": ["model_1", "model_2"],
                "model_group": ["model_group_1", "model_group_2"],
                "custom_llm_provider": ["provider_1", "provider_2"],
                "prompt_tokens": [60, 60],
                "completion_tokens": [71, 71],
                "spend": [0.005, 0.005],
                "api_requests": [1, 1],
                "successful_requests": [1, 1],
                "failed_requests": [0, 0],
                "cache_creation_input_tokens": [0, 0],
                "cache_read_input_tokens": [0, 0],
                "created_at": [datetime(2025, 11, 1, 12), datetime(2025, 11, 1, 2)],
                "updated_at": [datetime(2025, 11, 1, 12), datetime(2025, 11, 1, 12)],
            }
        )

        team_mock_data = pl.LazyFrame(
            {
                "team_id": ["a3d6b0bb-098f-4260-81d6-fabae695b622"],
                "team_alias": ["team_1"],
            }
        )
        verification_mock_data = pl.LazyFrame(
            {
                "team_id": ["a3d6b0bb-098f-4260-81d6-fabae695b622"],
                "key_alias": ["key_1"],
                "token": ["sk-test-cloudzero-token-010"],
            }
        )
        user_mock_data = pl.LazyFrame(
            {
                "user_id": ["069e8205-8f55-44fd-870b-0c036cab600c"],
                "user_email": ["user@example.com"],
            }
        )

        with (
            patch.object(
                LiteLLMDatabase, "_ensure_prisma_client"
            ) as mock_prisma_client_getter,
            patch.object(CloudZeroStreamer, "send_batched") as send_batched_mock,
            patch("litellm.integrations.cloudzero.cloudzero.datetime") as mock_datetime,
        ):
            fake_client = MagicMock()
            fake_db = MagicMock()

            async def query_raw_mock(query: str, *params):
                if "sha256(" in query:
                    return []
                start_time_utc = params[0] if len(params) > 0 else None
                end_time_utc = params[1] if len(params) > 1 else None
                limit = params[2] if len(params) > 2 else None

                spend_df = spend_mock_data.collect()
                verification_df = verification_mock_data.collect().rename(
                    {"key_alias": "api_key_alias"}
                )
                team_df = team_mock_data.collect()
                user_df = user_mock_data.collect()

                joined = (
                    spend_df.join(
                        verification_df, left_on="api_key", right_on="token", how="left"
                    )
                    .join(
                        team_df,
                        left_on="team_id",
                        right_on="team_id",
                        how="left",
                        suffix="_team",
                    )
                    .join(
                        user_df,
                        left_on="user_id",
                        right_on="user_id",
                        how="left",
                        suffix="_user",
                    )
                )

                for duplicate_column in ("team_id_team", "user_id_user"):
                    if duplicate_column in joined.columns:
                        joined = joined.drop(duplicate_column)

                if start_time_utc is not None:
                    joined = joined.filter(pl.col("updated_at") >= start_time_utc)
                if end_time_utc is not None:
                    joined = joined.filter(pl.col("updated_at") <= end_time_utc)

                joined = joined.select(
                    [
                        "id",
                        "date",
                        "user_id",
                        "api_key",
                        "model",
                        "model_group",
                        "custom_llm_provider",
                        "prompt_tokens",
                        "completion_tokens",
                        "spend",
                        "api_requests",
                        "successful_requests",
                        "failed_requests",
                        "cache_creation_input_tokens",
                        "cache_read_input_tokens",
                        "created_at",
                        "updated_at",
                        "team_id",
                        "api_key_alias",
                        "team_alias",
                        "user_email",
                    ]
                ).sort(["date", "created_at"], descending=[True, True])

                if limit is not None:
                    joined = joined.head(int(limit))

                return joined

            fake_db.query_raw = AsyncMock(side_effect=query_raw_mock)
            fake_db.litellm_verificationtoken.find_many = AsyncMock(return_value=[])
            fake_db.litellm_deletedverificationtoken.find_many = AsyncMock(return_value=[])
            fake_db.litellm_usertable.find_many = AsyncMock(return_value=[])
            fake_client.db = fake_db
            mock_prisma_client_getter.return_value = fake_client

            mock_datetime.now.return_value = datetime(2025, 11, 1, 12, 0, 1)

            def export_verifier(cbf_data, operation):
                assert operation == "replace_hourly"
                assert len(cbf_data) == 2

            send_batched_mock.side_effect = export_verifier

            logger = CloudZeroLogger(api_key="test", connection_id="test")

            await logger._hourly_usage_data_export()


class TestLiteLLMDatabaseUsageData:
    @pytest.mark.asyncio
    async def test_builds_frame_from_rows_recovered_for_double_hashed_keys(self, monkeypatch: pytest.MonkeyPatch):
        double_hashed = hashlib.sha256(b"sk-hashed-token").hexdigest()
        joined_row = {"api_key": "sk-joined", "api_key_alias": "joined", "team_id": "team-0", "user_email": None, "spend": 0.1}
        dirty_row = {"api_key": double_hashed, "api_key_alias": None, "team_id": None, "user_email": None, "spend": 0.5}

        async def query_raw(query: str, *params):
            if "sha256(" in query:
                return [{"digest": double_hashed, "key_alias": "batch-worker", "team_id": "team-1", "user_id": None}]
            return [joined_row, dirty_row]

        fake_client = MagicMock()
        fake_client.db.query_raw = AsyncMock(side_effect=query_raw)
        db = LiteLLMDatabase()
        monkeypatch.setattr(db, "_ensure_prisma_client", lambda: fake_client)

        result = await db.get_usage_data()

        assert result["api_key_alias"].to_list() == ["joined", "batch-worker"]
        assert result["team_id"].to_list() == ["team-0", "team-1"]


class _FakeCloudZero:
    """Applies the documented rules for replace_hourly and sum, and refuses requests over the size limit."""

    def __init__(self, max_request_bytes: int) -> None:
        self.max_request_bytes = max_request_bytes
        self.records: list[dict[str, str]] = []
        self.requests = 0
        self.on_request: Callable[[], None] = lambda: None

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests += 1
        self.on_request()
        if len(request.content) > self.max_request_bytes:
            return httpx.Response(413)
        drop: Final = json.loads(request.content)
        replaced: Final = (
            {record["time/usage_start"] for record in drop["data"]} if drop["operation"] == "replace_hourly" else set()
        )
        self.records = [r for r in self.records if r["time/usage_start"] not in replaced] + drop["data"]
        return httpx.Response(200)

    def cost(self) -> float:
        return sum(float(record["cost/cost"]) for record in self.records)


class _DailySpendTable:
    """The rows LiteLLM_DailyUserSpend holds, answering the export query the way Postgres does."""

    def __init__(self) -> None:
        self.rows: list[dict[str, object]] = []

    def spend(self, key: str, at: datetime, usd: float) -> None:
        self.rows.append(
            {
                "date": at.date().isoformat(),
                "api_key": key,
                "api_key_alias": key,
                "user_email": "user@example.com",
                "team_id": "team-1",
                "team_alias": "team",
                "model": "gpt-4o",
                "model_group": "gpt-4o",
                "custom_llm_provider": "openai",
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "spend": usd,
                "successful_requests": 1,
                "updated_at": at,
            }
        )

    async def query_raw(
        self, query: str, start: datetime | None, end: datetime | None, limit: int | None = None
    ) -> list[dict[str, object]]:
        updated: Final = [
            row
            for row in self.rows
            if (start is None or row["updated_at"] >= start) and (end is None or row["updated_at"] <= end)
        ]
        dates: Final = {row["date"] for row in updated}
        whole_days: Final = "dus.date IN (SELECT" in query
        return ([row for row in self.rows if row["date"] in dates] if whole_days else updated)[:limit]


@pytest.fixture
def cloudzero(monkeypatch: pytest.MonkeyPatch) -> _FakeCloudZero:
    max_request_bytes: Final = 5_000
    monkeypatch.setattr(
        "litellm.integrations.cloudzero.cz_stream_api.CLOUDZERO_MAX_REQUEST_BYTES", max_request_bytes
    )
    fake: Final = _FakeCloudZero(max_request_bytes)
    client: Final = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **_: client(transport=httpx.MockTransport(fake.handle)))
    return fake


@pytest.fixture
def table(monkeypatch: pytest.MonkeyPatch) -> _DailySpendTable:
    daily_spend: Final = _DailySpendTable()
    monkeypatch.setattr(
        LiteLLMDatabase, "_ensure_prisma_client", lambda _: SimpleNamespace(db=SimpleNamespace(query_raw=daily_spend.query_raw))
    )
    return daily_spend


async def _run_hourly_job(monkeypatch: pytest.MonkeyPatch, now: datetime) -> None:
    clock: Final = MagicMock()
    clock.now.return_value = now
    monkeypatch.setattr("litellm.integrations.cloudzero.cloudzero.datetime", clock)
    await CloudZeroLogger(api_key="test", connection_id="test")._hourly_usage_data_export()


@pytest.mark.asyncio
async def test_hourly_export_keeps_the_earlier_spend_of_keys_that_went_quiet(
    monkeypatch: pytest.MonkeyPatch, cloudzero: _FakeCloudZero, table: _DailySpendTable
) -> None:
    day: Final = datetime(2026, 10, 5, tzinfo=timezone.utc)
    table.spend("morning", day + timedelta(hours=9, minutes=30), 100.0)
    await _run_hourly_job(monkeypatch, day + timedelta(hours=10))
    table.spend("afternoon", day + timedelta(hours=15, minutes=30), 1.0)
    await _run_hourly_job(monkeypatch, day + timedelta(hours=16))

    assert cloudzero.cost() == 101.0


@pytest.mark.asyncio
async def test_a_day_larger_than_one_request_arrives_whole_and_only_once(
    monkeypatch: pytest.MonkeyPatch, cloudzero: _FakeCloudZero, table: _DailySpendTable
) -> None:
    at: Final = datetime(2026, 10, 5, 9, 30, tzinfo=timezone.utc)
    for number in range(25):
        table.spend(f"key-{number}", at, 1.0)

    for hour in (10, 11):
        await _run_hourly_job(monkeypatch, at.replace(hour=hour, minute=0))
        assert cloudzero.cost() == 25.0
    assert cloudzero.requests > 2


@pytest.mark.asyncio
async def test_a_sum_export_of_a_window_sends_only_the_rows_updated_in_it(
    cloudzero: _FakeCloudZero, table: _DailySpendTable
) -> None:
    day: Final = datetime(2026, 10, 5, tzinfo=timezone.utc)
    table.spend("morning", day + timedelta(hours=9), 100.0)
    table.spend("afternoon", day + timedelta(hours=15), 1.0)

    await CloudZeroLogger(api_key="test", connection_id="test").export_usage_data(
        operation="sum", start_time_utc=day + timedelta(hours=14), end_time_utc=day + timedelta(hours=16)
    )

    assert cloudzero.cost() == 1.0


@pytest.mark.asyncio
async def test_the_proxy_keeps_serving_while_an_export_is_transformed_and_sent(
    monkeypatch: pytest.MonkeyPatch, cloudzero: _FakeCloudZero, table: _DailySpendTable
) -> None:
    loop: Final = asyncio.get_running_loop()
    served: Final[list[bool]] = []

    def another_request_is_served() -> None:
        answered: Final = threading.Event()
        loop.call_soon_threadsafe(answered.set)
        served.append(answered.wait(timeout=2))

    transform: Final = CBFTransformer.transform

    def watched_transform(self: CBFTransformer, data: pl.DataFrame) -> pl.DataFrame:
        another_request_is_served()
        return transform(self, data)

    monkeypatch.setattr(CBFTransformer, "transform", watched_transform)
    cloudzero.on_request = another_request_is_served
    table.spend("morning", datetime(2026, 10, 5, 9, 30, tzinfo=timezone.utc), 1.0)

    await CloudZeroLogger(api_key="test", connection_id="test").export_usage_data()

    assert served == [True, True]


@pytest.mark.asyncio
async def test_two_exports_at_once_do_not_double_a_day_larger_than_one_request(
    cloudzero: _FakeCloudZero, table: _DailySpendTable
) -> None:
    for number in range(25):
        table.spend(f"key-{number}", datetime(2026, 10, 5, 9, 30, tzinfo=timezone.utc), 1.0)
    both_sending: Final = threading.Barrier(2)

    def wait_for_the_other_export() -> None:
        with suppress(threading.BrokenBarrierError):
            both_sending.wait(timeout=0.3)

    cloudzero.on_request = wait_for_the_other_export

    await asyncio.gather(
        *(CloudZeroLogger(api_key="test", connection_id="test").export_usage_data() for _ in range(2))
    )

    assert cloudzero.cost() == 25.0
