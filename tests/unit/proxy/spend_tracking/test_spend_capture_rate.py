import json
from collections.abc import Mapping
from datetime import date, datetime, timezone
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from pydantic import ValidationError

from litellm.constants import (
    SPEND_CAPTURE_RATE_CHECK_JOB_ID,
    SPEND_CAPTURE_RATE_DOCS_URL,
    SPEND_CAPTURE_RATE_MAX_RANGE_DAYS,
    SPEND_CAPTURE_RATE_MAX_SETTLE_DAYS,
)
from litellm.cost.billing.anthropic import ANTHROPIC_ADMIN_KEY_ENV_VAR
from litellm.cost.billing.openai import OPENAI_ADMIN_API_BASE_ENV_VAR, OPENAI_ADMIN_KEY_ENV_VAR
from litellm.proxy.spend_tracking.spend_capture_rate import (
    AZURE_BILLED_LITELLM_PROVIDERS,
    BEDROCK_BILLED_LITELLM_PROVIDERS,
    VERTEX_AI_BILLED_LITELLM_PROVIDERS,
    AwsBillingTransport,
    AzureBillingScope,
    AzureBillingTransport,
    BedrockBillingScope,
    GcpBillingScope,
    GcpBillingTransport,
    ProviderBillingCredentialMissing,
    ProviderBillingRequestFailed,
    alert_message,
    bill_scope,
    capture_rate_report,
    compute_capture_rate,
    run_scheduled_spend_capture_rate_check,
    run_spend_capture_rate_check,
)
from litellm.types.proxy.spend_capture_rate import CaptureRateReport, SpendCaptureRateCheckSettings

_ADMIN_KEY: Final = "sk-admin-test"


def _utc_midnight(day: str) -> int:
    return int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp())


def _bucket(day: str, *amounts: float) -> dict[str, object]:
    return {
        "object": "bucket",
        "start_time": _utc_midnight(day),
        "end_time": _utc_midnight(day) + 86400,
        "results": [
            {"object": "organization.costs.result", "amount": {"value": amount, "currency": "usd"}, "line_item": None}
            for amount in amounts
        ],
    }


class _FakeCostsApi:
    """Serves ``pages`` in order and records every request it saw."""

    def __init__(self, *pages: dict[str, object] | httpx.Response) -> None:
        self.responses = [
            page if isinstance(page, httpx.Response) else httpx.Response(200, json=page) for page in pages
        ]
        self.calls: list[tuple[str, Mapping[str, object], Mapping[str, str]]] = []

    async def __call__(self, url: str, params: Mapping[str, object], headers: Mapping[str, str]) -> httpx.Response:
        self.calls.append((url, dict(params), dict(headers)))
        return self.responses[len(self.calls) - 1]


def _page(*buckets: dict[str, object], next_page: str | None = None) -> dict[str, object]:
    return {"object": "page", "data": list(buckets), "has_more": next_page is not None, "next_page": next_page}


_UNFILTERED_OPENAI_SCOPE: Final = bill_scope(
    "openai",
    openai_project_ids=(),
    anthropic_workspace_ids=(),
    bedrock_scope=BedrockBillingScope(),
    azure_scope=AzureBillingScope(),
    gcp_scope=GcpBillingScope(),
)


def _fake_prisma(rows: list[dict[str, object]]) -> MagicMock:
    prisma: Final = MagicMock()
    prisma.db.query_raw = AsyncMock(return_value=rows)
    return prisma


class _FakeSpendDb:
    """Serves LiteLLM's tracked spend from ``captured`` and keeps the stored bill in ``bill``, as the two tables do."""

    def __init__(self, captured: Mapping[str, float], bill: Mapping[tuple[str, str], float] | None = None) -> None:
        self.captured = dict(captured)
        self.bill = dict(bill or {})
        self.scopes = dict.fromkeys(self.bill, _UNFILTERED_OPENAI_SCOPE)

    async def query_raw(self, query: str, *args: object) -> list[dict[str, object]]:
        if "LiteLLM_ProviderDailyBilledSpend" not in query:
            return [{"date": day, "spend": spend} for day, spend in self.captured.items()]
        provider, start, end, scope = args
        return [
            {"date": day, "spend": spend}
            for (stored_provider, day), spend in self.bill.items()
            if stored_provider == provider
            and str(start) <= day <= str(end)
            and self.scopes[(stored_provider, day)] == scope
        ]

    async def execute_raw(self, query: str, provider: str, days: list[str], spends: list[float], scope: str) -> int:
        assert "LiteLLM_ProviderDailyBilledSpend" in query, query
        self.bill = {**self.bill, **{(provider, day): spend for day, spend in zip(days, spends, strict=True)}}
        self.scopes = {**self.scopes, **{(provider, day): scope for day in days}}
        return len(days)


def _spend_prisma(db: _FakeSpendDb) -> MagicMock:
    prisma: Final = MagicMock()
    prisma.db = db
    return prisma


def test_capture_rate_covers_every_day_in_the_range_and_flags_the_threshold():
    report = compute_capture_rate(
        provider="openai",
        start_date=date(2026, 9, 20),
        end_date=date(2026, 9, 22),
        captured_by_day={"2026-09-20": 8.0, "2026-09-22": 1.0},
        billed_by_day={"2026-09-20": 10.0, "2026-09-21": 5.0},
        threshold=0.9,
    )

    assert [day.date for day in report.days] == ["2026-09-20", "2026-09-21", "2026-09-22"]
    assert [day.capture_rate for day in report.days] == [0.8, 0.0, None]
    assert report.captured_spend == 9.0
    assert report.provider_spend == 15.0
    assert report.capture_rate == 0.6
    assert report.below_threshold is True


def test_capture_rate_at_or_above_the_threshold_is_not_flagged_and_a_zero_bill_has_no_rate():
    healthy = compute_capture_rate(
        provider="openai",
        start_date=date(2026, 9, 20),
        end_date=date(2026, 9, 20),
        captured_by_day={"2026-09-20": 9.5},
        billed_by_day={"2026-09-20": 10.0},
        threshold=0.9,
    )
    over = compute_capture_rate(
        provider="openai",
        start_date=date(2026, 9, 20),
        end_date=date(2026, 9, 20),
        captured_by_day={"2026-09-20": 12.0},
        billed_by_day={"2026-09-20": 10.0},
        threshold=0.9,
    )
    unbilled = compute_capture_rate(
        provider="openai",
        start_date=date(2026, 9, 20),
        end_date=date(2026, 9, 20),
        captured_by_day={"2026-09-20": 3.0},
        billed_by_day={},
        threshold=0.9,
    )

    assert (healthy.capture_rate, healthy.below_threshold) == (0.95, False)
    assert (over.capture_rate, over.below_threshold) == (1.2, False)
    assert (unbilled.capture_rate, unbilled.below_threshold) == (None, False)
    assert alert_message(healthy) is None
    assert alert_message(over) is None
    assert alert_message(unbilled) is None


def test_alert_messages_name_the_cause_and_link_the_docs():
    below = compute_capture_rate(
        provider="openai",
        start_date=date(2026, 9, 14),
        end_date=date(2026, 9, 20),
        captured_by_day={"2026-09-14": 700.0},
        billed_by_day={"2026-09-14": 1000.0},
        threshold=0.9,
    )

    below_message = alert_message(below)
    missing_message = alert_message(ProviderBillingCredentialMissing("openai", OPENAI_ADMIN_KEY_ENV_VAR))
    failed_message = alert_message(ProviderBillingRequestFailed("openai", "HTTP 401: nope"))

    assert below_message is not None and "70.0%" in below_message and "90%" in below_message
    assert "$700.00" in below_message and "$1,000.00" in below_message
    assert "2026-09-14 to 2026-09-20" in below_message
    assert missing_message is not None and OPENAI_ADMIN_KEY_ENV_VAR in missing_message
    assert failed_message is not None and "HTTP 401: nope" in failed_message
    assert all(SPEND_CAPTURE_RATE_DOCS_URL in m for m in (below_message, missing_message, failed_message))


def test_a_rate_over_the_upper_threshold_is_flagged_and_alerts_only_when_one_is_set():
    window = {
        "provider": "openai",
        "start_date": date(2026, 9, 14),
        "end_date": date(2026, 9, 20),
        "captured_by_day": {"2026-09-14": 1200.0},
        "billed_by_day": {"2026-09-14": 1000.0},
        "threshold": 0.9,
    }
    unbounded = compute_capture_rate(**window)
    inside = compute_capture_rate(**window, upper_threshold=1.2)
    over = compute_capture_rate(**window, upper_threshold=1.1)

    assert (unbounded.above_threshold, inside.above_threshold, over.above_threshold) == (False, False, True)
    assert alert_message(unbounded) is None
    assert alert_message(inside) is None
    over_message = alert_message(over)
    assert over_message is not None and "120.0%" in over_message and "over the 110%" in over_message
    assert "$1,200.00" in over_message and "$1,000.00" in over_message
    assert SPEND_CAPTURE_RATE_DOCS_URL in over_message


@pytest.mark.asyncio
async def test_check_leaves_out_the_unsettled_days_and_alerts_over_the_upper_threshold(monkeypatch):
    monkeypatch.setenv(OPENAI_ADMIN_KEY_ENV_VAR, _ADMIN_KEY)
    monkeypatch.setenv(OPENAI_ADMIN_API_BASE_ENV_VAR, "https://gov.example.test/v1")
    api = _FakeCostsApi(_page(_bucket("2026-09-19", 100.0), _bucket("2026-09-20", 100.0)))
    prisma = _fake_prisma([{"date": "2026-09-19", "spend": 150.0}, {"date": "2026-09-20", "spend": 150.0}])
    alert: Final = AsyncMock()

    (report,) = await run_spend_capture_rate_check(
        prisma,
        SpendCaptureRateCheckSettings(lookback_days=2, settle_days=3, upper_threshold=1.25),
        alert=alert,
        publish=MagicMock(),
        today=date(2026, 9, 23),
        http_get=api,
    )

    assert isinstance(report, CaptureRateReport)
    assert (report.start_date, report.end_date) == ("2026-09-19", "2026-09-20")
    assert api.calls[0][0] == "https://gov.example.test/v1/organization/costs"
    assert api.calls[0][1]["end_time"] == _utc_midnight("2026-09-21")
    assert prisma.db.query_raw.await_args.args[1:3] == ("2026-09-19", "2026-09-20")
    alert.assert_awaited_once()
    assert "150.0%" in alert.await_args.args[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("configured", "alerts"),
    [({}, 1), ({"upper_threshold": None}, 0), ({"upper_threshold": 1.3}, 0)],
    ids=["default", "off", "raised"],
)
async def test_check_alerts_over_110_percent_unless_the_upper_threshold_is_off_or_raised(
    monkeypatch, configured, alerts
):
    monkeypatch.setenv(OPENAI_ADMIN_KEY_ENV_VAR, _ADMIN_KEY)
    api = _FakeCostsApi(_page(_bucket("2026-09-20", 100.0)))
    alert: Final = AsyncMock()

    (report,) = await run_spend_capture_rate_check(
        _fake_prisma([{"date": "2026-09-20", "spend": 120.0}]),
        SpendCaptureRateCheckSettings.model_validate({"lookback_days": 1, **configured}),
        alert=alert,
        publish=MagicMock(),
        today=date(2026, 9, 23),
        http_get=api,
    )

    assert isinstance(report, CaptureRateReport)
    assert report.capture_rate == 1.2
    assert alert.await_count == alerts, alert.await_args_list


@pytest.mark.asyncio
async def test_check_reads_the_closed_window_before_today_and_publishes_the_rate(monkeypatch):
    monkeypatch.setenv(OPENAI_ADMIN_KEY_ENV_VAR, _ADMIN_KEY)
    api = _FakeCostsApi(_page(_bucket("2026-09-21", 100.0), _bucket("2026-09-22", 100.0)))
    prisma = _fake_prisma([{"date": "2026-09-21", "spend": 95.0}, {"date": "2026-09-22", "spend": 91.0}])
    alert: Final = AsyncMock()
    publish = MagicMock()

    results = await run_spend_capture_rate_check(
        prisma,
        SpendCaptureRateCheckSettings(lookback_days=2, settle_days=1, threshold=0.9),
        alert=alert,
        publish=publish,
        today=date(2026, 9, 23),
        http_get=api,
    )

    (report,) = results
    assert isinstance(report, CaptureRateReport)
    assert (report.start_date, report.end_date) == ("2026-09-21", "2026-09-22")
    assert report.capture_rate == 0.93
    publish.assert_called_once_with("openai", 0.93)
    alert.assert_not_awaited()
    assert api.calls[0][1]["start_time"] == _utc_midnight("2026-09-21")
    assert api.calls[0][1]["end_time"] == _utc_midnight("2026-09-23")
    sql, start, end, providers = prisma.db.query_raw.await_args.args
    assert (start, end) == ("2026-09-21", "2026-09-22")
    assert set(providers) == {"openai", "text-completion-openai"}
    assert '"LiteLLM_DailyUserSpend"' in sql


@pytest.mark.asyncio
async def test_check_alerts_under_the_threshold_and_still_publishes_the_rate(monkeypatch):
    monkeypatch.setenv(OPENAI_ADMIN_KEY_ENV_VAR, _ADMIN_KEY)
    api = _FakeCostsApi(_page(_bucket("2026-09-22", 200.0)))
    prisma = _fake_prisma([{"date": "2026-09-22", "spend": 50.0}])
    alert: Final = AsyncMock()
    publish = MagicMock()

    await run_spend_capture_rate_check(
        prisma,
        SpendCaptureRateCheckSettings(lookback_days=1, settle_days=1),
        alert=alert,
        publish=publish,
        today=date(2026, 9, 23),
        http_get=api,
    )

    publish.assert_called_once_with("openai", 0.25)
    alert.assert_awaited_once()
    assert "25.0%" in alert.await_args.args[0]


@pytest.mark.asyncio
async def test_check_alerts_on_a_missing_admin_key_and_publishes_nothing(monkeypatch):
    monkeypatch.delenv(OPENAI_ADMIN_KEY_ENV_VAR, raising=False)
    api = _FakeCostsApi()
    prisma = _fake_prisma([])
    alert: Final = AsyncMock()
    publish = MagicMock()

    (result,) = await run_spend_capture_rate_check(
        prisma,
        SpendCaptureRateCheckSettings(settle_days=1),
        alert=alert,
        publish=publish,
        today=date(2026, 9, 23),
        http_get=api,
    )

    assert result == ProviderBillingCredentialMissing("openai", OPENAI_ADMIN_KEY_ENV_VAR)
    publish.assert_called_once_with("openai", None)
    alert.assert_awaited_once()
    assert api.calls == []
    prisma.db.query_raw.assert_not_awaited()


@pytest.mark.asyncio
async def test_check_alerts_on_an_unreadable_bill_and_publishes_no_rate(monkeypatch):
    monkeypatch.setenv(OPENAI_ADMIN_KEY_ENV_VAR, _ADMIN_KEY)
    api = _FakeCostsApi(httpx.Response(401, json={"error": {"message": "Incorrect API key provided"}}))
    prisma = _fake_prisma([{"date": "2026-09-22", "spend": 5.0}])
    alert: Final = AsyncMock()
    publish = MagicMock()

    (result,) = await run_spend_capture_rate_check(
        prisma,
        SpendCaptureRateCheckSettings(settle_days=1),
        alert=alert,
        publish=publish,
        today=date(2026, 9, 23),
        http_get=api,
    )

    assert result == ProviderBillingRequestFailed("openai", "HTTP 401: " + api.responses[0].text[:300])
    publish.assert_called_once_with("openai", None)
    alert.assert_awaited_once()
    assert "HTTP 401" in alert.await_args.args[0]
    prisma.db.query_raw.assert_not_awaited()


@pytest.mark.asyncio
async def test_check_publishes_no_rate_when_the_provider_billed_nothing(monkeypatch):
    monkeypatch.setenv(OPENAI_ADMIN_KEY_ENV_VAR, _ADMIN_KEY)
    api = _FakeCostsApi(_page())
    prisma = _fake_prisma([{"date": "2026-09-22", "spend": 5.0}])
    publish = MagicMock()
    alert: Final = AsyncMock()

    (report,) = await run_spend_capture_rate_check(
        prisma,
        SpendCaptureRateCheckSettings(lookback_days=1),
        alert=alert,
        publish=publish,
        today=date(2026, 9, 23),
        http_get=api,
    )

    assert isinstance(report, CaptureRateReport) and report.capture_rate is None
    publish.assert_called_once_with("openai", None)
    alert.assert_not_awaited()


def _pod_lock(acquired: bool) -> MagicMock:
    lock = MagicMock()
    lock.redis_cache = MagicMock()
    lock.redis_cache.async_get_cache = AsyncMock(return_value="other-pod")
    lock.get_redis_lock_key = MagicMock(return_value="lock-key")
    lock.acquire_lock = AsyncMock(return_value=acquired)
    lock.release_lock = AsyncMock()
    return lock


async def _scheduled_run(
    lock: MagicMock, monkeypatch, *, captured: float, prisma: MagicMock | None = None
) -> tuple[AsyncMock, MagicMock]:
    monkeypatch.setenv(OPENAI_ADMIN_KEY_ENV_VAR, _ADMIN_KEY)
    alert: Final = AsyncMock()
    publish = MagicMock()
    await run_scheduled_spend_capture_rate_check(
        prisma or _fake_prisma([{"date": "2026-09-22", "spend": captured}]),
        SpendCaptureRateCheckSettings(lookback_days=1, settle_days=1),
        pod_lock_manager=lock,
        alert=alert,
        publish=publish,
        today=date(2026, 9, 23),
        http_get=_FakeCostsApi(_page(_bucket("2026-09-22", 200.0))),
    )
    return alert, publish


async def _scheduled_run_under_threshold(lock: MagicMock, monkeypatch) -> tuple[AsyncMock, MagicMock]:
    return await _scheduled_run(lock, monkeypatch, captured=50.0)


@pytest.mark.asyncio
async def test_a_healthy_scheduled_check_publishes_and_never_touches_the_alert_lock(monkeypatch):
    lock = _pod_lock(acquired=False)

    alert, publish = await _scheduled_run(lock, monkeypatch, captured=190.0)

    publish.assert_called_once_with("openai", 0.95)
    alert.assert_not_awaited()
    lock.acquire_lock.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_scheduled_check_that_fails_never_claims_the_alert_window(monkeypatch):
    lock = _pod_lock(acquired=True)
    prisma: Final = MagicMock()
    prisma.db.query_raw = AsyncMock(side_effect=RuntimeError("database gone"))

    with pytest.raises(RuntimeError, match="database gone"):
        await _scheduled_run(lock, monkeypatch, captured=0.0, prisma=prisma)

    lock.acquire_lock.assert_not_awaited()


@pytest.mark.asyncio
async def test_scheduled_check_publishes_but_stays_quiet_when_another_pod_holds_the_alert_window(monkeypatch):
    lock = _pod_lock(acquired=False)

    alert, publish = await _scheduled_run_under_threshold(lock, monkeypatch)

    publish.assert_called_once_with("openai", 0.25)
    alert.assert_not_awaited()
    lock.release_lock.assert_not_awaited()


@pytest.mark.asyncio
async def test_scheduled_check_alerts_and_keeps_the_lock_until_it_expires_when_it_wins(monkeypatch):
    lock = _pod_lock(acquired=True)

    alert, publish = await _scheduled_run_under_threshold(lock, monkeypatch)

    lock.acquire_lock.assert_awaited_once_with(cronjob_id=SPEND_CAPTURE_RATE_CHECK_JOB_ID, ttl=900)
    lock.release_lock.assert_not_awaited()
    publish.assert_called_once_with("openai", 0.25)
    alert.assert_awaited_once()


@pytest.mark.asyncio
async def test_scheduled_check_alerts_when_the_lock_cannot_be_acquired_or_read(monkeypatch):
    lock = _pod_lock(acquired=False)
    lock.redis_cache.async_get_cache = AsyncMock(side_effect=ConnectionError("redis down"))

    alert, publish = await _scheduled_run_under_threshold(lock, monkeypatch)

    publish.assert_called_once_with("openai", 0.25)
    alert.assert_awaited_once()


@pytest.mark.asyncio
async def test_scheduled_check_alerts_without_a_lock_manager(monkeypatch):
    lock = _pod_lock(acquired=False)
    lock.redis_cache = None

    alert, publish = await _scheduled_run_under_threshold(lock, monkeypatch)

    lock.acquire_lock.assert_not_awaited()
    publish.assert_called_once_with("openai", 0.25)
    alert.assert_awaited_once()


def test_settings_reject_typos_and_out_of_range_values():
    with pytest.raises(ValidationError, match="threshhold"):
        SpendCaptureRateCheckSettings.model_validate({"threshhold": 0.9})
    with pytest.raises(ValidationError, match="threshold"):
        SpendCaptureRateCheckSettings.model_validate({"threshold": 1.5})
    with pytest.raises(ValidationError, match="providers"):
        SpendCaptureRateCheckSettings.model_validate({"providers": []})
    with pytest.raises(ValidationError, match="providers"):
        SpendCaptureRateCheckSettings.model_validate({"providers": ["cohere"]})
    with pytest.raises(ValidationError, match="lookback_days"):
        SpendCaptureRateCheckSettings.model_validate({"lookback_days": SPEND_CAPTURE_RATE_MAX_RANGE_DAYS + 1})
    with pytest.raises(ValidationError, match="upper_threshold"):
        SpendCaptureRateCheckSettings.model_validate({"upper_threshold": 1.0})
    with pytest.raises(ValidationError, match="settle_days"):
        SpendCaptureRateCheckSettings.model_validate({"settle_days": 0})
    with pytest.raises(ValidationError, match="settle_days"):
        SpendCaptureRateCheckSettings.model_validate({"settle_days": SPEND_CAPTURE_RATE_MAX_SETTLE_DAYS + 1})
    parsed = SpendCaptureRateCheckSettings.model_validate(
        json.loads('{"providers": ["openai"], "threshold": 0.8, "lookback_days": 3, "openai_project_ids": ["p"]}')
    )
    assert (parsed.threshold, parsed.lookback_days, parsed.openai_project_ids) == (0.8, 3, ("p",))


@pytest.mark.asyncio
async def test_check_leaves_out_the_latest_three_days_by_default(monkeypatch):
    monkeypatch.setenv(OPENAI_ADMIN_KEY_ENV_VAR, _ADMIN_KEY)

    (report,) = await run_spend_capture_rate_check(
        _fake_prisma([{"date": "2026-09-20", "spend": 100.0}]),
        SpendCaptureRateCheckSettings(lookback_days=1),
        alert=AsyncMock(),
        publish=MagicMock(),
        today=date(2026, 9, 23),
        http_get=_FakeCostsApi(_page(_bucket("2026-09-20", 100.0))),
    )

    assert isinstance(report, CaptureRateReport)
    assert (report.start_date, report.end_date) == ("2026-09-20", "2026-09-20")


@pytest.mark.asyncio
async def test_check_stores_every_day_of_the_bill_it_read_including_days_with_no_charge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(OPENAI_ADMIN_KEY_ENV_VAR, _ADMIN_KEY)
    db: Final = _FakeSpendDb({"2026-09-20": 90.0}, bill={("openai", "2026-09-20"): 1.0})

    await run_spend_capture_rate_check(
        _spend_prisma(db),
        SpendCaptureRateCheckSettings(lookback_days=2, settle_days=1),
        alert=AsyncMock(),
        publish=MagicMock(),
        today=date(2026, 9, 21),
        http_get=_FakeCostsApi(_page(_bucket("2026-09-20", 100.0))),
    )

    assert db.bill == {("openai", "2026-09-19"): 0.0, ("openai", "2026-09-20"): 100.0}


@pytest.mark.asyncio
async def test_check_stores_nothing_when_the_bill_cannot_be_read(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(OPENAI_ADMIN_KEY_ENV_VAR, raising=False)
    db: Final = _FakeSpendDb({"2026-09-20": 90.0})

    await run_spend_capture_rate_check(
        _spend_prisma(db),
        SpendCaptureRateCheckSettings(lookback_days=1, settle_days=1),
        alert=AsyncMock(),
        publish=MagicMock(),
        today=date(2026, 9, 21),
        http_get=_FakeCostsApi(),
    )

    assert db.bill == {}


@pytest.mark.asyncio
async def test_check_still_alerts_when_the_bill_cannot_be_stored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(OPENAI_ADMIN_KEY_ENV_VAR, _ADMIN_KEY)
    prisma: Final = _fake_prisma([{"date": "2026-09-20", "spend": 10.0}])
    prisma.db.execute_raw = AsyncMock(side_effect=RuntimeError("relation does not exist"))
    alert: Final = AsyncMock()

    await run_spend_capture_rate_check(
        prisma,
        SpendCaptureRateCheckSettings(lookback_days=1, settle_days=1),
        alert=alert,
        publish=MagicMock(),
        today=date(2026, 9, 21),
        http_get=_FakeCostsApi(_page(_bucket("2026-09-20", 100.0))),
    )

    assert alert.await_count == 1


@pytest.mark.asyncio
async def test_report_reads_a_fully_stored_bill_without_asking_the_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(OPENAI_ADMIN_KEY_ENV_VAR, raising=False)
    db: Final = _FakeSpendDb(
        {"2026-09-19": 45.0, "2026-09-20": 90.0},
        bill={("openai", "2026-09-19"): 50.0, ("openai", "2026-09-20"): 100.0, ("azure", "2026-09-20"): 7.0},
    )
    costs_api: Final = _FakeCostsApi()

    report: Final = await capture_rate_report(
        _spend_prisma(db),
        provider="openai",
        start_date=date(2026, 9, 19),
        end_date=date(2026, 9, 20),
        threshold=0.9,
        http_get=costs_api,
        use_stored_bill=True,
    )

    assert isinstance(report, CaptureRateReport)
    assert [(day.date, day.provider_spend) for day in report.days] == [("2026-09-19", 50.0), ("2026-09-20", 100.0)]
    assert costs_api.calls == []


@pytest.mark.asyncio
async def test_report_asks_the_provider_only_for_the_days_not_stored_yet(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(OPENAI_ADMIN_KEY_ENV_VAR, _ADMIN_KEY)
    db: Final = _FakeSpendDb({}, bill={("openai", "2026-09-19"): 50.0})
    costs_api: Final = _FakeCostsApi(_page(_bucket("2026-09-20", 100.0), _bucket("2026-09-21", 30.0)))

    report: Final = await capture_rate_report(
        _spend_prisma(db),
        provider="openai",
        start_date=date(2026, 9, 19),
        end_date=date(2026, 9, 21),
        threshold=0.9,
        http_get=costs_api,
        use_stored_bill=True,
    )

    assert isinstance(report, CaptureRateReport)
    assert [day.provider_spend for day in report.days] == [50.0, 100.0, 30.0]
    ((_, params, _),) = costs_api.calls
    assert (params["start_time"], params["end_time"]) == (_utc_midnight("2026-09-20"), _utc_midnight("2026-09-22"))
    assert db.bill == {("openai", "2026-09-19"): 50.0}


@pytest.mark.asyncio
async def test_report_reads_each_run_of_unstored_days_and_leaves_the_stored_days_between_them_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(OPENAI_ADMIN_KEY_ENV_VAR, _ADMIN_KEY)
    db: Final = _FakeSpendDb({}, bill={("openai", "2026-09-20"): 50.0, ("openai", "2026-09-21"): 60.0})
    costs_api: Final = _FakeCostsApi(_page(_bucket("2026-09-19", 10.0)), _page(_bucket("2026-09-22", 30.0)))

    report: Final = await capture_rate_report(
        _spend_prisma(db),
        provider="openai",
        start_date=date(2026, 9, 19),
        end_date=date(2026, 9, 22),
        threshold=0.9,
        http_get=costs_api,
        use_stored_bill=True,
    )

    assert isinstance(report, CaptureRateReport)
    assert [day.provider_spend for day in report.days] == [10.0, 50.0, 60.0, 30.0]
    assert [(params["start_time"], params["end_time"]) for _, params, _ in costs_api.calls] == [
        (_utc_midnight("2026-09-19"), _utc_midnight("2026-09-20")),
        (_utc_midnight("2026-09-22"), _utc_midnight("2026-09-23")),
    ]


@pytest.mark.asyncio
async def test_report_stops_reading_the_provider_once_one_run_of_days_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(OPENAI_ADMIN_KEY_ENV_VAR, _ADMIN_KEY)
    db: Final = _FakeSpendDb({}, bill={("openai", "2026-09-20"): 50.0})
    costs_api: Final = _FakeCostsApi(httpx.Response(500, text="boom"), _page(_bucket("2026-09-21", 30.0)))

    report: Final = await capture_rate_report(
        _spend_prisma(db),
        provider="openai",
        start_date=date(2026, 9, 19),
        end_date=date(2026, 9, 21),
        threshold=0.9,
        http_get=costs_api,
        use_stored_bill=True,
    )

    assert isinstance(report, ProviderBillingRequestFailed)
    assert len(costs_api.calls) == 1


@pytest.mark.asyncio
async def test_report_does_not_reuse_a_day_stored_through_a_different_billing_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(OPENAI_ADMIN_KEY_ENV_VAR, _ADMIN_KEY)
    db: Final = _FakeSpendDb({})
    await run_spend_capture_rate_check(
        _spend_prisma(db),
        SpendCaptureRateCheckSettings(lookback_days=1, settle_days=1),
        alert=AsyncMock(),
        publish=MagicMock(),
        today=date(2026, 9, 21),
        http_get=_FakeCostsApi(_page(_bucket("2026-09-20", 50.0))),
    )
    monkeypatch.setenv(OPENAI_ADMIN_API_BASE_ENV_VAR, "https://api.openai.example/v1")

    report: Final = await capture_rate_report(
        _spend_prisma(db),
        provider="openai",
        start_date=date(2026, 9, 20),
        end_date=date(2026, 9, 20),
        threshold=0.9,
        http_get=_FakeCostsApi(_page(_bucket("2026-09-20", 100.0))),
        use_stored_bill=True,
    )

    assert isinstance(report, CaptureRateReport)
    assert report.provider_spend == 100.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stored_projects", "requested_projects", "billed"),
    [
        (("proj_a", "proj_b"), ("proj_b", "proj_a"), 50.0),
        (("proj_a",), ("proj_b",), 100.0),
        ((), ("proj_a",), 100.0),
    ],
)
async def test_report_reuses_a_stored_day_only_for_the_billing_filters_it_was_read_with(
    monkeypatch: pytest.MonkeyPatch,
    stored_projects: tuple[str, ...],
    requested_projects: tuple[str, ...],
    billed: float,
) -> None:
    monkeypatch.setenv(OPENAI_ADMIN_KEY_ENV_VAR, _ADMIN_KEY)
    db: Final = _FakeSpendDb({})
    await run_spend_capture_rate_check(
        _spend_prisma(db),
        SpendCaptureRateCheckSettings(lookback_days=1, settle_days=1, openai_project_ids=stored_projects),
        alert=AsyncMock(),
        publish=MagicMock(),
        today=date(2026, 9, 21),
        http_get=_FakeCostsApi(_page(_bucket("2026-09-20", 50.0))),
    )

    report: Final = await capture_rate_report(
        _spend_prisma(db),
        provider="openai",
        start_date=date(2026, 9, 20),
        end_date=date(2026, 9, 20),
        threshold=0.9,
        openai_project_ids=requested_projects,
        http_get=_FakeCostsApi(_page(_bucket("2026-09-20", 100.0))),
        use_stored_bill=True,
    )

    assert isinstance(report, CaptureRateReport)
    assert report.provider_spend == billed


@pytest.mark.asyncio
async def test_report_ignores_the_stored_bill_unless_asked_to_use_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(OPENAI_ADMIN_KEY_ENV_VAR, _ADMIN_KEY)
    db: Final = _FakeSpendDb({}, bill={("openai", "2026-09-20"): 50.0})

    report: Final = await capture_rate_report(
        _spend_prisma(db),
        provider="openai",
        start_date=date(2026, 9, 20),
        end_date=date(2026, 9, 20),
        threshold=0.9,
        http_get=_FakeCostsApi(_page(_bucket("2026-09-20", 100.0))),
    )

    assert isinstance(report, CaptureRateReport)
    assert report.provider_spend == 100.0


@pytest.mark.asyncio
async def test_check_compares_bedrock_spend_against_the_scoped_cost_explorer_bill():
    requests: list[dict[str, object]] = []

    async def sign(url, body, headers):
        return headers

    async def post(url, body, headers):
        requests.append(json.loads(body))
        day = {"TimePeriod": {"Start": "2026-09-20"}, "Total": {"UnblendedCost": {"Amount": "200", "Unit": "USD"}}}
        return httpx.Response(200, json={"ResultsByTime": [day]})

    prisma = _fake_prisma([{"date": "2026-09-20", "spend": 100.0}])
    alert: Final = AsyncMock()
    publish = MagicMock()

    (report,) = await run_spend_capture_rate_check(
        prisma,
        SpendCaptureRateCheckSettings(
            providers=("bedrock",),
            lookback_days=1,
            settle_days=3,
            bedrock_cost_explorer_services=("Amazon Bedrock", "Claude (Amazon Bedrock Edition)"),
            bedrock_linked_account_ids=("111122223333",),
        ),
        alert=alert,
        publish=publish,
        today=date(2026, 9, 23),
        aws_transport=AwsBillingTransport(sign=sign, http_post=post),
    )

    assert isinstance(report, CaptureRateReport)
    assert (report.provider, report.start_date, report.capture_rate) == ("bedrock", "2026-09-20", 0.5)
    assert requests[0]["TimePeriod"] == {"Start": "2026-09-20", "End": "2026-09-21"}
    assert requests[0]["Filter"] == {
        "And": [
            {"Dimensions": {"Key": "SERVICE", "Values": ["Amazon Bedrock", "Claude (Amazon Bedrock Edition)"]}},
            {"Dimensions": {"Key": "LINKED_ACCOUNT", "Values": ["111122223333"]}},
        ]
    }
    assert prisma.db.query_raw.await_args.args[3] == BEDROCK_BILLED_LITELLM_PROVIDERS
    publish.assert_called_once_with("bedrock", 0.5)
    assert "bedrock" in alert.await_args.args[0] and "50.0%" in alert.await_args.args[0]


@pytest.mark.asyncio
async def test_an_unreadable_bedrock_bill_alerts_instead_of_reporting_a_rate():
    async def sign(url, body, headers):
        raise RuntimeError("Unable to locate credentials")

    alert: Final = AsyncMock()
    publish = MagicMock()

    (result,) = await run_spend_capture_rate_check(
        _fake_prisma([]),
        SpendCaptureRateCheckSettings(providers=("bedrock",)),
        alert=alert,
        publish=publish,
        today=date(2026, 9, 23),
        aws_transport=AwsBillingTransport(sign=sign),
    )

    assert isinstance(result, ProviderBillingRequestFailed)
    publish.assert_called_once_with("bedrock", None)
    assert "could not read the bedrock bill" in alert.await_args.args[0]


@pytest.mark.asyncio
async def test_check_compares_azure_spend_against_the_cost_management_bill_of_the_configured_scopes():
    requests: list[tuple[str, Mapping[str, object]]] = []

    async def token(endpoint):
        return "token"

    async def post(url, body, headers):
        requests.append((url, body))
        columns = [{"name": "CostUSD"}, {"name": "UsageDate"}, {"name": "Currency"}]
        return httpx.Response(200, json={"properties": {"columns": columns, "rows": [[80, 20260922, "USD"]]}})

    prisma = _fake_prisma([{"date": "2026-09-22", "spend": 100.0}])
    alert: Final = AsyncMock()
    publish = MagicMock()

    (report,) = await run_spend_capture_rate_check(
        prisma,
        SpendCaptureRateCheckSettings(
            providers=("azure",),
            lookback_days=1,
            settle_days=1,
            upper_threshold=1.1,
            azure_cost_management_scopes=("/subscriptions/aaaa",),
            azure_cost_service_names=("Azure OpenAI",),
        ),
        alert=alert,
        publish=publish,
        today=date(2026, 9, 23),
        azure_transport=AzureBillingTransport(token=token, http_post=post),
    )

    assert isinstance(report, CaptureRateReport)
    assert (report.provider, report.capture_rate, report.above_threshold) == ("azure", 1.25, True)
    url, body = requests[0]
    assert url.startswith("https://management.azure.com/subscriptions/aaaa/providers/Microsoft.CostManagement/query?")
    assert body["dataset"]["filter"]["dimensions"]["values"] == ["Azure OpenAI"]
    assert prisma.db.query_raw.await_args.args[3] == AZURE_BILLED_LITELLM_PROVIDERS
    publish.assert_called_once_with("azure", 1.25)
    assert "azure" in alert.await_args.args[0] and "125.0%" in alert.await_args.args[0]


@pytest.mark.asyncio
async def test_azure_without_a_configured_scope_alerts_instead_of_reading_a_bill():
    alert: Final = AsyncMock()

    (result,) = await run_spend_capture_rate_check(
        _fake_prisma([]),
        SpendCaptureRateCheckSettings(providers=("azure",)),
        alert=alert,
        publish=MagicMock(),
        today=date(2026, 9, 23),
    )

    assert isinstance(result, ProviderBillingRequestFailed)
    assert "azure_cost_management_scopes" in alert.await_args.args[0]


@pytest.mark.asyncio
async def test_check_compares_vertex_ai_spend_against_the_billing_export_table():
    requests: list[tuple[str, Mapping[str, object]]] = []

    async def token(project_id):
        return "token"

    async def post(url, body, headers):
        requests.append((url, body))
        row = {"f": [{"v": "2026-09-22"}, {"v": "USD"}, {"v": "200"}]}
        return httpx.Response(200, json={"jobComplete": True, "rows": [row]})

    prisma = _fake_prisma([{"date": "2026-09-22", "spend": 100.0}])
    alert: Final = AsyncMock()
    publish = MagicMock()

    (report,) = await run_spend_capture_rate_check(
        prisma,
        SpendCaptureRateCheckSettings(
            providers=("vertex_ai",),
            lookback_days=1,
            settle_days=1,
            gcp_billing_export_table="billing-admin.billing.export_v1",
            gcp_billing_project_ids=("llm-prod",),
        ),
        alert=alert,
        publish=publish,
        today=date(2026, 9, 23),
        gcp_transport=GcpBillingTransport(token=token, http_post=post),
    )

    assert isinstance(report, CaptureRateReport)
    assert (report.provider, report.capture_rate, report.below_threshold) == ("vertex_ai", 0.5, True)
    url, body = requests[0]
    assert url == "https://bigquery.googleapis.com/bigquery/v2/projects/billing-admin/queries"
    assert "FROM `billing-admin.billing.export_v1`" in body["query"]
    assert prisma.db.query_raw.await_args.args[3] == VERTEX_AI_BILLED_LITELLM_PROVIDERS
    publish.assert_called_once_with("vertex_ai", 0.5)
    assert "vertex_ai" in alert.await_args.args[0] and "50.0%" in alert.await_args.args[0]


@pytest.mark.asyncio
async def test_vertex_ai_without_a_configured_export_table_alerts_instead_of_reading_a_bill():
    alert: Final = AsyncMock()

    (result,) = await run_spend_capture_rate_check(
        _fake_prisma([]),
        SpendCaptureRateCheckSettings(providers=("vertex_ai",)),
        alert=alert,
        publish=MagicMock(),
        today=date(2026, 9, 23),
    )

    assert isinstance(result, ProviderBillingRequestFailed)
    assert "gcp_billing_export_table" in alert.await_args.args[0]


def _anthropic_cost_page(day: str, cents: str) -> dict[str, object]:
    return {"data": [{"starting_at": f"{day}T00:00:00Z", "cost": {"currency": "USD", "amount": cents}}]}


@pytest.mark.asyncio
async def test_check_compares_anthropic_direct_spend_against_the_bill_of_the_configured_workspaces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ANTHROPIC_ADMIN_KEY_ENV_VAR, "anthropic-admin-key-for-tests")
    api: Final = _FakeCostsApi(_anthropic_cost_page("2026-09-22", "20000.000000"))
    prisma: Final = _fake_prisma([{"date": "2026-09-22", "spend": 100.0}])
    alert: Final = AsyncMock()
    publish: Final = MagicMock()

    (report,) = await run_spend_capture_rate_check(
        prisma,
        SpendCaptureRateCheckSettings(
            providers=("anthropic",), lookback_days=1, settle_days=1, anthropic_workspace_ids=("wrkspc_prod",)
        ),
        alert=alert,
        publish=publish,
        today=date(2026, 9, 23),
        http_get=api,
    )

    assert isinstance(report, CaptureRateReport)
    assert (report.provider, report.provider_spend, report.capture_rate) == ("anthropic", 200.0, 0.5)
    assert api.calls[0][1]["workspace_ids[]"] == ("wrkspc_prod",)
    assert prisma.db.query_raw.await_args.args[3] == ("anthropic", "anthropic_text")
    publish.assert_called_once_with("anthropic", 0.5)
    assert "anthropic" in alert.await_args.args[0] and "50.0%" in alert.await_args.args[0]


@pytest.mark.asyncio
async def test_anthropic_without_an_admin_key_alerts_instead_of_reading_a_bill(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ANTHROPIC_ADMIN_KEY_ENV_VAR, raising=False)
    api: Final = _FakeCostsApi()
    alert: Final = AsyncMock()

    (result,) = await run_spend_capture_rate_check(
        _fake_prisma([]),
        SpendCaptureRateCheckSettings(providers=("anthropic",)),
        alert=alert,
        publish=MagicMock(),
        today=date(2026, 9, 23),
        http_get=api,
    )

    assert result == ProviderBillingCredentialMissing("anthropic", ANTHROPIC_ADMIN_KEY_ENV_VAR)
    assert api.calls == []
    assert ANTHROPIC_ADMIN_KEY_ENV_VAR in alert.await_args.args[0]


@pytest.mark.asyncio
async def test_report_does_not_reuse_an_anthropic_day_stored_for_other_workspaces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ANTHROPIC_ADMIN_KEY_ENV_VAR, "anthropic-admin-key-for-tests")
    db: Final = _FakeSpendDb({})
    await run_spend_capture_rate_check(
        _spend_prisma(db),
        SpendCaptureRateCheckSettings(
            providers=("anthropic",), lookback_days=1, settle_days=1, anthropic_workspace_ids=("wrkspc_a",)
        ),
        alert=AsyncMock(),
        publish=MagicMock(),
        today=date(2026, 9, 21),
        http_get=_FakeCostsApi(_anthropic_cost_page("2026-09-20", "5000")),
    )

    same_workspace, other_workspace = [
        await capture_rate_report(
            _spend_prisma(db),
            provider="anthropic",
            start_date=date(2026, 9, 20),
            end_date=date(2026, 9, 20),
            threshold=0.9,
            anthropic_workspace_ids=workspaces,
            http_get=_FakeCostsApi(_anthropic_cost_page("2026-09-20", "10000")),
            use_stored_bill=True,
        )
        for workspaces in (("wrkspc_a",), ("wrkspc_b",))
    ]

    assert isinstance(same_workspace, CaptureRateReport) and isinstance(other_workspace, CaptureRateReport)
    assert (same_workspace.provider_spend, other_workspace.provider_spend) == (50.0, 100.0)
