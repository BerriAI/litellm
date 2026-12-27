from collections.abc import Mapping
from datetime import date
from typing import Final

import httpx2 as httpx
import pytest

from litellm.constants import ANTHROPIC_ADMIN_API_DEFAULT_BASE, ANTHROPIC_ANALYTICS_COST_MAX_QUERY_DAYS
from litellm.cost.billing.anthropic import AnthropicCostRequestFailed, fetch_anthropic_daily_costs

_ADMIN_KEY: Final = "anthropic-admin-key-for-tests"


def _row(day: str, cents: str) -> dict[str, object]:
    return {
        "starting_at": f"{day}T00:00:00Z",
        "group": {"workspace_id": None, "model": None},
        "cost": {"currency": "USD", "amount": cents, "list_amount": cents, "requests": 1},
    }


class _FakeCostApi:
    """Serves ``pages`` in order and records every request it saw."""

    def __init__(self, *pages: dict[str, object] | httpx.Response | Exception) -> None:
        self._pages = list(pages)
        self.calls: list[tuple[str, Mapping[str, object], Mapping[str, str]]] = []

    async def __call__(self, url: str, params: Mapping[str, object], headers: Mapping[str, str]) -> httpx.Response:
        self.calls.append((url, dict(params), dict(headers)))
        page = self._pages.pop(0)
        if isinstance(page, Exception):
            raise page
        if isinstance(page, httpx.Response):
            return page
        return httpx.Response(200, json=page)


def _page(*rows: dict[str, object], next_page: str | None = None) -> dict[str, object]:
    return {"data": list(rows), "has_more": next_page is not None, "next_page": next_page}


@pytest.mark.asyncio
async def test_anthropic_cents_are_summed_as_usd_per_utc_day_across_pages_and_rows():
    api = _FakeCostApi(
        _page(_row("2026-09-20", "1000.000000"), _row("2026-09-20", "250.500000"), next_page="page_2"),
        _page(_row("2026-09-21", "400.000000")),
    )

    billed = await fetch_anthropic_daily_costs(date(2026, 9, 20), date(2026, 9, 22), admin_key=_ADMIN_KEY, http_get=api)

    assert dict(billed) == {"2026-09-20": pytest.approx(12.505), "2026-09-21": pytest.approx(4.0)}
    first, second = api.calls
    assert first[0] == f"{ANTHROPIC_ADMIN_API_DEFAULT_BASE}/organizations/analytics/cost"
    assert first[2]["x-api-key"] == _ADMIN_KEY
    assert first[1]["starting_at"] == "2026-09-20T00:00:00Z"
    assert first[1]["ending_at"] == "2026-09-23T00:00:00Z"
    assert first[1]["time_bucket_width"] == "1d"
    assert "page" not in first[1]
    assert "workspace_ids[]" not in first[1]
    assert second[1] == {**first[1], "page": "page_2"}


@pytest.mark.asyncio
async def test_a_day_bucketed_in_another_utc_offset_is_billed_to_its_utc_day():
    row = {**_row("2026-09-20", "100"), "starting_at": "2026-09-19T19:00:00-05:00"}
    api = _FakeCostApi(_page(row))

    billed = await fetch_anthropic_daily_costs(date(2026, 9, 20), date(2026, 9, 20), admin_key=_ADMIN_KEY, http_get=api)

    assert dict(billed) == {"2026-09-20": pytest.approx(1.0)}


@pytest.mark.asyncio
async def test_anthropic_costs_are_scoped_to_the_configured_workspaces():
    api = _FakeCostApi(_page())

    billed = await fetch_anthropic_daily_costs(
        date(2026, 9, 20), date(2026, 9, 20), admin_key=_ADMIN_KEY, workspace_ids=("wrkspc_a", "wrkspc_b"), http_get=api
    )

    assert dict(billed) == {}
    assert api.calls[0][1]["workspace_ids[]"] == ("wrkspc_a", "wrkspc_b")


@pytest.mark.asyncio
async def test_a_range_longer_than_one_request_allows_is_read_in_consecutive_windows():
    api = _FakeCostApi(_page(_row("2026-07-01", "100")), _page(_row("2026-08-05", "300")))

    billed = await fetch_anthropic_daily_costs(date(2026, 7, 1), date(2026, 8, 5), admin_key=_ADMIN_KEY, http_get=api)

    assert dict(billed) == {"2026-07-01": pytest.approx(1.0), "2026-08-05": pytest.approx(3.0)}
    windows = [(call[1]["starting_at"], call[1]["ending_at"]) for call in api.calls]
    assert windows == [
        ("2026-07-01T00:00:00Z", "2026-08-01T00:00:00Z"),
        ("2026-08-01T00:00:00Z", "2026-08-06T00:00:00Z"),
    ]
    assert all(
        (date.fromisoformat(end[:10]) - date.fromisoformat(start[:10])).days <= ANTHROPIC_ANALYTICS_COST_MAX_QUERY_DAYS
        for start, end in windows
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "page, detail_fragment",
    [
        (httpx.Response(401, json={"error": {"message": "The Admin API requires an Admin API key"}}), "HTTP 401"),
        (httpx.ConnectError("connection refused"), "request failed"),
        ({"data": [{"starting_at": "not-a-timestamp"}]}, "unexpected response shape"),
        (
            {"data": [{**_row("2026-09-20", "100"), "cost": {"amount": "100", "currency": "EUR"}}]},
            "unexpected response",
        ),
    ],
)
async def test_an_unreadable_anthropic_bill_is_a_request_failure_not_an_exception(page, detail_fragment):
    api = _FakeCostApi(page)

    billed = await fetch_anthropic_daily_costs(date(2026, 9, 20), date(2026, 9, 20), admin_key=_ADMIN_KEY, http_get=api)

    assert isinstance(billed, AnthropicCostRequestFailed)
    assert detail_fragment in billed.detail


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pages",
    [
        (_page(_row("2026-09-20", "100"), next_page="page_2"), httpx.Response(429, json={"error": "rate limited"})),
        (_page(_row("2026-07-01", "100")), httpx.Response(429, json={"error": "rate limited"})),
    ],
    ids=["later page", "later window"],
)
async def test_a_failure_after_the_first_request_fails_the_whole_read(pages):
    api = _FakeCostApi(*pages)

    billed = await fetch_anthropic_daily_costs(date(2026, 7, 1), date(2026, 9, 21), admin_key=_ADMIN_KEY, http_get=api)

    assert isinstance(billed, AnthropicCostRequestFailed)
    assert "HTTP 429" in billed.detail


@pytest.mark.asyncio
async def test_anthropic_costs_are_read_from_the_configured_admin_api_base():
    api = _FakeCostApi(_page())

    await fetch_anthropic_daily_costs(
        date(2026, 9, 20),
        date(2026, 9, 20),
        admin_key=_ADMIN_KEY,
        admin_api_base="https://anthropic.example.test/v1/",
        http_get=api,
    )

    assert [call[0] for call in api.calls] == ["https://anthropic.example.test/v1/organizations/analytics/cost"]
