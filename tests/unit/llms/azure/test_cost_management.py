from collections.abc import Mapping
from datetime import date
from typing import Final

import httpx
import pytest

import litellm
from litellm.constants import AZURE_COST_MANAGEMENT_API_VERSION
from litellm.llms.azure.cost_management import AzureCostManagementRequestFailed, fetch_azure_daily_costs

_SUB_A = "/subscriptions/aaaa"
_SUB_B = "/subscriptions/bbbb/resourceGroups/llm"
_COLUMNS = [{"name": "CostUSD", "type": "Number"}, {"name": "UsageDate", "type": "Number"}, {"name": "Currency"}]


def _page(rows: list[list[object]], next_link: str | None = None) -> dict[str, object]:
    return {"properties": {"columns": _COLUMNS, "rows": rows, "nextLink": next_link}}


class _FakeCostManagement:
    """Answers each URL from ``pages`` and records every request it saw."""

    def __init__(self, pages: Mapping[str, dict[str, object] | httpx.Response | Exception]) -> None:
        self.pages = pages
        self.calls: list[tuple[str, Mapping[str, object], Mapping[str, str]]] = []

    async def token(self, endpoint: str) -> str:
        return f"token-for-{endpoint}"

    async def post(self, url: str, body: Mapping[str, object], headers: Mapping[str, str]) -> httpx.Response:
        self.calls.append((url, dict(body), dict(headers)))
        page = self.pages[url]
        if isinstance(page, Exception):
            raise page
        return httpx.Response(200, json=page) if isinstance(page, dict) else page


def _url(scope: str, endpoint: str = "https://management.azure.com") -> str:
    return f"{endpoint}{scope}/providers/Microsoft.CostManagement/query?api-version={AZURE_COST_MANAGEMENT_API_VERSION}"


async def _fetch(api: _FakeCostManagement, **options):
    return await fetch_azure_daily_costs(
        date(2026, 9, 20),
        date(2026, 9, 21),
        scopes=options.pop("scopes", (_SUB_A,)),
        token=api.token,
        http_post=api.post,
        **options,
    )


@pytest.mark.asyncio
async def test_azure_costs_sum_each_day_across_pages_and_scopes():
    next_link = "https://management.azure.com/next?$skiptoken=1"
    api = _FakeCostManagement(
        {
            _url(_SUB_A): _page([[10.5, 20260920, "USD"]], next_link),
            next_link: _page([[1.5, 20260920, "USD"], [0, 20260921, "USD"]]),
            _url(_SUB_B): _page([[3, 20260921, "USD"]]),
        }
    )

    billed = await _fetch(api, scopes=(_SUB_A, _SUB_B))

    assert billed == {"2026-09-20": 12.0, "2026-09-21": 3.0}
    url, body, headers = api.calls[0]
    assert url == _url(_SUB_A)
    assert body == {
        "type": "ActualCost",
        "timeframe": "Custom",
        "timePeriod": {"from": "2026-09-20T00:00:00Z", "to": "2026-09-21T23:59:59Z"},
        "dataset": {"granularity": "Daily", "aggregation": {"totalCost": {"name": "CostUSD", "function": "Sum"}}},
    }
    assert headers == {"Authorization": "Bearer token-for-https://management.azure.com"}
    assert [call[0] for call in api.calls] == [_url(_SUB_A), next_link, _url(_SUB_B)]


@pytest.mark.asyncio
async def test_a_scope_with_no_charges_adds_nothing_to_the_bill():
    no_content = httpx.Response(204, request=httpx.Request("POST", "https://x"))
    api = _FakeCostManagement({_url(_SUB_A): no_content, _url(_SUB_B): _page([[3, 20260921, "USD"]])})

    billed = await _fetch(api, scopes=(_SUB_A, _SUB_B))

    assert billed == {"2026-09-21": 3.0}


@pytest.mark.parametrize(
    "inner",
    ["/subscriptions/aaaa/resourceGroups/llm", "/subscriptions/AAAA/", "/subscriptions/aaaa"],
)
@pytest.mark.asyncio
async def test_overlapping_scopes_are_refused_before_any_charge_is_counted_twice(inner):
    api = _FakeCostManagement({})

    billed = await _fetch(api, scopes=(inner, _SUB_A, "/subscriptions/aaaab"))

    assert isinstance(billed, AzureCostManagementRequestFailed)
    assert "counted twice" in billed.detail
    assert api.calls == []


@pytest.mark.asyncio
async def test_azure_costs_are_limited_to_the_listed_services():
    api = _FakeCostManagement({_url(_SUB_A): _page([])})

    await _fetch(api, service_names=("Azure OpenAI",))

    assert api.calls[0][1]["dataset"]["filter"] == {
        "dimensions": {"name": "ServiceName", "operator": "In", "values": ["Azure OpenAI"]}
    }


@pytest.mark.asyncio
async def test_azure_costs_are_read_from_the_configured_cloud_with_a_token_for_it():
    gov = "https://management.usgovcloudapi.net"
    api = _FakeCostManagement({_url(_SUB_A, gov): _page([])})

    await _fetch(api, endpoint=f"{gov}/")

    assert api.calls[0][2] == {"Authorization": f"Bearer token-for-{gov}"}


_DENIED = httpx.Response(
    403, json={"error": {"code": "AuthorizationFailed"}}, request=httpx.Request("POST", "https://x")
)


@pytest.mark.parametrize(
    ("page", "detail"),
    [
        (_DENIED, "HTTP 403"),
        (httpx.HTTPStatusError("denied", request=_DENIED.request, response=_DENIED), "AuthorizationFailed"),
        (httpx.ConnectError("refused"), "could not reach"),
        (litellm.Timeout(message="timed out", model="", llm_provider=""), "could not reach"),
        ({"unexpected": []}, "unexpected response shape"),
        ({"properties": {"columns": [{"name": "PreTaxCost"}], "rows": [[1]]}}, "unexpected response shape"),
        (_page([[5, "not-a-day", "USD"]]), "unexpected response shape"),
    ],
)
@pytest.mark.asyncio
async def test_an_unreadable_azure_bill_is_a_failure_and_never_a_zero_bill(page, detail):
    billed = await _fetch(_FakeCostManagement({_url(_SUB_A): page}))

    assert isinstance(billed, AzureCostManagementRequestFailed)
    assert detail in billed.detail


@pytest.mark.asyncio
async def test_a_missing_azure_identity_fails_before_any_request_is_sent():
    api = _FakeCostManagement({})

    async def no_identity(endpoint: str) -> str:
        raise RuntimeError("DefaultAzureCredential failed to retrieve a token")

    billed = await fetch_azure_daily_costs(
        date(2026, 9, 20), date(2026, 9, 20), scopes=(_SUB_A,), token=no_identity, http_post=api.post
    )

    assert isinstance(billed, AzureCostManagementRequestFailed)
    assert "failed to retrieve a token" in billed.detail
    assert api.calls == []


@pytest.mark.asyncio
async def test_a_range_longer_than_a_month_is_read_in_windows_that_cover_every_day_once() -> None:
    api: Final = _FakeCostManagement({_url(_SUB_A): _page([[1, 20260701, "USD"]])})

    billed: Final = await fetch_azure_daily_costs(
        date(2026, 7, 1), date(2026, 9, 5), scopes=(_SUB_A,), token=api.token, http_post=api.post
    )

    assert billed == {"2026-07-01": 3.0}
    assert [body["timePeriod"] for _, body, _ in api.calls] == [
        {"from": "2026-07-01T00:00:00Z", "to": "2026-07-31T23:59:59Z"},
        {"from": "2026-08-01T00:00:00Z", "to": "2026-08-31T23:59:59Z"},
        {"from": "2026-09-01T00:00:00Z", "to": "2026-09-05T23:59:59Z"},
    ]
