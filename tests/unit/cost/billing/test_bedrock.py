import json
from collections.abc import Mapping
from datetime import date

import httpx2 as httpx
import pytest

import litellm
from litellm.constants import AWS_COST_EXPLORER_DEFAULT_ENDPOINT
from litellm.cost.billing.bedrock import (
    AwsCostExplorerRequestFailed,
    fetch_bedrock_daily_costs,
    signing_region,
)


class _FakeCostExplorer:
    """Serves ``pages`` in order and records every signed request it saw."""

    def __init__(self, *pages: dict[str, object] | httpx.Response | Exception) -> None:
        self.pages = [httpx.Response(200, json=page) if isinstance(page, dict) else page for page in pages]
        self.calls: list[tuple[str, dict[str, object], Mapping[str, str]]] = []

    async def sign(self, url: str, body: bytes, headers: Mapping[str, str]) -> Mapping[str, str]:
        return {**headers, "Authorization": "signed"}

    async def post(self, url: str, body: bytes, headers: Mapping[str, str]) -> httpx.Response:
        self.calls.append((url, json.loads(body), dict(headers)))
        page = self.pages[len(self.calls) - 1]
        if isinstance(page, Exception):
            raise page
        return page


def _day(day: str, amount: str, unit: str = "USD") -> dict[str, object]:
    return {"TimePeriod": {"Start": day}, "Total": {"UnblendedCost": {"Amount": amount, "Unit": unit}}}


def _day_by_service(day: str, **billed: str) -> dict[str, object]:
    return {
        "TimePeriod": {"Start": day},
        "Groups": [
            {"Keys": [service], "Metrics": {"UnblendedCost": {"Amount": amount, "Unit": "USD"}}}
            for service, amount in billed.items()
        ],
    }


async def _fetch(api: _FakeCostExplorer, **scope):
    return await fetch_bedrock_daily_costs(
        date(2026, 9, 20),
        date(2026, 9, 21),
        services=scope.pop("services", ("Amazon Bedrock",)),
        sign=api.sign,
        http_post=api.post,
        **scope,
    )


@pytest.mark.asyncio
async def test_bedrock_costs_sum_each_day_across_pages_for_the_closed_range():
    api = _FakeCostExplorer(
        {"ResultsByTime": [_day("2026-09-20", "10.5")], "NextPageToken": "next"},
        {"ResultsByTime": [_day("2026-09-20", "1.5"), _day("2026-09-21", "0")]},
    )

    billed = await _fetch(api)

    assert billed == {"2026-09-20": 12.0, "2026-09-21": 0.0}
    url, first, headers = api.calls[0]
    assert url == f"{AWS_COST_EXPLORER_DEFAULT_ENDPOINT}/"
    assert first == {
        "TimePeriod": {"Start": "2026-09-20", "End": "2026-09-22"},
        "Granularity": "DAILY",
        "Metrics": ["UnblendedCost"],
        "Filter": {"Dimensions": {"Key": "SERVICE", "Values": ["Amazon Bedrock"]}},
    }
    assert headers["X-Amz-Target"] == "AWSInsightsIndexService.GetCostAndUsage"
    assert headers["Authorization"] == "signed"
    assert api.calls[1][1]["NextPageToken"] == "next"


@pytest.mark.asyncio
async def test_bedrock_costs_are_scoped_to_the_listed_services_and_accounts():
    api = _FakeCostExplorer({"ResultsByTime": []})

    await _fetch(api, services=("Amazon Bedrock", "Claude Sonnet (Amazon Bedrock Edition)"), linked_account_ids=("1",))

    assert api.calls[0][1]["Filter"] == {
        "And": [
            {
                "Dimensions": {
                    "Key": "SERVICE",
                    "Values": ["Amazon Bedrock", "Claude Sonnet (Amazon Bedrock Edition)"],
                }
            },
            {"Dimensions": {"Key": "LINKED_ACCOUNT", "Values": ["1"]}},
        ]
    }


@pytest.mark.asyncio
async def test_bedrock_costs_without_listed_services_sum_every_bedrock_service_and_nothing_else():
    api = _FakeCostExplorer(
        {
            "ResultsByTime": [
                _day_by_service(
                    "2026-09-20",
                    **{
                        "Amazon Bedrock": "1",
                        "Amazon Bedrock Service": "2",
                        "Claude Sonnet 4.5 (Amazon Bedrock Edition)": "4",
                        "Amazon Bedrock AgentCore": "8",
                        "Cohere Embed 4": "16",
                        "Amazon Simple Storage Service": "32",
                    },
                )
            ],
            "NextPageToken": "next",
        },
        {"ResultsByTime": [_day_by_service("2026-09-21", **{"Cohere Rerank 3.5 (Amazon Bedrock Edition)": "64"})]},
    )

    billed = await _fetch(api, services=())

    assert billed == {"2026-09-20": 7.0, "2026-09-21": 64.0}
    assert api.calls[0][1] == {
        "TimePeriod": {"Start": "2026-09-20", "End": "2026-09-22"},
        "Granularity": "DAILY",
        "Metrics": ["UnblendedCost"],
        "GroupBy": [{"Type": "DIMENSION", "Key": "SERVICE"}],
    }
    assert api.calls[1][1]["NextPageToken"] == "next"


@pytest.mark.asyncio
async def test_bedrock_costs_without_listed_services_are_still_scoped_to_the_listed_accounts():
    api = _FakeCostExplorer({"ResultsByTime": []})

    await _fetch(api, services=(), linked_account_ids=("1",))

    assert api.calls[0][1]["Filter"] == {"Dimensions": {"Key": "LINKED_ACCOUNT", "Values": ["1"]}}
    assert api.calls[0][1]["GroupBy"] == [{"Type": "DIMENSION", "Key": "SERVICE"}]


@pytest.mark.asyncio
async def test_bedrock_costs_are_read_from_the_configured_endpoint():
    api = _FakeCostExplorer({"ResultsByTime": []})

    await _fetch(api, endpoint="https://ce.example.test")

    assert api.calls[0][0] == "https://ce.example.test/"


_DENIED = httpx.Response(400, json={"__type": "AccessDeniedException"}, request=httpx.Request("POST", "https://ce"))


@pytest.mark.parametrize(
    ("page", "detail"),
    [
        (_DENIED, "HTTP 400"),
        (httpx.HTTPStatusError("denied", request=_DENIED.request, response=_DENIED), "AccessDeniedException"),
        (httpx.ConnectError("refused"), "could not reach"),
        (litellm.Timeout(message="timed out", model="", llm_provider=""), "could not reach"),
        ({"unexpected": []}, "unexpected response shape"),
        ({"ResultsByTime": [{"TimePeriod": {"Start": "2026-09-20"}, "Total": {}}]}, "UnblendedCost"),
        ({"ResultsByTime": [_day("2026-09-20", "NaN")]}, "unexpected response shape"),
        ({"ResultsByTime": [_day("2026-09-20", "5", "EUR")]}, "EUR"),
    ],
)
@pytest.mark.asyncio
async def test_an_unreadable_bedrock_bill_is_a_failure_and_never_a_zero_bill(page, detail):
    billed = await _fetch(_FakeCostExplorer(page))

    assert isinstance(billed, AwsCostExplorerRequestFailed)
    assert detail in billed.detail


@pytest.mark.parametrize(
    ("url", "region"),
    [
        ("https://ce.us-east-1.amazonaws.com", "us-east-1"),
        ("https://ce.cn-northwest-1.amazonaws.com.cn", "cn-northwest-1"),
        ("https://ce.us-gov-west-1.amazonaws.com", "us-gov-west-1"),
        ("https://billing-proxy.internal:8443", "us-east-1"),
    ],
)
def test_the_request_is_signed_for_the_region_of_the_cost_explorer_endpoint(url, region):
    assert signing_region(url) == region


@pytest.mark.asyncio
async def test_missing_aws_credentials_fail_before_any_request_is_sent():
    api = _FakeCostExplorer({"ResultsByTime": []})

    async def no_credentials(url, body, headers):
        raise RuntimeError("Unable to locate credentials")

    billed = await fetch_bedrock_daily_costs(
        date(2026, 9, 20), date(2026, 9, 20), services=("Amazon Bedrock",), sign=no_credentials, http_post=api.post
    )

    assert isinstance(billed, AwsCostExplorerRequestFailed)
    assert "Unable to locate credentials" in billed.detail
    assert api.calls == []
