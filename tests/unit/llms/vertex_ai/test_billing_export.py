from collections.abc import Mapping, Sequence
from datetime import date

import httpx
import pytest

import litellm
from litellm.constants import GCP_BILLING_QUERY_TIMEOUT_MS
from litellm.llms.vertex_ai.billing_export import GcpBillingExportRequestFailed, fetch_gcp_daily_costs

_TABLE = "billing-admin.billing_export.gcp_billing_export_v1_0123AB"
_URL = "https://bigquery.googleapis.com/bigquery/v2/projects/billing-admin/queries"


def _rows(*rows: tuple[str, str, str]) -> dict[str, object]:
    return {"jobComplete": True, "rows": [{"f": [{"v": value} for value in row]} for row in rows]}


class _FakeBigQuery:
    """Answers every query with ``answer`` and records each request it saw."""

    def __init__(self, answer: dict[str, object] | httpx.Response | Exception) -> None:
        self.answer = answer
        self.calls: list[tuple[str, Mapping[str, object], Mapping[str, str]]] = []
        self.token_projects: list[str] = []

    async def token(self, project_id: str) -> str:
        self.token_projects.append(project_id)
        return "gcp-token"

    async def post(self, url: str, body: Mapping[str, object], headers: Mapping[str, str]) -> httpx.Response:
        self.calls.append((url, dict(body), dict(headers)))
        if isinstance(self.answer, Exception):
            raise self.answer
        return httpx.Response(200, json=self.answer) if isinstance(self.answer, dict) else self.answer


async def _fetch(
    api: _FakeBigQuery,
    *,
    table: str = _TABLE,
    service_names: Sequence[str] = ("Vertex AI",),
    project_ids: Sequence[str] = (),
    endpoint: str | None = None,
) -> Mapping[str, float] | GcpBillingExportRequestFailed:
    return await fetch_gcp_daily_costs(
        date(2026, 9, 20),
        date(2026, 9, 21),
        table=table,
        service_names=service_names,
        project_ids=project_ids,
        endpoint=endpoint,
        token=api.token,
        http_post=api.post,
    )


def _parameters(body: Mapping[str, object]) -> dict[str, object]:
    return {parameter["name"]: parameter["parameterValue"] for parameter in body["queryParameters"]}


@pytest.mark.asyncio
async def test_gcp_costs_are_the_usd_cost_net_of_credits_of_each_day_in_the_export() -> None:
    api = _FakeBigQuery(_rows(("2026-09-20", "USD", "12.5"), ("2026-09-21", "USD", "0.25")))

    costs = await _fetch(api)

    assert dict(costs) == {"2026-09-20": 12.5, "2026-09-21": 0.25}
    assert api.token_projects == ["billing-admin"]
    ((url, body, headers),) = api.calls
    assert url == _URL
    assert headers == {"Authorization": "Bearer gcp-token"}
    assert body["useLegacySql"] is False
    assert body["timeoutMs"] == body["jobTimeoutMs"] == GCP_BILLING_QUERY_TIMEOUT_MS
    assert f"FROM `{_TABLE}`" in body["query"]
    assert "project.id" not in body["query"]
    assert "SUM(cost + IFNULL((SELECT SUM(credit.amount) FROM UNNEST(credits) AS credit), 0)) AS cost" in body["query"]
    assert _parameters(body) == {
        "start_date": {"value": "2026-09-20"},
        "end_date": {"value": "2026-09-22"},
        "service_names": {"arrayValues": [{"value": "Vertex AI"}]},
    }


@pytest.mark.asyncio
async def test_gcp_costs_are_scoped_to_the_configured_services_and_projects() -> None:
    api = _FakeBigQuery(_rows())

    costs = await _fetch(
        api,
        service_names=("Vertex AI", "Claude Sonnet"),
        project_ids=("llm-prod",),
        endpoint="https://bigquery.example.test/",
    )

    assert dict(costs) == {}
    ((url, body, _),) = api.calls
    assert url == "https://bigquery.example.test/bigquery/v2/projects/billing-admin/queries"
    assert "project.id IN UNNEST(@project_ids)" in body["query"]
    assert _parameters(body)["service_names"] == {"arrayValues": [{"value": "Vertex AI"}, {"value": "Claude Sonnet"}]}
    assert _parameters(body)["project_ids"] == {"arrayValues": [{"value": "llm-prod"}]}


@pytest.mark.parametrize(
    "table",
    ["billing_export.gcp_billing_export_v1", "p.d.t` WHERE TRUE; DROP TABLE `p.d.t", "p.d.t.extra", ""],
)
@pytest.mark.asyncio
async def test_a_table_that_is_not_a_plain_name_is_refused_before_any_request(table: str) -> None:
    api = _FakeBigQuery(_rows())

    result = await _fetch(api, table=table)

    assert isinstance(result, GcpBillingExportRequestFailed)
    assert "<project>.<dataset>.<table>" in result.detail
    assert api.calls == [] and api.token_projects == []


@pytest.mark.parametrize(
    ("answer", "detail"),
    [
        (_rows(("2026-09-20", "EUR", "3"), ("2026-09-20", "USD", "4")), "the bill is in EUR"),
        ({"jobComplete": False}, "did not finish"),
        ({**_rows(("2026-09-20", "USD", "3")), "pageToken": "next"}, "more rows than one page"),
        (
            {"jobComplete": True, "errors": [{"reason": "accessDenied", "message": "no table access"}]},
            "no table access",
        ),
        ({**_rows(("2026-09-20", "USD", "3")), "errors": [{"reason": "resourcesExceeded"}]}, "reported errors"),
        (_rows(("2026-09-20", "USD", "NaN")), "unexpected response shape"),
        (_rows(("not-a-day", "USD", "3")), "unexpected response shape"),
        ({"rows": [{"f": [{"v": "2026-09-20"}]}], "jobComplete": True}, "unexpected response shape"),
        ({}, "unexpected response shape"),
        (httpx.Response(200, text="not json"), "unexpected response shape"),
        (httpx.Response(403, text="Access Denied: bigquery.jobs.create"), "HTTP 403: Access Denied"),
        (httpx.ConnectError("boom"), "could not reach https://bigquery.googleapis.com (ConnectError)"),
        (
            litellm.Timeout(message="slow", model="", llm_provider=""),
            "could not reach https://bigquery.googleapis.com (Timeout)",
        ),
    ],
)
@pytest.mark.asyncio
async def test_an_unreadable_gcp_bill_is_a_failure_never_a_zero_bill(
    answer: dict[str, object] | httpx.Response | Exception, detail: str
) -> None:
    result = await _fetch(_FakeBigQuery(answer))

    assert isinstance(result, GcpBillingExportRequestFailed)
    assert detail in result.detail


@pytest.mark.asyncio
async def test_a_failed_google_token_lookup_is_reported_without_a_request() -> None:
    api = _FakeBigQuery(_rows())

    async def no_token(project_id: str) -> str:
        raise RuntimeError("no default credentials")

    result = await fetch_gcp_daily_costs(
        date(2026, 9, 20),
        date(2026, 9, 21),
        table=_TABLE,
        service_names=("Vertex AI",),
        token=no_token,
        http_post=api.post,
    )

    assert result == GcpBillingExportRequestFailed("could not get a Google token: no default credentials")
    assert api.calls == []
