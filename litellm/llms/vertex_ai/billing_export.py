"""Cloud Billing's BigQuery export: the USD a Google Cloud billing account was charged per UTC day.

Google Cloud has no cost query API, so the bill is read from the standard usage cost export table with one
``jobs.query`` call. The proxy's Google credentials need ``bigquery.jobs.create`` on the table's project and
``bigquery.tables.getData`` on the table.
https://cloud.google.com/billing/docs/how-to/export-data-bigquery-tables/standard-usage
https://cloud.google.com/bigquery/docs/reference/rest/v2/jobs/query
"""

import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from types import MappingProxyType
from typing import Final, TypeAlias

import httpx
from pydantic import ConfigDict, Field, FiniteFloat, ValidationError

from litellm.constants import GCP_BILLING_BIGQUERY_DEFAULT_ENDPOINT, GCP_BILLING_QUERY_TIMEOUT_MS
from litellm.llms.custom_httpx.provider_billing import (
    PROVIDER_BILLING_TRANSPORT_ERRORS,
    BillingHttpPostJson,
    provider_billing_post_json,
)
from litellm.types.llms.base import LiteLLMBaseModel

GCP_BILLING_BIGQUERY_ENDPOINT_ENV_VAR: Final = "GCP_BILLING_BIGQUERY_ENDPOINT"
# The table name is spliced into the SQL because BigQuery cannot bind one, so nothing but a plain name is accepted.
_TABLE: Final = re.compile(r"(?P<project>[A-Za-z0-9-]+)\.[A-Za-z0-9_]+\.[A-Za-z0-9_-]+")

GcpTokenProvider: TypeAlias = Callable[[str], Awaitable[str]]


@dataclass(frozen=True, slots=True)
class GcpBillingExportRequestFailed:
    detail: str


class _Cell(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    v: str


class _Row(LiteLLMBaseModel):
    """One ``(day, currency, cost)`` row, in the order the query selects them."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    f: tuple[_Cell, _Cell, _Cell]


class _JobError(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    message: str = "no message"


class _QueryResponse(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    job_complete: bool = Field(alias="jobComplete")
    errors: tuple[_JobError, ...] = ()
    rows: tuple[_Row, ...] = ()
    page_token: str | None = Field(None, alias="pageToken")


class _Cost(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    day: date
    currency: str
    cost: FiniteFloat


async def gcp_bigquery_token(project_id: str) -> str:
    """A bearer token from the proxy's Google credentials, the ones Vertex AI calls without their own use."""
    from litellm.llms.vertex_ai.vertex_llm_base import VertexBase

    token, _ = await VertexBase().get_access_token_async(credentials=None, project_id=project_id)
    return token


def _strings(name: str, values: Sequence[str]) -> Mapping[str, object]:
    return {
        "name": name,
        "parameterType": {"type": "ARRAY", "arrayType": {"type": "STRING"}},
        "parameterValue": {"arrayValues": [{"value": value} for value in values]},
    }


def _day(name: str, value: date) -> Mapping[str, object]:
    return {"name": name, "parameterType": {"type": "DATE"}, "parameterValue": {"value": value.isoformat()}}


def _query(
    table: str, start_date: date, end_date: date, service_names: Sequence[str], project_ids: Sequence[str]
) -> Mapping[str, object]:
    in_projects: Final = " AND project.id IN UNNEST(@project_ids)" if project_ids else ""
    return MappingProxyType(
        {
            "query": (
                "SELECT FORMAT_DATE('%F', DATE(usage_start_time)) AS day, currency, "
                "SUM(cost + IFNULL((SELECT SUM(credit.amount) FROM UNNEST(credits) AS credit), 0)) AS cost "
                f"FROM `{table}` "
                "WHERE usage_start_time >= TIMESTAMP(@start_date) AND usage_start_time < TIMESTAMP(@end_date) "
                f"AND service.description IN UNNEST(@service_names){in_projects} "
                "GROUP BY day, currency"
            ),
            "useLegacySql": False,
            "parameterMode": "NAMED",
            "timeoutMs": GCP_BILLING_QUERY_TIMEOUT_MS,
            "jobTimeoutMs": GCP_BILLING_QUERY_TIMEOUT_MS,
            "queryParameters": [
                _day("start_date", start_date),
                _day("end_date", end_date + timedelta(days=1)),
                _strings("service_names", service_names),
                *([_strings("project_ids", project_ids)] if project_ids else []),
            ],
        }
    )


def _daily_costs(response: _QueryResponse) -> Mapping[str, float] | GcpBillingExportRequestFailed:
    if not response.job_complete:
        return GcpBillingExportRequestFailed(f"the query did not finish within {GCP_BILLING_QUERY_TIMEOUT_MS} ms")
    if response.errors:
        return GcpBillingExportRequestFailed(
            f"the query reported errors: {'; '.join(error.message for error in response.errors)}"
        )
    if response.page_token:
        return GcpBillingExportRequestFailed("the query returned more rows than one page holds")
    try:
        costs: Final = tuple(
            _Cost.model_validate({"day": row.f[0].v, "currency": row.f[1].v, "cost": row.f[2].v})
            for row in response.rows
        )
    except ValidationError as exc:
        return GcpBillingExportRequestFailed(f"unexpected response shape: {exc}")
    foreign: Final = sorted({cost.currency for cost in costs if cost.currency != "USD"})
    if foreign:
        return GcpBillingExportRequestFailed(f"the bill is in {', '.join(foreign)}, and only USD is compared")
    return MappingProxyType({cost.day.isoformat(): cost.cost for cost in costs})


async def fetch_gcp_daily_costs(
    start_date: date,
    end_date: date,
    *,
    table: str,
    service_names: Sequence[str],
    project_ids: Sequence[str] = (),
    endpoint: str | None = None,
    token: GcpTokenProvider = gcp_bigquery_token,
    http_post: BillingHttpPostJson = provider_billing_post_json,
) -> Mapping[str, float] | GcpBillingExportRequestFailed:
    """Cost net of credits in USD per UTC day (ISO date) for the closed range, read from the export ``table``."""
    name: Final = _TABLE.fullmatch(table)
    if name is None:
        return GcpBillingExportRequestFailed(f"table {table!r} is not a <project>.<dataset>.<table> name")
    base: Final = (endpoint or GCP_BILLING_BIGQUERY_DEFAULT_ENDPOINT).rstrip("/")
    try:
        bearer: Final = await token(name["project"])
    except Exception as exc:  # noqa: BLE001  # google-auth raises many types; each means the bill is unreadable
        return GcpBillingExportRequestFailed(f"could not get a Google token: {exc}")
    try:
        response: Final = await http_post(
            f"{base}/bigquery/v2/projects/{name['project']}/queries",
            _query(table, start_date, end_date, service_names, project_ids),
            MappingProxyType({"Authorization": f"Bearer {bearer}"}),
        )
    except httpx.HTTPStatusError as exc:
        return GcpBillingExportRequestFailed(f"HTTP {exc.response.status_code}: {exc.response.text[:300]}")
    except PROVIDER_BILLING_TRANSPORT_ERRORS as exc:
        return GcpBillingExportRequestFailed(f"request failed: could not reach {base} ({type(exc).__name__})")
    if response.status_code != 200:
        return GcpBillingExportRequestFailed(f"HTTP {response.status_code}: {response.text[:300]}")
    try:
        return _daily_costs(_QueryResponse.model_validate(response.json()))
    except (ValueError, ValidationError) as exc:
        return GcpBillingExportRequestFailed(f"unexpected response shape: {exc}")
