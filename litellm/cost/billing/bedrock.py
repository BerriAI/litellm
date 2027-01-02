"""AWS Cost Explorer ``GetCostAndUsage``: the USD an AWS account was billed per UTC day for the Bedrock services.

Cost Explorer is a global service served from one endpoint and signed for ``us-east-1``. It is read with the proxy's
own AWS credentials, or with the role in ``AWS_COST_EXPLORER_ROLE_ARN`` when the bill lives in another account, and
needs ``ce:GetCostAndUsage``.
"""

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import chain
from types import MappingProxyType
from typing import Final, TypeAlias

import httpx2 as httpx
from pydantic import ConfigDict, Field, FiniteFloat, ValidationError

from litellm.constants import (
    AWS_COST_EXPLORER_DEFAULT_ENDPOINT,
    AWS_COST_EXPLORER_SIGNING_REGION,
    BEDROCK_COST_EXPLORER_SERVICE_NAMES,
    BEDROCK_COST_EXPLORER_SERVICE_SUFFIX,
    PROVIDER_BILLING_TIMEOUT_SECONDS,
)
from litellm.llms.custom_httpx.provider_billing import PROVIDER_BILLING_TRANSPORT_ERRORS, provider_billing_client
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.base import LiteLLMBaseModel

AWS_COST_EXPLORER_ROLE_ARN_ENV_VAR: Final = "AWS_COST_EXPLORER_ROLE_ARN"
AWS_COST_EXPLORER_ENDPOINT_ENV_VAR: Final = "AWS_COST_EXPLORER_ENDPOINT"
_GET_COST_AND_USAGE_TARGET: Final = "AWSInsightsIndexService.GetCostAndUsage"
_COST_METRIC: Final = "UnblendedCost"
_ROLE_SESSION_NAME: Final = "litellm-spend-capture-rate"

AwsRequestSigner: TypeAlias = Callable[[str, bytes, Mapping[str, str]], Awaitable[Mapping[str, str]]]
BillingHttpPost: TypeAlias = Callable[[str, bytes, Mapping[str, str]], Awaitable[httpx.Response]]


@dataclass(frozen=True, slots=True)
class AwsCostExplorerRequestFailed:
    detail: str


class _CostAmount(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    amount: FiniteFloat = Field(alias="Amount")
    unit: str = Field(alias="Unit")


class _CostPeriod(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    start: date = Field(alias="Start")


class _CostTotal(LiteLLMBaseModel):
    """A day without the requested metric is an unreadable bill, never a zero one."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    unblended_cost: _CostAmount = Field(alias=_COST_METRIC)


class _CostResult(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    period: _CostPeriod = Field(alias="TimePeriod")
    total: _CostTotal = Field(alias="Total")

    def day_amounts(self) -> tuple[tuple[str, _CostAmount], ...]:
        return ((self.period.start.isoformat(), self.total.unblended_cost),)


class _CostPage(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    results: tuple[_CostResult, ...] = Field(alias="ResultsByTime")
    next_page_token: str | None = Field(None, alias="NextPageToken")


class _ServiceCost(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    keys: tuple[str] = Field(alias="Keys")
    metrics: _CostTotal = Field(alias="Metrics")


class _CostByServiceResult(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    period: _CostPeriod = Field(alias="TimePeriod")
    groups: tuple[_ServiceCost, ...] = Field(alias="Groups")

    def day_amounts(self) -> tuple[tuple[str, _CostAmount], ...]:
        day: Final = self.period.start.isoformat()
        return tuple((day, group.metrics.unblended_cost) for group in self.groups if is_bedrock_service(group.keys[0]))


class _CostByServicePage(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    results: tuple[_CostByServiceResult, ...] = Field(alias="ResultsByTime")
    next_page_token: str | None = Field(None, alias="NextPageToken")


def is_bedrock_service(service: str) -> bool:
    """Bedrock bills its own models under two SERVICE names and each third-party model under a suffixed one."""
    return service in BEDROCK_COST_EXPLORER_SERVICE_NAMES or service.endswith(BEDROCK_COST_EXPLORER_SERVICE_SUFFIX)


def signing_region(url: str) -> str:
    """The region in a ``ce.<region>.amazonaws.com[.cn]`` host, so an endpoint in another partition signs for it."""
    labels: Final = (httpx.URL(url).host or "").split(".")
    is_regional: Final = len(labels) >= 4 and labels[0] == "ce" and labels[2] == "amazonaws"
    return labels[1] if is_regional else AWS_COST_EXPLORER_SIGNING_REGION


def _sign_with_proxy_credentials(url: str, body: bytes, headers: Mapping[str, str]) -> Mapping[str, str]:
    from botocore.auth import SigV4Auth
    from botocore.awsrequest import AWSRequest

    from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM

    region: Final = signing_region(url)
    role_arn: Final = get_secret_str(AWS_COST_EXPLORER_ROLE_ARN_ENV_VAR)
    credentials: Final = BaseAWSLLM().get_credentials(
        aws_region_name=region,
        aws_role_name=role_arn,
        aws_session_name=None if role_arn is None else _ROLE_SESSION_NAME,
    )
    request: Final = AWSRequest(method="POST", url=url, data=body, headers=dict(headers))
    SigV4Auth(credentials, "ce", region).add_auth(request)
    return dict(request.headers.items())


async def sign_cost_explorer_request(url: str, body: bytes, headers: Mapping[str, str]) -> Mapping[str, str]:
    """Resolving credentials can call STS, so it runs off the event loop."""
    return await asyncio.to_thread(_sign_with_proxy_credentials, url, body, headers)


async def provider_billing_post(url: str, body: bytes, headers: Mapping[str, str]) -> httpx.Response:
    client: Final = provider_billing_client()
    return await client.post(url, data=body, headers=dict(headers), timeout=PROVIDER_BILLING_TIMEOUT_SECONDS)


def _dimension(key: str, values: Sequence[str]) -> Mapping[str, object]:
    return {"Dimensions": {"Key": key, "Values": list(values)}}


def _cost_scope(services: Sequence[str], linked_account_ids: Sequence[str]) -> Mapping[str, object]:
    """Cost Explorer only filters SERVICE by exact name, so with no ``services`` the bill is grouped by SERVICE instead."""
    by_account: Final = [_dimension("LINKED_ACCOUNT", linked_account_ids)] if linked_account_ids else []
    if not services:
        return {
            "GroupBy": [{"Type": "DIMENSION", "Key": "SERVICE"}],
            **({"Filter": by_account[0]} if by_account else {}),
        }
    by_service: Final = _dimension("SERVICE", services)
    return {"Filter": {"And": [by_service, *by_account]} if by_account else by_service}


def _http_failure(response: httpx.Response) -> AwsCostExplorerRequestFailed:
    return AwsCostExplorerRequestFailed(f"HTTP {response.status_code}: {response.text[:300]}")


async def fetch_bedrock_daily_costs(
    start_date: date,
    end_date: date,
    *,
    services: Sequence[str],
    linked_account_ids: Sequence[str] = (),
    endpoint: str | None = None,
    sign: AwsRequestSigner = sign_cost_explorer_request,
    http_post: BillingHttpPost = provider_billing_post,
) -> Mapping[str, float] | AwsCostExplorerRequestFailed:
    """Unblended USD billed per UTC day (ISO date) over the closed range, following pagination.

    Sums ``services`` when any are listed, otherwise every service ``is_bedrock_service`` accepts.
    """
    url: Final = (endpoint or AWS_COST_EXPLORER_DEFAULT_ENDPOINT).rstrip("/") + "/"
    query: Final[Mapping[str, object]] = MappingProxyType(
        {
            "TimePeriod": {"Start": start_date.isoformat(), "End": (end_date + timedelta(days=1)).isoformat()},
            "Granularity": "DAILY",
            "Metrics": [_COST_METRIC],
            **_cost_scope(services, linked_account_ids),
        }
    )
    headers: Final = MappingProxyType(
        {"Content-Type": "application/x-amz-json-1.1", "X-Amz-Target": _GET_COST_AND_USAGE_TARGET}
    )

    page_model: Final = _CostPage if services else _CostByServicePage

    async def fetch_from(
        token: str | None,
    ) -> tuple[_CostResult | _CostByServiceResult, ...] | AwsCostExplorerRequestFailed:
        body: Final = json.dumps({**query, **({} if token is None else {"NextPageToken": token})}).encode()
        try:
            signed: Final = await sign(url, body, headers)
        except Exception as exc:  # noqa: BLE001  # botocore and STS raise many types; each means the bill is unreadable
            return AwsCostExplorerRequestFailed(f"could not sign the request with AWS credentials: {exc}")
        try:
            response: Final = await http_post(url, body, signed)
        except httpx.HTTPStatusError as exc:
            return _http_failure(exc.response)
        except PROVIDER_BILLING_TRANSPORT_ERRORS as exc:
            return AwsCostExplorerRequestFailed(f"request failed: could not reach {url} ({type(exc).__name__})")
        if response.status_code != 200:
            return _http_failure(response)
        try:
            page: Final = page_model.model_validate(response.json())
        except (ValueError, ValidationError) as exc:
            return AwsCostExplorerRequestFailed(f"unexpected response shape: {exc}")
        if page.next_page_token is None:
            return page.results
        rest: Final = await fetch_from(page.next_page_token)
        return rest if isinstance(rest, AwsCostExplorerRequestFailed) else page.results + rest

    results: Final = await fetch_from(None)
    if isinstance(results, AwsCostExplorerRequestFailed):
        return results
    amounts: Final = tuple(chain.from_iterable(result.day_amounts() for result in results))
    foreign: Final = sorted({amount.unit for _, amount in amounts if amount.unit != "USD"})
    if foreign:
        return AwsCostExplorerRequestFailed(f"the bill is in {', '.join(foreign)}, and only USD is compared")
    return MappingProxyType(
        {day: sum(amount.amount for other, amount in amounts if other == day) for day in {day for day, _ in amounts}}
    )
