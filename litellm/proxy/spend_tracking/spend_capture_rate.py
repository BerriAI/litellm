"""Compare the spend LiteLLM captured for a provider against what that provider billed for the same UTC days.

LiteLLM's side is ``LiteLLM_DailyUserSpend``, summed over the ``custom_llm_provider`` values that land on the
provider's bill. The provider's side is its billing API, read with the customer's own billing credential
(OpenAI: the organization costs endpoint and an admin key in ``OPENAI_ADMIN_KEY``; Anthropic: the
Usage and Cost Analytics API and an admin key in ``ANTHROPIC_ADMIN_KEY``; Bedrock: AWS Cost Explorer
and the proxy's AWS credentials; Azure: Cost Management and the proxy's Azure identity; Vertex AI: the Cloud
Billing BigQuery export and the proxy's Google credentials).
"""

import hashlib
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, TypeAlias

from pydantic import ConfigDict, TypeAdapter
from typing_extensions import assert_never

from litellm._internal_context import with_service_target
from litellm._logging import verbose_proxy_logger
from litellm.constants import (
    BEDROCK_COST_EXPLORER_DEFAULT_SERVICES,
    GCP_BILLING_DEFAULT_SERVICES,
    SPEND_CAPTURE_RATE_CHECK_JOB_ID,
    SPEND_CAPTURE_RATE_CHECK_LOCK_TTL_SECONDS,
    SPEND_CAPTURE_RATE_DOCS_URL,
)
from litellm.cost.billing.anthropic import (
    ANTHROPIC_ADMIN_API_BASE_ENV_VAR,
    ANTHROPIC_ADMIN_KEY_ENV_VAR,
    AnthropicCostRequestFailed,
    fetch_anthropic_daily_costs,
)
from litellm.cost.billing.azure import (
    AZURE_COST_MANAGEMENT_ENDPOINT_ENV_VAR,
    AzureCostManagementRequestFailed,
    AzureTokenProvider,
    azure_management_token,
    fetch_azure_daily_costs,
)
from litellm.cost.billing.bedrock import (
    AWS_COST_EXPLORER_ENDPOINT_ENV_VAR,
    AWS_COST_EXPLORER_ROLE_ARN_ENV_VAR,
    AwsCostExplorerRequestFailed,
    AwsRequestSigner,
    BillingHttpPost,
    fetch_bedrock_daily_costs,
    provider_billing_post,
    sign_cost_explorer_request,
)
from litellm.cost.billing.openai import (
    OPENAI_ADMIN_API_BASE_ENV_VAR,
    OPENAI_ADMIN_KEY_ENV_VAR,
    BillingHttpGet,
    OpenAICostsRequestFailed,
    fetch_openai_daily_costs,
    provider_billing_get,
)
from litellm.llms.custom_httpx.provider_billing import BillingHttpPostJson, provider_billing_post_json
from litellm.llms.vertex_ai.billing_export import (
    GCP_BILLING_BIGQUERY_ENDPOINT_ENV_VAR,
    GcpBillingExportRequestFailed,
    GcpTokenProvider,
    fetch_gcp_daily_costs,
    gcp_bigquery_token,
)
from litellm.proxy.db.db_transaction_queue.pod_lock_manager import POD_LOCK_TARGET
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.proxy.spend_capture_rate import (
    CaptureRateDay,
    CaptureRateReport,
    SpendCaptureProvider,
    SpendCaptureRateCheckSettings,
)

if TYPE_CHECKING:
    from litellm.caching.redis_cache import RedisCache
    from litellm.proxy.db.db_transaction_queue.pod_lock_manager import PodLockManager
    from litellm.proxy.utils import PrismaClient

OPENAI_BILLED_LITELLM_PROVIDERS: Final = ("openai", "text-completion-openai")
BEDROCK_BILLED_LITELLM_PROVIDERS: Final = ("bedrock", "bedrock_mantle")
AZURE_BILLED_LITELLM_PROVIDERS: Final = ("azure", "azure_text", "azure_ai")
VERTEX_AI_BILLED_LITELLM_PROVIDERS: Final = ("vertex_ai", "vertex_ai_beta")
ANTHROPIC_BILLED_LITELLM_PROVIDERS: Final = ("anthropic", "anthropic_text")

CaptureRatePublisher: TypeAlias = Callable[[SpendCaptureProvider, float | None], None]

_CAPTURED_SPEND_BY_DAY_SQL: Final = """
    SELECT date, COALESCE(SUM(spend), 0)::float AS spend
    FROM "LiteLLM_DailyUserSpend"
    WHERE date >= $1 AND date <= $2 AND custom_llm_provider = ANY($3::text[])
    GROUP BY date
"""

_STORED_BILL_BY_DAY_SQL: Final = """
    SELECT date, billed_spend AS spend
    FROM "LiteLLM_ProviderDailyBilledSpend"
    WHERE provider = $1 AND date >= $2 AND date <= $3 AND scope = $4
"""

_STORE_BILL_SQL: Final = """
    INSERT INTO "LiteLLM_ProviderDailyBilledSpend" (provider, date, billed_spend, scope, fetched_at)
    SELECT $1, bill.day, bill.spend, $4, CURRENT_TIMESTAMP
    FROM UNNEST($2::text[], $3::float8[]) AS bill(day, spend)
    ON CONFLICT (provider, date)
    DO UPDATE SET billed_spend = EXCLUDED.billed_spend, scope = EXCLUDED.scope, fetched_at = EXCLUDED.fetched_at
"""


@dataclass(frozen=True, slots=True)
class ProviderBillingCredentialMissing:
    provider: SpendCaptureProvider
    env_var: str


@dataclass(frozen=True, slots=True)
class ProviderBillingRequestFailed:
    provider: SpendCaptureProvider
    detail: str


ProviderBillingFailure: TypeAlias = ProviderBillingCredentialMissing | ProviderBillingRequestFailed
CheckResult: TypeAlias = CaptureRateReport | ProviderBillingFailure


class _CapturedSpendRow(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    date: str
    spend: float


_CAPTURED_SPEND_ROWS: Final = TypeAdapter(tuple[_CapturedSpendRow, ...])


async def captured_spend_by_day(
    prisma_client: "PrismaClient",
    *,
    litellm_providers: Sequence[str],
    start_date: date,
    end_date: date,
) -> Mapping[str, float]:
    """LiteLLM's tracked spend per UTC day (ISO date) for the given ``custom_llm_provider`` values."""
    from litellm.proxy.utils import query_raw_rows

    rows: Final = await query_raw_rows(
        prisma_client.db,
        _CAPTURED_SPEND_BY_DAY_SQL,
        start_date.isoformat(),
        end_date.isoformat(),
        tuple(litellm_providers),
    )
    return MappingProxyType({row.date: row.spend for row in _CAPTURED_SPEND_ROWS.validate_python(rows)})


async def stored_bill_by_day(
    prisma_client: "PrismaClient", *, provider: SpendCaptureProvider, start_date: date, end_date: date, scope: str
) -> Mapping[str, float]:
    """The provider's bill per UTC day (ISO date) for the days the scheduled check stored under ``scope``."""
    from litellm.proxy.utils import query_raw_rows

    rows: Final = await query_raw_rows(
        prisma_client.db, _STORED_BILL_BY_DAY_SQL, provider, start_date.isoformat(), end_date.isoformat(), scope
    )
    return MappingProxyType({row.date: row.spend for row in _CAPTURED_SPEND_ROWS.validate_python(rows)})


async def store_bill(prisma_client: "PrismaClient", report: CaptureRateReport, scope: str) -> None:
    """Keep every day of a bill the scheduled check read; a day read again takes the provider's latest figure."""
    try:
        await prisma_client.db.execute_raw(
            _STORE_BILL_SQL,
            report.provider,
            [day.date for day in report.days],
            [day.provider_spend for day in report.days],
            scope,
        )
    except Exception as exc:  # noqa: BLE001  # a bill that cannot be stored must not stop the check or its alert
        verbose_proxy_logger.warning("Spend capture-rate check: could not store the %s bill: %s", report.provider, exc)


def _ratio(captured: float, billed: float) -> float | None:
    return None if billed <= 0 else captured / billed


def _days(start_date: date, end_date: date) -> tuple[date, ...]:
    return tuple(start_date + timedelta(days=offset) for offset in range((end_date - start_date).days + 1))


def compute_capture_rate(
    *,
    provider: SpendCaptureProvider,
    start_date: date,
    end_date: date,
    captured_by_day: Mapping[str, float],
    billed_by_day: Mapping[str, float],
    threshold: float,
    upper_threshold: float | None = None,
) -> CaptureRateReport:
    days: Final = tuple(
        CaptureRateDay(
            date=day.isoformat(),
            captured_spend=captured_by_day.get(day.isoformat(), 0.0),
            provider_spend=billed_by_day.get(day.isoformat(), 0.0),
            capture_rate=_ratio(captured_by_day.get(day.isoformat(), 0.0), billed_by_day.get(day.isoformat(), 0.0)),
        )
        for day in _days(start_date, end_date)
    )
    captured: Final = sum(day.captured_spend for day in days)
    billed: Final = sum(day.provider_spend for day in days)
    rate: Final = _ratio(captured, billed)
    return CaptureRateReport(
        provider=provider,
        start_date=start_date.isoformat(),
        end_date=end_date.isoformat(),
        captured_spend=captured,
        provider_spend=billed,
        capture_rate=rate,
        threshold=threshold,
        below_threshold=rate is not None and rate < threshold,
        upper_threshold=upper_threshold,
        above_threshold=rate is not None and upper_threshold is not None and rate > upper_threshold,
        days=days,
    )


@dataclass(frozen=True, slots=True)
class BedrockBillingScope:
    services: Sequence[str] = BEDROCK_COST_EXPLORER_DEFAULT_SERVICES
    linked_account_ids: Sequence[str] = ()


@dataclass(frozen=True, slots=True)
class AzureBillingScope:
    scopes: Sequence[str] = ()
    service_names: Sequence[str] = ()


@dataclass(frozen=True, slots=True)
class AzureBillingTransport:
    token: AzureTokenProvider = azure_management_token
    http_post: BillingHttpPostJson = provider_billing_post_json


@dataclass(frozen=True, slots=True)
class GcpBillingScope:
    table: str | None = None
    service_names: Sequence[str] = GCP_BILLING_DEFAULT_SERVICES
    project_ids: Sequence[str] = ()


@dataclass(frozen=True, slots=True)
class GcpBillingTransport:
    token: GcpTokenProvider = gcp_bigquery_token
    http_post: BillingHttpPostJson = provider_billing_post_json


@dataclass(frozen=True, slots=True)
class AwsBillingTransport:
    sign: AwsRequestSigner = sign_cost_explorer_request
    http_post: BillingHttpPost = provider_billing_post


_DEFAULT_BEDROCK_SCOPE: Final = BedrockBillingScope()
_DEFAULT_AWS_TRANSPORT: Final = AwsBillingTransport()
_DEFAULT_AZURE_SCOPE: Final = AzureBillingScope()
_DEFAULT_AZURE_TRANSPORT: Final = AzureBillingTransport()
_DEFAULT_GCP_SCOPE: Final = GcpBillingScope()
_DEFAULT_GCP_TRANSPORT: Final = GcpBillingTransport()


def _configured(env_var: str) -> Sequence[str]:
    """The billing endpoint or role a bill is read through is part of which bill it is; neither is a credential."""
    return (get_secret_str(env_var) or "",)


def _bill_filters(
    provider: SpendCaptureProvider,
    *,
    openai_project_ids: Sequence[str],
    anthropic_workspace_ids: Sequence[str],
    bedrock_scope: BedrockBillingScope,
    azure_scope: AzureBillingScope,
    gcp_scope: GcpBillingScope,
) -> Sequence[Sequence[str]]:
    match provider:
        case "openai":
            return (openai_project_ids, _configured(OPENAI_ADMIN_API_BASE_ENV_VAR))
        case "bedrock":
            return (
                bedrock_scope.services,
                bedrock_scope.linked_account_ids,
                _configured(AWS_COST_EXPLORER_ENDPOINT_ENV_VAR),
                _configured(AWS_COST_EXPLORER_ROLE_ARN_ENV_VAR),
            )
        case "azure":
            return (azure_scope.scopes, azure_scope.service_names, _configured(AZURE_COST_MANAGEMENT_ENDPOINT_ENV_VAR))
        case "vertex_ai":
            return (
                (gcp_scope.table or "",),
                gcp_scope.service_names,
                gcp_scope.project_ids,
                _configured(GCP_BILLING_BIGQUERY_ENDPOINT_ENV_VAR),
            )
        case "anthropic":
            return (anthropic_workspace_ids, _configured(ANTHROPIC_ADMIN_API_BASE_ENV_VAR))
        case _:
            assert_never(provider)


def bill_scope(
    provider: SpendCaptureProvider,
    *,
    openai_project_ids: Sequence[str],
    anthropic_workspace_ids: Sequence[str],
    bedrock_scope: BedrockBillingScope,
    azure_scope: AzureBillingScope,
    gcp_scope: GcpBillingScope,
) -> str:
    """Names the slice of ``provider``'s bill these filters select, so a stored day is reused only for the same slice."""
    filters: Final = _bill_filters(
        provider,
        openai_project_ids=openai_project_ids,
        anthropic_workspace_ids=anthropic_workspace_ids,
        bedrock_scope=bedrock_scope,
        azure_scope=azure_scope,
        gcp_scope=gcp_scope,
    )
    return hashlib.sha256(json.dumps([sorted(set(values)) for values in filters]).encode()).hexdigest()


async def _provider_bill(
    provider: SpendCaptureProvider,
    start_date: date,
    end_date: date,
    *,
    openai_project_ids: Sequence[str],
    anthropic_workspace_ids: Sequence[str],
    bedrock_scope: BedrockBillingScope,
    azure_scope: AzureBillingScope,
    gcp_scope: GcpBillingScope,
    http_get: BillingHttpGet,
    aws_transport: AwsBillingTransport,
    azure_transport: AzureBillingTransport,
    gcp_transport: GcpBillingTransport,
) -> Mapping[str, float] | ProviderBillingFailure:
    match provider:
        case "openai":
            admin_key: Final = get_secret_str(OPENAI_ADMIN_KEY_ENV_VAR)
            if admin_key is None:
                return ProviderBillingCredentialMissing(provider, OPENAI_ADMIN_KEY_ENV_VAR)
            openai_bill: Final = await fetch_openai_daily_costs(
                start_date,
                end_date,
                admin_key=admin_key,
                admin_api_base=get_secret_str(OPENAI_ADMIN_API_BASE_ENV_VAR),
                project_ids=openai_project_ids,
                http_get=http_get,
            )
            if isinstance(openai_bill, OpenAICostsRequestFailed):
                return ProviderBillingRequestFailed(provider, openai_bill.detail)
            return openai_bill
        case "bedrock":
            bedrock_bill: Final = await fetch_bedrock_daily_costs(
                start_date,
                end_date,
                services=bedrock_scope.services,
                linked_account_ids=bedrock_scope.linked_account_ids,
                endpoint=get_secret_str(AWS_COST_EXPLORER_ENDPOINT_ENV_VAR),
                sign=aws_transport.sign,
                http_post=aws_transport.http_post,
            )
            if isinstance(bedrock_bill, AwsCostExplorerRequestFailed):
                return ProviderBillingRequestFailed(provider, bedrock_bill.detail)
            return bedrock_bill
        case "azure":
            if not azure_scope.scopes:
                return ProviderBillingRequestFailed(
                    provider, "set azure_cost_management_scopes under general_settings.spend_capture_rate_check"
                )
            azure_bill: Final = await fetch_azure_daily_costs(
                start_date,
                end_date,
                scopes=azure_scope.scopes,
                service_names=azure_scope.service_names,
                endpoint=get_secret_str(AZURE_COST_MANAGEMENT_ENDPOINT_ENV_VAR),
                token=azure_transport.token,
                http_post=azure_transport.http_post,
            )
            if isinstance(azure_bill, AzureCostManagementRequestFailed):
                return ProviderBillingRequestFailed(provider, azure_bill.detail)
            return azure_bill
        case "vertex_ai":
            if gcp_scope.table is None:
                return ProviderBillingRequestFailed(
                    provider, "set gcp_billing_export_table under general_settings.spend_capture_rate_check"
                )
            gcp_bill: Final = await fetch_gcp_daily_costs(
                start_date,
                end_date,
                table=gcp_scope.table,
                service_names=gcp_scope.service_names,
                project_ids=gcp_scope.project_ids,
                endpoint=get_secret_str(GCP_BILLING_BIGQUERY_ENDPOINT_ENV_VAR),
                token=gcp_transport.token,
                http_post=gcp_transport.http_post,
            )
            if isinstance(gcp_bill, GcpBillingExportRequestFailed):
                return ProviderBillingRequestFailed(provider, gcp_bill.detail)
            return gcp_bill
        case "anthropic":
            anthropic_admin_key: Final = get_secret_str(ANTHROPIC_ADMIN_KEY_ENV_VAR)
            if anthropic_admin_key is None:
                return ProviderBillingCredentialMissing(provider, ANTHROPIC_ADMIN_KEY_ENV_VAR)
            anthropic_bill: Final = await fetch_anthropic_daily_costs(
                start_date,
                end_date,
                admin_key=anthropic_admin_key,
                admin_api_base=get_secret_str(ANTHROPIC_ADMIN_API_BASE_ENV_VAR),
                workspace_ids=anthropic_workspace_ids,
                http_get=http_get,
            )
            if isinstance(anthropic_bill, AnthropicCostRequestFailed):
                return ProviderBillingRequestFailed(provider, anthropic_bill.detail)
            return anthropic_bill
        case _:
            assert_never(provider)


_BILLED_LITELLM_PROVIDERS: Final[Mapping[SpendCaptureProvider, Sequence[str]]] = MappingProxyType(
    {
        "openai": OPENAI_BILLED_LITELLM_PROVIDERS,
        "bedrock": BEDROCK_BILLED_LITELLM_PROVIDERS,
        "azure": AZURE_BILLED_LITELLM_PROVIDERS,
        "vertex_ai": VERTEX_AI_BILLED_LITELLM_PROVIDERS,
        "anthropic": ANTHROPIC_BILLED_LITELLM_PROVIDERS,
    }
)


def _missing_spans(days: Sequence[date], stored: Mapping[str, float]) -> tuple[tuple[date, date], ...]:
    """Each unbroken run of days with no stored bill, so a stored stretch between two runs is not read again."""
    missing: Final = tuple(day for day in days if day.isoformat() not in stored)
    starts: Final = tuple(day for day in missing if (day - timedelta(days=1)).isoformat() in stored or day == days[0])
    ends: Final = tuple(day for day in missing if (day + timedelta(days=1)).isoformat() in stored or day == days[-1])
    return tuple(zip(starts, ends, strict=True))


async def _bill_for_spans(
    spans: Sequence[tuple[date, date]],
    read: Callable[[date, date], Awaitable[Mapping[str, float] | ProviderBillingFailure]],
) -> Mapping[str, float] | ProviderBillingFailure:
    """Reads the spans in order and stops at the first one the provider fails, since the report has failed by then."""
    if not spans:
        return {}
    bill: Final = await read(*spans[0])
    if isinstance(bill, (ProviderBillingCredentialMissing, ProviderBillingRequestFailed)):
        return bill
    rest: Final = await _bill_for_spans(spans[1:], read)
    return (
        rest if isinstance(rest, (ProviderBillingCredentialMissing, ProviderBillingRequestFailed)) else {**bill, **rest}
    )


async def capture_rate_report(
    prisma_client: "PrismaClient",
    *,
    provider: SpendCaptureProvider,
    start_date: date,
    end_date: date,
    threshold: float,
    upper_threshold: float | None = None,
    openai_project_ids: Sequence[str] = (),
    anthropic_workspace_ids: Sequence[str] = (),
    bedrock_scope: BedrockBillingScope = _DEFAULT_BEDROCK_SCOPE,
    azure_scope: AzureBillingScope = _DEFAULT_AZURE_SCOPE,
    gcp_scope: GcpBillingScope = _DEFAULT_GCP_SCOPE,
    http_get: BillingHttpGet = provider_billing_get,
    aws_transport: AwsBillingTransport = _DEFAULT_AWS_TRANSPORT,
    azure_transport: AzureBillingTransport = _DEFAULT_AZURE_TRANSPORT,
    gcp_transport: GcpBillingTransport = _DEFAULT_GCP_TRANSPORT,
    use_stored_bill: bool = False,
) -> CheckResult:
    """With ``use_stored_bill``, stored days come from the table and the provider is asked only for the rest."""
    stored: Final[Mapping[str, float]] = (
        await stored_bill_by_day(
            prisma_client,
            provider=provider,
            start_date=start_date,
            end_date=end_date,
            scope=bill_scope(
                provider,
                openai_project_ids=openai_project_ids,
                anthropic_workspace_ids=anthropic_workspace_ids,
                bedrock_scope=bedrock_scope,
                azure_scope=azure_scope,
                gcp_scope=gcp_scope,
            ),
        )
        if use_stored_bill
        else {}
    )
    billed: Final = await _bill_for_spans(
        _missing_spans(_days(start_date, end_date), stored),
        lambda first, last: _provider_bill(
            provider,
            first,
            last,
            openai_project_ids=openai_project_ids,
            anthropic_workspace_ids=anthropic_workspace_ids,
            bedrock_scope=bedrock_scope,
            azure_scope=azure_scope,
            gcp_scope=gcp_scope,
            http_get=http_get,
            aws_transport=aws_transport,
            azure_transport=azure_transport,
            gcp_transport=gcp_transport,
        ),
    )
    if isinstance(billed, (ProviderBillingCredentialMissing, ProviderBillingRequestFailed)):
        return billed
    captured: Final = await captured_spend_by_day(
        prisma_client,
        litellm_providers=_BILLED_LITELLM_PROVIDERS[provider],
        start_date=start_date,
        end_date=end_date,
    )
    return compute_capture_rate(
        provider=provider,
        start_date=start_date,
        end_date=end_date,
        captured_by_day=captured,
        billed_by_day={**billed, **stored},
        threshold=threshold,
        upper_threshold=upper_threshold,
    )


def alert_message(result: CheckResult) -> str | None:
    """The alert a check outcome warrants, or ``None`` when the capture rate is healthy."""
    match result:
        case ProviderBillingCredentialMissing(provider=provider, env_var=env_var):
            return (
                f"Spend capture-rate check: {env_var} is not set, so the {provider} bill cannot be read. "
                f"Set it or remove general_settings.spend_capture_rate_check. {SPEND_CAPTURE_RATE_DOCS_URL}"
            )
        case ProviderBillingRequestFailed(provider=provider, detail=detail):
            return f"Spend capture-rate check: could not read the {provider} bill ({detail}). {SPEND_CAPTURE_RATE_DOCS_URL}"
        case CaptureRateReport():
            if result.capture_rate is None:
                return None
            compared: Final = (
                f"LiteLLM captured ${result.captured_spend:,.2f} against the ${result.provider_spend:,.2f} "
                f"{result.provider} bill for {result.start_date} to {result.end_date}"
            )
            if result.below_threshold:
                return (
                    f"Spend capture rate for {result.provider} is {result.capture_rate:.1%}, under the "
                    f"{result.threshold:.0%} threshold: {compared}. "
                    f"Requests reach {result.provider} outside LiteLLM or cost tracking is dropping spend. "
                    f"{SPEND_CAPTURE_RATE_DOCS_URL}"
                )
            if result.above_threshold and result.upper_threshold is not None:
                return (
                    f"Spend capture rate for {result.provider} is {result.capture_rate:.1%}, over the "
                    f"{result.upper_threshold:.0%} upper threshold: {compared}. "
                    f"LiteLLM prices above what {result.provider} billed. {SPEND_CAPTURE_RATE_DOCS_URL}"
                )
            return None
        case _:
            assert_never(result)


def _published_rate(result: CheckResult) -> float | None:
    """The gauge value: the rate, or ``None`` (NaN on the gauge) when this window produced no rate."""
    return result.capture_rate if isinstance(result, CaptureRateReport) else None


async def _check_every_provider(
    prisma_client: "PrismaClient",
    settings: SpendCaptureRateCheckSettings,
    *,
    publish: CaptureRatePublisher,
    today: date | None,
    http_get: BillingHttpGet,
    aws_transport: AwsBillingTransport,
    azure_transport: AzureBillingTransport,
    gcp_transport: GcpBillingTransport,
) -> tuple[CheckResult, ...]:
    """Check every configured provider over the settled days before ``today``, store each bill and publish each outcome."""
    end_date: Final = (today or datetime.now(timezone.utc).date()) - timedelta(days=settings.settle_days)
    start_date: Final = end_date - timedelta(days=settings.lookback_days - 1)
    bedrock_scope: Final = BedrockBillingScope(
        settings.bedrock_cost_explorer_services, settings.bedrock_linked_account_ids
    )
    azure_scope: Final = AzureBillingScope(settings.azure_cost_management_scopes, settings.azure_cost_service_names)
    gcp_scope: Final = GcpBillingScope(
        settings.gcp_billing_export_table, settings.gcp_billing_service_names, settings.gcp_billing_project_ids
    )
    results: Final = tuple(
        [
            await capture_rate_report(
                prisma_client,
                provider=provider,
                start_date=start_date,
                end_date=end_date,
                threshold=settings.threshold,
                upper_threshold=settings.upper_threshold,
                openai_project_ids=settings.openai_project_ids,
                anthropic_workspace_ids=settings.anthropic_workspace_ids,
                bedrock_scope=bedrock_scope,
                azure_scope=azure_scope,
                gcp_scope=gcp_scope,
                http_get=http_get,
                aws_transport=aws_transport,
                azure_transport=azure_transport,
                gcp_transport=gcp_transport,
            )
            for provider in settings.providers
        ]
    )
    for result in results:
        if isinstance(result, CaptureRateReport):
            await store_bill(
                prisma_client,
                result,
                bill_scope(
                    result.provider,
                    openai_project_ids=settings.openai_project_ids,
                    anthropic_workspace_ids=settings.anthropic_workspace_ids,
                    bedrock_scope=bedrock_scope,
                    azure_scope=azure_scope,
                    gcp_scope=gcp_scope,
                ),
            )
        publish(result.provider, _published_rate(result))
        verbose_proxy_logger.info("Spend capture-rate check: %s", result)
    return results


def _alert_messages(results: Sequence[CheckResult]) -> tuple[str, ...]:
    return tuple(message for message in map(alert_message, results) if message is not None)


async def run_spend_capture_rate_check(
    prisma_client: "PrismaClient",
    settings: SpendCaptureRateCheckSettings,
    *,
    alert: Callable[[str], Awaitable[None]],
    publish: CaptureRatePublisher,
    today: date | None = None,
    http_get: BillingHttpGet = provider_billing_get,
    aws_transport: AwsBillingTransport = _DEFAULT_AWS_TRANSPORT,
    azure_transport: AzureBillingTransport = _DEFAULT_AZURE_TRANSPORT,
    gcp_transport: GcpBillingTransport = _DEFAULT_GCP_TRANSPORT,
) -> tuple[CheckResult, ...]:
    """Check every configured provider, publish each rate, and alert on every outcome that warrants one."""
    results: Final = await _check_every_provider(
        prisma_client,
        settings,
        publish=publish,
        today=today,
        http_get=http_get,
        aws_transport=aws_transport,
        azure_transport=azure_transport,
        gcp_transport=gcp_transport,
    )
    for message in _alert_messages(results):
        await alert(message)
    return results


async def run_scheduled_spend_capture_rate_check(
    prisma_client: "PrismaClient",
    settings: SpendCaptureRateCheckSettings,
    *,
    pod_lock_manager: "PodLockManager | None",
    alert: Callable[[str], Awaitable[None]],
    publish: CaptureRatePublisher,
    today: date | None = None,
    http_get: BillingHttpGet = provider_billing_get,
    aws_transport: AwsBillingTransport = _DEFAULT_AWS_TRANSPORT,
    azure_transport: AzureBillingTransport = _DEFAULT_AZURE_TRANSPORT,
    gcp_transport: GcpBillingTransport = _DEFAULT_GCP_TRANSPORT,
) -> tuple[CheckResult, ...]:
    """Every worker publishes its own gauge; the first replica whose finished check has an alert claims the window."""
    results: Final = await _check_every_provider(
        prisma_client,
        settings,
        publish=publish,
        today=today,
        http_get=http_get,
        aws_transport=aws_transport,
        azure_transport=azure_transport,
        gcp_transport=gcp_transport,
    )
    messages: Final = _alert_messages(results)
    if not messages:
        return results
    if not await _claims_alert_window(pod_lock_manager):
        verbose_proxy_logger.info("Spend capture-rate check: another pod alerted this window")
        return results
    for message in messages:
        await alert(message)
    return results


async def _claims_alert_window(pod_lock_manager: "PodLockManager | None") -> bool:
    """The lock is left to expire, so every replica firing within its TTL of the winner stays quiet."""
    redis_cache: Final = None if pod_lock_manager is None else pod_lock_manager.redis_cache
    if pod_lock_manager is None or redis_cache is None:
        return True
    acquired: Final = await pod_lock_manager.acquire_lock(
        cronjob_id=SPEND_CAPTURE_RATE_CHECK_JOB_ID, ttl=SPEND_CAPTURE_RATE_CHECK_LOCK_TTL_SECONDS
    )
    return acquired or not await _lock_is_held(pod_lock_manager, redis_cache)


@with_service_target(POD_LOCK_TARGET)
async def _lock_is_held(pod_lock_manager: "PodLockManager", redis_cache: "RedisCache") -> bool:
    try:
        return bool(
            await redis_cache.async_get_cache(pod_lock_manager.get_redis_lock_key(SPEND_CAPTURE_RATE_CHECK_JOB_ID))
        )
    except Exception as exc:  # noqa: BLE001  # an unreadable lock must not silence the alert
        verbose_proxy_logger.warning("Spend capture-rate check: could not read the lock: %s", exc)
        return False
