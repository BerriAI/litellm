"""The captured-spend to provider-bill ratio: the share of a provider's bill that went through LiteLLM and was priced.

``capture_rate = captured_spend / provider_spend`` over the same UTC days. 1.0 means LiteLLM saw and priced every
dollar the provider billed, lower means traffic reaches the provider outside LiteLLM or cost tracking drops spend,
higher means LiteLLM prices above the bill or the provider bills under its listed prices. ``None`` means the provider
billed nothing, so there is no ratio.
"""

from typing import Literal

from pydantic import ConfigDict, Field

from litellm.constants import (
    BEDROCK_COST_EXPLORER_DEFAULT_SERVICES,
    GCP_BILLING_DEFAULT_SERVICES,
    SPEND_CAPTURE_RATE_MAX_RANGE_DAYS,
    SPEND_CAPTURE_RATE_MAX_SETTLE_DAYS,
)
from litellm.types.llms.base import LiteLLMBaseModel

SpendCaptureProvider = Literal["openai", "bedrock", "azure", "vertex_ai", "anthropic"]


class SpendCaptureRateCheckSettings(LiteLLMBaseModel):
    """``general_settings.spend_capture_rate_check``: the daily check of captured spend against the provider bill."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    providers: tuple[SpendCaptureProvider, ...] = Field(("openai",), min_length=1)
    threshold: float = Field(0.9, gt=0, le=1)
    upper_threshold: float | None = Field(
        1.1, gt=1, description="Also alert when the rate is over this; null never alerts on a rate above 1.0"
    )
    lookback_days: int = Field(7, ge=1, le=SPEND_CAPTURE_RATE_MAX_RANGE_DAYS)
    settle_days: int = Field(
        3,
        ge=1,
        le=SPEND_CAPTURE_RATE_MAX_SETTLE_DAYS,
        description="Most recent UTC days left out of the window, today included, so a bill that lags is not read early",
    )
    openai_project_ids: tuple[str, ...] = Field(
        (),
        description=(
            "Scope the OpenAI bill to these project ids; empty compares against the whole organization. Captured "
            "spend is never scoped, so list every project LiteLLM's OpenAI keys belong to"
        ),
    )
    anthropic_workspace_ids: tuple[str, ...] = Field(
        (),
        description=(
            "Scope the Anthropic bill to these workspace ids; empty compares against the whole organization. Captured "
            "spend is never scoped, so list every workspace LiteLLM's Anthropic keys belong to"
        ),
    )
    bedrock_cost_explorer_services: tuple[str, ...] = Field(
        BEDROCK_COST_EXPLORER_DEFAULT_SERVICES,
        min_length=1,
        description=(
            "AWS Cost Explorer SERVICE names summed as the Bedrock bill. Models sold through AWS Marketplace are billed "
            "under their own service name, so list each one LiteLLM calls"
        ),
    )
    bedrock_linked_account_ids: tuple[str, ...] = Field(
        (),
        description=(
            "Scope the Bedrock bill to these AWS account ids; empty compares against every account the billing "
            "credential can see. Captured spend is never scoped, so list every account LiteLLM's Bedrock traffic uses"
        ),
    )
    azure_cost_management_scopes: tuple[str, ...] = Field(
        (),
        description=(
            "Azure Cost Management scopes summed as the Azure bill, such as /subscriptions/<id> or "
            "/subscriptions/<id>/resourceGroups/<name>. Required for the azure provider"
        ),
    )
    azure_cost_service_names: tuple[str, ...] = Field(
        (),
        description=(
            "Limit the Azure bill to these Cost Management ServiceName values; empty counts every charge in the "
            "scopes, which fits a subscription or resource group that holds only model deployments"
        ),
    )
    gcp_billing_export_table: str | None = Field(
        None,
        description=(
            "The Cloud Billing standard usage cost export table in BigQuery, as <project>.<dataset>.<table>. Required "
            "for the vertex_ai provider"
        ),
    )
    gcp_billing_service_names: tuple[str, ...] = Field(
        GCP_BILLING_DEFAULT_SERVICES,
        min_length=1,
        description=(
            "service.description values in the export summed as the Vertex AI bill. Partner models are billed under "
            "their own service name, so list each one LiteLLM calls"
        ),
    )
    gcp_billing_project_ids: tuple[str, ...] = Field(
        (),
        description=(
            "Scope the Google Cloud bill to these project ids; empty compares against every project in the export. "
            "Captured spend is never scoped, so list every project LiteLLM's Vertex AI traffic uses"
        ),
    )


class CaptureRateDay(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    date: str
    captured_spend: float
    provider_spend: float
    capture_rate: float | None


class CaptureRateReport(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    provider: SpendCaptureProvider
    start_date: str
    end_date: str
    captured_spend: float
    provider_spend: float
    capture_rate: float | None
    threshold: float
    below_threshold: bool
    upper_threshold: float | None
    above_threshold: bool
    days: tuple[CaptureRateDay, ...]
