"""The captured-spend to provider-bill ratio: the share of a provider's bill that went through LiteLLM and was priced.

``capture_rate = captured_spend / provider_spend`` over the same UTC days. 1.0 means LiteLLM saw and priced every
dollar the provider billed, lower means traffic reaches the provider outside LiteLLM or cost tracking drops spend,
higher means LiteLLM prices above the bill or the provider bills under its listed prices. ``None`` means the provider
billed nothing, so there is no ratio.
"""

from collections.abc import Mapping
from typing import Final, Literal

from pydantic import ConfigDict, Field, TypeAdapter, model_validator

from litellm._logging import verbose_proxy_logger
from litellm.constants import (
    BEDROCK_COST_EXPLORER_DEFAULT_SERVICES,
    SPEND_CAPTURE_RATE_MAX_RANGE_DAYS,
    SPEND_CAPTURE_RATE_MAX_SETTLE_DAYS,
)
from litellm.types.llms.base import LiteLLMBaseModel

SpendCaptureProvider = Literal["openai", "bedrock", "anthropic"]

REMOVED_SPEND_CAPTURE_PROVIDERS: Final = frozenset({"azure", "vertex_ai"})
REMOVED_SPEND_CAPTURE_SETTINGS: Final = frozenset(
    {
        "azure_cost_management_scopes",
        "azure_cost_service_names",
        "gcp_billing_export_table",
        "gcp_billing_service_names",
        "gcp_billing_project_ids",
    }
)
_RAW_SETTINGS: Final = TypeAdapter(dict[str, object])
_RAW_LIST: Final = TypeAdapter(list[object])


class SpendCaptureRateCheckSettings(LiteLLMBaseModel):
    """``general_settings.spend_capture_rate_check``: the daily check of captured spend against the provider bill."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    providers: tuple[SpendCaptureProvider, ...] = ("openai",)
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

    @model_validator(mode="before")
    @classmethod
    def _drop_removed_providers(cls, raw: object) -> object:
        """Azure and Vertex AI reconciliation was removed; a config that still names them must keep booting."""
        if not isinstance(raw, Mapping):
            return raw
        settings: Final = _RAW_SETTINGS.validate_python(raw)
        providers: Final = settings.get("providers")
        listed: Final = (
            [str(provider) for provider in _RAW_LIST.validate_python(providers)]
            if isinstance(providers, (list, tuple))
            else None
        )
        if listed is not None and not listed:
            raise ValueError("providers must name at least one provider")
        stale: Final = sorted(
            {key for key in settings if key in REMOVED_SPEND_CAPTURE_SETTINGS}
            | {provider for provider in listed or () if provider in REMOVED_SPEND_CAPTURE_PROVIDERS}
        )
        if not stale:
            return settings
        verbose_proxy_logger.warning(
            "general_settings.spend_capture_rate_check: ignoring %s, provider cost reconciliation no longer "
            "supports Azure or Vertex AI",
            ", ".join(stale),
        )
        kept: Final = {key: value for key, value in settings.items() if key not in REMOVED_SPEND_CAPTURE_SETTINGS}
        if listed is None:
            return kept
        return {
            **kept,
            "providers": [provider for provider in listed if provider not in REMOVED_SPEND_CAPTURE_PROVIDERS],
        }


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
