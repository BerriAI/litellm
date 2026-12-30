from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from litellm.cost.shared.response_usage import ResponseTokenCounts
from litellm.types.utils import CallTypesLiteral, ModelInfo, StandardBuiltInToolsParams, Usage
from litellm.utils import CostPerToken

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LitellmLoggingObject


@dataclass(frozen=True, slots=True)
class Candidate:
    """One model name to try pricing under, with the provider its cost map row is looked up under."""

    model: str | None
    pricing_provider: str | None
    request_provider: str | None
    is_catalog_fallback: bool
    is_last_primary: bool
    is_last: bool


@dataclass(frozen=True, slots=True)
class CostRequest:
    """The normalized inputs of one ``completion_cost`` call. Each route reads only what it needs."""

    completion_response: object | None
    call_type: CallTypesLiteral
    candidates: tuple[Candidate, ...]
    custom_llm_provider: str | None
    pricing_provider: str | None
    region_name: str | None
    response_carries_usage: bool
    usage: Usage | None
    messages: Sequence[object]
    prompt: str
    completion: str | Sequence[str] | None
    total_time: float | None
    size: str | None
    quality: str | None
    n: int | None
    optional_params: Mapping[str, object] | None
    custom_pricing: bool | None
    custom_cost_per_token: CostPerToken | None
    custom_cost_per_second: float | None
    caller_set_prices: bool
    bills_provider_reported_cost: bool
    explicit_pricing: bool
    custom_priced_request_model: str | None
    requested_model: str | None
    selected_model: str | None
    priced_base_model: str | None
    model_info_override: ModelInfo | None
    deployment_model_info: ModelInfo | None
    bedrock_model_info: ModelInfo | None
    router_model_id: str | None
    standard_built_in_tools_params: StandardBuiltInToolsParams | None
    litellm_logging_obj: LitellmLoggingObject | None
    service_tier: str | None
    completion_window: str | None
    data_residency: str | None
    vertex_location: str | None
    response_api_base: str | None
    base_model: str | None
    invoked_model_id: str | None
    pricing_provider_override: str | None

    @property
    def reported_cost_applies(self) -> bool:
        return self.bills_provider_reported_cost or not self.caller_set_prices


@dataclass(frozen=True, slots=True)
class ResolvedCandidate:
    """A candidate after the response and the model name settled its provider, region, and token counts."""

    candidate: Candidate
    model: str
    custom_llm_provider: str | None
    region_name: str | None
    token_counts: ResponseTokenCounts
