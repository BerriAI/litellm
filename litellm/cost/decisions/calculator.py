from typing import Final

import litellm
from litellm.cost.shared.decisions_pricing import decisions_pricing_fields, decisions_request_price
from litellm.cost.shared.model_resolution import model_info_with_rates
from litellm.cost.shared.token_cost import generic_cost_per_token
from litellm.types.utils import ModelInfo, Usage
from litellm.utils import cached_model_info_for_call


def decisions_cost(
    model: str,
    custom_llm_provider: str,
    usage_block: Usage,
    api_base: str | None,
    api_key: str | None,
    service_tier: str | None,
    data_residency: str | None,
    model_info: ModelInfo | None = None,
    vertex_location: str | None = None,
) -> tuple[float, float] | None:
    decisions_model_info: Final = (
        model_info
        if model_info is not None
        else cached_model_info_for_call(model, custom_llm_provider, api_base, api_key)
    )
    raw_row: Final = (
        litellm.model_cost.get(decisions_model_info["key"], {})  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # model cost map is dynamically loaded
        if "key" in decisions_model_info
        else {}
    )
    decisions_overrides: Final = decisions_pricing_fields(raw_row) or decisions_pricing_fields(decisions_model_info)
    request_price: Final = decisions_request_price(decisions_model_info, decisions_overrides)
    if request_price is not None:
        return request_price, 0.0
    if decisions_overrides:
        return generic_cost_per_token(
            model=model,
            usage=usage_block,
            custom_llm_provider=custom_llm_provider,
            service_tier=service_tier,
            data_residency=data_residency,
            vertex_location=vertex_location,
            model_info=model_info_with_rates(decisions_model_info, decisions_overrides),
        )
    return None
