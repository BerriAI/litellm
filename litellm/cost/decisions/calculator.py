from typing import Final

from pydantic import TypeAdapter

import litellm
from litellm.cost.shared.decisions_pricing import decisions_pricing_fields, decisions_request_price
from litellm.cost.shared.request import PreparedCostRequest
from litellm.cost.shared.utils import generic_cost_per_token
from litellm.types.utils import ModelInfo
from litellm.utils import cached_model_info_for_call


def decisions_cost(prepared: PreparedCostRequest) -> tuple[float, float] | None:
    model: Final = prepared.model
    custom_llm_provider: Final = prepared.custom_llm_provider
    usage_block: Final = prepared.usage
    api_base: Final = prepared.request.api_base
    api_key: Final = prepared.request.api_key
    service_tier: Final = prepared.request.service_tier
    data_residency: Final = prepared.request.data_residency
    decisions_model_info: Final = cached_model_info_for_call(model, custom_llm_provider, api_base, api_key)
    decisions_overrides: Final = decisions_pricing_fields(
        litellm.model_cost.get(decisions_model_info["key"], {})  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # model cost map is dynamically loaded
    )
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
            model_info=TypeAdapter(ModelInfo).validate_python({**decisions_model_info, **decisions_overrides}),
        )
    return None
