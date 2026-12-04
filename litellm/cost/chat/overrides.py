from litellm.cost.shared.utils import generic_cost_per_token
from litellm.types.utils import ModelInfo, Usage


def override_token_cost(
    model: str,
    usage: Usage,
    provider: str | None,
    model_info: ModelInfo,
    service_tier: str | None,
    data_residency: str | None,
    vertex_location: str | None,
) -> tuple[float, float]:
    if provider == "anthropic":
        from litellm.cost.chat.providers.anthropic import cost_per_token

        return cost_per_token(model=model, usage=usage, service_tier=service_tier, model_info=model_info)
    return generic_cost_per_token(
        model=model,
        usage=usage,
        custom_llm_provider=provider or "",
        service_tier=service_tier,
        data_residency=data_residency,
        vertex_location=vertex_location,
        model_info=model_info,
    )
