from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Final, Protocol

from litellm._logging import verbose_logger
from litellm.litellm_core_utils.llm_cost_calc.utils import generic_cost_per_token
from litellm.llms.deepseek.cost_calculator import cost_per_token as deepseek_cost_per_token
from litellm.llms.fireworks_ai.cost_calculator import cost_per_token as fireworks_cost_per_token
from litellm.llms.lemonade.cost_calculator import cost_per_token as lemonade_cost_per_token
from litellm.llms.perplexity.cost_calculator import cost_per_token as perplexity_cost_per_token
from litellm.llms.tencent.cost_calculator import cost_per_token as tencent_cost_per_token
from litellm.llms.xai.cost_calculator import cost_per_token as xai_cost_per_token
from litellm.types.utils import CallTypesLiteral, ModelInfo, ModelInfoBase, Usage
from litellm.utils import cached_model_info_for_call

_USAGE_ONLY_CALCULATORS: Final[Mapping[str, Callable[[str, Usage], tuple[float, float]]]] = MappingProxyType(
    {
        "deepseek": deepseek_cost_per_token,
        "fireworks_ai": fireworks_cost_per_token,
        "lemonade": lemonade_cost_per_token,
        "perplexity": perplexity_cost_per_token,
        "tencent": tencent_cost_per_token,
        "xai": xai_cost_per_token,
    }
)


@dataclass(frozen=True, slots=True)
class ChatCostRequest:
    model: str
    provider_model: str
    custom_llm_provider: str
    usage: Usage
    call_type: CallTypesLiteral = "completion"
    response_time_ms: float | None = 0.0
    prompt_characters: int | None = None
    completion_characters: int | None = None
    request_model: str | None = None
    service_tier: str | None = None
    data_residency: str | None = None
    vertex_location: str | None = None
    model_info: ModelInfo | None = None
    api_base: str | None = None
    api_key: str | None = None


class ChatCostCalculator(Protocol):
    def calculate(self, request: ChatCostRequest) -> tuple[float, float]: ...


def has_token_or_tiered_pricing(model_info: ModelInfoBase) -> bool:
    return (
        (model_info.get("input_cost_per_token") or 0.0) > 0
        or (model_info.get("output_cost_per_token") or 0.0) > 0
        or model_info.get("tiered_pricing") is not None
    )


class GenericChatCostCalculator:
    def calculate(self, request: ChatCostRequest) -> tuple[float, float]:
        return generic_cost_per_token(
            model=request.model,
            usage=request.usage,
            custom_llm_provider=request.custom_llm_provider,
            service_tier=request.service_tier,
            data_residency=request.data_residency,
            model_info=request.model_info,
        )


@dataclass(frozen=True, slots=True)
class ProviderChatCostCalculator:
    generic: ChatCostCalculator

    def calculate(self, request: ChatCostRequest) -> tuple[float, float]:
        if (calculator := _USAGE_ONLY_CALCULATORS.get(request.custom_llm_provider)) is not None:
            return calculator(request.model, request.usage)
        match request.custom_llm_provider:
            case "vertex_ai":
                from litellm.llms.vertex_ai.cost_calculator import cost_per_character, cost_per_token, cost_router

                metric: Final = cost_router(
                    model=request.provider_model,
                    custom_llm_provider=request.custom_llm_provider,
                    call_type=request.call_type,
                )
                if metric == "cost_per_character":
                    return cost_per_character(
                        model=request.provider_model,
                        custom_llm_provider=request.custom_llm_provider,
                        prompt_characters=request.prompt_characters,
                        completion_characters=request.completion_characters,
                        usage=request.usage,
                        service_tier=request.service_tier,
                        vertex_location=request.vertex_location,
                    )
                return cost_per_token(
                    model=request.provider_model,
                    custom_llm_provider=request.custom_llm_provider,
                    usage=request.usage,
                    service_tier=request.service_tier,
                    vertex_location=request.vertex_location,
                )
            case "anthropic":
                from litellm.llms.anthropic.cost_calculation import cost_per_token

                return cost_per_token(model=request.model, usage=request.usage, service_tier=request.service_tier)
            case "bedrock":
                if request.model_info is not None:
                    return self.generic.calculate(replace(request, data_residency=None))
                from litellm.llms.bedrock.cost_calculation import cost_per_token

                return cost_per_token(model=request.model, usage=request.usage, service_tier=request.service_tier)
            case "openai":
                from litellm.llms.openai.cost_calculation import cost_per_token

                return cost_per_token(
                    model=request.model,
                    usage=request.usage,
                    service_tier=request.service_tier,
                    data_residency=request.data_residency,
                )
            case "databricks":
                from litellm.llms.databricks.cost_calculator import cost_per_token

                return cost_per_token(model=request.model, usage=request.usage, service_tier=request.service_tier)
            case "azure":
                from litellm.llms.azure.cost_calculation import cost_per_token

                return cost_per_token(
                    model=request.model,
                    usage=request.usage,
                    response_time_ms=request.response_time_ms,
                    service_tier=request.service_tier,
                )
            case "gemini":
                from litellm.llms.gemini.cost_calculator import cost_per_token

                return cost_per_token(model=request.model, usage=request.usage, service_tier=request.service_tier)
            case "dashscope" | "qwencloud" | "qwen_ai_platform":
                from litellm.llms.dashscope.cost_calculator import cost_per_token

                return cost_per_token(
                    model=request.model, usage=request.usage, custom_llm_provider=request.custom_llm_provider
                )
            case "azure_ai":
                from litellm.llms.azure_ai.cost_calculator import cost_per_token

                return cost_per_token(
                    model=request.model,
                    usage=request.usage,
                    response_time_ms=request.response_time_ms,
                    request_model=request.request_model,
                    service_tier=request.service_tier,
                )
            case _:
                model_info: Final = cached_model_info_for_call(
                    request.model, request.custom_llm_provider, request.api_base, request.api_key
                )
                if has_token_or_tiered_pricing(model_info):
                    return self.generic.calculate(request)
                verbose_logger.debug(
                    "No per-token, tiered, or per-second pricing for model=%s; cost is 0", request.model
                )
                return 0.0, 0.0
