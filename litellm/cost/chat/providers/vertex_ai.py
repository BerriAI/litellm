# What is this?
## Cost calculation for Google AI Studio / Vertex AI models
from collections.abc import Sequence
from typing import Final, Literal

import litellm
from litellm import verbose_logger
from litellm.constants import VERTEX_DEFERRED_SERVICE_TIER
from litellm.cost.batch.calculator import batch_cost_calculator
from litellm.cost.shared.rate_keys import is_above_128k
from litellm.cost.shared.token_cost import generic_cost_per_token
from litellm.cost.shared.uplifts import get_vertex_regional_endpoint_uplift
from litellm.types.utils import ModelInfo, ModelResponse, Usage

"""
Gemini pricing covers: 
- token
- image
- audio
- video
"""

"""
Vertex AI -> character based pricing 

Google AI Studio -> token based pricing
"""

models_without_dynamic_pricing: Final = ["gemini-1.0-pro", "gemini-pro", "gemini-2"]


def cost_router(
    model: str,
    custom_llm_provider: str,
    call_type: Literal["embedding", "aembedding"] | str,
) -> Literal["cost_per_character", "cost_per_token"]:
    """
    Route the cost calc to the right place, based on model/call_type/etc.

    Returns
        - str, the specific google cost calc function it should route to.
    """
    if (
        custom_llm_provider == "vertex_ai"
        and (
            "claude" in model
            or "llama" in model
            or "mistral" in model
            or "jamba" in model
            or "codestral" in model
            or "gemma" in model
        )
        or custom_llm_provider == "vertex_ai"
        and (call_type == "embedding" or call_type == "aembedding")
        or custom_llm_provider == "vertex_ai"
        and ("gemini-2" in model)
    ):
        return "cost_per_token"
    return "cost_per_character"


def cost_per_character(
    model: str,
    custom_llm_provider: str,
    usage: Usage,
    prompt_characters: float | None = None,
    completion_characters: float | None = None,
    service_tier: str | None = None,
    vertex_location: str | None = None,
    row: ModelInfo | None = None,
) -> tuple[float, float]:
    """
    Calculates the cost per character for a given VertexAI model, input messages, and response object.

    Input:
        - model: str, the model name without provider prefix
        - custom_llm_provider: str, "vertex_ai-*"
        - prompt_characters: float, the number of input characters
        - completion_characters: float, the number of output characters
        - service_tier: optional tier derived from Gemini trafficType
          ("priority" for ON_DEMAND_PRIORITY, "flex" for FLEX/batch).
        - vertex_location: the Vertex AI location serving the request; non-global
          locations apply the model's regional-endpoint uplift multiplier
        - row: the prices to bill instead of the model's cost map row

    Returns:
        Tuple[float, float] - prompt_cost_in_usd, completion_cost_in_usd

    Raises:
        Exception if model requires >128k pricing, but model cost not mapped
    """
    ## GET MODEL INFO
    model_info = litellm.get_model_info(model=model, custom_llm_provider=custom_llm_provider) if row is None else row

    ## CALCULATE INPUT COST
    if prompt_characters is None:
        prompt_cost, _ = cost_per_token(
            model=model,
            custom_llm_provider=custom_llm_provider,
            usage=usage,
            service_tier=service_tier,
            row=row,
        )
    else:
        try:
            if (
                is_above_128k(tokens=prompt_characters * 4)  # 1 token = 4 char
                and model not in models_without_dynamic_pricing
            ):
                ## check if character pricing, else default to token pricing
                if not (
                    "input_cost_per_character_above_128k_tokens" in model_info
                    and model_info["input_cost_per_character_above_128k_tokens"] is not None
                ):
                    raise ValueError(
                        f"model info for model={model} does not have 'input_cost_per_character_above_128k_tokens'-pricing for > 128k tokens\nmodel_info={model_info}"
                    )
                prompt_cost = prompt_characters * model_info["input_cost_per_character_above_128k_tokens"]
            else:
                if not (
                    "input_cost_per_character" in model_info and model_info["input_cost_per_character"] is not None
                ):
                    raise ValueError(
                        f"model info for model={model} does not have 'input_cost_per_character'-pricing\nmodel_info={model_info}"
                    )
                prompt_cost = prompt_characters * model_info["input_cost_per_character"]
        except Exception as e:
            verbose_logger.debug(
                "litellm.litellm_core_utils.llm_cost_calc.google.py::cost_per_character(): Exception occured - %s\nDefaulting to None",
                e,
            )
            prompt_cost, _ = cost_per_token(
                model=model,
                custom_llm_provider=custom_llm_provider,
                usage=usage,
                service_tier=service_tier,
                row=row,
            )

    ## CALCULATE OUTPUT COST
    if completion_characters is None:
        _, completion_cost = cost_per_token(
            model=model,
            custom_llm_provider=custom_llm_provider,
            usage=usage,
            service_tier=service_tier,
            row=row,
        )
    else:
        completion_tokens: Final = usage.completion_tokens
        try:
            if (
                is_above_128k(tokens=completion_characters * 4)  # 1 token = 4 char
                and model not in models_without_dynamic_pricing
            ):
                if not (
                    "output_cost_per_character_above_128k_tokens" in model_info
                    and model_info["output_cost_per_character_above_128k_tokens"] is not None
                ):
                    raise ValueError(
                        f"model info for model={model} does not have 'output_cost_per_character_above_128k_tokens' pricing\nmodel_info={model_info}"
                    )
                completion_cost = completion_tokens * model_info["output_cost_per_character_above_128k_tokens"]
            else:
                if not (
                    "output_cost_per_character" in model_info and model_info["output_cost_per_character"] is not None
                ):
                    raise ValueError(
                        f"model info for model={model} does not have 'output_cost_per_character'-pricing\nmodel_info={model_info}"
                    )
                completion_cost = completion_characters * model_info["output_cost_per_character"]
        except Exception as e:
            verbose_logger.debug(
                "litellm.litellm_core_utils.llm_cost_calc.google.py::cost_per_character(): Exception occured - %s\nDefaulting to None",
                e,
            )
            _, completion_cost = cost_per_token(
                model=model,
                custom_llm_provider=custom_llm_provider,
                usage=usage,
                service_tier=service_tier,
                row=row,
            )

    vertex_uplift: Final = get_vertex_regional_endpoint_uplift(model_info, vertex_location)
    return prompt_cost * vertex_uplift, completion_cost * vertex_uplift


def _handle_128k_pricing(
    model_info: ModelInfo,
    usage: Usage,
) -> tuple[float, float]:
    ## CALCULATE INPUT COST
    input_cost_per_token_above_128k_tokens: Final = model_info.get("input_cost_per_token_above_128k_tokens")
    output_cost_per_token_above_128k_tokens = model_info.get("output_cost_per_token_above_128k_tokens")

    prompt_tokens: Final = usage.prompt_tokens
    completion_tokens: Final = usage.completion_tokens

    if is_above_128k(tokens=prompt_tokens) and input_cost_per_token_above_128k_tokens is not None:
        prompt_cost = prompt_tokens * input_cost_per_token_above_128k_tokens
    else:
        prompt_cost = prompt_tokens * (model_info["input_cost_per_token"] or 0.0)

    ## CALCULATE OUTPUT COST
    output_cost_per_token_above_128k_tokens = model_info.get("output_cost_per_token_above_128k_tokens")
    if is_above_128k(tokens=completion_tokens) and output_cost_per_token_above_128k_tokens is not None:
        completion_cost = completion_tokens * output_cost_per_token_above_128k_tokens
    else:
        completion_cost = completion_tokens * (model_info["output_cost_per_token"] or 0.0)

    return prompt_cost, completion_cost


def cost_per_token(
    model: str,
    custom_llm_provider: str,
    usage: Usage,
    service_tier: str | None = None,
    vertex_location: str | None = None,
    row: ModelInfo | None = None,
) -> tuple[float, float]:
    """
    Calculates the cost per token for a given model, prompt tokens, and completion tokens.

    Input:
        - model: str, the model name without provider prefix
        - custom_llm_provider: str, either "vertex_ai-*" or "gemini"
        - prompt_tokens: float, the number of input tokens
        - completion_tokens: float, the number of output tokens
        - service_tier: optional tier derived from Gemini trafficType
          ("priority" for ON_DEMAND_PRIORITY, "flex" for FLEX/batch), or "deferred" for an
          Interactions API call Google ran on the Deferred tier, which bills at the batch rates
        - vertex_location: the Vertex AI location serving the request; non-global
          locations apply the model's regional-endpoint uplift multiplier
        - row: the prices to bill instead of the model's cost map row

    Returns:
        Tuple[float, float] - prompt_cost_in_usd, completion_cost_in_usd

    Raises:
        Exception if model requires >128k pricing, but model cost not mapped
    """

    ## GET MODEL INFO
    model_info: Final = (
        litellm.get_model_info(model=model, custom_llm_provider=custom_llm_provider) if row is None else row
    )

    if service_tier is not None and service_tier.lower() == VERTEX_DEFERRED_SERVICE_TIER:
        return batch_cost_calculator(
            usage=usage,
            model=model,
            custom_llm_provider=custom_llm_provider,
            model_info=model_info,
            vertex_location=vertex_location,
        )

    ## HANDLE 128k+ PRICING
    input_cost_per_token_above_128k_tokens: Final = model_info.get("input_cost_per_token_above_128k_tokens")
    output_cost_per_token_above_128k_tokens: Final = model_info.get("output_cost_per_token_above_128k_tokens")
    if input_cost_per_token_above_128k_tokens is not None or output_cost_per_token_above_128k_tokens is not None:
        prompt_cost_128k, completion_cost_128k = _handle_128k_pricing(
            model_info=model_info,
            usage=usage,
        )
        vertex_uplift: Final = get_vertex_regional_endpoint_uplift(model_info, vertex_location)
        return prompt_cost_128k * vertex_uplift, completion_cost_128k * vertex_uplift

    return generic_cost_per_token(
        model=model,
        custom_llm_provider=custom_llm_provider,
        usage=usage,
        service_tier=service_tier,
        vertex_location=vertex_location,
        model_info=row,
    )


def vertex_prompt_characters(messages: Sequence[object], prompt_characters: int | None) -> int | None:
    if len(messages) == 0:
        return prompt_characters
    return litellm.utils.count_characters(
        text=litellm.utils.get_formatted_prompt(data={"messages": messages}, call_type="completion")
    )


def vertex_completion_characters(completion_response: object) -> int | None:
    if not isinstance(completion_response, ModelResponse):
        return None
    return litellm.utils.count_characters(text=litellm.utils.get_response_string(response_obj=completion_response))
