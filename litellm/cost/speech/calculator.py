from typing import Final

import litellm
from litellm.cost.shared.rate_keys import select_cost_metric_for_model
from litellm.cost.shared.token_cost import generic_cost_per_character, generic_cost_per_token
from litellm.cost.speech.providers.vertex_ai import vertex_speech_cost
from litellm.types.llms.openai import HttpxBinaryResponseContent
from litellm.types.utils import CallTypesLiteral, ModelInfoBase, Usage
from litellm.utils import cached_get_model_info_helper


def speech_billed_characters(
    speech_response: HttpxBinaryResponseContent | None, prompt: str, custom_llm_provider: str | None
) -> int:
    reported: Final = speech_response.hidden_params.get("billed_characters") if speech_response is not None else None
    if isinstance(reported, int):
        return reported
    if custom_llm_provider == "openai":
        return len(prompt)
    return litellm.utils.count_characters(text=prompt)


def speech_billed_seconds(response: object) -> float | None:
    reported: Final = (
        response.hidden_params.get("billed_seconds") if isinstance(response, HttpxBinaryResponseContent) else None
    )
    return reported if isinstance(reported, (int, float)) else None


def speech_cost_per_billed_second(model_info: ModelInfoBase, response: object) -> float | None:
    billed_seconds: Final = speech_billed_seconds(response)
    rate: Final = model_info.get("output_cost_per_second")
    return None if rate is None or billed_seconds is None else rate * billed_seconds


def speech_cost(
    *,
    model: str,
    model_without_prefix: str,
    custom_llm_provider: str,
    usage_block: Usage,
    prompt_characters: int | None,
    completion_characters: int | None,
    service_tier: str | None,
    data_residency: str | None,
    call_type: CallTypesLiteral,
    response: object,
) -> tuple[float, float]:
    if custom_llm_provider in ("vertex_ai", "vertex_ai_beta"):
        lyria_generation_cost: Final = vertex_speech_cost(model_without_prefix)
        if lyria_generation_cost is not None:
            return 0.0, lyria_generation_cost
    speech_model_info: Final = cached_get_model_info_helper(
        model=model_without_prefix,
        custom_llm_provider=custom_llm_provider,
        preserve_unset_costs=True,
    )
    per_second: Final = speech_cost_per_billed_second(speech_model_info, response)
    if per_second is not None:
        return 0.0, per_second
    cost_metric: Final = select_cost_metric_for_model(speech_model_info)
    prompt_cost: float = 0.0
    completion_cost: float = 0.0
    if cost_metric == "cost_per_character":
        if prompt_characters is None:
            raise ValueError(
                f"prompt_characters must be provided for tts calls. prompt_characters={prompt_characters}, model={model}, custom_llm_provider={custom_llm_provider}, call_type={call_type}"
            )
        _prompt_cost, _completion_cost = generic_cost_per_character(
            model=model_without_prefix,
            custom_llm_provider=custom_llm_provider,
            prompt_characters=prompt_characters,
            completion_characters=0,
            custom_prompt_cost=None,
            custom_completion_cost=0,
        )
        if _prompt_cost is None or _completion_cost is None:
            raise ValueError(
                f"cost for tts call is None. prompt_cost={_prompt_cost}, completion_cost={_completion_cost}, model={model_without_prefix}, custom_llm_provider={custom_llm_provider}, prompt_characters={prompt_characters}, completion_characters={completion_characters}"
            )
        prompt_cost = _prompt_cost
        completion_cost = _completion_cost
    elif cost_metric == "cost_per_token":
        prompt_cost, completion_cost = generic_cost_per_token(
            model=model_without_prefix,
            usage=usage_block,
            custom_llm_provider=custom_llm_provider,
            service_tier=service_tier,
            data_residency=data_residency,
        )

    return prompt_cost, completion_cost
