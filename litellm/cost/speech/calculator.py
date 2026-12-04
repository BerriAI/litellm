from typing import Final

import litellm
from litellm.cost.shared.request import PreparedCostRequest
from litellm.cost.shared.utils import generic_cost_per_character, generic_cost_per_token, select_cost_metric_for_model
from litellm.cost.speech.providers.vertex_ai import vertex_speech_cost
from litellm.types.llms.openai import HttpxBinaryResponseContent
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


def speech_cost(prepared: PreparedCostRequest) -> tuple[float, float]:
    model: Final = prepared.model
    model_without_prefix: Final = prepared.provider_model
    custom_llm_provider: Final = prepared.custom_llm_provider
    usage_block: Final = prepared.usage
    prompt_characters: Final = prepared.request.prompt_characters
    completion_characters: Final = prepared.request.completion_characters
    service_tier: Final = prepared.request.service_tier
    data_residency: Final = prepared.request.data_residency
    call_type: Final = prepared.request.call_type
    if custom_llm_provider in ("vertex_ai", "vertex_ai_beta"):
        lyria_generation_cost: Final = vertex_speech_cost(model_without_prefix)
        if lyria_generation_cost is not None:
            return 0.0, lyria_generation_cost
    speech_model_info: Final = cached_get_model_info_helper(
        model=model_without_prefix,
        custom_llm_provider=custom_llm_provider,
        preserve_unset_costs=True,
    )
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
