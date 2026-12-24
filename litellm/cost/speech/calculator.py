from typing import Final

import litellm
from litellm.cost.shared.rate_keys import select_cost_metric_for_model
from litellm.types.llms.openai import HttpxBinaryResponseContent
from litellm.types.utils import CallTypesLiteral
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


def unpriced_speech_cost(
    *,
    model: str,
    model_without_prefix: str,
    custom_llm_provider: str,
    prompt_characters: int | None,
    call_type: CallTypesLiteral,
) -> tuple[float, float]:
    """What a speech call costs once the Rust cost core has declined it: nothing, or the error its row calls for."""
    speech_model_info: Final = cached_get_model_info_helper(
        model=model_without_prefix,
        custom_llm_provider=custom_llm_provider,
        preserve_unset_costs=True,
    )
    if select_cost_metric_for_model(speech_model_info) == "cost_per_character" and prompt_characters is None:
        raise ValueError(
            f"prompt_characters must be provided for tts calls. prompt_characters={prompt_characters}, model={model}, custom_llm_provider={custom_llm_provider}, call_type={call_type}"
        )
    return 0.0, 0.0
