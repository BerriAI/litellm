from typing import Final

from pydantic import TypeAdapter, ValidationError

from litellm.constants import OPENAI_AUDIO_TRANSCRIPTION_PROVIDERS, TRANSCRIPTION_ADDON_PRICING_MODELS_KEY
from litellm.cost.shared.model_info import model_info_for_cost as _cost_map_model_info
from litellm.cost.shared.model_resolution import raw_cost_map_entry as _raw_cost_map_entry
from litellm.cost.shared.response_usage import get_transcription_usage_duration as _get_transcription_usage_duration
from litellm.cost.shared.token_cost import generic_cost_per_token
from litellm.cost.transcription.pricing import TRANSCRIPTION_SECOND_RATE_KEYS as _TRANSCRIPTION_SECOND_RATE_KEYS
from litellm.cost.transcription.pricing import TRANSCRIPTION_TOKEN_RATE_KEYS as _TRANSCRIPTION_TOKEN_RATE_KEYS
from litellm.cost.transcription.pricing import declared_transcription_rate as _declared_transcription_rate
from litellm.cost.transcription.providers.groq import transcription_billed_duration
from litellm.litellm_core_utils.audio_utils.utils import normalized_audio_duration_seconds
from litellm.litellm_core_utils.core_helpers import as_str_mapping, attribute_or_none
from litellm.types.utils import ModelInfo, PromptTokensDetailsWrapper, Usage
from litellm.utils import cached_get_model_info_helper


def transcription_pricing_provider(model: str, custom_llm_provider: str | None) -> str | None:
    if custom_llm_provider not in OPENAI_AUDIO_TRANSCRIPTION_PROVIDERS:
        return custom_llm_provider
    provider_info: Final = _cost_map_model_info(model, custom_llm_provider)
    if (
        _declared_transcription_rate(provider_info, _TRANSCRIPTION_TOKEN_RATE_KEYS + _TRANSCRIPTION_SECOND_RATE_KEYS)
        is not None
    ):
        return custom_llm_provider
    return "openai"


def _transcription_uses_token_pricing(
    model: str,
    custom_llm_provider: str | None,
    usage_block: Usage | None,
) -> bool:
    if usage_block is None:
        return False

    model_info: Final = cached_get_model_info_helper(model=model, custom_llm_provider=custom_llm_provider)
    if (
        _declared_transcription_rate(model_info, _TRANSCRIPTION_TOKEN_RATE_KEYS) is None
        and _declared_transcription_rate(model_info, _TRANSCRIPTION_SECOND_RATE_KEYS) is not None
    ):
        return False

    return transcription_reports_tokens(usage_block)


def transcription_reports_tokens(usage_block: Usage) -> bool:
    prompt_tokens_val: Final = getattr(usage_block, "prompt_tokens", 0) or 0
    completion_tokens_val: Final = getattr(usage_block, "completion_tokens", 0) or 0
    prompt_details: Final[PromptTokensDetailsWrapper | None] = getattr(usage_block, "prompt_tokens_details", None)

    if prompt_details is not None:
        audio_token_count: Final = getattr(prompt_details, "audio_tokens", 0) or 0
        text_token_count: Final = getattr(prompt_details, "text_tokens", 0) or 0
        if audio_token_count > 0 or text_token_count > 0:
            return True

    return (prompt_tokens_val > 0) or (completion_tokens_val > 0)


def transcription_duration_for_cost(completion_response: object) -> float:
    billed_duration: Final = _get_transcription_usage_duration(completion_response)
    if billed_duration is not None and billed_duration > 0:
        return billed_duration
    hidden_params: Final = as_str_mapping(attribute_or_none(completion_response, "_hidden_params")) or {}
    measured_duration: Final = normalized_audio_duration_seconds(
        hidden_params.get("audio_transcription_duration", attribute_or_none(completion_response, "duration"))
    )
    return measured_duration if measured_duration is not None and measured_duration > 0 else 0.0


def transcription_addon_pricing_models_of(response: object) -> tuple[str, ...]:
    hidden_params: Final = as_str_mapping(attribute_or_none(response, "_hidden_params")) or {}
    try:
        return ADDON_PRICING_MODELS.validate_python(hidden_params.get(TRANSCRIPTION_ADDON_PRICING_MODELS_KEY, ()))
    except ValidationError:
        return ()


def _transcription_addon_cost(response: object, custom_llm_provider: str | None, duration: float) -> float:
    from litellm.cost.shared.audio import cost_per_second as openai_cost_per_second

    return sum(
        (
            openai_cost_per_second(model=addon, custom_llm_provider=custom_llm_provider, duration=duration)[0]
            for addon in transcription_addon_pricing_models_of(response)
            if _raw_cost_map_entry(addon) is not None
        ),
        0.0,
    )


def deployment_row_transcription_cost(
    row: ModelInfo,
    *,
    model: str,
    custom_llm_provider: str,
    usage: Usage,
    response: object | None,
    duration: float,
    service_tier: str | None,
    data_residency: str | None,
) -> tuple[float, float] | None:
    """Price a transcription from the deployment's own row. None means the row prices neither the reported tokens nor seconds."""
    from litellm.cost.shared.audio import cost_per_second as openai_cost_per_second

    model_without_prefix: Final = model.removeprefix(f"{custom_llm_provider}/")
    prices_tokens: Final = (
        _declared_transcription_rate(row, _TRANSCRIPTION_TOKEN_RATE_KEYS) is not None
        or row.get("tiered_pricing") is not None
    )
    if prices_tokens and transcription_reports_tokens(usage):
        from litellm.cost.shared.rust_routes import rust_token_kind_cost

        return rust_token_kind_cost(
            "generic_tokens", model, custom_llm_provider, usage, service_tier, data_residency, None, row=dict(row)
        ) or generic_cost_per_token(
            model=model,
            usage=usage,
            custom_llm_provider=custom_llm_provider,
            service_tier=service_tier,
            data_residency=data_residency,
            model_info=row,
        )
    if row.get("input_cost_per_second") is None and row.get("output_cost_per_second") is None:
        return None
    prompt_cost, completion_cost = openai_cost_per_second(
        model=model_without_prefix, custom_llm_provider=custom_llm_provider, duration=duration, row=row
    )
    return prompt_cost + _transcription_addon_cost(response, custom_llm_provider, duration), completion_cost


def transcription_cost(model: str, custom_llm_provider: str | None, duration: float) -> tuple[float, float]:
    from litellm.cost.shared.audio import cost_per_second as openai_cost_per_second

    return openai_cost_per_second(model=model, custom_llm_provider=custom_llm_provider, duration=duration)


ADDON_PRICING_MODELS: Final = TypeAdapter(tuple[str, ...])


def calculate_transcription_cost(
    *,
    model: str,
    model_without_prefix: str,
    custom_llm_provider: str,
    usage_block: Usage,
    service_tier: str | None,
    data_residency: str | None,
    response: object | None,
    audio_transcription_file_duration: float,
) -> tuple[float, float]:
    transcription_provider: Final = transcription_pricing_provider(model_without_prefix, custom_llm_provider)
    if _transcription_uses_token_pricing(model_without_prefix, transcription_provider, usage_block):
        return generic_cost_per_token(
            model=model,
            usage=usage_block,
            custom_llm_provider=transcription_provider,
            service_tier=service_tier,
            data_residency=data_residency,
        )

    billed_duration: Final = transcription_billed_duration(
        model_without_prefix, custom_llm_provider, audio_transcription_file_duration
    )
    from litellm.cost.shared.audio import cost_per_second as openai_cost_per_second

    transcription_prompt_cost, transcription_completion_cost = openai_cost_per_second(
        model=model_without_prefix,
        custom_llm_provider=transcription_provider,
        duration=billed_duration,
    )
    return (
        transcription_prompt_cost + _transcription_addon_cost(response, transcription_provider, billed_duration),
        transcription_completion_cost,
    )
