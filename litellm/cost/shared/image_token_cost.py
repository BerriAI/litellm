from collections.abc import Callable, Mapping
from typing import Final

from pydantic import TypeAdapter

from litellm._internal_context import current_billing_time
from litellm.cost.shared.rate_keys import get_cost_per_unit
from litellm.cost.shared.token_cost import TokenTypeCostBreakdown, generic_cost_per_token, get_token_type_cost_breakdown
from litellm.cost.shared.token_details import token_detail_value
from litellm.litellm_core_utils.core_helpers import attribute_or_none
from litellm.types.llms.base import CachedTokensDetails
from litellm.types.utils import (
    CompletionTokensDetailsWrapper,
    ImageResponse,
    ModelInfo,
    PromptTokensDetailsWrapper,
    Usage,
)
from litellm.utils import get_model_info

_IMAGE_TOKEN_DETAILS: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])


_IMAGE_TOKEN_RATE_KEYS: Final[tuple[str, ...]] = (
    "input_cost_per_token",
    "output_cost_per_token",
    "input_cost_per_image_token",
    "output_cost_per_image_token",
)


def prices_tokens(model_info: ModelInfo) -> bool:
    """Whether the price table carries any token rate, so a token-priced calculator can bill from usage."""
    return any(model_info.get(key) is not None for key in _IMAGE_TOKEN_RATE_KEYS)


def flat_image_cost(model_info: ModelInfo | None, image_response: ImageResponse) -> float:
    """The per-image price times the images returned; 0.0 when the table sets no per-image price."""
    if model_info is None:
        return 0.0
    output_cost_per_image: Final = get_cost_per_unit(model_info, "output_cost_per_image", default_value=None) or 0.0
    num_images: Final = len(image_response.data) if image_response.data else 0
    return output_cost_per_image * num_images


def resolve_image_model_info(model: str, custom_llm_provider: str, model_info: ModelInfo | None) -> ModelInfo:
    """The price table an image cost calculator consults for ``model``.

    ``shared_backend_model_info`` keeps deployment prices off the shared ``{provider}/{model}`` key, so
    a name lookup alone reads the public rate, and a model only the deployment prices has no entry at all.
    """
    if model_info is None:
        return get_model_info(model=model, custom_llm_provider=custom_llm_provider)
    try:
        shared_model_info: Final = get_model_info(model=model, custom_llm_provider=custom_llm_provider)
    except Exception:  # noqa: BLE001  # get_model_info raises a bare Exception for an unmapped model
        return model_info
    resolved: Final[ModelInfo] = {**shared_model_info, **model_info}
    return resolved


ImageTokenCostReporter = Callable[[float, float, TokenTypeCostBreakdown | None], None]


def calculate_image_token_cost(
    model: str,
    usage: Usage,
    custom_llm_provider: str,
    model_info: ModelInfo | None,
    report_token_cost: ImageTokenCostReporter | None,
    vertex_location: str | None = None,
    service_tier: str | None = None,
) -> float:
    pricing: Final = (
        get_model_info(model=model, custom_llm_provider=custom_llm_provider) if model_info is None else model_info
    )
    billing_time: Final = current_billing_time()
    input_cost, output_cost = generic_cost_per_token(
        model=model,
        usage=usage,
        custom_llm_provider=custom_llm_provider,
        model_info=pricing,
        vertex_location=vertex_location,
        service_tier=service_tier,
        current_time=billing_time,
    )
    if report_token_cost is not None:
        breakdown: Final = get_token_type_cost_breakdown(
            model=model,
            usage=usage,
            custom_llm_provider=custom_llm_provider,
            model_info=pricing,
            vertex_location=vertex_location,
            service_tier=service_tier,
            current_time=billing_time,
        )
        report_token_cost(input_cost, output_cost, breakdown)
    return input_cost + output_cost


def _image_cache_details(
    cached_details: object,
    cached_tokens: int,
    prompt_tokens: int,
    text_tokens: int | None,
    image_tokens: int | None,
    *,
    infer_full_cache_split: bool,
) -> CachedTokensDetails | None:
    supplied: Final = (
        None if cached_details is None else CachedTokensDetails.model_validate(cached_details, from_attributes=True)
    )
    split_is_complete: Final = (
        supplied is not None and (supplied.text_tokens or 0) + (supplied.image_tokens or 0) == cached_tokens
    )
    if (
        infer_full_cache_split
        and not split_is_complete
        and cached_tokens == prompt_tokens == (text_tokens or 0) + (image_tokens or 0)
    ):
        return CachedTokensDetails(text_tokens=text_tokens, image_tokens=image_tokens)
    return supplied


def normalized_image_usage(
    image_response: ImageResponse, model_info: ModelInfo | None = None, *, infer_full_cache_split: bool = False
) -> Usage | None:
    """The token usage an image response is billed on, each count itemized by modality. None when the response
    reports no usage, or the price table prices no tokens, so the caller falls back to the per-image price."""
    usage: Final = image_response.usage
    if usage is None:
        return None

    prompt_tokens: Final = usage.input_tokens
    completion_tokens: Final = usage.output_tokens
    total_tokens: Final = usage.total_tokens

    if prompt_tokens is None or completion_tokens is None or total_tokens is None:
        return None

    # ImageResponse may carry a default zeroed usage object even when provider
    # usage metadata is absent. Treat this as missing usage and fall back.
    if prompt_tokens == 0 and completion_tokens == 0 and total_tokens == 0:
        return None

    if model_info is not None and not prices_tokens(model_info):
        return None

    input_tokens_details: Final[object] = getattr(usage, "input_tokens_details", None) or getattr(
        usage, "prompt_tokens_details", None
    )
    prompt_tokens_details: PromptTokensDetailsWrapper | None = None
    if input_tokens_details is not None:
        # input_tokens_details may be a dict (e.g. OpenAI image edit responses)
        # or an object; read it tolerantly like the output side below, so image
        # input tokens are priced at input_cost_per_image_token instead of
        # silently falling back to the text rate.
        input_text_tokens: Final = token_detail_value(input_tokens_details, "text_tokens")
        input_image_tokens: Final = token_detail_value(input_tokens_details, "image_tokens")
        input_cached_tokens: Final = token_detail_value(input_tokens_details, "cached_tokens") or 0
        cached_details: Final[object] = (
            _IMAGE_TOKEN_DETAILS.validate_python(input_tokens_details).get("cached_tokens_details")
            if isinstance(input_tokens_details, dict)
            else getattr(input_tokens_details, "cached_tokens_details", None)
        )
        prompt_tokens_details = PromptTokensDetailsWrapper(
            text_tokens=input_text_tokens,
            image_tokens=input_image_tokens,
            cached_tokens=input_cached_tokens,
            cached_tokens_details=_image_cache_details(
                cached_details=cached_details,
                cached_tokens=input_cached_tokens,
                prompt_tokens=prompt_tokens,
                text_tokens=input_text_tokens,
                image_tokens=input_image_tokens,
                infer_full_cache_split=infer_full_cache_split,
            ),
        )

    completion_tokens_details_attr: Final[object] = getattr(usage, "completion_tokens_details", None)
    output_tokens_details: Final[object] = (
        getattr(usage, "output_tokens_details", None)
        if completion_tokens_details_attr is None
        else completion_tokens_details_attr
    )

    text_tokens: Final = token_detail_value(output_tokens_details, "text_tokens") or 0
    image_tokens: Final = token_detail_value(output_tokens_details, "image_tokens") or 0
    audio_tokens: Final = token_detail_value(output_tokens_details, "audio_tokens") or 0
    reasoning_tokens: Final = token_detail_value(output_tokens_details, "reasoning_tokens") or 0
    has_output_modalities: Final = any(
        token_detail_value(output_tokens_details, modality) is not None
        for modality in ("text_tokens", "image_tokens", "audio_tokens")
    )
    unitemized_tokens: Final = max(completion_tokens - text_tokens - image_tokens - audio_tokens - reasoning_tokens, 0)
    unitemized_image_tokens: Final = unitemized_tokens if not has_output_modalities and image_response.data else 0
    completion_tokens_details: Final = CompletionTokensDetailsWrapper(
        text_tokens=text_tokens + unitemized_tokens - unitemized_image_tokens,
        image_tokens=image_tokens + unitemized_image_tokens,
        reasoning_tokens=reasoning_tokens,
        audio_tokens=audio_tokens,
    )

    return Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        prompt_tokens_details=prompt_tokens_details,
        completion_tokens_details=completion_tokens_details,
    )


def calculate_image_response_cost_from_usage(
    model: str,
    image_response: ImageResponse,
    custom_llm_provider: str,
    model_info: ModelInfo | None = None,
    vertex_location: str | None = None,
    service_tier: str | None = None,
    *,
    report_token_cost: ImageTokenCostReporter | None = None,
    infer_full_cache_split: bool = False,
) -> float | None:
    """
    Calculate image generation cost from usage metadata when available.

    Returns:
        Optional[float]: total cost from token usage, or None when usage metadata
        is missing/incomplete and caller should fall back to flat per-image pricing.
    """
    normalized_usage: Final = normalized_image_usage(
        image_response, model_info, infer_full_cache_split=infer_full_cache_split
    )
    if normalized_usage is None:
        return None
    return calculate_image_token_cost(
        model=model,
        usage=normalized_usage,
        custom_llm_provider=custom_llm_provider,
        model_info=model_info,
        vertex_location=vertex_location,
        service_tier=service_tier,
        report_token_cost=report_token_cost,
    )


def calculate_image_response_web_search_cost(
    image_response: ImageResponse,
    custom_llm_provider: str,
    model_info: ModelInfo,
) -> float:
    """
    Cost of Google Search grounding performed during image generation.

    The grounding request count is carried on the image usage object by the
    provider transformers; it is billed with the same per-request accounting
    used for chat completions.
    """
    usage: Final = image_response.usage
    if usage is None:
        return 0.0

    web_search_requests: Final = attribute_or_none(usage, "web_search_requests")
    if not web_search_requests:
        return 0.0

    from litellm.llms import get_cost_for_web_search_request

    synthetic_usage = Usage(prompt_tokens_details=PromptTokensDetailsWrapper(web_search_requests=web_search_requests))
    return (
        get_cost_for_web_search_request(
            custom_llm_provider=custom_llm_provider,
            usage=synthetic_usage,
            model_info=model_info,
        )
        or 0.0
    )
