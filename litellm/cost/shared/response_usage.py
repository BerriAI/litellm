from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

from pydantic import BaseModel
from typing_extensions import TypedDict, assert_never

import litellm
from litellm import verbose_logger
from litellm.cost.shared.constants import ATTRIBUTE_VALUE as _ATTRIBUTE_VALUE
from litellm.cost.shared.constants import SupportsGet as _SupportsGet
from litellm.cost.shared.constants import SupportsGetWithDefault as _SupportsGetWithDefault
from litellm.cost.shared.rate_keys import prices_a_service_tier
from litellm.cost.shared.usage import InteractionsUsageObjectTransformation, TranscriptionUsageObjectTransformation
from litellm.litellm_core_utils.audio_utils.utils import normalized_audio_duration_seconds
from litellm.litellm_core_utils.core_helpers import as_str_mapping, attribute_or_none, require_attributes
from litellm.litellm_core_utils.hidden_params import get_hidden_params
from litellm.litellm_core_utils.internal_call_metadata import requests_background
from litellm.litellm_core_utils.service_tier_utils import (
    GEMINI_TRAFFIC_TYPE_SERVICE_TIERS,
    LATENCY_OPTIMIZED_SERVICE_TIER,
    OPTIMIZED_LATENCY,
    PERFORMANCE_CONFIG_LATENCY_FIELD,
)
from litellm.responses.utils import ResponseAPILoggingUtils
from litellm.rust_bridge._rust import billable_service_tier
from litellm.types.agents import LiteLLMSendMessageResponse
from litellm.types.decisions import (
    DecisionsResponse,
    DecisionsUsage,
    OpenAIDecisionCacheWriteTokensDetails,
    OpenAIDecisionResponse,
    OpenAIDecisionUsage,
)
from litellm.types.extraction import ExtractionResponse, ExtractionUsage
from litellm.types.interactions import InteractionsAPIResponse
from litellm.types.llms.openai import HttpxBinaryResponseContent, ResponseAPIUsage, ResponsesAPIResponse
from litellm.types.rerank import RerankResponse
from litellm.types.utils import (
    CacheCreationTokenDetails,
    CallTypesLiteral,
    PromptTokensDetailsWrapper,
    ServiceTier,
    TranscriptionUsageDurationObject,
    TranscriptionUsageTokensObject,
    Usage,
)
from litellm.utils import (
    EmbeddingResponse,
    ImageResponse,
    ModelResponse,
    ModelResponseStream,
    TextCompletionResponse,
    TranscriptionResponse,
)


def get_response_model(completion_response: object) -> str | None:
    """
    Extract the model name from a completion response object.

    Used as a fallback for cost calculation when the input model name
    doesn't exist in model_cost (e.g., Azure Model Router).
    """
    if completion_response is None:
        return None

    if isinstance(completion_response, InteractionsAPIResponse):
        return completion_response.model or completion_response.agent
    if isinstance(completion_response, ImageResponse):
        return None
    if isinstance(completion_response, BaseModel):
        return getattr(completion_response, "model", None)
    elif isinstance(completion_response, dict):
        return completion_response.get("model", None)

    return None


def _map_traffic_type_to_service_tier(traffic_type: object) -> str | None:
    """
    Map a Gemini usageMetadata.trafficType value to a LiteLLM service_tier string.

    This allows the same `_priority` / `_flex` cost-key suffix logic used for
    OpenAI/Azure to work for Gemini and Vertex AI models.

    trafficType values seen in practice
    ------------------------------------
    ON_DEMAND               -> standard pricing  (service_tier = None)
    ON_DEMAND_PRIORITY      -> priority pricing  (service_tier = "priority")
    FLEX / BATCH / ON_DEMAND_FLEX -> batch/flex pricing (service_tier = "flex")
    """
    if traffic_type is None:
        return None
    service_tier: Final = GEMINI_TRAFFIC_TYPE_SERVICE_TIERS.get(str(traffic_type).upper())
    return service_tier


def normalize_service_tier(service_tier: object) -> str | None:
    """
    Reduce a service_tier value to a concrete billable tier string or None.

    "auto" is a routing preference and any non-string value is not a billable
    tier, so both defer to standard pricing (or to the tier the provider reports
    on the response usage) instead of crashing the downstream cost-key lookup,
    which calls service_tier.lower()
    """
    if not isinstance(service_tier, str) or service_tier.lower() == ServiceTier.AUTO.value:
        return None
    return service_tier


def requested_background_options(request_params: Mapping[str, object] | None) -> Mapping[str, object] | None:
    """The `background_options` a Responses API request sends the provider. `extra_body` is merged over the
    request body, so a value it names replaces a top-level one."""
    if not request_params:
        return None
    extra_body: Final = as_str_mapping(request_params.get("extra_body"))
    sent: Final = extra_body if extra_body and "background_options" in extra_body else request_params
    return as_str_mapping(sent.get("background_options")) or None


_RESPONSES_CALL_TYPES: Final = frozenset({"responses", "aresponses", "get_responses", "aget_responses"})
_INFERRED_CALL_TYPES: Final = frozenset({"completion", "acompletion"})


def _is_responses_call(call_type: str | None, completion_response: object) -> bool:
    """`completion_cost` reads a call type the caller left out as a completion, so a Responses API response
    priced that way still counts."""
    return call_type in _RESPONSES_CALL_TYPES or (
        (call_type is None or call_type in _INFERRED_CALL_TYPES)
        and isinstance(completion_response, ResponsesAPIResponse)
    )


def requested_completion_window(
    call_type: str | None, completion_response: object, optional_params: Mapping[str, object] | None
) -> str | None:
    """The `background_options.completion_window` a background Responses API request asked for, which the
    provider's response does not report back. Only a call the provider ran in the background has one."""
    if (
        not optional_params
        or not _is_responses_call(call_type, completion_response)
        or not requests_background(optional_params)
    ):
        return None
    background_options: Final = requested_background_options(optional_params)
    completion_window: Final = background_options.get("completion_window") if background_options else None
    return completion_window if isinstance(completion_window, str) else None


def served_image_service_tier(completion_response: object, usage_object: Usage | None) -> str | None:
    """Image requests never send a tier upstream, so only the tier the provider reports can price them."""
    return resolve_billable_service_tier(
        requested=None,
        served=served_service_tier(completion_response, usage_object),
    )


def resolve_billable_service_tier(requested: object, served: object) -> str | None:
    """Served tier wins when it names a priced tier or explicitly says base pricing; otherwise the request decides."""
    return billable_service_tier(
        requested if isinstance(requested, str) else None, served if isinstance(served, str) else None
    )


def served_service_tier(completion_response: object, usage_object: Usage | None) -> str | None:
    """Find the tier the provider actually served: response, then usage, then Gemini trafficType."""
    response_tier: Final = _extract_service_tier(completion_response)
    if isinstance(response_tier, str):
        return response_tier
    usage_tier: Final = _extract_service_tier(usage_object)
    if isinstance(usage_tier, str):
        return usage_tier
    hidden_params: Final[object] = getattr(completion_response, "_hidden_params", None)
    if hidden_params is None:
        return None
    provider_specific: Final[object] = (
        require_attributes(hidden_params, _SupportsGet, "get").get("provider_specific_fields") or {}
    )
    raw_traffic_type: Final = require_attributes(provider_specific, _SupportsGet, "get").get("traffic_type")
    if not raw_traffic_type:
        return None
    return _map_traffic_type_to_service_tier(raw_traffic_type) or "default"


def served_performance_latency(completion_response: object) -> str | None:
    """The latency Bedrock reports it served the call at (``performanceConfig.latency``), kept in the
    response's hidden provider-specific fields."""
    provider_specific: Final = as_str_mapping(
        (get_hidden_params(completion_response) or {}).get("provider_specific_fields")
    )
    latency: Final = (provider_specific or {}).get(PERFORMANCE_CONFIG_LATENCY_FIELD)
    return latency if isinstance(latency, str) and latency else None


def billable_tier_with_served_latency(billable_tier: str | None, completion_response: object) -> str | None:
    """A standard call Bedrock served at optimized latency bills its row's latency-optimized prices. A priced
    tier keeps its own price, since AWS lists no price for a priced tier at optimized latency."""
    tier: Final = (
        None if billable_tier is not None and billable_tier.lower() == LATENCY_OPTIMIZED_SERVICE_TIER else billable_tier
    )
    served_latency: Final = served_performance_latency(completion_response)
    if prices_a_service_tier(tier) or served_latency is None or served_latency.lower() != OPTIMIZED_LATENCY:
        return tier
    return LATENCY_OPTIMIZED_SERVICE_TIER


def _extract_service_tier(source: object) -> str | None:
    """Read a raw ``service_tier`` off a response body or usage object, dict or pydantic model alike."""
    if isinstance(source, BaseModel):
        return getattr(source, "service_tier", None)
    elif isinstance(source, dict):
        return source.get("service_tier")

    return None


def _no_usage(_key: str, /) -> None:
    return None


def get_usage_object(
    completion_response: object,
) -> Usage | None:
    usage_obj: Final[object] = (
        completion_response.get("usage")
        if isinstance(completion_response, dict)
        else getattr(completion_response, "get", _no_usage)("usage")
    )

    if isinstance(completion_response, (DecisionsResponse, OpenAIDecisionResponse)):
        return None if completion_response.usage is None else decisions_usage(completion_response.usage)
    if isinstance(completion_response, ExtractionResponse):
        return extraction_usage(completion_response.usage)
    if isinstance(completion_response, HttpxBinaryResponseContent):
        return completion_response.usage
    if usage_obj is None:
        return None
    if isinstance(usage_obj, Usage):
        return usage_obj
    elif isinstance(usage_obj, dict) and litellm.AnthropicConfig.is_anthropic_usage_object(usage_obj):
        return litellm.AnthropicConfig().calculate_usage(usage_object=usage_obj, reasoning_content=None)
    elif (
        usage_obj is not None
        and (isinstance(usage_obj, dict) or isinstance(usage_obj, ResponseAPIUsage))
        and ResponseAPILoggingUtils.is_response_api_usage(usage_obj)
    ):
        return ResponseAPILoggingUtils.transform_response_api_usage_to_chat_usage(usage_obj)
    elif isinstance(usage_obj, (TranscriptionUsageDurationObject, TranscriptionUsageTokensObject)):
        return TranscriptionUsageObjectTransformation.transform_transcription_usage_object(usage_obj)
    elif isinstance(usage_obj, dict) and InteractionsUsageObjectTransformation.is_interactions_usage_object(usage_obj):
        return InteractionsUsageObjectTransformation.transform_interactions_usage_object(usage_obj)
    elif isinstance(usage_obj, dict):
        return Usage(**usage_obj)
    elif isinstance(usage_obj, BaseModel):
        return usage_from_model(usage_obj)
    else:
        verbose_logger.debug("Unknown usage object type: %s, usage_obj: %s", type(usage_obj), usage_obj)
        return None


class _DumpedUsageFields(TypedDict, total=False, extra_items=object):
    pass


def _dumped_usage_fields(usage_model: BaseModel) -> Mapping[str, object]:
    return usage_model.model_dump()


def usage_from_model(usage_model: BaseModel) -> Usage:
    return Usage(**_DumpedUsageFields(**_dumped_usage_fields(usage_model)))


def _decisions_cache_write_lifetimes(
    details: OpenAIDecisionCacheWriteTokensDetails | None,
) -> CacheCreationTokenDetails | None:
    if details is None:
        return None
    return CacheCreationTokenDetails(
        ephemeral_30m_input_tokens=details.ttl_30m_tokens, ephemeral_12h_input_tokens=details.ttl_12h_tokens
    )


def _decisions_prompt_tokens_details(usage: DecisionsUsage | OpenAIDecisionUsage) -> PromptTokensDetailsWrapper:
    match usage:
        case DecisionsUsage():
            return PromptTokensDetailsWrapper(
                cached_tokens=usage.cached_tokens, cache_write_tokens=usage.cache_write_tokens
            )
        case OpenAIDecisionUsage():
            return PromptTokensDetailsWrapper(
                cached_tokens=usage.input_tokens_details.cached_tokens,
                cache_write_tokens=usage.input_tokens_details.cache_write_tokens,
                cache_creation_token_details=_decisions_cache_write_lifetimes(
                    usage.input_tokens_details.cache_write_tokens_details
                ),
            )
        case _:
            assert_never(usage)


def decisions_usage(usage: DecisionsUsage | OpenAIDecisionUsage) -> Usage:
    return Usage(
        prompt_tokens=usage.input_tokens,
        completion_tokens=usage.output_tokens,
        total_tokens=usage.input_tokens + usage.output_tokens,
        prompt_tokens_details=_decisions_prompt_tokens_details(usage),
    )


def get_transcription_usage_duration(completion_response: object) -> float | None:
    response_fields: Final = as_str_mapping(completion_response)
    usage_object: Final = (
        response_fields.get("usage") if response_fields is not None else attribute_or_none(completion_response, "usage")
    )
    usage_fields: Final = as_str_mapping(usage_object)
    usage_type: Final = (
        usage_fields.get("type") if usage_fields is not None else attribute_or_none(usage_object, "type")
    )
    if usage_type != "duration":
        return None
    seconds: Final = (
        usage_fields.get("seconds") if usage_fields is not None else attribute_or_none(usage_object, "seconds")
    )
    return normalized_audio_duration_seconds(seconds)


def extraction_usage(usage: ExtractionUsage) -> Usage:
    return Usage(
        prompt_tokens=usage.input_tokens,
        completion_tokens=usage.output_tokens,
        total_tokens=usage.input_tokens + usage.output_tokens,
    )


def is_known_usage_objects(usage_obj: object) -> bool:
    """Returns True if the usage obj is a known Usage type"""
    return (
        isinstance(usage_obj, litellm.Usage)
        or isinstance(usage_obj, ResponseAPIUsage)
        or isinstance(usage_obj, DecisionsUsage)
        or isinstance(usage_obj, OpenAIDecisionUsage)
        or isinstance(usage_obj, ExtractionUsage)
        or TranscriptionUsageObjectTransformation.is_transcription_usage_object(usage_obj)
    )


@dataclass(frozen=True, slots=True)
class ResponseTokenCounts:
    prompt_tokens: int
    completion_tokens: int
    cache_creation_input_tokens: int | None
    cache_read_input_tokens: int | None


def _usage_as_mapping(usage_obj: object) -> Mapping[str, object]:
    if isinstance(usage_obj, (DecisionsUsage, OpenAIDecisionUsage)):
        return decisions_usage(usage_obj).model_dump()
    if isinstance(usage_obj, ExtractionUsage):
        return extraction_usage(usage_obj).model_dump()
    if usage_obj is None:
        return {}
    if isinstance(usage_obj, BaseModel):
        return usage_obj.model_dump()
    return usage_obj  # pyright: ignore[reportReturnType]  # any usage offering get and in is priced, and anything else raises on first use


def _chat_shaped_usage(usage: Mapping[str, object]) -> Mapping[str, object]:
    if litellm.AnthropicConfig.is_anthropic_usage_object(usage):
        return litellm.AnthropicConfig().calculate_usage(usage_object=usage, reasoning_content=None).model_dump()
    if ResponseAPILoggingUtils.is_response_api_usage(usage):
        return ResponseAPILoggingUtils.transform_response_api_usage_to_chat_usage(usage).model_dump()
    if InteractionsUsageObjectTransformation.is_interactions_usage_object(usage):
        return InteractionsUsageObjectTransformation.transform_interactions_usage_object(usage).model_dump()
    return usage


def response_token_counts(completion_response: object) -> ResponseTokenCounts:
    usage_obj: Final[object] = (
        completion_response.get("usage", {})
        if isinstance(completion_response, dict)
        else getattr(completion_response, "usage", {})
    )
    if isinstance(usage_obj, BaseModel) and not is_known_usage_objects(usage_obj=usage_obj):
        setattr(
            completion_response,
            "usage",
            usage_from_model(usage_obj),
        )
    usage: Final = _chat_shaped_usage(_usage_as_mapping(usage_obj))
    prompt_tokens_details: Final = "prompt_tokens_details" in usage and usage["prompt_tokens_details"]
    return ResponseTokenCounts(
        prompt_tokens=usage.get("prompt_tokens", 0),  # pyright: ignore[reportArgumentType]  # provider counts pass through unchanged
        completion_tokens=usage.get("completion_tokens", 0),  # pyright: ignore[reportArgumentType]  # provider counts pass through unchanged
        cache_creation_input_tokens=usage.get("cache_creation_input_tokens", 0),  # pyright: ignore[reportArgumentType]  # provider counts pass through unchanged
        cache_read_input_tokens=(
            require_attributes(prompt_tokens_details, _SupportsGetWithDefault, "get").get("cached_tokens", 0)  # pyright: ignore[reportArgumentType]  # provider counts pass through unchanged
            if prompt_tokens_details
            else usage.get("cache_read_input_tokens", 0)  # pyright: ignore[reportArgumentType]  # provider counts pass through unchanged
        ),
    )


def infer_call_type(call_type: CallTypesLiteral | None, completion_response: object) -> CallTypesLiteral | None:
    if call_type is not None:
        return call_type

    if completion_response is None:
        return None

    if isinstance(completion_response, ModelResponse) or isinstance(completion_response, ModelResponseStream):
        return "completion"
    elif isinstance(completion_response, EmbeddingResponse):
        return "embedding"
    elif isinstance(completion_response, TranscriptionResponse):
        return "transcription"
    elif isinstance(completion_response, HttpxBinaryResponseContent):
        return "speech"
    elif isinstance(completion_response, RerankResponse):
        return "rerank"
    elif isinstance(completion_response, ImageResponse):
        return "image_generation"
    elif isinstance(completion_response, TextCompletionResponse):
        return "text_completion"
    elif isinstance(completion_response, LiteLLMSendMessageResponse):
        return "send_message"
    elif isinstance(completion_response, (DecisionsResponse, OpenAIDecisionResponse)):
        return "adecisions"
    elif isinstance(completion_response, ExtractionResponse):
        return "aextraction"

    return call_type


_infer_call_type = infer_call_type


def attribute_value(obj: object, name: str) -> object:
    return _ATTRIBUTE_VALUE.validate_python(getattr(obj, name))
