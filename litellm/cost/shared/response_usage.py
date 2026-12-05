from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

from pydantic import BaseModel
from typing_extensions import ReadOnly, TypedDict, assert_never

import litellm
from litellm import verbose_logger
from litellm.cost.shared.constants import ATTRIBUTE_VALUE as _ATTRIBUTE_VALUE
from litellm.cost.shared.constants import SupportsGet as _SupportsGet
from litellm.cost.shared.usage import InteractionsUsageObjectTransformation, TranscriptionUsageObjectTransformation
from litellm.litellm_core_utils.audio_utils.utils import normalized_audio_duration_seconds
from litellm.litellm_core_utils.core_helpers import as_str_mapping, attribute_or_none, require_attributes
from litellm.litellm_core_utils.service_tier_utils import GEMINI_TRAFFIC_TYPE_SERVICE_TIERS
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
from litellm.types.llms.openai import HttpxBinaryResponseContent, ResponseAPIUsage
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


def request_service_tier(
    service_tier: object,
    optional_params: Mapping[str, object] | None,
    completion_response: object,
    usage_object: Usage | None,
) -> str | None:
    """The tier a call is billed at: the caller's explicit tier, else the one resolved from the request and response"""
    explicit_tier: Final = normalize_service_tier(service_tier)
    if explicit_tier is not None:
        return explicit_tier
    return resolve_billable_service_tier(
        requested=optional_params.get("service_tier") if optional_params is not None else None,
        served=served_service_tier(completion_response, usage_object),
    )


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


def with_known_usage_object(completion_response: object, usage_obj: BaseModel | None) -> None:
    """Replace a usage model the cost code does not know with its `Usage` form, on the response itself."""
    if usage_obj is not None and not is_known_usage_objects(usage_obj=usage_obj):
        setattr(completion_response, "usage", usage_from_model(usage_obj))


@dataclass(frozen=True, slots=True)
class ResponseTokenCounts:
    prompt_tokens: int
    completion_tokens: int
    cache_creation_input_tokens: int | None
    cache_read_input_tokens: int | None


class _ChatUsageFields(TypedDict, total=False):
    prompt_tokens: ReadOnly[int]
    completion_tokens: ReadOnly[int]
    cache_creation_input_tokens: ReadOnly[int | None]
    cache_read_input_tokens: ReadOnly[int | None]
    prompt_tokens_details: ReadOnly[Mapping[str, int] | None]


def _usage_fields(usage_obj: object) -> Mapping[str, object]:
    if isinstance(usage_obj, (DecisionsUsage, OpenAIDecisionUsage)):
        return decisions_usage(usage_obj).model_dump()
    if isinstance(usage_obj, ExtractionUsage):
        return extraction_usage(usage_obj).model_dump()
    if usage_obj is None:
        return {}
    if isinstance(usage_obj, BaseModel):
        return usage_obj.model_dump()
    return usage_obj  # pyright: ignore[reportReturnType]  # a malformed usage must keep failing where it is read


def _chat_usage_fields(usage: Mapping[str, object]) -> Mapping[str, object]:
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
    if isinstance(usage_obj, BaseModel):
        with_known_usage_object(completion_response, usage_obj)
    fields: Final = _chat_usage_fields(_usage_fields(usage_obj))
    usage: Final[_ChatUsageFields] = fields  # pyright: ignore[reportAssignmentType]  # counts stay unvalidated
    prompt_tokens_details: Final = usage.get("prompt_tokens_details")
    return ResponseTokenCounts(
        prompt_tokens=usage.get("prompt_tokens", 0),
        completion_tokens=usage.get("completion_tokens", 0),
        cache_creation_input_tokens=usage.get("cache_creation_input_tokens", 0),
        cache_read_input_tokens=(
            prompt_tokens_details.get("cached_tokens", 0)
            if "prompt_tokens_details" in usage and prompt_tokens_details != {} and prompt_tokens_details
            else usage.get("cache_read_input_tokens", 0)
        ),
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
