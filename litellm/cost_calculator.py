# What is this?
## File for 'response_cost' calculation in Logging
import logging
import math
import time
from collections.abc import Mapping, Sequence
from datetime import datetime
from functools import lru_cache
from itertools import accumulate
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol, TypeAlias, cast

from httpx import Response
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypedDict, assert_never

import litellm
import litellm._logging
from litellm import verbose_logger
from litellm.constants import (
    DEFAULT_MAX_LRU_CACHE_SIZE,
    DEFAULT_REPLICATE_GPU_PRICE_PER_SECOND,
    OPENAI_AUDIO_TRANSCRIPTION_PROVIDERS,
    OPENAI_LIVE_TERMINAL_RESPONSE_EVENT_TYPES,
    REALTIME_METERED_USAGE_KEY,
    REALTIME_TRANSCRIPTION_ADDON_MODELS_KEY,
    SUBSCRIPTION_BACKED_PROVIDERS,
    TRANSCRIPTION_ADDON_PRICING_MODELS_KEY,
)
from litellm.litellm_core_utils.audio_utils.utils import normalized_audio_duration_seconds
from litellm.litellm_core_utils.aws_partition import contains_bedrock_arn
from litellm.litellm_core_utils.core_helpers import (
    as_str_mapping,
    attribute_or_none,
    billed_usage_cost,
    require_attributes,
)
from litellm.litellm_core_utils.decisions_pricing import (
    decisions_pricing_fields,
    decisions_request_price,
    is_decisions_call_type,
)
from litellm.litellm_core_utils.hidden_params import HIDDEN_PARAMS_ATTR
from litellm.litellm_core_utils.llm_cost_calc.pricing_bridge import (
    AdjustFacts,
    CallFacts,
    adjusted_cost,
    billed_token_rates,
    price,
    priced_usage,
    web_search_use,
)
from litellm.litellm_core_utils.llm_cost_calc.tool_call_cost_tracking import (
    StandardBuiltInToolCostTracking,
)
from litellm.litellm_core_utils.llm_cost_calc.usage_object_transformation import (
    InteractionsUsageObjectTransformation,
    TranscriptionUsageObjectTransformation,
)
from litellm.litellm_core_utils.llm_cost_calc.utils import (
    BilledTokenRates,
    CostCalculatorUtils,
    TokenTypeCostBreakdown,
    calculate_cache_writing_cost,
    generic_cost_per_character,
    generic_cost_per_token,
    get_batch_cost_rates,
    get_billable_input_tokens,
    get_cost_per_unit,
    get_fedramp_uplift_multiplier,
    get_modality_token_cost_key,
    get_regional_uplift_multiplier,
    get_service_tier_cost_key,
    get_token_type_cost_breakdown,
    get_vertex_regional_endpoint_uplift,
    get_web_search_requests_from_usage,
    parse_prompt_tokens_details,
    select_cost_metric_for_model,
    uses_inclusive_token_thresholds,
)
from litellm.litellm_core_utils.llm_response_utils.response_metadata import response_ms_since_logging_start
from litellm.litellm_core_utils.redact_messages import should_redact_message_logging
from litellm.litellm_core_utils.service_tier_utils import GEMINI_TRAFFIC_TYPE_SERVICE_TIERS
from litellm.llms.base_llm.search.transformation import SearchResponse
from litellm.responses.utils import ResponseAPILoggingUtils
from litellm.rust_bridge._rust import RustReceipt, billable_service_tier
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
from litellm.types.llms.base import CachedTokensDetails, LiteLLMBaseModel
from litellm.types.llms.openai import (
    HttpxBinaryResponseContent,
    ImageGenerationRequestQuality,
    OpenAIModerationResponse,
    OpenAIRealtimeStreamList,
    OpenAIRealtimeStreamResponseBaseObject,
    ResponseAPIUsage,
    ResponsesAPIResponse,
)
from litellm.types.llms.xai import RealtimeMeteredUsage
from litellm.types.rerank import RerankBilledUnits, RerankResponse
from litellm.types.utils import (
    CacheCreationTokenDetails,
    CallTypesLiteral,
    LiteLLMRealtimeStreamLoggingObject,
    LlmProviders,
    LlmProvidersSet,
    ModelInfo,
    ModelInfoBase,
    PromptTokensDetailsWrapper,
    ServiceTier,
    StandardBuiltInToolsParams,
    TranscriptionUsageDurationObject,
    TranscriptionUsageTokensObject,
    Usage,
    VectorStoreSearchResponse,
    is_server_derived_pricing_key,
)
from litellm.utils import (
    CallTypes,
    CostPerToken,
    EmbeddingResponse,
    ImageResponse,
    ModelInfoLookupMiss,
    ModelResponse,
    ModelResponseStream,
    ProviderConfigManager,
    TextCompletionResponse,
    TranscriptionResponse,
    cached_cost_map_key,
    cached_get_model_info_helper,
    cached_model_info_for_call,
    cost_map_entry_foreign_provider,
    get_model_info_for_call,
    lookup_catalog_model_info,
    mapped_model_fill_missing,
    pricing_with_overrides,
    provider_matched_runtime_model_cost_registrations,
    runtime_model_cost_registrations,
    token_counter,
    unmapped_model_generalization,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import (
        Logging as LitellmLoggingObject,
    )
    from litellm.llms.base_llm.ocr.transformation import OCRUsageInfo
else:
    LitellmLoggingObject = Any

# Pre-resolved CallTypes enum values for fast membership checks
_A2A_CALL_TYPES: Final = frozenset(
    {
        CallTypes.asend_message.value,
        CallTypes.send_message.value,
    }
)

_VIDEO_CALL_TYPES: Final = frozenset(
    {
        CallTypes.create_video.value,
        CallTypes.acreate_video.value,
        CallTypes.video_edit.value,
        CallTypes.avideo_edit.value,
        CallTypes.video_remix.value,
        CallTypes.avideo_remix.value,
    }
)


_SPEECH_CALL_TYPES: Final = frozenset(
    {
        CallTypes.speech.value,
        CallTypes.aspeech.value,
    }
)

_TRANSCRIPTION_CALL_TYPES: Final = frozenset(
    {
        CallTypes.atranscription.value,
        CallTypes.transcription.value,
    }
)

_RERANK_CALL_TYPES: Final = frozenset(
    {
        CallTypes.rerank.value,
        CallTypes.arerank.value,
    }
)

_SEARCH_CALL_TYPES: Final = frozenset(
    {
        CallTypes.search.value,
        CallTypes.asearch.value,
    }
)

_CALL_TYPES_WITH_DEDICATED_PRICING: Final = frozenset(
    {
        CallTypes.ocr.value,
        CallTypes.aocr.value,
        CallTypes.retrieve_batch.value,
        CallTypes.aretrieve_batch.value,
        CallTypes.vector_store_search.value,
        CallTypes.avector_store_search.value,
    }
)

_AREALTIME_CALL_TYPE: Final = CallTypes.arealtime.value
_RUST_PRICED_CALL_TYPES: Final = frozenset(
    {
        CallTypes.completion.value,
        CallTypes.acompletion.value,
        CallTypes.anthropic_messages.value,
        CallTypes.aanthropic_messages.value,
    }
)
_RUST_PRICED_PROVIDERS: Final = frozenset({"anthropic", "bedrock", "vertex_ai", "azure_ai"})
_MCP_CALL_TYPE: Final = CallTypes.call_mcp_tool.value


def _cost_per_token_custom_pricing_helper(
    prompt_tokens: float = 0,
    completion_tokens: float = 0,
    response_time_ms: float | None = 0.0,
    cached_tokens: float = 0,
    cache_creation_tokens: float = 0,
    ### CUSTOM PRICING ###
    custom_cost_per_token: CostPerToken | None = None,
    custom_cost_per_second: float | None = None,
) -> tuple[float, float] | None:
    """Internal helper function for calculating cost, if custom pricing given.

    prompt_tokens is assumed to include both cached_tokens and cache_creation_tokens
    (OpenAI-compatible convention). Anthropic-style usage where prompt_tokens excludes
    cache tokens is handled at the caller (cost_per_token) before invoking this helper.
    """
    if custom_cost_per_token is None and custom_cost_per_second is None:
        return None

    if custom_cost_per_token is not None:
        input_cost_per_token: Final = custom_cost_per_token["input_cost_per_token"]
        output_cost_per_token: Final = custom_cost_per_token["output_cost_per_token"]

        cache_read_input_token_cost: Final = custom_cost_per_token.get(
            "cache_read_input_token_cost",
            input_cost_per_token,
        )
        cache_creation_input_token_cost: Final = custom_cost_per_token.get(
            "cache_creation_input_token_cost",
            input_cost_per_token,
        )

        regular_prompt_tokens: Final = max(
            prompt_tokens - cached_tokens - cache_creation_tokens,
            0,
        )

        input_cost: Final = (
            regular_prompt_tokens * input_cost_per_token
            + cached_tokens * cache_read_input_token_cost
            + cache_creation_tokens * cache_creation_input_token_cost
        )
        output_cost = completion_tokens * output_cost_per_token
        return input_cost, output_cost
    elif custom_cost_per_second is not None:
        output_cost = custom_cost_per_second * (response_time_ms or 0.0) / 1000
        return 0, output_cost

    return None


def _get_additional_costs(
    model: str,
    custom_llm_provider: str | None,
    prompt_tokens: int,
    completion_tokens: int,
) -> dict[str, float] | None:
    """
    Calculate additional costs beyond standard token costs.

    This function delegates to provider-specific config classes to calculate
    any additional costs like routing fees, infrastructure costs, etc.

    Args:
        model: The model name
        custom_llm_provider: The provider name (optional)
        prompt_tokens: Number of prompt tokens
        completion_tokens: Number of completion tokens

    Returns:
        Optional dictionary with cost names and amounts, or None if no additional costs
    """
    if not custom_llm_provider:
        return None

    try:
        config_class = None
        if custom_llm_provider in ("azure_ai", "azure"):
            from litellm.llms.azure_ai.common_utils import AzureFoundryModelInfo

            config_class = AzureFoundryModelInfo.get_azure_ai_config_for_model(model)
        # Add more providers here as needed
        # elif custom_llm_provider == "other_provider":
        #     config_class = get_other_provider_config(model)

        if config_class and hasattr(config_class, "calculate_additional_costs"):
            return config_class.calculate_additional_costs(
                model=model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )
    except Exception as e:
        verbose_logger.debug("Error calculating additional costs: %s", e)

    return None


_TranscriptionRateKey: TypeAlias = Literal[
    "input_cost_per_second",
    "output_cost_per_second",
    "input_cost_per_audio_token",
    "output_cost_per_audio_token",
    "input_cost_per_token",
    "output_cost_per_token",
]
_TRANSCRIPTION_TOKEN_RATE_KEYS: Final[tuple[_TranscriptionRateKey, ...]] = (
    "input_cost_per_token",
    "output_cost_per_token",
    "input_cost_per_audio_token",
    "output_cost_per_audio_token",
)
_TRANSCRIPTION_SECOND_RATE_KEYS: Final[tuple[_TranscriptionRateKey, ...]] = (
    "input_cost_per_second",
    "output_cost_per_second",
)


def _transcription_pricing_provider(model: str, custom_llm_provider: str | None) -> str | None:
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

    prompt_tokens_val: Final = getattr(usage_block, "prompt_tokens", 0) or 0
    completion_tokens_val: Final = getattr(usage_block, "completion_tokens", 0) or 0
    prompt_details: Final[PromptTokensDetailsWrapper | None] = getattr(usage_block, "prompt_tokens_details", None)

    if prompt_details is not None:
        audio_token_count: Final = getattr(prompt_details, "audio_tokens", 0) or 0
        text_token_count: Final = getattr(prompt_details, "text_tokens", 0) or 0
        if audio_token_count > 0 or text_token_count > 0:
            return True

    return (prompt_tokens_val > 0) or (completion_tokens_val > 0)


def _transcription_duration_for_cost(completion_response: object) -> float:
    billed_duration: Final = _get_transcription_usage_duration(completion_response)
    if billed_duration is not None and billed_duration > 0:
        return billed_duration
    hidden_params: Final = as_str_mapping(attribute_or_none(completion_response, "_hidden_params")) or {}
    measured_duration: Final = normalized_audio_duration_seconds(
        hidden_params.get("audio_transcription_duration", attribute_or_none(completion_response, "duration"))
    )
    return measured_duration if measured_duration is not None and measured_duration > 0 else 0.0


def _transcription_addon_pricing_models_of(response: object) -> tuple[str, ...]:
    hidden_params: Final = as_str_mapping(attribute_or_none(response, "_hidden_params")) or {}
    try:
        return _ADDON_PRICING_MODELS.validate_python(hidden_params.get(TRANSCRIPTION_ADDON_PRICING_MODELS_KEY, ()))
    except ValidationError:
        return ()


def _transcription_addon_cost(response: object, custom_llm_provider: str | None, duration: float) -> float:
    from litellm.llms.openai.cost_calculation import cost_per_second as openai_cost_per_second

    return sum(
        (
            openai_cost_per_second(model=addon, custom_llm_provider=custom_llm_provider, duration=duration)[0]
            for addon in _transcription_addon_pricing_models_of(response)
            if _raw_cost_map_entry(addon) is not None
        ),
        0.0,
    )


OCRPricingField = Literal["ocr_cost_per_page", "ocr_cost_per_credit", "annotation_cost_per_page"]


class OCRPricing(TypedDict, total=False):
    ocr_cost_per_page: ReadOnly[float | None]
    ocr_cost_per_credit: ReadOnly[float | None]
    annotation_cost_per_page: ReadOnly[float | None]


_WALL_CLOCK_PRICED_MODES: Final = frozenset({"audio_transcription", "chat", "completion", "embedding", "responses"})
_GROQ_WHISPER_TRANSCRIPTION_MODELS: Final = frozenset({"whisper-large-v3", "whisper-large-v3-turbo"})
_GROQ_MINIMUM_TRANSCRIPTION_SECONDS: Final = 10.0


def _has_token_or_tiered_pricing(model_info: ModelInfoBase) -> bool:
    return (
        (model_info.get("input_cost_per_token") or 0.0) > 0
        or (model_info.get("output_cost_per_token") or 0.0) > 0
        or model_info.get("tiered_pricing") is not None
    )


def _bills_wall_clock_seconds(model_info: ModelInfoBase) -> bool:
    mode: Final = model_info.get("mode")
    return mode is None or mode in _WALL_CLOCK_PRICED_MODES


def _per_second_pricing_cost(
    model: str,
    custom_llm_provider: str | None,
    response_time_ms: float | None,
    audio_seconds: float = 0.0,
    api_base: str | None = None,
    api_key: str | None = None,
) -> tuple[float, float] | None:
    try:
        model_info: Final = cached_model_info_for_call(model, custom_llm_provider, api_base, api_key)
    except Exception:  # noqa: BLE001  # the lookup raises plain Exception for an unmapped model
        return None
    return _per_second_pricing_cost_from_info(model_info, response_time_ms, audio_seconds)


def _per_second_pricing_cost_from_info(
    model_info: ModelInfoBase,
    response_time_ms: float | None,
    audio_seconds: float = 0.0,
    bills_audio_seconds: bool = False,
) -> tuple[float, float] | None:
    if _has_token_or_tiered_pricing(model_info) or not _bills_wall_clock_seconds(model_info):
        return None
    cost_per_second: Final = model_info.get("cost_per_second")
    input_cost_per_second: Final = model_info.get("input_cost_per_second")
    output_cost_per_second: Final = model_info.get("output_cost_per_second")
    resolved_cost_per_second: Final = (
        cost_per_second
        if cost_per_second is not None
        else input_cost_per_second
        if input_cost_per_second is not None
        else output_cost_per_second
    )
    if resolved_cost_per_second is None:
        return None

    seconds: Final = (
        audio_seconds
        if bills_audio_seconds or (audio_seconds > 0 and model_info.get("mode") == "audio_transcription")
        else (response_time_ms or 0.0) / 1000
    )
    verbose_logger.debug(
        "For model=%s - cost_per_second: %s; response time: %s",
        model_info.get("key"),
        resolved_cost_per_second,
        response_time_ms,
    )
    return resolved_cost_per_second * seconds, 0.0


def cost_per_token(
    model: str = "",
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    response_time_ms: float | None = 0.0,
    custom_llm_provider: str | None = None,
    region_name: object = None,
    ### CHARACTER PRICING ###
    prompt_characters: int | None = None,
    completion_characters: int | None = None,
    ### PROMPT CACHING PRICING ### - used for anthropic
    cache_creation_input_tokens: int | None = 0,
    cache_read_input_tokens: int | None = 0,
    ### CUSTOM PRICING ###
    custom_cost_per_token: CostPerToken | None = None,
    custom_cost_per_second: float | None = None,
    requested_model_info_override: ModelInfo | None = None,
    ### NUMBER OF QUERIES ###
    number_of_queries: int | None = None,
    ### USAGE OBJECT ###
    usage_object: Usage | None = None,  # just read the usage object if provided
    ### BILLED UNITS ###
    rerank_billed_units: RerankBilledUnits | None = None,
    ### CALL TYPE ###
    call_type: CallTypesLiteral = "completion",
    audio_transcription_file_duration: float = 0.0,  # for audio transcription calls - the file time in seconds
    ### SERVICE TIER ###
    service_tier: str | None = None,  # for OpenAI service tier pricing
    ### DATA RESIDENCY ###
    data_residency: str | None = None,  # for OpenAI regional-processing uplift (e.g. "eu", "us")
    ### VERTEX LOCATION ###
    vertex_location: str | None = None,  # for Vertex AI regional-endpoint uplift (e.g. "us-east5", "global")
    response: object | None = None,
    ### REQUEST MODEL ###
    request_model: str | None = None,  # original request model for router detection
    custom_model_info: OCRPricing | None = None,
    bedrock_model_info: ModelInfo | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
) -> tuple[float, float]:
    """
    Calculates the cost per token for a given model, prompt tokens, and completion tokens.

    Parameters:
        model (str): The name of the model to use. Default is ""
        prompt_tokens (int): The number of tokens in the prompt.
        completion_tokens (int): The number of tokens in the completion.
        response_time (float): The amount of time, in milliseconds, it took the call to complete.
        prompt_characters (float): The number of characters in the prompt. Used for vertex ai cost calculation.
        completion_characters (float): The number of characters in the completion response. Used for vertex ai cost calculation.
        custom_llm_provider (str): The llm provider to whom the call was made (see init.py for full list)
        custom_cost_per_token: Optional[CostPerToken]: the cost per input + output token for the llm api call.
        custom_cost_per_second: Optional[float]: the cost per second for the llm api call.
        call_type: Optional[str]: the call type

    Returns:
        tuple: A tuple containing the cost in USD dollars for prompt tokens and completion tokens, respectively.
    """

    if model is None:
        raise Exception("Invalid arg. Model cannot be none.")

    # `model` is normally a string, but callers that mock the transport can pass
    # non-string objects. Only run the string-based dedup/prefix-join when it is
    # actually a string — e.g. a MagicMock's `.startswith()` is always truthy and
    # its slices return new mocks, which would spin the dedup loop forever.
    model_is_str: Final = isinstance(model, str)

    ## RECONSTRUCT USAGE BLOCK ##
    if usage_object is not None:
        usage_block = usage_object
    else:
        usage_block = Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            cache_creation_input_tokens=cache_creation_input_tokens,
            cache_read_input_tokens=cache_read_input_tokens,
        )

    ## CUSTOM PRICING ##
    # Normalize cache token counts across providers:
    #   - OpenAI-compatible: usage.prompt_tokens_details.cached_tokens
    #     (prompt_tokens already INCLUDES cached_tokens)
    #   - Anthropic: usage.cache_read_input_tokens / cache_creation_input_tokens
    #     (prompt_tokens does NOT include these — adjust before calling helper)
    _cache_read_tokens: float = 0
    _cache_creation_tokens: float = 0
    _is_anthropic_style = False

    if usage_object is not None:
        _pt_details: Final[PromptTokensDetailsWrapper | None] = getattr(usage_object, "prompt_tokens_details", None)
        if _pt_details is not None:
            _cache_read_tokens = float(getattr(_pt_details, "cached_tokens", 0) or 0)
            # OpenAI-compatible providers report cache-write tokens under
            # either `cache_write_tokens` (kimi-k2) or `cache_creation_tokens`.
            # Mirror db_spend_update_writer to stay symmetric.
            _cache_creation_tokens = float(
                getattr(_pt_details, "cache_write_tokens", 0) or getattr(_pt_details, "cache_creation_tokens", 0) or 0
            )

        _anthropic_read: Final[int | None] = getattr(usage_object, "cache_read_input_tokens", None)
        _anthropic_create: Final[int | None] = getattr(usage_object, "cache_creation_input_tokens", None)
        if _anthropic_read is not None or _anthropic_create is not None:
            _is_anthropic_style = True
            if _anthropic_read is not None:
                _cache_read_tokens = float(_anthropic_read)
            if _anthropic_create is not None:
                _cache_creation_tokens = float(_anthropic_create)

    if not _cache_read_tokens and cache_read_input_tokens:
        _cache_read_tokens = float(cache_read_input_tokens)
        _is_anthropic_style = True
    if not _cache_creation_tokens and cache_creation_input_tokens:
        _cache_creation_tokens = float(cache_creation_input_tokens)
        _is_anthropic_style = True

    # Anthropic reports prompt_tokens as input_tokens (excluding cache tokens).
    # Adjust so the helper's "prompt_tokens includes cache tokens" invariant holds.
    copilot_chat_usage: Final = usage_object is not None and (
        custom_llm_provider == "github_copilot"
        or (custom_llm_provider is None and model_is_str and model.startswith("github_copilot/"))
    )
    _normalized_prompt_tokens: Final = float(prompt_tokens) + (
        _cache_read_tokens + _cache_creation_tokens if _is_anthropic_style and not copilot_chat_usage else 0
    )

    response_cost: Final = _cost_per_token_custom_pricing_helper(
        prompt_tokens=_normalized_prompt_tokens,
        completion_tokens=completion_tokens,
        response_time_ms=response_time_ms,
        cached_tokens=_cache_read_tokens,
        cache_creation_tokens=_cache_creation_tokens,
        custom_cost_per_second=custom_cost_per_second,
        custom_cost_per_token=custom_cost_per_token,
    )

    if response_cost is not None:
        return response_cost[0], response_cost[1]

    if requested_model_info_override is not None:
        if call_type in _RERANK_CALL_TYPES:
            return rerank_cost(
                model=model,
                custom_llm_provider=custom_llm_provider,
                billed_units=rerank_billed_units,
                model_info=requested_model_info_override,
            )
        character_price: Final = requested_model_info_override.get("input_cost_per_character")
        if call_type in _SPEECH_CALL_TYPES and character_price is not None:
            return (prompt_characters or 0) * character_price, 0.0
        per_second: Final = _per_second_pricing_cost_from_info(
            requested_model_info_override,
            response_time_ms,
            audio_transcription_file_duration,
            bills_audio_seconds=call_type in _TRANSCRIPTION_CALL_TYPES,
        )
        if per_second is not None:
            return per_second
        if custom_llm_provider == "anthropic":
            from litellm.llms.anthropic.cost_calculation import cost_per_token as anthropic_cost_per_token

            return anthropic_cost_per_token(
                model=model, usage=usage_block, service_tier=service_tier, model_info=requested_model_info_override
            )
        return generic_cost_per_token(
            model=model,
            usage=usage_block,
            custom_llm_provider=custom_llm_provider or "",
            service_tier=service_tier,
            data_residency=data_residency,
            vertex_location=vertex_location,
            model_info=requested_model_info_override,
        )

    model_cost_ref: Final = litellm.model_cost
    # Only callers that explicitly pass `custom_llm_provider` get the
    # dedup/prefix-join treatment. When provider is omitted, preserve legacy
    # behavior: `model_with_provider` stays equal to the raw `model` string
    # (provider is detected below for downstream use only).
    caller_supplied_provider: Final = custom_llm_provider is not None

    # Router/proxy deployments may repeat the provider segment (e.g. model_name
    # "openai/openai/gpt-5.5"). Strip duplicated `{provider}/` chains before joining.
    if caller_supplied_provider and model_is_str:
        _dup_prefix: Final = f"{custom_llm_provider}/"
        while model.startswith(_dup_prefix):
            _remainder = model[len(_dup_prefix) :]
            if _remainder.startswith(_dup_prefix):
                model = _remainder
            else:
                break

    model_with_provider = model
    if caller_supplied_provider:
        _prov_prefix: Final = f"{custom_llm_provider}/"
        if model_is_str and model.startswith(_prov_prefix):
            model_with_provider = model
        else:
            model_with_provider = f"{custom_llm_provider}/{model}"
        if region_name is not None:
            bare_model: Final = model[len(_prov_prefix) :] if model_is_str and model.startswith(_prov_prefix) else model
            model_with_provider_and_region: Final = f"{custom_llm_provider}/{region_name}/{bare_model}"
            if model_with_provider_and_region in model_cost_ref:  # use region based pricing, if it's available
                model_with_provider = model_with_provider_and_region
    else:
        _, custom_llm_provider, _, _ = litellm.get_llm_provider(model=model)

    assert custom_llm_provider is not None  # caller-supplied or get_llm_provider

    model_parts: Final = model.split("/", 1)
    model_is_provider_relative: Final = (
        model_with_provider == f"{custom_llm_provider}/{model}" and model_with_provider in model_cost_ref
    )
    model_without_prefix: Final = model if len(model_parts) == 1 or model_is_provider_relative else model_parts[1]
    """
    Code block that formats model to lookup in litellm.model_cost
    Option1. model = "bedrock/ap-northeast-1/anthropic.claude-instant-v1". This is the most accurate since it is region based. Should always be option 1
    Option2. model = "openai/gpt-4"       - model = provider/model
    Option3. model = "anthropic.claude-3" - model = model
    """
    if model_with_provider in model_cost_ref:  # Option 2. use model with provider, model = "openai/gpt-4"
        model = model_with_provider
    elif model in model_cost_ref:  # Option 1. use model passed, model="gpt-4"
        model = model
    elif (
        model_without_prefix in model_cost_ref
    ):  # Option 3. if user passed model="bedrock/anthropic.claude-3", use model="anthropic.claude-3"
        model = model_without_prefix

    if is_decisions_call_type(call_type):
        decisions_model_info: Final = cached_model_info_for_call(model, custom_llm_provider, api_base, api_key)
        decisions_overrides: Final = decisions_pricing_fields(
            litellm.model_cost.get(decisions_model_info["key"], {})  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # model cost map is dynamically loaded
        )
        request_price: Final = decisions_request_price(decisions_model_info, decisions_overrides)
        if request_price is not None:
            return request_price, 0.0
        if decisions_overrides:
            return generic_cost_per_token(
                model=model,
                usage=usage_block,
                custom_llm_provider=custom_llm_provider,
                service_tier=service_tier,
                data_residency=data_residency,
                model_info=cast(  # cast-ok: _decisions fields override same-named ModelInfo rates
                    ModelInfo, {**decisions_model_info, **decisions_overrides}
                ),
            )
    if call_type == "speech" or call_type == "aspeech":
        if custom_llm_provider in ("vertex_ai", "vertex_ai_beta"):
            from litellm.llms.vertex_ai.common_utils import get_vertex_ai_lyria_generation_cost

            lyria_generation_cost: Final = get_vertex_ai_lyria_generation_cost(model=model_without_prefix)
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
    elif call_type == "arerank" or call_type == "rerank":
        return rerank_cost(
            model=model,
            custom_llm_provider=custom_llm_provider,
            billed_units=rerank_billed_units,
        )
    elif call_type == "avector_store_search" or call_type == "vector_store_search":
        return vector_store_search_cost(
            model=model,
            custom_llm_provider=custom_llm_provider,
            response=cast(VectorStoreSearchResponse, response),
        )
    elif call_type == "ocr" or call_type == "aocr":
        return ocr_cost(
            model=model,
            custom_llm_provider=custom_llm_provider,
            response=response,
            model_info=custom_model_info,
        )
    elif (
        call_type == "aretrieve_batch"
        or call_type == "retrieve_batch"
        or call_type == CallTypes.aretrieve_batch
        or call_type == CallTypes.retrieve_batch
    ):
        return batch_cost_calculator(
            usage=usage_block,
            model=model,
            custom_llm_provider=custom_llm_provider,
            data_residency=data_residency,
            vertex_location=vertex_location,
        )
    elif call_type == "atranscription" or call_type == "transcription":
        transcription_provider: Final = _transcription_pricing_provider(model_without_prefix, custom_llm_provider)
        if _transcription_uses_token_pricing(model_without_prefix, transcription_provider, usage_block):
            return generic_cost_per_token(
                model=model,
                usage=usage_block,
                custom_llm_provider=transcription_provider,
                service_tier=service_tier,
                data_residency=data_residency,
            )

        billed_duration: Final = (
            max(audio_transcription_file_duration, _GROQ_MINIMUM_TRANSCRIPTION_SECONDS)
            if (
                custom_llm_provider == "groq"
                and model_without_prefix in _GROQ_WHISPER_TRANSCRIPTION_MODELS
                and audio_transcription_file_duration > 0
            )
            else audio_transcription_file_duration
        )
        from litellm.llms.openai.cost_calculation import cost_per_second as openai_cost_per_second

        transcription_prompt_cost, transcription_completion_cost = openai_cost_per_second(
            model=model_without_prefix,
            custom_llm_provider=transcription_provider,
            duration=billed_duration,
        )
        return (
            transcription_prompt_cost + _transcription_addon_cost(response, transcription_provider, billed_duration),
            transcription_completion_cost,
        )
    elif call_type == "search" or call_type == "asearch":
        # Search providers use per-query pricing
        from litellm.search import search_provider_cost_per_query

        return search_provider_cost_per_query(
            model=model,
            custom_llm_provider=custom_llm_provider,
            number_of_queries=number_of_queries or 1,
            optional_params=(getattr(response, "_hidden_params", None) if response else None),
            search_response=response if isinstance(response, SearchResponse) else None,
        )
    elif (
        per_second_cost := _per_second_pricing_cost(
            model=model,
            custom_llm_provider=custom_llm_provider,
            response_time_ms=response_time_ms,
            audio_seconds=audio_transcription_file_duration,
            api_base=api_base,
            api_key=api_key,
        )
    ) is not None:
        return per_second_cost
    elif custom_llm_provider == "vertex_ai":
        from litellm.llms.vertex_ai.cost_calculator import cost_per_character as google_cost_per_character
        from litellm.llms.vertex_ai.cost_calculator import cost_per_token as google_cost_per_token
        from litellm.llms.vertex_ai.cost_calculator import cost_router as google_cost_router

        cost_router: Final = google_cost_router(
            model=model_without_prefix,
            custom_llm_provider=custom_llm_provider,
            call_type=call_type,
        )
        if cost_router == "cost_per_character":
            return google_cost_per_character(
                model=model_without_prefix,
                custom_llm_provider=custom_llm_provider,
                prompt_characters=prompt_characters,
                completion_characters=completion_characters,
                usage=usage_block,
                service_tier=service_tier,
                vertex_location=vertex_location,
            )
        elif cost_router == "cost_per_token":
            return google_cost_per_token(
                model=model_without_prefix,
                custom_llm_provider=custom_llm_provider,
                usage=usage_block,
                service_tier=service_tier,
                vertex_location=vertex_location,
            )
    elif custom_llm_provider == "anthropic":
        from litellm.llms.anthropic.cost_calculation import cost_per_token as anthropic_cost_per_token

        return anthropic_cost_per_token(model=model, usage=usage_block, service_tier=service_tier)
    elif custom_llm_provider == "bedrock":
        resolved_bedrock_info: Final = bedrock_model_info or _bedrock_pricing_info(model, None, "bedrock", False)
        if resolved_bedrock_info is not None:
            return generic_cost_per_token(
                model=model,
                usage=usage_block,
                custom_llm_provider="bedrock",
                service_tier=service_tier,
                model_info=resolved_bedrock_info,
            )
        from litellm.llms.bedrock.cost_calculation import cost_per_token as bedrock_cost_per_token

        return bedrock_cost_per_token(model=model, usage=usage_block, service_tier=service_tier)
    elif custom_llm_provider == "openai":
        from litellm.llms.openai.cost_calculation import cost_per_token as openai_cost_per_token

        return openai_cost_per_token(
            model=model,
            usage=usage_block,
            service_tier=service_tier,
            data_residency=data_residency,
        )
    elif custom_llm_provider == "databricks":
        from litellm.llms.databricks.cost_calculator import cost_per_token as databricks_cost_per_token

        return databricks_cost_per_token(model=model, usage=usage_block, service_tier=service_tier)
    elif custom_llm_provider == "fireworks_ai":
        from litellm.llms.fireworks_ai.cost_calculator import cost_per_token as fireworks_ai_cost_per_token

        return fireworks_ai_cost_per_token(model=model, usage=usage_block)
    elif custom_llm_provider == "azure":
        from litellm.llms.azure.cost_calculation import cost_per_token as azure_openai_cost_per_token

        return azure_openai_cost_per_token(
            model=model,
            usage=usage_block,
            response_time_ms=response_time_ms,
            service_tier=service_tier,
        )
    elif custom_llm_provider == "gemini":
        from litellm.llms.gemini.cost_calculator import cost_per_token as gemini_cost_per_token

        return gemini_cost_per_token(model=model, usage=usage_block, service_tier=service_tier)
    elif custom_llm_provider == "deepseek":
        from litellm.llms.deepseek.cost_calculator import cost_per_token as deepseek_cost_per_token

        return deepseek_cost_per_token(model=model, usage=usage_block)
    elif custom_llm_provider == "tencent":
        from litellm.llms.tencent.cost_calculator import cost_per_token as tencent_cost_per_token

        return tencent_cost_per_token(model=model, usage=usage_block)
    elif custom_llm_provider == "perplexity":
        from litellm.llms.perplexity.cost_calculator import cost_per_token as perplexity_cost_per_token

        return perplexity_cost_per_token(model=model, usage=usage_block)
    elif custom_llm_provider == "xai":
        from litellm.llms.xai.cost_calculator import cost_per_token as xai_cost_per_token

        return xai_cost_per_token(model=model, usage=usage_block)
    elif custom_llm_provider == "lemonade":
        from litellm.llms.lemonade.cost_calculator import cost_per_token as lemonade_cost_per_token

        return lemonade_cost_per_token(model=model, usage=usage_block)
    elif custom_llm_provider in ("dashscope", "qwencloud", "qwen_ai_platform"):
        from litellm.llms.dashscope.cost_calculator import (
            cost_per_token as dashscope_cost_per_token,
        )

        return dashscope_cost_per_token(model=model, usage=usage_block, custom_llm_provider=custom_llm_provider)
    elif custom_llm_provider == "azure_ai":
        from litellm.llms.azure_ai.cost_calculator import cost_per_token as azure_ai_cost_per_token

        return azure_ai_cost_per_token(
            model=model,
            usage=usage_block,
            response_time_ms=response_time_ms,
            request_model=request_model,
            service_tier=service_tier,
        )
    else:
        model_info: Final = cached_model_info_for_call(model, custom_llm_provider, api_base, api_key)
        if _has_token_or_tiered_pricing(model_info):
            return generic_cost_per_token(
                model=model,
                usage=usage_block,
                custom_llm_provider=custom_llm_provider,
                service_tier=service_tier,
                data_residency=data_residency,
            )
        verbose_logger.debug("No per-token, tiered, or per-second pricing for model=%s; cost is 0", model)
        return 0.0, 0.0


def get_replicate_completion_pricing(completion_response: dict, total_time: float = 0.0):
    # see https://replicate.com/pricing
    # for all litellm currently supported LLMs, almost all requests go to a100_80gb
    a100_80gb_price_per_second_public: Final = (
        DEFAULT_REPLICATE_GPU_PRICE_PER_SECOND  # assume all calls sent to A100 80GB for now
    )
    if total_time == 0.0:  # total time is in ms
        start_time: Final = completion_response.get("created", time.time())
        end_time: Final = getattr(completion_response, "ended", time.time())
        total_time = end_time - start_time

    return a100_80gb_price_per_second_public * total_time / 1000


def has_hidden_params(obj: object) -> bool:
    return hasattr(obj, "_hidden_params")


def _get_provider_for_cost_calc(
    model: str | None,
    custom_llm_provider: str | None = None,
) -> str | None:
    if custom_llm_provider is not None:
        return custom_llm_provider
    if model is None:
        return None
    try:
        _, custom_llm_provider, _, _ = litellm.get_llm_provider(model=model)
    except Exception as e:
        verbose_logger.debug(
            "litellm.cost_calculator.py::_get_provider_for_cost_calc() - Error inferring custom_llm_provider - %s", e
        )
        return None

    return custom_llm_provider


def _get_hidden_str_for_cost_calc(hidden_params: object, key: str) -> str | None:
    if not isinstance(hidden_params, Mapping):
        return None
    value: Final[object] = hidden_params.get(key)
    return value if isinstance(value, str) and value else None


_NON_TOKEN_RATE_FIELDS: Final = frozenset(
    {
        "cost_per_second",
        "input_cost_per_second",
        "output_cost_per_second",
        "input_cost_per_query",
        "input_cost_per_text_message",
        "input_cost_per_character",
        "output_cost_per_character",
        "tiered_pricing",
    }
)


def _is_rate_field(field: str) -> bool:
    return field in _NON_TOKEN_RATE_FIELDS or ("cost_per" in field and "token" in field)


def cost_map_entry_prices_anything(entry: Mapping[str, object]) -> bool:
    return any(value is not None and _is_rate_field(field) for field, value in entry.items())


def _bedrock_registration_has_prices(entry: Mapping[str, object]) -> bool:
    return cost_map_entry_prices_anything(entry) or any(
        value is not None and field.startswith("cache_") and is_server_derived_pricing_key(field)
        for field, value in entry.items()
    )


def _bedrock_cost_registration(model: str | None) -> tuple[str, Mapping[str, object]] | None:
    if model is None:
        return None
    return next(
        (
            (key, entry)
            for key, entry in runtime_model_cost_registrations(model, "bedrock")
            if _bedrock_registration_has_prices(entry)
        ),
        None,
    )


def _bedrock_pricing_info(
    model: str | None,
    invoked_model_id: str | None,
    custom_llm_provider: str | None,
    explicit_pricing: bool,
) -> ModelInfo | None:
    if explicit_pricing or custom_llm_provider != "bedrock" or not model:
        return None
    registration: Final = _bedrock_cost_registration(model)
    profile: Final = _cost_map_model_info(invoked_model_id, "bedrock") if invoked_model_id else None
    profile_prices: Final = cost_map_key_declared_prices(profile["key"]) if profile is not None else None
    if profile is None or not profile_prices:
        return _cost_map_model_info(registration[0], None) if registration is not None else None
    overrides: Final = registration[1] if registration is not None and registration[0] != profile["key"] else {}
    served_rates: Final = _served_model_rates(model, profile["key"])
    if not overrides and not served_rates:
        return profile
    return cast(  # cast-ok: the profile's own model info, its prices swapped for the declared-prices merge
        ModelInfo,
        {
            **{field: value for field, value in profile.items() if not is_server_derived_pricing_key(field)},
            **pricing_with_overrides(pricing_with_overrides(served_rates, profile_prices), overrides),
        },
    )


def _served_model_rates(model: str, profile_key: str) -> Mapping[str, object]:
    served: Final = _cost_map_model_info(model, "bedrock")
    if served is None or served["key"] == profile_key:
        return {}
    return _declared_pricing_fields(declared_cost_map_pricing(served["key"], model, "bedrock"))


def cost_map_key_prices_anything(key: str) -> bool:
    entry: Final = _raw_cost_map_entry(key)
    return entry is not None and cost_map_entry_prices_anything(entry)


def _declared_pricing_fields(entry: Mapping[str, object]) -> Mapping[str, object]:
    return MappingProxyType(
        {field: value for field, value in entry.items() if value is not None and is_server_derived_pricing_key(field)}
    )


def cost_map_key_declared_prices(key: str) -> Mapping[str, object]:
    return _declared_pricing_fields(_raw_cost_map_entry(key) or {})


def _declares_rates(model_info: ModelInfo | None) -> bool:
    return model_info is not None and cost_map_key_prices_anything(model_info["key"])


def bedrock_profile_pricing(profile_key: str, overrides: Mapping[str, object]) -> Mapping[str, object]:
    return pricing_with_overrides(cost_map_key_declared_prices(profile_key), overrides)


def unpriced_bedrock_arn(model: str) -> bool:
    if not contains_bedrock_arn(model):
        return False
    key: Final = cached_cost_map_key(model, "bedrock")
    return key is None or not cost_map_key_declared_prices(key)


def bedrock_arn_without_rates(model: str) -> bool:
    if not contains_bedrock_arn(model):
        return False
    key: Final = cached_cost_map_key(model, "bedrock")
    return key is None or not cost_map_key_prices_anything(key)


def base_model_for_pricing(base_model: object) -> str | None:
    return base_model if isinstance(base_model, str) and not unpriced_bedrock_arn(base_model) else None


def _base_model_pricing_provider(base_model: str, custom_llm_provider: str | None) -> str | None:
    """The provider to price an explicit base_model under, when the deployment's own provider has
    no rates for it (e.g. chatgpt/ subscription rows) but the base model's own row does"""
    if custom_llm_provider is None or _declares_rates(_cost_map_model_info(base_model, custom_llm_provider)):
        return None
    own_model_info: Final = _cost_map_model_info(base_model, None)
    if own_model_info is None or not _declares_rates(own_model_info):
        return None
    return own_model_info["litellm_provider"]


def _subscription_api_rate_model(model: str | None, custom_llm_provider: object) -> str | None:
    if not litellm.price_subscriptions_at_api_rates or model is None:
        return None
    provider: Final = custom_llm_provider if isinstance(custom_llm_provider, str) else model.partition("/")[0]
    if provider not in SUBSCRIPTION_BACKED_PROVIDERS:
        return None
    api_model: Final = model.removeprefix(f"{provider}/")
    return api_model if _base_model_pricing_provider(api_model, provider) is not None else None


def base_model_declares_rates(base_model: str, custom_llm_provider: str | None) -> bool:
    return _declares_rates(_cost_map_model_info(base_model, custom_llm_provider)) or (
        _base_model_pricing_provider(base_model, custom_llm_provider) is not None
    )


def _routed_model_pricing_provider(
    request_model: str | None, served_model: str | None, custom_llm_provider: object
) -> str | None:
    from litellm.llms.azure_ai.cost_calculator import is_azure_model_router as azure_ai_is_model_router_name

    if custom_llm_provider != "azure" or request_model is None or served_model is None:
        return None
    if not azure_ai_is_model_router_name(request_model) or _resolves_to_rates(served_model, "azure"):
        return None
    return "azure_ai" if _resolves_to_rates(served_model, "azure_ai") else None


def _pricing_provider_for_cost_candidate(
    candidate_provider: str | None,
    request_provider: str | None,
    current_provider: object,
) -> str | None:
    if candidate_provider != request_provider:
        return candidate_provider
    return current_provider if isinstance(current_provider, str) else None


def _invoked_model_id_for_cost(
    optional_params: object,
    logging_obj: LitellmLoggingObject | None,
) -> str | None:
    recorded: Final[object] = getattr(logging_obj, "model_call_details", None)
    return _get_hidden_str_for_cost_calc(optional_params, "model_id") or _get_hidden_str_for_cost_calc(
        recorded, "model_id"
    )


def select_model_name_for_cost_calc(
    model: str | None,
    completion_response: object | None,
    base_model: str | None = None,
    custom_pricing: bool | None = None,
    custom_llm_provider: str | None = None,
    router_model_id: str | None = None,
    region_name: str | None = None,
    invoked_model_id: str | None = None,
) -> str | None:
    """
    1. If custom pricing is true, return received model name
    2. If base_model is set (e.g. for azure models), return that, unless it is an unpriced Bedrock ARN
    3. If completion response has model set return that, unless only the requested model's cost-map row has rates
    4. Check if model is passed in return that
    """

    return_model: str | None = None
    custom_llm_provider = _get_provider_for_cost_calc(model=model, custom_llm_provider=custom_llm_provider)

    completion_response_model: Final = _get_response_model(completion_response)
    hidden_params: Final[dict | None] = getattr(completion_response, "_hidden_params", None)
    provider_response_model: Final = _get_hidden_str_for_cost_calc(hidden_params, "provider_response_model")
    requested_model: Final = model or _get_hidden_str_for_cost_calc(hidden_params, "litellm_model_name")
    priced_base_model: Final = base_model_for_pricing(base_model)
    explicit_pricing: Final = custom_pricing is True or priced_base_model is not None
    configured_model: Final = model or (
        completion_response_model if isinstance(completion_response_model, str) else None
    )
    bedrock_model_info: Final = _bedrock_pricing_info(
        configured_model, invoked_model_id, custom_llm_provider, explicit_pricing
    )
    bedrock_pricing_model: Final = bedrock_model_info["key"] if bedrock_model_info is not None else None
    priced_from_response: Final = provider_response_model is not None or completion_response_model is not None
    priced_region: Final = (
        _get_hidden_str_for_cost_calc(hidden_params, "region_name") or region_name
        if not explicit_pricing and priced_from_response
        else None
    )

    if custom_pricing is True:
        if router_model_id is not None and router_model_id in litellm.model_cost:
            entry: Final = litellm.model_cost[router_model_id]
            if cost_map_entry_prices_anything(entry):
                return_model = router_model_id
            else:
                return_model = model
        else:
            return_model = model

    elif priced_base_model is not None or bedrock_pricing_model is not None:
        return_model = (
            _base_model_without_nested_provider(priced_base_model, custom_llm_provider)
            if priced_base_model is not None
            else bedrock_pricing_model
        )

    elif provider_response_model is not None:
        return _served_or_priced_requested_model(
            provider_response_model, requested_model, custom_llm_provider, priced_region
        )

    elif completion_response_model is None and hidden_params is not None:
        if hidden_params.get("model", None) is not None and len(hidden_params["model"]) > 0:
            return_model = hidden_params.get("model", model)

    if return_model is None and completion_response_model is not None:
        return _served_or_priced_requested_model(
            completion_response_model, requested_model, custom_llm_provider, priced_region
        )

    if return_model is None and model is not None:
        return_model = model

    if return_model is None:
        return None
    return _cost_map_model_name(return_model, custom_llm_provider, priced_region)


_select_model_name_for_cost_calc = select_model_name_for_cost_calc


def _cost_map_model_name(model: str, custom_llm_provider: str | None, region_name: str | None) -> str:
    if custom_llm_provider is None or _model_contains_known_llm_provider(model):
        return model
    provider_prefix: Final = custom_llm_provider if region_name is None else f"{custom_llm_provider}/{region_name}"
    return _strip_unregistered_leading_segments(f"{provider_prefix}/{model}", region_name)


def declared_cost_map_pricing(key: str, model: str, custom_llm_provider: str | None) -> Mapping[str, object]:
    entry: Final = _raw_cost_map_entry(key)
    if entry is None:
        return unmapped_model_generalization(model, custom_llm_provider) or MappingProxyType({})
    fill_missing: Final = mapped_model_fill_missing(key, entry)
    return entry if fill_missing is None else MappingProxyType({**fill_missing, **entry})


def _resolves_to_rates(model: str, custom_llm_provider: str | None) -> bool:
    key: Final = cached_cost_map_key(model, custom_llm_provider)
    return key is not None and cost_map_entry_prices_anything(
        declared_cost_map_pricing(key, model, custom_llm_provider)
    )


def _base_model_without_nested_provider(base_model: str, custom_llm_provider: str | None) -> str:
    provider, _, rest = base_model.partition("/")
    nested_provider, _, name = rest.partition("/")
    nests_a_provider: Final = provider in LlmProvidersSet and nested_provider in LlmProvidersSet and bool(name)
    if not nests_a_provider or _resolves_to_rates(base_model, custom_llm_provider):
        return base_model
    unnested: Final = f"{provider}/{name}"
    return unnested if _resolves_to_rates(unnested, custom_llm_provider) else base_model


def _served_or_priced_requested_model(
    served_model: str, requested_model: str | None, custom_llm_provider: str | None, priced_region: str | None
) -> str:
    served: Final = _cost_map_model_name(served_model, custom_llm_provider, priced_region)
    if requested_model is None:
        return served
    requested: Final = _cost_map_model_name(requested_model, custom_llm_provider, None)
    if served in (requested, requested.partition("/")[2]):
        return served
    pricing_provider: Final = _get_provider_for_cost_calc(requested, custom_llm_provider)
    requested_sets_the_price: Final = _is_bedrock_cross_region_profile_of(
        requested_model, served_model, pricing_provider
    ) or _is_fireworks_router(requested_model, pricing_provider)
    if requested_sets_the_price and _resolves_to_rates(requested, pricing_provider):
        return requested
    if _resolves_to_rates(served, pricing_provider):
        return served
    return requested if _resolves_to_rates(requested, pricing_provider) else served


def _is_fireworks_router(requested_model: str, custom_llm_provider: str | None) -> bool:
    return custom_llm_provider == "fireworks_ai" and "/routers/" in f"/{requested_model}"


def _is_bedrock_cross_region_profile_of(profile: str, served_model: str, custom_llm_provider: str | None) -> bool:
    if custom_llm_provider != "bedrock":
        return False
    from litellm.llms.bedrock.common_utils import (
        get_bedrock_cross_region_inference_regions,
        strip_bedrock_routing_prefix,
    )

    region, _, profiled_model = strip_bedrock_routing_prefix(profile).partition(".")
    return (
        region in get_bedrock_cross_region_inference_regions()
        and strip_bedrock_routing_prefix(served_model) == profiled_model
    )


def _strip_unregistered_leading_segments(model: str, region_name: str | None) -> str:
    """Resolve a provider-prefixed slash alias like "vertex_ai/vertex/claude-opus-5" to the
    registered cost key ("vertex_ai/claude-opus-5"), keeping the model unchanged when it already
    resolves downstream (custom-priced router ids) or no stripped candidate is registered (#38069)."""
    segments: Final = model.split("/")
    if "/".join(segments[1:]) in litellm.model_cost:
        return model
    head_len: Final = 2 if region_name is not None and len(segments) > 2 and segments[1] == region_name else 1
    head: Final = "/".join(segments[:head_len])
    tail: Final = segments[head_len:]
    strippable: Final = next((index for index, segment in enumerate(tail) if segment in LlmProvidersSet), len(tail))
    candidates: Final = (f"{head}/{'/'.join(tail[start:])}" for start in range(min(strippable, len(tail) - 1) + 1))
    return next((candidate for candidate in candidates if candidate in litellm.model_cost), model)


@lru_cache(maxsize=DEFAULT_MAX_LRU_CACHE_SIZE)
def _model_contains_known_llm_provider(model: str) -> bool:
    """
    Check if the model contains a known llm provider
    """
    _provider_prefix: Final = model.split("/")[0]
    return _provider_prefix in LlmProvidersSet


class _SupportsGet(Protocol):
    def get(self, key: str, /) -> object: ...


class _SupportsGetWithDefault(Protocol):
    def get(self, key: str, default: object, /) -> object: ...


_NO_HIDDEN_VALUE: Final = object()


def _get_response_model(completion_response: object) -> str | None:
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


def _normalize_service_tier(service_tier: object) -> str | None:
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


def _served_image_service_tier(completion_response: object, usage_object: Usage | None) -> str | None:
    """Image requests never send a tier upstream, so only the tier the provider reports can price them."""
    return _resolve_billable_service_tier(
        requested=None,
        served=_served_service_tier(completion_response, usage_object),
    )


def _resolve_billable_service_tier(requested: object, served: object) -> str | None:
    """Served tier wins when it names a priced tier or explicitly says base pricing; otherwise the request decides."""
    return billable_service_tier(
        requested if isinstance(requested, str) else None, served if isinstance(served, str) else None
    )


def _served_service_tier(completion_response: object, usage_object: Usage | None) -> str | None:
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
    usage_obj: Final = cast(
        Usage | ResponseAPIUsage | dict | BaseModel,
        (
            completion_response.get("usage")
            if isinstance(completion_response, dict)
            else getattr(completion_response, "get", _no_usage)("usage")
        ),
    )

    if isinstance(completion_response, (DecisionsResponse, OpenAIDecisionResponse)):
        return None if completion_response.usage is None else _decisions_usage(completion_response.usage)
    if isinstance(completion_response, ExtractionResponse):
        return _extraction_usage(completion_response.usage)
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
    elif isinstance(usage_obj, BaseModel) and TranscriptionUsageObjectTransformation.is_transcription_usage_object(
        usage_obj
    ):
        return TranscriptionUsageObjectTransformation.transform_transcription_usage_object(
            cast(
                TranscriptionUsageDurationObject | TranscriptionUsageTokensObject,
                usage_obj,
            )
        )
    elif isinstance(usage_obj, dict) and InteractionsUsageObjectTransformation.is_interactions_usage_object(usage_obj):
        return InteractionsUsageObjectTransformation.transform_interactions_usage_object(usage_obj)
    elif isinstance(usage_obj, dict):
        return Usage(**usage_obj)
    elif isinstance(usage_obj, BaseModel):
        return _usage_from_model(usage_obj)
    else:
        verbose_logger.debug("Unknown usage object type: %s, usage_obj: %s", type(usage_obj), usage_obj)
        return None


class _DumpedUsageFields(TypedDict, total=False, extra_items=object):
    pass


def _dumped_usage_fields(usage_model: BaseModel) -> Mapping[str, object]:
    return usage_model.model_dump()


def _usage_from_model(usage_model: BaseModel) -> Usage:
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


def _decisions_usage(usage: DecisionsUsage | OpenAIDecisionUsage) -> Usage:
    return Usage(
        prompt_tokens=usage.input_tokens,
        completion_tokens=usage.output_tokens,
        total_tokens=usage.input_tokens + usage.output_tokens,
        prompt_tokens_details=_decisions_prompt_tokens_details(usage),
    )


def _get_transcription_usage_duration(completion_response: object) -> float | None:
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


def _extraction_usage(usage: ExtractionUsage) -> Usage:
    return Usage(
        prompt_tokens=usage.input_tokens,
        completion_tokens=usage.output_tokens,
        total_tokens=usage.input_tokens + usage.output_tokens,
    )


def _is_known_usage_objects(usage_obj: object) -> bool:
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


def _store_cost_breakdown_in_logging_obj(
    litellm_logging_obj: LitellmLoggingObject | None,
    prompt_tokens_cost_usd_dollar: float | None,
    completion_tokens_cost_usd_dollar: float | None,
    cost_for_built_in_tools_cost_usd_dollar: float | None,
    total_cost_usd_dollar: float,
    additional_costs: dict[str, float] | None = None,
    original_cost: float | None = None,
    discount_percent: float | None = None,
    discount_amount: float | None = None,
    margin_percent: float | None = None,
    margin_fixed_amount: float | None = None,
    margin_total_amount: float | None = None,
    cache_read_cost: float | None = None,
    cache_creation_cost: float | None = None,
    reasoning_cost: float | None = None,
    service_tier: str | None = None,
    data_residency: str | None = None,
    vertex_location: str | None = None,
    billed_token_rates: BilledTokenRates | None = None,
) -> None:
    """
    Helper function to store cost breakdown in the logging object.

    Args:
        litellm_logging_obj: The logging object to store breakdown in
        prompt_tokens_cost_usd_dollar: Cost of input tokens
        completion_tokens_cost_usd_dollar: Cost of completion tokens (includes reasoning if applicable)
        cost_for_built_in_tools_cost_usd_dollar: Cost of built-in tools
        total_cost_usd_dollar: Total cost of request
        additional_costs: Free-form additional costs dict (e.g., {"azure_model_router_flat_cost": 0.00014})
        original_cost: Cost before discount
        discount_percent: Discount percentage applied (0.05 = 5%)
        discount_amount: Discount amount in USD
        margin_percent: Margin percentage applied (0.10 = 10%)
        margin_fixed_amount: Fixed margin amount in USD
        margin_total_amount: Total margin added in USD
        service_tier: Tier the costs above were priced on, already resolved
        data_residency: Region uplift the costs above were priced on, already resolved
        vertex_location: Vertex AI location the costs above were priced on, already resolved
    """
    if litellm_logging_obj is None:
        return

    try:
        # Store the cost breakdown
        litellm_logging_obj.set_cost_breakdown(
            input_cost=prompt_tokens_cost_usd_dollar,
            output_cost=completion_tokens_cost_usd_dollar,
            total_cost=total_cost_usd_dollar,
            cost_for_built_in_tools_cost_usd_dollar=cost_for_built_in_tools_cost_usd_dollar,
            additional_costs=additional_costs,
            original_cost=original_cost,
            discount_percent=discount_percent,
            discount_amount=discount_amount,
            margin_percent=margin_percent,
            margin_fixed_amount=margin_fixed_amount,
            margin_total_amount=margin_total_amount,
            cache_read_cost=cache_read_cost,
            cache_creation_cost=cache_creation_cost,
            reasoning_cost=reasoning_cost,
            service_tier=service_tier,
            data_residency=data_residency,
            vertex_location=vertex_location,
            billed_token_rates=billed_token_rates,
        )

    except Exception as breakdown_error:
        verbose_logger.debug("Error storing cost breakdown: %s", breakdown_error)
        # Don't fail the main cost calculation if breakdown storage fails


def _without_provider_stated_cost(usage: Usage | None) -> Usage | None:
    if usage is None or getattr(usage, "cost", None) is None:
        return usage
    return usage.model_copy(update=MappingProxyType({"cost": None}))


def _split_responses_ws_logging_object_by_service_tier(
    completion_response: LiteLLMRealtimeStreamLoggingObject,
) -> tuple[LiteLLMRealtimeStreamLoggingObject, ...] | None:
    partition: Final = ResponsesWebSocketTokenUsageProcessor.partition_results_by_service_tier(
        cast(Sequence[Mapping[str, object]], completion_response.results)
    )
    if len(partition) <= 1:
        return None
    return tuple(
        LiteLLMRealtimeStreamLoggingObject(
            results=cast(OpenAIRealtimeStreamList, list(group)),
            usage=ResponsesWebSocketTokenUsageProcessor.collect_and_combine_usage_from_responses_ws_results(group),
            service_tier=tier,
        )
        for tier, group in partition.items()
    )


def _response_time_ms_for_cost(
    completion_response: object,
    litellm_logging_obj: LitellmLoggingObject | None,
    total_time: float | None,
) -> float:
    stamped: Final = getattr(completion_response, "_response_ms", None)
    if isinstance(stamped, (int, float)):
        return float(stamped)
    if total_time:
        return total_time
    if litellm_logging_obj is None:
        return 0.0
    reported_ms: Final = response_ms_since_logging_start(litellm_logging_obj)
    if reported_ms is not None and litellm_logging_obj.stream is not True:
        return reported_ms
    return litellm_logging_obj.get_response_ms()


def _model_is_none_error(completion_response_text: str, litellm_logging_obj: LitellmLoggingObject | None) -> ValueError:
    message: Final = "Model is None and does not exist in passed completion_response."
    model_call_details: Final = {} if litellm_logging_obj is None else litellm_logging_obj.model_call_details
    if should_redact_message_logging(model_call_details) or model_call_details.get("query_image") is not None:
        return ValueError(message)
    return ValueError(f"{message} Passed completion_response={completion_response_text}, model=None")


def _breakdown_total(litellm_logging_obj: LitellmLoggingObject | None) -> float | None:
    breakdown: Final = None if litellm_logging_obj is None else litellm_logging_obj.cost_breakdown
    total: Final[object] = None if breakdown is None else breakdown.get("total_cost")
    return float(total) if isinstance(total, (int, float)) and not isinstance(total, bool) else None


def _cost_map_priced_input_output(
    model: str | None,
    custom_llm_provider: str | None,
    usage: Usage | None,
    call_type: CallTypesLiteral | None,
    service_tier: str | None,
    data_residency: str | None,
) -> tuple[float, float]:
    if not model or usage is None:
        return 0.0, 0.0
    try:
        return cost_per_token(
            model=model,
            custom_llm_provider=custom_llm_provider,
            usage_object=usage,
            call_type=call_type or "completion",
            service_tier=service_tier,
            data_residency=data_residency,
        )
    except Exception as pricing_error:  # noqa: BLE001  # cost_per_token raises plain Exception for an unmapped model
        verbose_logger.debug("No cost map price for reported-cost split of %s: %s", model, pricing_error)
        return 0.0, 0.0


def split_reported_cost_by_cost_map_ratio(
    reported_total: float,
    model: str | None,
    custom_llm_provider: str | None,
    usage: Usage | None,
    call_type: CallTypesLiteral | None,
    service_tier: str | None,
    data_residency: str | None,
) -> tuple[float, float]:
    """Apportions a provider-reported total between input and output in the ratio litellm's own cost map would
    price the same usage, so a per-input-token model books the whole total on input. Unmapped or zero-priced
    usage keeps the whole total on output."""
    priced_input, priced_output = _cost_map_priced_input_output(
        model=model,
        custom_llm_provider=custom_llm_provider,
        usage=usage,
        call_type=call_type,
        service_tier=service_tier,
        data_residency=data_residency,
    )
    priced_total: Final = priced_input + priced_output
    if priced_total <= 0:
        return 0.0, reported_total
    input_cost: Final = reported_total * (priced_input / priced_total)
    return input_cost, reported_total - input_cost


def billed_flat_cost(
    base_cost: float,
    custom_llm_provider: str | None,
    model: str | None,
    litellm_logging_obj: LitellmLoggingObject | None,
) -> float:
    adjusted: Final = adjusted_cost(base_cost, custom_llm_provider, model)
    _store_cost_breakdown_in_logging_obj(
        litellm_logging_obj=litellm_logging_obj,
        prompt_tokens_cost_usd_dollar=None,
        completion_tokens_cost_usd_dollar=None,
        cost_for_built_in_tools_cost_usd_dollar=0.0,
        total_cost_usd_dollar=adjusted.cost,
        original_cost=base_cost,
        discount_percent=adjusted.discount_percent,
        discount_amount=adjusted.discount_amount,
        margin_percent=adjusted.margin_percent,
        margin_fixed_amount=adjusted.margin_fixed_amount,
        margin_total_amount=adjusted.margin_total_amount,
    )
    return adjusted.cost


def _adjusted_provider_billed_cost(
    reported_cost: float,
    custom_llm_provider: str | None,
    pricing_provider: str | None,
    model: str | None,
    region_name: str | None,
    litellm_logging_obj: LitellmLoggingObject | None,
    usage: Usage | None,
    call_type: CallTypesLiteral | None,
    service_tier: str | None,
    data_residency: str | None,
) -> float:
    adjusted: Final = adjusted_cost(reported_cost, custom_llm_provider, model, region_name)
    input_cost, output_cost = split_reported_cost_by_cost_map_ratio(
        reported_total=adjusted.cost,
        model=model,
        custom_llm_provider=pricing_provider,
        usage=usage,
        call_type=call_type,
        service_tier=service_tier,
        data_residency=data_residency,
    )
    _store_cost_breakdown_in_logging_obj(
        litellm_logging_obj=litellm_logging_obj,
        prompt_tokens_cost_usd_dollar=input_cost,
        completion_tokens_cost_usd_dollar=output_cost,
        cost_for_built_in_tools_cost_usd_dollar=0.0,
        total_cost_usd_dollar=adjusted.cost,
        original_cost=reported_cost,
        discount_percent=adjusted.discount_percent,
        discount_amount=adjusted.discount_amount,
        margin_percent=adjusted.margin_percent,
        margin_fixed_amount=adjusted.margin_fixed_amount,
        margin_total_amount=adjusted.margin_total_amount,
        service_tier=service_tier,
        data_residency=data_residency,
    )
    return adjusted.cost


def _adjusted_stored_cost(
    *,
    original_cost: float,
    prompt_cost: float,
    completion_cost: float,
    tool_cost: float,
    additional_costs: dict[str, float] | None,
    custom_llm_provider: str | None,
    pricing_provider: str | None,
    model: str | None,
    discount_model: str | None,
    region_name: str | None,
    litellm_logging_obj: LitellmLoggingObject | None,
    usage: Usage | None,
    service_tier: str | None,
    data_residency: str | None,
    vertex_location: str | None,
    custom_cost_per_token: CostPerToken | None,
    bedrock_model_info: ModelInfo | None,
    api_base: str | None,
    api_key: str | None,
) -> float:
    adjusted: Final = adjusted_cost(original_cost, custom_llm_provider, discount_model, region_name)
    token_breakdown: Final = (
        get_token_type_cost_breakdown(
            model=model,
            custom_llm_provider=pricing_provider,
            usage=usage,
            service_tier=service_tier,
            data_residency=data_residency,
            vertex_location=vertex_location,
            custom_cost_per_token=custom_cost_per_token,
            model_info=bedrock_model_info,
            api_base=api_base,
            api_key=api_key,
        )
        if litellm_logging_obj is not None and usage is not None and model
        else None
    )
    _store_cost_breakdown_in_logging_obj(
        litellm_logging_obj=litellm_logging_obj,
        prompt_tokens_cost_usd_dollar=prompt_cost,
        completion_tokens_cost_usd_dollar=completion_cost,
        cost_for_built_in_tools_cost_usd_dollar=tool_cost,
        total_cost_usd_dollar=adjusted.cost,
        original_cost=original_cost,
        additional_costs=additional_costs,
        discount_percent=adjusted.discount_percent,
        discount_amount=adjusted.discount_amount,
        margin_percent=adjusted.margin_percent,
        margin_fixed_amount=adjusted.margin_fixed_amount,
        margin_total_amount=adjusted.margin_total_amount,
        cache_read_cost=None if token_breakdown is None else token_breakdown.cache_read_cost,
        cache_creation_cost=None if token_breakdown is None else token_breakdown.cache_creation_cost,
        reasoning_cost=None if token_breakdown is None else token_breakdown.reasoning_cost,
        service_tier=service_tier,
        data_residency=data_residency,
        vertex_location=vertex_location,
        billed_token_rates=None if token_breakdown is None else token_breakdown.rates,
    )
    return adjusted.cost


class _ImageCostItemization:
    def __init__(self) -> None:
        self.input_cost = 0.0
        self.output_cost: float | None = None
        self.token_breakdown: TokenTypeCostBreakdown | None = None

    def record_token_cost(
        self, input_cost: float, output_cost: float, breakdown: TokenTypeCostBreakdown | None
    ) -> None:
        self.input_cost += input_cost
        self.output_cost = (self.output_cost or 0.0) + output_cost
        if breakdown is not None:
            self.token_breakdown = breakdown

    def store(
        self,
        logging_obj: LitellmLoggingObject | None,
        total_cost: float,
        service_tier: str | None,
        vertex_location: str | None,
        has_svg_authoring: bool,
    ) -> None:
        output_cost: Final = self.output_cost
        token_breakdown: Final = self.token_breakdown
        remainder: Final = 0.0 if output_cost is None else total_cost - (self.input_cost + output_cost)
        _store_cost_breakdown_in_logging_obj(
            litellm_logging_obj=logging_obj,
            prompt_tokens_cost_usd_dollar=self.input_cost,
            completion_tokens_cost_usd_dollar=(
                total_cost
                if output_cost is None
                else total_cost - self.input_cost
                if has_svg_authoring
                else output_cost
            ),
            cost_for_built_in_tools_cost_usd_dollar=(
                None if has_svg_authoring or math.isclose(remainder, 0.0, abs_tol=1e-15) else remainder
            ),
            total_cost_usd_dollar=total_cost,
            cache_read_cost=None if token_breakdown is None else token_breakdown.cache_read_cost,
            cache_creation_cost=None if token_breakdown is None else token_breakdown.cache_creation_cost,
            reasoning_cost=None if token_breakdown is None else token_breakdown.reasoning_cost,
            service_tier=service_tier,
            vertex_location=vertex_location,
            billed_token_rates=None if token_breakdown is None else token_breakdown.rates,
        )


def _image_response_cost(
    model: str,
    custom_llm_provider: str | None,
    completion_response: ImageResponse,
    quality: str | None,
    n: int | None,
    size: str | None,
    optional_params: Mapping[str, object] | None,
    call_type: str,
    model_info: ModelInfo | None,
    vertex_location: str | None,
    service_tier: str | None,
    logging_obj: LitellmLoggingObject | None,
) -> float:
    itemization: Final = _ImageCostItemization() if logging_obj is not None else None
    total: Final = CostCalculatorUtils.route_image_generation_cost_calculator(
        model=model,
        custom_llm_provider=custom_llm_provider,
        completion_response=completion_response,
        quality=quality,
        n=n,
        size=size,
        optional_params=optional_params,
        call_type=call_type,
        model_info=model_info,
        vertex_location=vertex_location,
        service_tier=service_tier,
        report_token_cost=None if itemization is None else itemization.record_token_cost,
    )
    if itemization is not None:
        itemization.store(logging_obj, total, service_tier, vertex_location, completion_response.svg_usage is not None)
    return total


_NO_HIDDEN_PARAMS: Final[Mapping[str, object]] = MappingProxyType({})


class _DumpedChatMessage(TypedDict, total=False):
    provider_specific_fields: ReadOnly[Mapping[str, object] | None]


class _DumpedChatChoice(TypedDict, total=False):
    message: ReadOnly[_DumpedChatMessage]


_DUMPED_CHAT_CHOICES: Final[TypeAdapter[Sequence[_DumpedChatChoice]]] = TypeAdapter(Sequence[_DumpedChatChoice])


_USAGE_ITERATIONS: Final[TypeAdapter[Sequence[object] | None]] = TypeAdapter(Sequence[object] | None)


def _stop_fields_of(completion_response: object) -> Mapping[str, object]:
    """The Anthropic ``stop_reason`` and ``stop_details`` of a response: a Messages body carries them itself, a chat
    completion on its first choice's ``provider_specific_fields``."""
    if isinstance(completion_response, ModelResponse):
        message: Final = next((choice.message for choice in completion_response.choices), None)
        return as_str_mapping(attribute_or_none(message, "provider_specific_fields")) or _NO_HIDDEN_PARAMS
    body: Final = as_str_mapping(completion_response) or _NO_HIDDEN_PARAMS
    if "choices" not in body:
        return body
    try:
        choices: Final = _DUMPED_CHAT_CHOICES.validate_python(body["choices"])
    except ValidationError:
        return _NO_HIDDEN_PARAMS
    return next((choice.get("message", {}).get("provider_specific_fields") for choice in choices), None) or (
        _NO_HIDDEN_PARAMS
    )


def _is_unbilled_anthropic_refusal(
    completion_response: object, model: str | None, custom_llm_provider: str | None, usage: Usage | None
) -> bool:
    if usage is None:
        return False
    hidden_params: Final = _hidden_params_of(completion_response)
    hidden_provider: Final = hidden_params.get("custom_llm_provider")
    provider: Final = _get_provider_for_cost_calc(
        model=model,
        custom_llm_provider=custom_llm_provider or (hidden_provider if isinstance(hidden_provider, str) else None),
    )
    if provider != "anthropic":
        return False
    from litellm.litellm_core_utils.core_helpers import UPSTREAM_BILLS_REFUSALS_HIDDEN_PARAM
    from litellm.llms.anthropic.cost_calculation import is_unbilled_refusal as is_unbilled_anthropic_refusal

    if hidden_params.get(UPSTREAM_BILLS_REFUSALS_HIDDEN_PARAM) is True:
        return False
    try:
        attempts: Final = _USAGE_ITERATIONS.validate_python(attribute_or_none(usage, "iterations"))
    except ValidationError:
        return False
    if attempts is not None and len(attempts) > 1:
        return False
    return is_unbilled_anthropic_refusal(_stop_fields_of(completion_response), usage.completion_tokens or 0)


def _hidden_params_of(completion_response: object) -> Mapping[str, object]:
    return as_str_mapping(attribute_or_none(completion_response, "_hidden_params")) or _NO_HIDDEN_PARAMS


def _reports_web_search_another_way(completion_response: object, usage: Usage) -> bool:
    """The response reports web search through ``url_citation`` annotations or prompt token details, which
    ``completion_cost`` bills the old way."""
    if not isinstance(completion_response, ModelResponse):
        return False
    if StandardBuiltInToolCostTracking.response_includes_annotation_type(
        response_object=completion_response, annotation_type="url_citation"
    ):
        return True
    details: Final = usage.prompt_tokens_details
    return details is not None and getattr(details, "web_search_requests", None) is not None


def _web_search_requests_for_rust(completion_response: object, usage: Usage) -> int | None:
    """The web search count the Rust core bills: the usage's, else a raw Messages response's."""
    from litellm.llms.anthropic.cost_calculation import get_anthropic_web_search_requests_from_response

    reported: Final = get_web_search_requests_from_usage(usage)
    if reported is not None or isinstance(completion_response, ModelResponse):
        return reported
    return get_anthropic_web_search_requests_from_response(completion_response)


def rust_priced_cost(
    completion_response: object,
    model: str | None,
    call_type: str,
    custom_llm_provider: object,
    usage: Usage | None,
    region_name: object,
    base_model: str | None,
    custom_pricing: bool | None,
    router_model_id: str | None,
    invoked_model_id: str | None,
    service_tier: str | None,
    data_residency: str | None,
    vertex_location: str | None,
    standard_built_in_tools_params: StandardBuiltInToolsParams | None,
    litellm_logging_obj: LitellmLoggingObject | None,
    reported_cost_applies: bool,
) -> float | None:
    """``completion_cost`` of a Claude token call on the /v1/messages providers, priced in Rust. ``None`` where
    ``completion_cost`` prices the call the old way: another provider or call kind, built-in tools other than a
    reported web search, a provider-stated cost, or a call the Rust core leaves to Python."""
    from litellm.llms.azure_ai.cost_calculator import is_azure_model_router as azure_ai_is_model_router_name

    if call_type not in _RUST_PRICED_CALL_TYPES or model is None or usage is None:
        return None
    if not isinstance(custom_llm_provider, str) or custom_llm_provider not in _RUST_PRICED_PROVIDERS:
        return None
    response: Final = (
        completion_response if isinstance(completion_response, ModelResponse) else as_str_mapping(completion_response)
    )
    if response is None:
        return None
    if reported_cost_applies and billed_usage_cost(response, custom_llm_provider) is not None:
        return None
    hidden_params: Final = _hidden_params_of(response)
    hidden_region: Final[object] = hidden_params.get("region_name", region_name)
    hidden_models: Final = (hidden_params.get("model"), hidden_params.get("litellm_model_name"))
    tools_params: Final[Mapping[str, object]] = standard_built_in_tools_params or _NO_HIDDEN_PARAMS
    web_search_options: Final[object] = tools_params.get("web_search_options")
    search_context: Final[object] = (as_str_mapping(web_search_options) or _NO_HIDDEN_PARAMS).get("search_context_size")
    if hidden_params.get("custom_llm_provider", custom_llm_provider) != custom_llm_provider:
        return None
    if not (hidden_region is None or isinstance(hidden_region, str)):
        return None
    if _reports_web_search_another_way(response, usage):
        return None
    if any(isinstance(name, str) and azure_ai_is_model_router_name(name) for name in hidden_models):
        return None
    if any(value for key, value in tools_params.items() if key != "web_search_options"):
        return None
    region: Final = hidden_region if isinstance(hidden_region, str) and hidden_region else None
    response_model: Final = _get_response_model(response)
    hidden_model: Final[object] = hidden_params.get("model")
    receipt: Final = price(
        CallFacts(
            by="call",
            provider=custom_llm_provider,
            request_model=model,
            response_model=response_model,
            base_model=base_model,
            custom_pricing=custom_pricing is True,
            deployment_id=router_model_id,
            region=_get_hidden_str_for_cost_calc(hidden_params, "region_name") or region,
            invoked_model_id=invoked_model_id,
            provider_response_model=_get_hidden_str_for_cost_calc(hidden_params, "provider_response_model"),
            hidden_model=hidden_model
            if response_model is None and isinstance(hidden_model, str) and hidden_model
            else None,
        ),
        priced_usage(
            usage,
            web_search_use(
                _web_search_requests_for_rust(response, usage),
                search_context if isinstance(search_context, str) else None,
            ),
        ),
        service_tier=service_tier,
        data_residency=data_residency,
        vertex_location=vertex_location,
        requested_model=None if litellm_logging_obj is None else litellm_logging_obj.model,
        adjust=AdjustFacts(
            provider=custom_llm_provider,
            model=model if custom_pricing is True else None,
            region=region,
        ),
    )
    if receipt is None:
        return None
    store_receipt_breakdown(litellm_logging_obj, receipt, service_tier, data_residency, vertex_location)
    return receipt.total


def store_receipt_breakdown(
    litellm_logging_obj: LitellmLoggingObject | None,
    receipt: RustReceipt,
    service_tier: str | None,
    data_residency: str | None,
    vertex_location: str | None,
) -> None:
    """The cost breakdown of a call Rust priced, stored on its logging object as ``completion_cost`` stores it."""
    _store_cost_breakdown_in_logging_obj(
        litellm_logging_obj=litellm_logging_obj,
        prompt_tokens_cost_usd_dollar=receipt.prompt_cost,
        completion_tokens_cost_usd_dollar=receipt.completion_cost,
        cost_for_built_in_tools_cost_usd_dollar=receipt.tools_cost,
        total_cost_usd_dollar=receipt.total,
        original_cost=receipt.original_cost,
        discount_percent=receipt.discount_percent,
        discount_amount=receipt.discount_amount,
        margin_percent=receipt.margin_percent,
        margin_fixed_amount=receipt.margin_fixed_amount,
        margin_total_amount=receipt.margin_total_amount,
        cache_read_cost=receipt.cache_read_cost,
        cache_creation_cost=receipt.cache_creation_cost,
        reasoning_cost=receipt.reasoning_cost,
        service_tier=service_tier,
        data_residency=data_residency,
        vertex_location=vertex_location,
        billed_token_rates=billed_token_rates(receipt),
    )


def completion_cost(
    completion_response: object | None = None,
    model: str | None = None,
    prompt: str = "",
    messages: Sequence[object] = [],
    completion: str | list[str] | None = "",
    total_time: float | None = 0.0,  # used for replicate, sagemaker
    call_type: CallTypesLiteral | None = None,
    ### REGION ###
    custom_llm_provider: str | None = None,
    region_name=None,  # used for bedrock pricing
    ### IMAGE GEN ###
    size: str | None = None,
    quality: str | None = None,
    n: int | None = None,  # number of images
    ### CUSTOM PRICING ###
    custom_cost_per_token: CostPerToken | None = None,
    custom_cost_per_second: float | None = None,
    requested_model_info_override: ModelInfo | None = None,
    optional_params: dict[str, object] | None = None,
    custom_pricing: bool | None = None,
    base_model: str | None = None,
    standard_built_in_tools_params: StandardBuiltInToolsParams | None = None,
    litellm_model_name: str | None = None,
    router_model_id: str | None = None,
    litellm_logging_obj: LitellmLoggingObject | None = None,
    pricing_provider: str | None = None,
    ### SERVICE TIER ###
    service_tier: str | None = None,  # for OpenAI service tier pricing
    ### DATA RESIDENCY ###
    data_residency: str | None = None,  # for OpenAI regional-processing uplift (e.g. "eu", "us")
    ### VERTEX LOCATION ###
    vertex_location: str | None = None,  # for Vertex AI regional-endpoint uplift (e.g. "us-east5", "global")
) -> float:
    """
    Return the USD cost of a LiteLLM call.

    Pass `completion_response` to price a response LiteLLM returned. Without one, pass `model` plus
    `messages` / `prompt` and `completion`, and token counts are computed from the text. Prices come from
    `litellm.model_cost` unless `custom_cost_per_token` or `custom_cost_per_second` is given. `total_time`
    is in milliseconds and only matters for per-second pricing such as Replicate and SageMaker.

    Raises if no candidate model name resolves to pricing. Register the model via `litellm.register_model`
    or add it to model_prices_and_context_window.json.
    """
    from litellm.llms.azure_ai.cost_calculator import is_azure_model_router as azure_ai_is_model_router_name
    from litellm.llms.together_ai.cost_calculator import get_model_params_and_category, has_together_registry_pricing

    try:
        response_api_base: Final = _response_api_base(completion_response)
        call_type = infer_call_type(call_type, completion_response) or "completion"
        if isinstance(completion_response, DecisionsResponse) and completion_response.usage is None:
            raise ValueError("Cannot calculate Decisions cost: provider did not report usage")
        routed_provider: Final = custom_llm_provider
        if pricing_provider is not None:
            custom_llm_provider = pricing_provider  # rebind-ok: model_info.pricing_provider overrides the routing provider for cost-map lookups

        if call_type == CallTypes.aresponses_websocket.value and isinstance(
            completion_response, LiteLLMRealtimeStreamLoggingObject
        ):
            ws_tier_parts: Final = _split_responses_ws_logging_object_by_service_tier(completion_response)
            if ws_tier_parts is not None:
                return sum(
                    completion_cost(
                        completion_response=part,
                        model=model,
                        prompt=prompt,
                        messages=messages,
                        completion=completion,
                        total_time=total_time,
                        call_type=call_type,
                        custom_llm_provider=custom_llm_provider,
                        region_name=region_name,
                        size=size,
                        quality=quality,
                        n=n,
                        custom_cost_per_token=custom_cost_per_token,
                        requested_model_info_override=requested_model_info_override,
                        custom_cost_per_second=custom_cost_per_second,
                        optional_params=optional_params,
                        custom_pricing=custom_pricing,
                        base_model=base_model,
                        pricing_provider=pricing_provider,
                        standard_built_in_tools_params=standard_built_in_tools_params,
                        litellm_model_name=litellm_model_name,
                        router_model_id=router_model_id,
                        litellm_logging_obj=litellm_logging_obj,
                        service_tier=service_tier,
                        data_residency=data_residency,
                        vertex_location=vertex_location,
                    )
                    for part in ws_tier_parts
                )

        # Handle Inputs to completion_cost
        prompt_tokens = 0
        prompt_characters: int | None = None
        completion_tokens = 0
        completion_characters: int | None = None
        cache_creation_input_tokens: int | None = None
        cache_read_input_tokens: int | None = None
        audio_transcription_file_duration: float = 0.0
        provider_usage_object: Final = get_usage_object(completion_response=completion_response)
        cost_per_token_usage_object: Final[Usage | None] = (
            _without_provider_stated_cost(provider_usage_object) if custom_pricing else provider_usage_object
        )
        rerank_billed_units: RerankBilledUnits | None = None
        if _is_unbilled_anthropic_refusal(completion_response, model, routed_provider, provider_usage_object):
            return 0.0

        explicit_tier: Final = _normalize_service_tier(service_tier)
        if explicit_tier is not None:
            service_tier = explicit_tier
        else:
            service_tier = _resolve_billable_service_tier(  # rebind-ok: resolved from request then response
                requested=optional_params.get("service_tier") if optional_params is not None else None,
                served=_served_service_tier(completion_response, cost_per_token_usage_object),
            )

        priced_base_model: Final = base_model_for_pricing(base_model) or (
            _subscription_api_rate_model(model, custom_llm_provider) if custom_pricing is not True else None
        )
        explicit_pricing: Final = custom_pricing is True or priced_base_model is not None
        caller_set_prices: Final = (
            explicit_pricing or custom_cost_per_token is not None or custom_cost_per_second is not None
        )
        custom_priced_request_model: Final = model if custom_pricing is True else None
        configured_cost_per_query: Final = (
            _configured_search_cost_per_query(litellm_logging_obj) if custom_pricing else None
        )
        base_model_provider: Final = (
            _base_model_pricing_provider(
                priced_base_model,
                _get_provider_for_cost_calc(
                    model=model,
                    custom_llm_provider=custom_llm_provider if isinstance(custom_llm_provider, str) else None,
                ),
            )
            if priced_base_model is not None and custom_pricing is not True
            else None
        )
        pricing_provider_override: Final = base_model_provider or (
            _routed_model_pricing_provider(model, _get_response_model(completion_response), custom_llm_provider)
            if base_model is None and custom_pricing is not True
            else None
        )
        invoked_model_id: Final = _invoked_model_id_for_cost(
            _LOGGED_LITELLM_PARAMS.validate_python(optional_params) if optional_params is not None else None,
            litellm_logging_obj,
        )
        selected_model: Final = select_model_name_for_cost_calc(
            model=model,
            completion_response=completion_response,
            custom_llm_provider=pricing_provider_override or custom_llm_provider,
            custom_pricing=custom_pricing,
            base_model=priced_base_model,
            router_model_id=router_model_id,
            region_name=region_name,
            invoked_model_id=invoked_model_id,
        )

        bedrock_model_info: Final = _bedrock_pricing_info(
            model or _get_response_model(completion_response),
            invoked_model_id,
            _get_provider_for_cost_calc(model, custom_llm_provider),
            explicit_pricing,
        )
        requested_model: Final = model
        request_pricing_provider: Final = custom_llm_provider if isinstance(custom_llm_provider, str) else None
        deployment_model_info: Final = (
            foreign_deployment_model_info(
                router_model_id,
                custom_pricing,
                request_pricing_provider or _serving_provider(completion_response, model),
            )
            if requested_model_info_override is None and call_type not in _CALL_TYPES_WITH_DEDICATED_PRICING
            else None
        )
        model_info_override: Final = requested_model_info_override or deployment_model_info
        raw_candidates: Final = (
            (
                selected_model,
                pricing_provider_override or request_pricing_provider,
            ),
            (_get_response_model(completion_response), request_pricing_provider),
            *(((model, request_pricing_provider),) if model is not None else ()),
        )
        potential_model_names: Final = (
            raw_candidates if custom_pricing is True else _priced_candidates_before_unpriced_rules(raw_candidates)
        )

        rust_priced: Final = (
            rust_priced_cost(
                completion_response=completion_response,
                model=model,
                call_type=call_type,
                custom_llm_provider=custom_llm_provider,
                usage=cost_per_token_usage_object,
                region_name=region_name,
                base_model=base_model,
                custom_pricing=custom_pricing,
                router_model_id=router_model_id,
                invoked_model_id=invoked_model_id,
                service_tier=service_tier,
                data_residency=data_residency,
                vertex_location=vertex_location,
                standard_built_in_tools_params=standard_built_in_tools_params,
                litellm_logging_obj=litellm_logging_obj,
                reported_cost_applies=not caller_set_prices,
            )
            if pricing_provider_override is None
            and custom_cost_per_token is None
            and custom_cost_per_second is None
            and model_info_override is None
            else None
        )
        if rust_priced is not None:
            return rust_priced

        priced_response: Final[object] = completion_response
        cost_candidates: Final = (
            *((candidate, request_pricing_provider) for candidate in potential_model_names),
            *(
                (candidate, None)
                for candidate in _ai21_catalog_candidates(
                    potential_model_names, request_pricing_provider, completion_response
                )
            ),
        )
        for idx, ((candidate_model, candidate_pricing_provider), candidate_request_provider) in enumerate(
            cost_candidates
        ):
            model = candidate_model
            try:
                if verbose_logger.isEnabledFor(logging.DEBUG):
                    verbose_logger.debug("selected model name for cost calculation: %s", model)

                if completion_response is not None and (
                    isinstance(completion_response, (BaseModel, dict))
                    or isinstance(completion_response, HttpxBinaryResponseContent)
                    and completion_response.usage is not None
                ):
                    if isinstance(completion_response, dict):
                        usage_obj: dict | Usage | None = completion_response.get("usage", {})
                    else:
                        usage_obj = getattr(completion_response, "usage", {})
                    if isinstance(usage_obj, BaseModel) and not _is_known_usage_objects(usage_obj=usage_obj):
                        _usage_for_dump = cast(BaseModel, usage_obj)
                        setattr(
                            completion_response,
                            "usage",
                            _usage_from_model(_usage_for_dump),
                        )
                    if isinstance(usage_obj, (DecisionsUsage, OpenAIDecisionUsage)):
                        _usage = _decisions_usage(usage_obj).model_dump()
                    elif isinstance(usage_obj, ExtractionUsage):
                        _usage = _extraction_usage(usage_obj).model_dump()
                    elif usage_obj is None:
                        _usage = {}
                    elif isinstance(usage_obj, BaseModel):
                        _usage = cast(BaseModel, usage_obj).model_dump()
                    else:
                        _usage = usage_obj

                    if litellm.AnthropicConfig.is_anthropic_usage_object(_usage):
                        _usage = (
                            litellm.AnthropicConfig()
                            .calculate_usage(usage_object=_usage, reasoning_content=None)
                            .model_dump()
                        )
                    elif ResponseAPILoggingUtils.is_response_api_usage(_usage):
                        _usage = ResponseAPILoggingUtils.transform_response_api_usage_to_chat_usage(_usage).model_dump()
                    elif TranscriptionUsageObjectTransformation.is_transcription_usage_object(_usage):
                        tr_usage = TranscriptionUsageObjectTransformation.transform_transcription_usage_object(
                            cast(
                                TranscriptionUsageDurationObject | TranscriptionUsageTokensObject,
                                _usage,
                            )
                        )
                        if tr_usage is not None:
                            _usage = tr_usage.model_dump()
                    elif InteractionsUsageObjectTransformation.is_interactions_usage_object(_usage):
                        _usage = InteractionsUsageObjectTransformation.transform_interactions_usage_object(
                            _usage
                        ).model_dump()
                    else:
                        _usage = _usage

                    # get input/output tokens from completion_response
                    prompt_tokens = _usage.get("prompt_tokens", 0)
                    completion_tokens = _usage.get("completion_tokens", 0)
                    cache_creation_input_tokens = _usage.get("cache_creation_input_tokens", 0)
                    cache_read_input_tokens = _usage.get("cache_read_input_tokens", 0)
                    if (
                        "prompt_tokens_details" in _usage
                        and _usage["prompt_tokens_details"] != {}
                        and _usage["prompt_tokens_details"]
                    ):
                        prompt_tokens_details = _usage.get("prompt_tokens_details") or {}
                        cache_read_input_tokens = prompt_tokens_details.get("cached_tokens", 0)

                    hidden_params = getattr(completion_response, "_hidden_params", None)
                    if hidden_params is not None:
                        custom_llm_provider = pricing_provider or hidden_params.get(
                            "custom_llm_provider", custom_llm_provider or None
                        )
                        hidden_region_name = require_attributes(
                            _ATTRIBUTE_VALUE.validate_python(hidden_params), _SupportsGetWithDefault, "get"
                        ).get("region_name", _NO_HIDDEN_VALUE)
                        if hidden_region_name is not _NO_HIDDEN_VALUE:
                            region_name = hidden_region_name

                else:
                    if model is None:
                        raise _model_is_none_error(f"{completion_response}", litellm_logging_obj)
                    if len(messages) > 0:
                        prompt_tokens = token_counter(model=model, messages=messages)
                    elif len(prompt) > 0:
                        prompt_tokens = token_counter(model=model, text=prompt)
                    completion_tokens = token_counter(model=model, text=completion)

                # Handle A2A calls before model check - A2A doesn't require a model
                if call_type in _A2A_CALL_TYPES:
                    from litellm.a2a_protocol.cost_calculator import A2ACostCalculator

                    return A2ACostCalculator.calculate_a2a_cost(litellm_logging_obj=litellm_logging_obj)

                if model is None:
                    raise _model_is_none_error(f"{completion_response}", litellm_logging_obj)
                if custom_llm_provider is None:
                    try:
                        model, custom_llm_provider, _, _ = litellm.get_llm_provider(
                            model=model
                        )  # strip the llm provider from the model name -> for image gen cost calculation
                    except Exception as e:
                        verbose_logger.debug(
                            "litellm.cost_calculator.py::completion_cost() - Error inferring custom_llm_provider - %s",
                            e,
                        )
                if CostCalculatorUtils.call_type_has_image_response(call_type) and isinstance(
                    completion_response, ImageResponse
                ):
                    return _image_response_cost(
                        model=model,
                        custom_llm_provider=custom_llm_provider,
                        completion_response=completion_response,
                        quality=quality,
                        n=n,
                        size=size,
                        optional_params=optional_params,
                        call_type=call_type,
                        model_info=_deployment_model_info(litellm_logging_obj, custom_pricing, router_model_id),
                        vertex_location=vertex_location,
                        service_tier=_served_image_service_tier(completion_response, cost_per_token_usage_object),
                        logging_obj=litellm_logging_obj,
                    )
                elif call_type in _VIDEO_CALL_TYPES:
                    ### VIDEO GENERATION COST CALCULATION ###
                    _video_model_info: ModelInfo | None = _deployment_model_info(
                        litellm_logging_obj, custom_pricing, router_model_id
                    )

                    _video_usage_obj: object = attribute_or_none(completion_response, "usage")
                    duration_seconds: float | None = None
                    video_resolution: str | None = None
                    provider_reported_cost: float | None = None
                    if completion_response is not None and _video_usage_obj:
                        duration_seconds = _VIDEO_USAGE_NUMBER.validate_python(
                            _video_usage_value(_video_usage_obj, "duration_seconds")
                        )
                        provider_reported_cost = _VIDEO_USAGE_NUMBER.validate_python(
                            _video_usage_value(_video_usage_obj, "provider_reported_cost_usd")
                        )
                        if (
                            video_resolution_value := _video_usage_value(_video_usage_obj, "video_resolution")
                        ) is not None:
                            video_resolution = str(video_resolution_value).strip().lower()

                        if _video_model_info is None and provider_reported_cost is not None:
                            return float(provider_reported_cost)

                        if duration_seconds is not None:
                            # Calculate cost based on video duration using video-specific cost calculation
                            from litellm.llms.openai.cost_calculation import (
                                video_generation_cost,
                            )

                            return video_generation_cost(
                                model=model,
                                duration_seconds=duration_seconds,
                                custom_llm_provider=custom_llm_provider,
                                model_info=_video_model_info,
                                video_resolution=video_resolution,
                            ) * _video_count(_video_usage_obj) + _video_input_image_cost(
                                requested_model or model,
                                custom_llm_provider,
                                _video_model_info,
                                getattr(completion_response, "usage", None),
                            )
                    # Fallback to default video cost calculation if no duration available
                    return default_video_cost_calculator(
                        model=model,
                        duration_seconds=0.0,  # Default to 0 if no duration available
                        custom_llm_provider=custom_llm_provider,
                        model_info=_video_model_info,
                        video_resolution=video_resolution,
                    ) * _video_count(_video_usage_obj)
                elif call_type in _SPEECH_CALL_TYPES:
                    prompt_characters = _speech_billed_characters(
                        completion_response if isinstance(completion_response, HttpxBinaryResponseContent) else None,
                        prompt,
                        custom_llm_provider,
                    )
                elif call_type in _TRANSCRIPTION_CALL_TYPES:
                    audio_transcription_file_duration = _transcription_duration_for_cost(completion_response)
                elif call_type in _RERANK_CALL_TYPES:
                    if completion_response is not None and isinstance(completion_response, RerankResponse):
                        meta_obj = completion_response.meta
                        if meta_obj is not None:
                            billed_units: RerankBilledUnits = meta_obj.get("billed_units") or {}
                        else:
                            billed_units = {}

                        rerank_billed_units = RerankBilledUnits(
                            search_units=billed_units.get("search_units"),
                            total_tokens=billed_units.get("total_tokens"),
                        )

                        search_units = billed_units.get("search_units") or 1  # cohere charges per request by default.
                        completion_tokens = search_units
                elif call_type in _SEARCH_CALL_TYPES:
                    from litellm.search import search_provider_cost_per_query

                    # Extract number_of_queries from optional_params or default to 1
                    number_of_queries = 1
                    if optional_params is not None:
                        # Check if query is a list (multiple queries)
                        query = optional_params.get("query")
                        if isinstance(query, list):
                            number_of_queries = len(query)
                        elif query is not None:
                            number_of_queries = 1

                    search_model = model or ""
                    if custom_llm_provider and "/" not in search_model:
                        # If model is like "tavily-search", construct "tavily/search" for cost lookup
                        search_model = f"{custom_llm_provider}/search"

                    (
                        prompt_cost,
                        completion_cost_result,
                    ) = (
                        (number_of_queries * configured_cost_per_query, 0.0)
                        if configured_cost_per_query is not None
                        else search_provider_cost_per_query(
                            model=search_model,
                            custom_llm_provider=custom_llm_provider,
                            number_of_queries=number_of_queries,
                            optional_params=optional_params,
                            search_response=completion_response
                            if isinstance(completion_response, SearchResponse)
                            else None,
                        )
                    )

                    # Return the total cost (prompt_cost + completion_cost, but for search it's just prompt_cost)
                    _final_cost = prompt_cost + completion_cost_result

                    return _adjusted_stored_cost(
                        original_cost=_final_cost,
                        prompt_cost=prompt_cost,
                        completion_cost=completion_cost_result,
                        tool_cost=0.0,
                        additional_costs=None,
                        custom_llm_provider=custom_llm_provider,
                        pricing_provider=custom_llm_provider,
                        model=model,
                        discount_model=model,
                        region_name=region_name if isinstance(region_name, str) else None,
                        litellm_logging_obj=litellm_logging_obj,
                        usage=None,
                        service_tier=service_tier,
                        data_residency=data_residency,
                        vertex_location=None,
                        custom_cost_per_token=None,
                        bedrock_model_info=None,
                        api_base=None,
                        api_key=None,
                    )
                elif call_type == _AREALTIME_CALL_TYPE and isinstance(
                    completion_response, LiteLLMRealtimeStreamLoggingObject
                ):
                    if cost_per_token_usage_object is None or custom_llm_provider is None:
                        raise ValueError(
                            f"usage object and custom_llm_provider must be provided for realtime stream cost calculation. Got cost_per_token_usage_object={cost_per_token_usage_object}, custom_llm_provider={custom_llm_provider}"
                        )
                    return handle_realtime_stream_cost_calculation(
                        results=completion_response.results,
                        combined_usage_object=cost_per_token_usage_object,
                        custom_llm_provider=custom_llm_provider,
                        litellm_model_name=model,
                        data_residency=data_residency,
                        litellm_logging_obj=litellm_logging_obj,
                        custom_pricing_model=selected_model if custom_pricing else None,
                        base_pricing_model=(
                            selected_model if priced_base_model is not None and not custom_pricing else None
                        ),
                        deployment_models=(priced_base_model, requested_model),
                        token_model_info=model_info_override,
                    )
                elif call_type == _MCP_CALL_TYPE:
                    from litellm.proxy.mcp_server.cost_calculator import (
                        MCPCostCalculator,
                    )

                    return MCPCostCalculator.calculate_mcp_tool_call_cost(litellm_logging_obj=litellm_logging_obj)
                response_time_ms = _response_time_ms_for_cost(
                    completion_response=completion_response,
                    litellm_logging_obj=litellm_logging_obj,
                    total_time=total_time,
                )
                model_for_discount = custom_priced_request_model or (
                    model.removeprefix("ai21/") if idx >= len(potential_model_names) else model
                )
                if (
                    not caller_set_prices
                    and (reported_cost := billed_usage_cost(priced_response, custom_llm_provider)) is not None
                    and not _has_registered_rerank_price(call_type, model, custom_llm_provider)
                ):
                    return _adjusted_provider_billed_cost(
                        reported_cost=reported_cost,
                        custom_llm_provider=custom_llm_provider,
                        pricing_provider=_pricing_provider_for_cost_candidate(
                            candidate_provider=candidate_pricing_provider,
                            request_provider=candidate_request_provider,
                            current_provider=custom_llm_provider,
                        ),
                        model=model_for_discount,
                        region_name=region_name if isinstance(region_name, str) else None,
                        litellm_logging_obj=litellm_logging_obj,
                        usage=cost_per_token_usage_object,
                        call_type=call_type,
                        service_tier=service_tier,
                        data_residency=data_residency,
                    )
                # Calculate cost based on prompt_tokens, completion_tokens
                if (
                    "togethercomputer" in model or "together_ai" in model or custom_llm_provider == "together_ai"
                ) and not has_together_registry_pricing(model, litellm.model_cost):
                    model = get_model_params_and_category(model, call_type=CallTypes(call_type))

                # replicate llms are calculate based on time for request running
                # see https://replicate.com/pricing
                elif (model in litellm.replicate_models or "replicate" in model) and model not in litellm.model_cost:
                    # for unmapped replicate model, default to replicate's time tracking logic
                    return get_replicate_completion_pricing(completion_response, response_time_ms)

                if model is None:
                    raise _model_is_none_error(f"{completion_response}", litellm_logging_obj)

                if custom_llm_provider is not None and custom_llm_provider == "vertex_ai":
                    # Calculate the prompt characters + response characters
                    if len(messages) > 0:
                        prompt_string = litellm.utils.get_formatted_prompt(
                            data={"messages": messages}, call_type="completion"
                        )

                        prompt_characters = litellm.utils.count_characters(text=prompt_string)
                    if completion_response is not None and isinstance(completion_response, ModelResponse):
                        completion_string = litellm.utils.get_response_string(response_obj=completion_response)
                        completion_characters = litellm.utils.count_characters(text=completion_string)

                # Get the original request model for router detection
                request_model_for_cost = None
                if litellm_logging_obj is not None:
                    request_model_for_cost = litellm_logging_obj.model

                (
                    prompt_tokens_cost_usd_dollar,
                    completion_tokens_cost_usd_dollar,
                ) = cost_per_token(
                    model=model,
                    prompt_tokens=prompt_tokens or 0,
                    completion_tokens=completion_tokens or 0,
                    custom_llm_provider=_pricing_provider_for_cost_candidate(
                        candidate_provider=candidate_pricing_provider,
                        request_provider=candidate_request_provider,
                        current_provider=custom_llm_provider,
                    ),
                    response_time_ms=response_time_ms,
                    region_name=None if explicit_pricing else region_name,
                    custom_cost_per_second=custom_cost_per_second,
                    custom_cost_per_token=custom_cost_per_token,
                    requested_model_info_override=model_info_override,
                    prompt_characters=prompt_characters,
                    completion_characters=completion_characters,
                    cache_creation_input_tokens=cache_creation_input_tokens,
                    cache_read_input_tokens=cache_read_input_tokens,
                    usage_object=cost_per_token_usage_object,
                    call_type=call_type,
                    audio_transcription_file_duration=audio_transcription_file_duration,
                    rerank_billed_units=rerank_billed_units,
                    service_tier=service_tier,
                    data_residency=data_residency,
                    vertex_location=vertex_location,
                    response=completion_response,
                    custom_model_info=_ocr_model_info(litellm_logging_obj, custom_pricing, router_model_id),
                    bedrock_model_info=bedrock_model_info,
                    api_base=_request_api_base(litellm_logging_obj, response_api_base),
                    api_key=_request_api_key(litellm_logging_obj),
                )

                # Get additional costs from provider (e.g., routing fees, infrastructure costs)
                if custom_llm_provider in ("azure_ai", "azure") and not azure_ai_is_model_router_name(model):
                    model_for_additional_costs = request_model_for_cost
                    if completion_response is not None:
                        hidden_params = getattr(completion_response, "_hidden_params", None) or {}
                        hidden_model = hidden_params.get("model") or hidden_params.get("litellm_model_name")
                        if (
                            hidden_model
                            and (
                                "model_router" in (hidden_model or "").lower()
                                or "model-router" in (hidden_model or "").lower()
                            )
                            or model_for_additional_costs is None
                        ):
                            model_for_additional_costs = hidden_model
                    if model_for_additional_costs is None:
                        model_for_additional_costs = model
                    additional_costs = _get_additional_costs(
                        model=model_for_additional_costs,
                        custom_llm_provider=custom_llm_provider,
                        prompt_tokens=prompt_tokens or 0,
                        completion_tokens=completion_tokens or 0,
                    )
                else:
                    additional_costs = None

                _final_cost = prompt_tokens_cost_usd_dollar + completion_tokens_cost_usd_dollar
                cost_for_built_in_tools = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
                    model=model,
                    response_object=completion_response,
                    usage=cost_per_token_usage_object,
                    standard_built_in_tools_params=standard_built_in_tools_params,
                    custom_llm_provider=custom_llm_provider,
                )
                _final_cost += cost_for_built_in_tools
                if additional_costs:
                    _final_cost += sum(additional_costs.values())

                return _adjusted_stored_cost(
                    original_cost=_final_cost,
                    prompt_cost=prompt_tokens_cost_usd_dollar,
                    completion_cost=completion_tokens_cost_usd_dollar,
                    tool_cost=cost_for_built_in_tools,
                    additional_costs=additional_costs,
                    custom_llm_provider=custom_llm_provider,
                    pricing_provider=_pricing_provider_for_cost_candidate(
                        candidate_provider=candidate_pricing_provider,
                        request_provider=candidate_request_provider,
                        current_provider=custom_llm_provider,
                    ),
                    model=model,
                    discount_model=model_for_discount,
                    region_name=region_name if isinstance(region_name, str) else None,
                    litellm_logging_obj=litellm_logging_obj,
                    usage=cost_per_token_usage_object,
                    service_tier=service_tier,
                    data_residency=data_residency,
                    vertex_location=vertex_location,
                    custom_cost_per_token=custom_cost_per_token,
                    bedrock_model_info=deployment_model_info or bedrock_model_info,
                    api_base=_request_api_base(litellm_logging_obj, response_api_base),
                    api_key=_request_api_key(litellm_logging_obj),
                )
            except Exception as e:
                verbose_logger.debug(
                    "litellm.cost_calculator.py::completion_cost() - Error calculating cost for model=%s - %s", model, e
                )
                if idx == len(cost_candidates) - 1 or (
                    idx == len(potential_model_names) - 1 and custom_llm_provider != "ai21_chat"
                ):
                    raise e
        raise Exception(f"Unable to calculate cost for received potential model names - {potential_model_names}")
    except Exception as e:
        raise e


_ADDITIONAL_HEADERS: Final = TypeAdapter(Mapping[str, object])


def get_response_cost_from_hidden_params(
    hidden_params: Mapping[str, object] | BaseModel,
) -> float | None:
    params: Final[Mapping[str, object]] = (
        hidden_params.model_dump() if isinstance(hidden_params, BaseModel) else hidden_params
    )
    additional_headers: Final = params.get("additional_headers")
    if not isinstance(additional_headers, Mapping):
        return None
    headers: Final = _ADDITIONAL_HEADERS.validate_python(additional_headers)
    return _billable_header_cost(headers.get("llm_provider-x-litellm-response-cost"))


def _billable_header_cost(value: object) -> float | None:
    if not isinstance(value, (str, int, float)):
        return None
    try:
        cost: Final = float(value)
    except ValueError:
        return None
    return cost if math.isfinite(cost) and cost >= 0 else None


def response_cost_calculator(
    response_object: ModelResponse
    | EmbeddingResponse
    | ImageResponse
    | TranscriptionResponse
    | TextCompletionResponse
    | HttpxBinaryResponseContent
    | RerankResponse
    | ResponsesAPIResponse
    | LiteLLMRealtimeStreamLoggingObject
    | OpenAIModerationResponse
    | Response
    | SearchResponse
    | DecisionsResponse
    | OpenAIDecisionResponse
    | ExtractionResponse,
    model: str,
    custom_llm_provider: str | None,
    call_type: Literal[
        "embedding",
        "aembedding",
        "completion",
        "acompletion",
        "atext_completion",
        "text_completion",
        "image_generation",
        "aimage_generation",
        "moderation",
        "amoderation",
        "atranscription",
        "transcription",
        "aspeech",
        "speech",
        "rerank",
        "arerank",
        "search",
        "asearch",
        "decisions",
        "adecisions",
        "systemone",
        "asystemone",
        "extraction",
        "aextraction",
    ],
    optional_params: dict[str, object],
    cache_hit: bool | None = None,
    base_model: str | None = None,
    custom_pricing: bool | None = None,
    prompt: str = "",
    standard_built_in_tools_params: StandardBuiltInToolsParams | None = None,
    litellm_model_name: str | None = None,
    router_model_id: str | None = None,
    litellm_logging_obj: LitellmLoggingObject | None = None,
    pricing_provider: str | None = None,
    ### SERVICE TIER ###
    service_tier: str | None = None,  # for OpenAI service tier pricing
    ### DATA RESIDENCY ###
    data_residency: str | None = None,  # for OpenAI regional-processing uplift (e.g. "eu", "us")
    ### VERTEX LOCATION ###
    vertex_location: str | None = None,  # for Vertex AI regional-endpoint uplift (e.g. "us-east5", "global")
    region_name: str | None = None,
    custom_cost_per_token: CostPerToken | None = None,
    custom_cost_per_second: float | None = None,
    requested_model_info_override: ModelInfo | None = None,
) -> float:
    """
    Returns
    - float or None: cost of response
    """
    try:
        response_cost: float = 0.0
        if cache_hit is not None and cache_hit is True:
            response_cost = 0.0
        else:
            if isinstance(response_object, BaseModel):
                if hasattr(response_object, HIDDEN_PARAMS_ATTR):
                    hidden_params: Final = cast(  # cast-ok: cost metadata supports dict and Pydantic storage
                        dict[str, object] | BaseModel,
                        getattr(response_object, HIDDEN_PARAMS_ATTR),
                    )
                    provider_response_cost: Final = get_response_cost_from_hidden_params(hidden_params)
                    if provider_response_cost is not None and not custom_pricing:
                        if _breakdown_total(litellm_logging_obj) != provider_response_cost:
                            header_priced_model: Final = select_model_name_for_cost_calc(
                                model=model,
                                completion_response=response_object,
                                custom_llm_provider=custom_llm_provider,
                                custom_pricing=custom_pricing,
                                base_model=base_model,
                                router_model_id=router_model_id,
                                region_name=region_name,
                            )
                            header_input_cost, header_output_cost = split_reported_cost_by_cost_map_ratio(
                                reported_total=provider_response_cost,
                                model=header_priced_model or model,
                                custom_llm_provider=pricing_provider or custom_llm_provider,
                                usage=get_usage_object(response_object),
                                call_type=call_type,
                                service_tier=service_tier,
                                data_residency=data_residency,
                            )
                            _store_cost_breakdown_in_logging_obj(
                                litellm_logging_obj=litellm_logging_obj,
                                prompt_tokens_cost_usd_dollar=header_input_cost,
                                completion_tokens_cost_usd_dollar=header_output_cost,
                                cost_for_built_in_tools_cost_usd_dollar=0.0,
                                total_cost_usd_dollar=provider_response_cost,
                                original_cost=provider_response_cost,
                            )
                        return provider_response_cost

            response_cost = completion_cost(
                completion_response=response_object,
                model=model,
                call_type=call_type,
                custom_llm_provider=custom_llm_provider,
                optional_params=optional_params,
                custom_pricing=custom_pricing,
                base_model=base_model,
                custom_cost_per_token=custom_cost_per_token,
                requested_model_info_override=requested_model_info_override,
                custom_cost_per_second=custom_cost_per_second,
                prompt=prompt,
                standard_built_in_tools_params=standard_built_in_tools_params,
                litellm_model_name=litellm_model_name,
                router_model_id=router_model_id,
                litellm_logging_obj=litellm_logging_obj,
                pricing_provider=pricing_provider,
                service_tier=service_tier,
                data_residency=data_residency,
                vertex_location=vertex_location,
                region_name=region_name,
            )
        return response_cost
    except Exception as e:
        raise e


def _speech_billed_characters(
    speech_response: HttpxBinaryResponseContent | None, prompt: str, custom_llm_provider: str | None
) -> int:
    reported: Final = speech_response.hidden_params.get("billed_characters") if speech_response is not None else None
    if isinstance(reported, int):
        return reported
    if custom_llm_provider == "openai":
        return len(prompt)
    return litellm.utils.count_characters(text=prompt)


_VIDEO_USAGE_NUMBER: Final[TypeAdapter[float | None]] = TypeAdapter(float | None)


def _video_usage_value(usage: object, field: str) -> object:
    fields: Final = as_str_mapping(usage)
    return fields.get(field) if fields is not None else attribute_or_none(usage, field)


def _video_count(usage: object) -> int:
    count: Final = _video_usage_value(usage, "video_count")
    return count if type(count) is int and count > 1 else 1


def _video_input_image_cost(
    model: str,
    custom_llm_provider: str | None,
    model_info: ModelInfo | None,
    usage: object,
) -> float:
    match usage:
        case {"billable_input_image_count": int(billable_input_images)} if billable_input_images > 0:
            deployment_rate: Final = model_info.get("input_cost_per_image") if model_info is not None else None
            image_rate: Final = (
                deployment_rate
                if deployment_rate is not None
                else litellm.get_model_info(model=model, custom_llm_provider=custom_llm_provider).get(
                    "input_cost_per_image"
                )
            )
            return billable_input_images * image_rate if isinstance(image_rate, (int, float)) else 0.0
        case _:
            return 0.0


_LOGGED_LITELLM_PARAMS: Final = TypeAdapter(Mapping[str, object])


def _configured_search_cost_per_query(litellm_logging_obj: LitellmLoggingObject | None) -> float | None:
    logged_params: Final = getattr(litellm_logging_obj, "litellm_params", None)
    if logged_params is None:
        return None
    cost_per_query: Final = _LOGGED_LITELLM_PARAMS.validate_python(logged_params).get("input_cost_per_query")
    return float(cost_per_query) if isinstance(cost_per_query, (int, float)) else None


def _response_api_base(completion_response: object) -> str | None:
    return _get_hidden_str_for_cost_calc(attribute_or_none(completion_response, "_hidden_params"), "api_base")


def _logged_api_base(litellm_logging_obj: LitellmLoggingObject | None) -> str | None:
    logged_params: Final = getattr(litellm_logging_obj, "litellm_params", None)
    if not isinstance(logged_params, Mapping):
        return None
    api_base: Final = _LOGGED_LITELLM_PARAMS.validate_python(logged_params).get("api_base")
    return api_base if isinstance(api_base, str) and api_base else None


def _request_api_base(litellm_logging_obj: LitellmLoggingObject | None, response_api_base: str | None) -> str | None:
    return _logged_api_base(litellm_logging_obj) or response_api_base


def _request_api_key(litellm_logging_obj: LitellmLoggingObject | None) -> str | None:
    api_key: Final = getattr(litellm_logging_obj, "model_info_api_key", None)
    return api_key if isinstance(api_key, str) and _logged_api_base(litellm_logging_obj) else None


def _deployment_model_info(
    litellm_logging_obj: LitellmLoggingObject | None,
    custom_pricing: bool | None,
    router_model_id: str | None,
) -> ModelInfo | None:
    if not custom_pricing:
        return None
    registered_deployment_info: Final = _raw_cost_map_entry(router_model_id) if router_model_id is not None else None
    if registered_deployment_info is not None:
        return cast(ModelInfo, registered_deployment_info)  # cast-ok: router registers deployment prices under its id
    if litellm_logging_obj is None:
        return None
    litellm_params: Final = litellm_logging_obj.litellm_params
    if not litellm_params:
        return None
    return next(
        (
            model_info
            for metadata_key in ("metadata", "litellm_metadata")
            if (metadata := litellm_params.get(metadata_key)) and (model_info := metadata.get("model_info")) is not None
        ),
        None,
    )


def _ocr_model_info(
    litellm_logging_obj: LitellmLoggingObject | None,
    custom_pricing: bool | None,
    router_model_id: str | None,
) -> OCRPricing | None:
    deployment_info: Final = _deployment_model_info(litellm_logging_obj, custom_pricing, router_model_id)
    litellm_params: Final = (
        litellm_logging_obj.litellm_params if custom_pricing and litellm_logging_obj is not None else None
    )
    if litellm_params is None:
        return deployment_info
    return _layered_ocr_pricing(litellm_params, deployment_info)


def _first_ocr_price(field: OCRPricingField, *sources: Mapping[str, object] | None) -> float | None:
    return next(
        (price for source in sources if source is not None and isinstance(price := source.get(field), int | float)),
        None,
    )


def _layered_ocr_pricing(*sources: Mapping[str, object] | None) -> OCRPricing:
    return OCRPricing(
        ocr_cost_per_page=_first_ocr_price("ocr_cost_per_page", *sources),
        ocr_cost_per_credit=_first_ocr_price("ocr_cost_per_credit", *sources),
        annotation_cost_per_page=_first_ocr_price("annotation_cost_per_page", *sources),
    )


def _cost_map_model_info(
    model: str, custom_llm_provider: str | None, api_base: str | None = None, api_key: str | None = None
) -> ModelInfo | None:
    try:
        return get_model_info_for_call(
            model=model, custom_llm_provider=custom_llm_provider, api_base=api_base, api_key=api_key
        )
    except Exception:
        return None


_CostCandidate: TypeAlias = tuple[str | None, str | None]


def _is_unpriced_generalized_candidate(candidate: _CostCandidate) -> bool:
    model, pricing_provider = candidate
    if model is None:
        return False
    rule_info: Final = unmapped_model_generalization(model, pricing_provider)
    return rule_info is not None and not cost_map_entry_prices_anything(rule_info)


def _ai21_catalog_candidates(
    candidates: tuple[_CostCandidate, ...], request_provider: str | None, completion_response: object | None
) -> tuple[_CostCandidate, ...]:
    """AI21 calls route as ``ai21_chat`` while every AI21 catalog row is priced under ``ai21``. These candidates are
    tried only after every ``ai21_chat`` candidate missed, so registered ``ai21_chat`` and provider-less prices win and
    discounts, margins and the cost breakdown keep the ``ai21_chat`` request provider."""
    hidden_params: Final[object] = getattr(completion_response, "_hidden_params", None)
    hidden_provider: Final = _get_hidden_str_for_cost_calc(hidden_params, "custom_llm_provider")
    possible_providers: Final = (
        (request_provider, hidden_provider)
        if request_provider is not None or hidden_provider is not None
        else tuple(_get_provider_for_cost_calc(model) for model, _ in candidates)
    )
    if "ai21_chat" not in possible_providers:
        return ()
    ai21_models: Final = (model.removeprefix("ai21_chat/") for model, _ in candidates if model is not None)
    return tuple((model, "ai21") for model in ai21_models if _resolves_to_numeric_rates(model, "ai21"))


def _resolves_to_numeric_rates(model: str, custom_llm_provider: str) -> bool:
    key: Final = cached_cost_map_key(model, custom_llm_provider)
    if key is None:
        return False
    entry: Final = declared_cost_map_pricing(key, model, custom_llm_provider)
    scalar_rates: Final = tuple(
        value for field, value in entry.items() if field != "tiered_pricing" and _is_rate_field(field)
    )
    return cost_map_entry_prices_anything(entry) and all(
        value is None or (isinstance(value, (int, float)) and not isinstance(value, bool)) for value in scalar_rates
    )


def _priced_candidates_before_unpriced_rules(candidates: tuple[_CostCandidate, ...]) -> tuple[_CostCandidate, ...]:
    unpriced: Final = tuple(_is_unpriced_generalized_candidate(candidate) for candidate in candidates)
    return (
        *(candidate for candidate, is_unpriced in zip(candidates, unpriced, strict=True) if not is_unpriced),
        *(candidate for candidate, is_unpriced in zip(candidates, unpriced, strict=True) if is_unpriced),
    )


def _raw_cost_map_entry(key: str) -> Mapping[str, object] | None:
    raw_entry: Final = litellm.model_cost.get(key)
    return raw_entry if isinstance(raw_entry, Mapping) else None


def _serving_provider(completion_response: object, model: str | None) -> str | None:
    return _get_hidden_str_for_cost_calc(
        getattr(completion_response, "_hidden_params", None), "custom_llm_provider"
    ) or _get_provider_for_cost_calc(model or _get_response_model(completion_response))


def foreign_deployment_model_info(
    router_model_id: str | None, custom_pricing: bool | None, request_provider: str | None
) -> ModelInfo | None:
    if custom_pricing is not True or router_model_id is None:
        return None
    entry: Final = _raw_cost_map_entry(router_model_id)
    if entry is None or not cost_map_entry_prices_anything(entry):
        return None
    declared_provider: Final = cost_map_entry_foreign_provider(entry, request_provider)
    if declared_provider is None:
        return None
    info: Final = lookup_catalog_model_info(router_model_id, declared_provider)
    if isinstance(info, ModelInfoLookupMiss):
        return None
    return ModelInfo(**info, supported_openai_params=None)


def pricing_entry_for_cost_calc(
    model: str | None,
    completion_response: object | None,
    custom_llm_provider: str | None,
    custom_pricing: bool | None,
    base_model: str | None,
    router_model_id: str | None,
    region_name: str | None,
    litellm_logging_obj: LitellmLoggingObject | None,
) -> tuple[str, Mapping[str, object]] | None:
    deployment_entry: Final = _deployment_model_info(litellm_logging_obj, custom_pricing, router_model_id)
    deployment_key: Final = router_model_id or model
    if deployment_entry is not None and deployment_key is not None:
        return deployment_key, deployment_entry
    selected_model: Final = select_model_name_for_cost_calc(
        model=model,
        completion_response=completion_response,
        base_model=base_model,
        custom_pricing=custom_pricing,
        custom_llm_provider=custom_llm_provider,
        router_model_id=router_model_id,
        region_name=region_name,
        invoked_model_id=_invoked_model_id_for_cost(None, litellm_logging_obj),
    )
    bedrock_model_info: Final = _bedrock_pricing_info(
        model or _get_response_model(completion_response),
        _invoked_model_id_for_cost(None, litellm_logging_obj),
        _get_provider_for_cost_calc(model, custom_llm_provider),
        custom_pricing is True or base_model_for_pricing(base_model) is not None,
    )
    if bedrock_model_info is not None:
        key: Final = bedrock_model_info["key"]
        declared_pricing: Final = declared_cost_map_pricing(key, model or key, custom_llm_provider)
        registration: Final = _bedrock_cost_registration(model)
        declared_keys: Final = frozenset(declared_pricing) | (
            frozenset(registration[1]) if registration is not None else frozenset[str]()
        )
        selected_entry: Final[Mapping[str, object]] = bedrock_model_info
        return key, MappingProxyType({name: value for name, value in selected_entry.items() if name in declared_keys})
    candidates: Final = (selected_model, _get_response_model(completion_response), model)
    api_base: Final = _request_api_base(litellm_logging_obj, _response_api_base(completion_response))
    api_key: Final = _request_api_key(litellm_logging_obj)
    lookups: Final = (_cost_map_model_info(name, custom_llm_provider, api_base, api_key) for name in candidates if name)
    resolved: Final = next(
        (info for info in lookups if info),
        None,
    )
    if resolved is None:
        return None
    return resolved["key"], declared_cost_map_pricing(resolved["key"], model or resolved["key"], custom_llm_provider)


def ocr_cost(
    model: str,
    custom_llm_provider: str | None,
    response: object | None = None,
    model_info: OCRPricing | None = None,
) -> tuple[float, float]:
    """
    Args:
        model: str - model name
        custom_llm_provider: Optional[str] - custom LLM provider
        response: Optional[Any] - response object
        model_info: Optional[OCRPricing] - deployment-specific OCR pricing; each rate it sets
            overrides the model cost map's, the rest fall back to the map

    Returns:
        Tuple[float, float]: cost of OCR processing

        (Parent function requires a tuple, so we return a tuple. Cost is only in the first element.)
    """
    from litellm.llms.base_llm.ocr.transformation import OCRResponse

    #########################################################
    # validate it's an OCR response
    #########################################################
    if response is None or not isinstance(response, OCRResponse):
        raise ValueError(f"response must be of type OCRResponse got type={type(response)}")

    if response.usage_info is None:
        raise ValueError("OCR response usage_info is None")

    credits: Final = getattr(response.usage_info, "credits", None)
    pricing: Final = _layered_ocr_pricing(model_info, _cost_map_model_info(model, custom_llm_provider))

    cost_per_credit: Final = pricing.get("ocr_cost_per_credit")
    if credits is not None and cost_per_credit is not None:
        return cost_per_credit * credits, 0.0

    ocr_cost_per_page: Final = pricing.get("ocr_cost_per_page")
    annotation_cost_per_page: Final = pricing.get("annotation_cost_per_page")
    annotation_rate: Final = annotation_cost_per_page if annotation_cost_per_page is not None else ocr_cost_per_page

    pages_processed: Final = response.usage_info.pages_processed
    annotation_pages: Final = response.usage_info.pages_processed_annotation or 0
    has_billable_annotation_pages: Final = annotation_rate is not None and annotation_pages > 0

    if pages_processed is None and not has_billable_annotation_pages:
        if cost_per_credit is not None or ocr_cost_per_page is None:
            # Surface missing usage data instead of silently under-reporting
            # cost. The previous behavior raised ValueError; we now return 0.0
            # for credit-priced or unpriced models, so log a warning to keep
            # the regression visible to operators.
            verbose_logger.warning(
                "OCR cost: model=%s custom_llm_provider=%s response.usage_info."
                "pages_processed is None and credits=%s; returning 0.0 cost.",
                model,
                custom_llm_provider,
                credits,
            )
            return 0.0, 0.0
        raise ValueError("OCR response pages_processed is None")

    if ocr_cost_per_page is None and not has_billable_annotation_pages:
        # No per-page pricing configured. Either the model is on credit-based
        # pricing (and credits weren't returned, so the credit branch above did
        # not match) or the model has no OCR pricing entry at all. Surface a
        # warning so that missing pricing entries are visible rather than
        # silently producing zero cost for billable usage.
        verbose_logger.warning(
            "OCR cost: model=%s custom_llm_provider=%s reported "
            "pages_processed=%s but no ocr_cost_per_page is configured; "
            "returning 0.0 cost.",
            model,
            custom_llm_provider,
            pages_processed,
        )
        return 0.0, 0.0

    ocr_pages_cost: Final = (ocr_cost_per_page or 0.0) * (pages_processed or 0)
    annotation_pages_cost: Final = (annotation_rate or 0.0) * annotation_pages
    return ocr_pages_cost + annotation_pages_cost, 0.0


_OCR_BATCH_PAGE_RATE_KEYS: Final = ("ocr_cost_per_page_batches", "ocr_cost_per_page")
_OCR_BATCH_ANNOTATION_RATE_KEYS: Final = ("annotation_cost_per_page_batches", "annotation_cost_per_page")


def ocr_batch_cost(
    model: str,
    custom_llm_provider: str | None,
    usage_info: "OCRUsageInfo",
    model_info: ModelInfo | None = None,
) -> tuple[float, float]:
    """Per-page cost of one OCR result inside a batch output file.

    Batch OCR is billed per page at the ``*_batches`` rate, falling back to the
    synchronous per-page rate when a model has no batch price recorded, the same
    fallback ``batch_cost_calculator`` applies to per-token batch pricing. Each
    per-page family (OCR pages, annotation pages) belongs to the deployment's
    ``model_info`` when it prices that family at either rate and to the published
    cost map otherwise, so a deployment overriding one family keeps the model's
    published rate for the other, and the cost map is only consulted for a family
    the deployment leaves out. Returns ``(prompt_cost, completion_cost)`` with the
    whole cost in the first slot, like ``ocr_cost``.
    """
    pages_processed: Final = usage_info.pages_processed or 0
    annotation_pages: Final = usage_info.pages_processed_annotation or 0
    deployment_page_rate: Final = _first_price(model_info, *_OCR_BATCH_PAGE_RATE_KEYS)
    deployment_annotation_rate: Final = _first_price(model_info, *_OCR_BATCH_ANNOTATION_RATE_KEYS)
    needs_published_pricing: Final = (pages_processed > 0 and deployment_page_rate is None) or (
        annotation_pages > 0 and deployment_annotation_rate is None
    )
    published: Final = (
        _lookup_model_info_or_none(model=model, custom_llm_provider=custom_llm_provider)
        if needs_published_pricing
        else None
    )
    if needs_published_pricing and published is None:
        verbose_logger.warning(
            "OCR batch cost: model=%s custom_llm_provider=%s has no pricing entry; "
            "billing only the per-page families the deployment prices.",
            _single_log_line(model),
            _single_log_line(custom_llm_provider),
        )

    page_rate: Final = (
        deployment_page_rate
        if deployment_page_rate is not None
        else _first_price(published, *_OCR_BATCH_PAGE_RATE_KEYS)
    )
    annotation_rate: Final = (
        deployment_annotation_rate
        if deployment_annotation_rate is not None
        else _first_price(published, *_OCR_BATCH_ANNOTATION_RATE_KEYS)
    )
    if page_rate is None and pages_processed > 0:
        verbose_logger.warning(
            "OCR batch cost: model=%s custom_llm_provider=%s reported pages_processed=%s but no "
            "ocr_cost_per_page is configured; returning 0.0 cost for those pages.",
            _single_log_line(model),
            _single_log_line(custom_llm_provider),
            pages_processed,
        )
    effective_annotation_rate: Final = annotation_rate if annotation_rate is not None else page_rate
    return (page_rate or 0.0) * pages_processed + (effective_annotation_rate or 0.0) * annotation_pages, 0.0


def _single_log_line(value: str | None) -> str:
    return str(value).replace("\n", "").replace("\r", "")


def _lookup_model_info_or_none(model: str, custom_llm_provider: str | None) -> ModelInfo | None:
    try:
        return litellm.get_model_info(model=model, custom_llm_provider=custom_llm_provider)
    except Exception:  # noqa: BLE001  # get_model_info raises bare Exception for unmapped models; caller logs and bills 0.0
        return None


def _first_price(model_info: ModelInfo | None, *keys: str) -> float | None:
    if model_info is None:
        return None
    return next((price for price in (model_info.get(k) for k in keys) if isinstance(price, (int, float))), None)


def vector_store_search_cost(
    model: str | None,
    custom_llm_provider: str,
    response: VectorStoreSearchResponse,
) -> tuple[float, float]:
    """
    Returns
    - float or None: cost of vector store search
    """
    api_type: str | None = None
    if custom_llm_provider is None:
        custom_llm_provider = "openai"

    if model is not None and "/" in model:
        api_type, custom_llm_provider, _, _ = litellm.get_llm_provider(
            model=model,
        )

    config: Final = ProviderConfigManager.get_provider_vector_stores_config(
        provider=LlmProviders(custom_llm_provider),
        api_type=api_type,
    )

    if config is None:
        verbose_logger.debug("Vector store search is not supported for %s", custom_llm_provider)
        return 0.0, 0.0

    return config.calculate_vector_store_cost(
        response=response,
    )


def _has_registered_rerank_price(call_type: str | None, model: str | None, custom_llm_provider: str | None) -> bool:
    if call_type not in _RERANK_CALL_TYPES or model is None or custom_llm_provider is None:
        return False
    return any(
        cost_map_entry_prices_anything(entry)
        for _, entry in provider_matched_runtime_model_cost_registrations(model, custom_llm_provider)
    )


def rerank_cost(
    model: str,
    custom_llm_provider: str | None,
    billed_units: RerankBilledUnits | None = None,
    model_info: ModelInfo | None = None,
) -> tuple[float, float]:
    """
    Returns
    - float or None: cost of response OR none if error.
    """
    _, custom_llm_provider, _, _ = litellm.get_llm_provider(model=model, custom_llm_provider=custom_llm_provider)

    config: Final = ProviderConfigManager.get_provider_rerank_config(
        model=model,
        api_base=None,
        present_version_params=[],
        provider=LlmProviders(custom_llm_provider),
    )
    return config.calculate_rerank_cost(
        model=model,
        custom_llm_provider=custom_llm_provider,
        billed_units=billed_units,
        model_info=model_info or _rerank_model_info(model, custom_llm_provider),
    )


def _rerank_model_info(model: str, custom_llm_provider: str) -> ModelInfo | None:
    try:
        return ModelInfo(
            **cached_get_model_info_helper(
                model=model, custom_llm_provider=custom_llm_provider, preserve_unset_costs=True
            ),
            supported_openai_params=None,
        )
    except Exception:  # noqa: BLE001  # the lookup raises plain Exception for an unmapped model
        return None


def transcription_cost(model: str, custom_llm_provider: str | None, duration: float) -> tuple[float, float]:
    from litellm.llms.openai.cost_calculation import cost_per_second as openai_cost_per_second

    return openai_cost_per_second(model=model, custom_llm_provider=custom_llm_provider, duration=duration)


def default_image_cost_calculator(
    model: str,
    custom_llm_provider: str | None = None,
    quality: str | None = None,
    n: int | None = 1,  # Default to 1 image
    size: str | None = "1024-x-1024",  # OpenAI default
    optional_params: Mapping[str, object] | None = None,
    model_info: ModelInfo | None = None,
) -> float:
    """
    Default image cost calculator for image generation

    Args:
        model (str): Model name
        image_response (ImageResponse): Response from image generation
        quality (Optional[str]): Image quality setting
        n (Optional[int]): Number of images generated
        size (Optional[str]): Image size (e.g. "1024x1024" or "1024-x-1024")
        model_info (Optional[ModelInfo]): The deployment's own prices, consulted before the cost map

    Returns:
        float: Cost in USD for the image generation

    Raises:
        Exception: If model pricing not found in cost map
    """
    # Standardize size format to use "-x-"
    size_str: str = size or "1024-x-1024"
    size_str = size_str.replace("x", "-x-") if "x" in size_str and "-x-" not in size_str else size_str

    # Parse dimensions
    height, width = map(int, size_str.split("-x-"))

    # Build model names for cost lookup
    base_model_name = f"{size_str}/{model}"
    model_name_without_custom_llm_provider: str | None = None
    if custom_llm_provider and model.startswith(f"{custom_llm_provider}/"):
        model_name_without_custom_llm_provider = model.replace(f"{custom_llm_provider}/", "")
        base_model_name = f"{custom_llm_provider}/{size_str}/{model_name_without_custom_llm_provider}"
    model_name_with_quality: Final = f"{quality}/{base_model_name}" if quality else base_model_name
    provider_first_model_name_with_quality: Final = (
        f"{custom_llm_provider}/{quality}/{size_str}/{model_name_without_custom_llm_provider or model}"
        if quality and custom_llm_provider
        else None
    )

    # gpt-image-1 models use low, medium, high quality. If user did not specify quality, use medium fot gpt-image-1 model family
    model_name_with_v2_quality: Final = f"{ImageGenerationRequestQuality.HIGH.value}/{base_model_name}"

    verbose_logger.debug("Looking up cost for models: %s, %s", model_name_with_quality, base_model_name)

    model_without_provider: Final = f"{size_str}/{model.split('/')[-1]}"
    model_with_quality_without_provider = f"{quality}/{model_without_provider}" if quality else model_without_provider

    models_to_check: Final = (
        model_name_with_quality,
        provider_first_model_name_with_quality,
        base_model_name,
        model_name_with_v2_quality,
        model_with_quality_without_provider,
        model_without_provider,
        model,
        model_name_without_custom_llm_provider,
    )
    matched_model: Final = next(
        (_model for _model in models_to_check if _model is not None and _model in litellm.model_cost), None
    )
    if matched_model is None and model_info is None:
        raise Exception(f"Model not found in cost map. Tried checking {models_to_check}")

    shared_cost_info: Final = litellm.model_cost[matched_model] if matched_model is not None else None
    price_tables: Final = tuple(table for table in (model_info, shared_cost_info) if table is not None)
    image_count: Final = n if n is not None else 1
    unit_counts: Final = (
        ("input_cost_per_image", image_count),
        ("output_cost_per_image", image_count),
        ("input_cost_per_pixel", height * width * image_count),
    )
    cost: Final = next(
        (
            price * units
            for price_table in price_tables
            for cost_key, units in unit_counts
            if (price := price_table.get(cost_key)) is not None
        ),
        None,
    )
    if cost is None:
        raise Exception(f"No pricing information found for model {model}. Tried checking {models_to_check}")
    return cost


_VIDEO_COST_INFO: Final = TypeAdapter(Mapping[str, object])


def default_video_cost_calculator(
    model: str,
    duration_seconds: float,
    custom_llm_provider: str | None = None,
    model_info: ModelInfo | None = None,
    video_resolution: str | None = None,
) -> float:
    """
    Default video cost calculator for video generation

    Args:
        model (str): Model name
        duration_seconds (float): Duration of the generated video in seconds
        custom_llm_provider (Optional[str]): Custom LLM provider
        model_info (Optional[ModelInfo]): Deployment-level model info containing
            custom video pricing. When provided, used before falling back to
            the global litellm.model_cost lookup.
        video_resolution (Optional[str]): From usage (e.g. ``720p``, ``1080p``) for tiered per-second pricing.

    Returns:
        float: Cost in USD for the video generation

    Raises:
        Exception: If model pricing not found in cost map
    """
    from litellm.llms.openai.cost_calculation import video_clip_cost, video_output_cost_per_second

    # Use custom model_info pricing if provided (deployment-specific pricing)
    cost_info: dict | None = None
    if model_info is not None:
        cost_info = dict(model_info)
    else:
        # Build model names for cost lookup
        base_model_name = model
        model_name_without_custom_llm_provider: str | None = None
        if custom_llm_provider and model.startswith(f"{custom_llm_provider}/"):
            model_name_without_custom_llm_provider = model.replace(f"{custom_llm_provider}/", "")
            base_model_name = f"{custom_llm_provider}/{model_name_without_custom_llm_provider}"

        verbose_logger.debug("Looking up cost for video model: %s", base_model_name)

        model_without_provider: Final = model.split("/")[-1]

        # Try model with provider first, fall back to base model name
        models_to_check: Final[list[str | None]] = [
            base_model_name,
            model,
            model_without_provider,
            model_name_without_custom_llm_provider,
        ]
        for _model in models_to_check:
            if _model is not None and _model in litellm.model_cost:
                cost_info = litellm.model_cost[_model]
                break

        # If still not found, try with custom_llm_provider prefix
        if cost_info is None and custom_llm_provider:
            prefixed_model: Final = f"{custom_llm_provider}/{model}"
            if prefixed_model in litellm.model_cost:
                cost_info = litellm.model_cost[prefixed_model]

    if cost_info is None:
        raise Exception(f"Model not found in cost map for model={model}")

    clip_cost: Final = video_clip_cost(_VIDEO_COST_INFO.validate_python(cost_info), duration_seconds, video_resolution)
    if clip_cost is not None:
        return clip_cost

    video_cost: Final = cost_info.get("output_cost_per_video")
    if video_cost is not None:
        return video_cost

    # Check for video-specific cost per second first
    video_cost_per_second: Final = cost_info.get("output_cost_per_video_per_second")
    if video_cost_per_second is not None:
        return video_cost_per_second * duration_seconds

    output_cost_per_second: Final = video_output_cost_per_second(cost_info, video_resolution)
    if output_cost_per_second is not None:
        return output_cost_per_second * duration_seconds

    # If no cost information found, return 0
    verbose_logger.info(
        "No cost information found for video model %s. Please add pricing to model_prices_and_context_window.json",
        model,
    )
    return 0.0


def _optional_batch_rate(
    model_info: ModelInfo,
    key: Literal[
        "input_cost_per_audio_token_batches",
        "cache_read_input_audio_token_cost_batches",
        "input_cost_per_image_token_batches",
        "input_cost_per_video_token_batches",
    ],
    prompt_tokens: int,
    *,
    threshold_is_inclusive: bool = False,
) -> float | None:
    context_key: Final = get_modality_token_cost_key(
        model_info, key, prompt_tokens, threshold_is_inclusive=threshold_is_inclusive
    )
    context_rate: Final = get_cost_per_unit(model_info, context_key, None)
    return model_info.get(key) if context_rate is None else context_rate


def _batch_rate(
    model_info: ModelInfo,
    key: Literal[
        "input_cost_per_audio_token_batches",
        "cache_read_input_audio_token_cost_batches",
        "input_cost_per_image_token_batches",
        "input_cost_per_video_token_batches",
    ],
    fallback: float,
    *,
    prompt_tokens: int = 0,
) -> float:
    rate: Final = _optional_batch_rate(model_info, key, prompt_tokens)
    return fallback if rate is None else rate


def _batch_or_half(batch_rate: float | None, standard_rate: float | None, default: float = 0.0) -> float:
    if batch_rate is not None:
        return batch_rate
    if standard_rate is not None:
        return standard_rate / 2
    return default


def _completion_image_tokens(usage: Usage) -> int:
    details: Final = usage.completion_tokens_details
    image_tokens: Final = (details.image_tokens or 0) if details is not None else 0
    return min(image_tokens, usage.completion_tokens)


def batch_cost_calculator(
    usage: Usage,
    model: str,
    custom_llm_provider: str | None = None,
    model_info: ModelInfo | None = None,
    data_residency: str | None = None,
    *,
    vertex_location: str | None = None,
) -> tuple[float, float]:
    """
    Calculate the cost of a batch job.

    Args:
        model_info: Optional deployment-level model info containing custom
            batch pricing (e.g. input_cost_per_token_batches). When provided,
            skips the global litellm.get_model_info() lookup so that
            deployment-specific pricing is used.
    """

    _, custom_llm_provider, _, _ = litellm.get_llm_provider(model=model, custom_llm_provider=custom_llm_provider)

    verbose_logger.debug(
        "Calculating batch cost per token. model=%s, custom_llm_provider=%s",
        model,
        custom_llm_provider,
    )

    if model_info is None:
        try:
            model_info = litellm.get_model_info(model=model, custom_llm_provider=custom_llm_provider)
        except Exception:
            model_info = None
    elif not any(
        model_info.get(k) is not None
        for k in (
            "input_cost_per_token_batches",
            "input_cost_per_token",
            "output_cost_per_token_batches",
            "output_cost_per_token",
        )
    ):
        deployment_info: Final = model_info
        try:
            global_info: Final = litellm.get_model_info(model=model, custom_llm_provider=custom_llm_provider)
            if global_info:
                model_info = {
                    **global_info,
                    **{key: value for key, value in deployment_info.items() if value is not None},
                }
        except Exception:
            pass

    if not model_info:
        return 0.0, 0.0

    batch_rates: Final = get_batch_cost_rates(model_info, usage, custom_llm_provider)
    input_cost_per_token: Final = model_info.get("input_cost_per_token")
    output_cost_per_token: Final = model_info.get("output_cost_per_token")
    total_prompt_cost = 0.0
    total_completion_cost = 0.0
    if batch_rates.input is not None:
        total_prompt_cost = _batch_prompt_cost(
            usage,
            model_info,
            batch_rates.input,
            batch_rates.cache_read,
            batch_rates.cache_read_image,
            batch_rates.cache_creation,
            batch_rates.cache_creation_rates_by_ttl,
            threshold_is_inclusive=uses_inclusive_token_thresholds(custom_llm_provider),
        )
    elif input_cost_per_token is not None:
        total_prompt_cost = _half_price_prompt_cost(
            usage, model_info, input_cost_per_token, batch_rates.cache_read_image
        )
    text_rate: Final = _batch_or_half(batch_rates.output, output_cost_per_token)
    image_rate: Final = _batch_or_half(
        model_info.get("output_cost_per_image_token_batches"),
        model_info.get("output_cost_per_image_token"),
        default=text_rate,
    )
    image_tokens: Final = _completion_image_tokens(usage)
    text_tokens: Final = usage.completion_tokens - image_tokens
    total_completion_cost = text_tokens * text_rate + image_tokens * image_rate

    uplift: Final = get_regional_uplift_multiplier(model_info, data_residency) * get_fedramp_uplift_multiplier(
        model_info, data_residency
    )
    if uplift != 1.0:
        total_prompt_cost *= uplift
        total_completion_cost *= uplift

    vertex_uplift: Final = get_vertex_regional_endpoint_uplift(model_info, vertex_location)
    return total_prompt_cost * vertex_uplift, total_completion_cost * vertex_uplift


def _standard_rate(
    model_info: ModelInfo, key: str, prompt_tokens: int, *, threshold_is_inclusive: bool = False
) -> float | None:
    cost_key: Final = get_modality_token_cost_key(
        model_info, key, prompt_tokens, threshold_is_inclusive=threshold_is_inclusive
    )
    return get_cost_per_unit(model_info, cost_key, None)


def _cached_modality_rate(
    model_info: ModelInfo,
    standard_key: Literal["cache_read_input_audio_token_cost", "cache_read_input_image_token_cost"],
    batch_modality_rate: float | None,
    batch_cache_read_rate: float | None,
    cache_read_rate: float | None,
    prompt_tokens: int,
) -> float | None:
    if batch_modality_rate is not None:
        return batch_modality_rate
    if batch_cache_read_rate is not None:
        return batch_cache_read_rate
    standard_modality_rate: Final = _standard_rate(model_info, standard_key, prompt_tokens)
    return cache_read_rate if standard_modality_rate is None else standard_modality_rate


def _half_price_prompt_cost(
    usage: Usage, model_info: ModelInfo, input_cost_per_token: float, batch_cache_read_image_rate: float | None
) -> float:
    details: Final = parse_prompt_tokens_details(usage)
    cache_creation_tokens: Final = details["cache_creation_tokens"]
    base_input_tokens: Final = get_billable_input_tokens(usage) - cache_creation_tokens
    cache_read_cost_key: Final = get_service_tier_cost_key("cache_read_input_token_cost", None)
    half_cache_read_rate: Final = (get_cost_per_unit(model_info, cache_read_cost_key, 0.0) or 0.0) / 2
    cached_audio_rate: Final = _batch_or_half(
        _optional_batch_rate(model_info, "cache_read_input_audio_token_cost_batches", usage.prompt_tokens),
        _standard_rate(model_info, "cache_read_input_audio_token_cost", usage.prompt_tokens),
        default=half_cache_read_rate,
    )
    cached_image_rate: Final = _batch_or_half(
        batch_cache_read_image_rate,
        _standard_rate(model_info, "cache_read_input_image_token_cost", usage.prompt_tokens),
        default=half_cache_read_rate,
    )
    cached_audio_tokens: Final = details["cache_hit_audio_tokens"]
    cached_image_tokens: Final = details["cached_image_tokens"]
    cached_text_tokens: Final = max(details["cache_hit_tokens"] - cached_audio_tokens - cached_image_tokens, 0)
    configured_cache_creation_cost: Final = model_info.get("cache_creation_input_token_cost")
    cache_creation_cost: Final = (
        input_cost_per_token if configured_cache_creation_cost is None else configured_cache_creation_cost
    )
    return (
        base_input_tokens * input_cost_per_token / 2
        + cached_text_tokens * half_cache_read_rate
        + cached_audio_tokens * cached_audio_rate
        + cached_image_tokens * cached_image_rate
        + cache_creation_tokens * cache_creation_cost / 2
    )


def _batch_prompt_cost(
    usage: Usage,
    model_info: ModelInfo,
    input_rate: float,
    batch_cache_read_rate: float | None,
    batch_cache_read_image_rate: float | None,
    cache_creation_rate: float | None,
    cache_creation_rates_by_ttl: Mapping[str, float],
    *,
    threshold_is_inclusive: bool = False,
) -> float:
    details: Final = parse_prompt_tokens_details(usage)
    cache_read_rate: Final = (
        _standard_rate(model_info, "cache_read_input_token_cost", usage.prompt_tokens)
        if batch_cache_read_rate is None
        else batch_cache_read_rate
    )
    cached_audio_rate: Final = _cached_modality_rate(
        model_info,
        "cache_read_input_audio_token_cost",
        _optional_batch_rate(model_info, "cache_read_input_audio_token_cost_batches", usage.prompt_tokens),
        batch_cache_read_rate,
        cache_read_rate,
        usage.prompt_tokens,
    )
    cached_image_rate: Final = _cached_modality_rate(
        model_info,
        "cache_read_input_image_token_cost",
        batch_cache_read_image_rate,
        batch_cache_read_rate,
        cache_read_rate,
        usage.prompt_tokens,
    )
    cached_audio_tokens: Final = details["cache_hit_audio_tokens"] if cached_audio_rate is not None else 0
    cached_image_tokens: Final = details["cached_image_tokens"] if cached_image_rate is not None else 0
    cached_text_tokens: Final = (
        max(details["cache_hit_tokens"] - details["cache_hit_audio_tokens"] - details["cached_image_tokens"], 0)
        if cache_read_rate is not None
        else 0
    )
    cached_tokens: Final = cached_text_tokens + cached_audio_tokens + cached_image_tokens
    bills_cache_writes: Final = cache_creation_rate is not None or bool(cache_creation_rates_by_ttl)
    written_tokens: Final = details["cache_creation_tokens"] if bills_cache_writes else 0
    audio_tokens, image_tokens, video_tokens = (
        details["audio_tokens"],
        details["image_tokens"],
        details["video_tokens"],
    )
    text_tokens: Final = max(
        (usage.prompt_tokens or 0) - audio_tokens - image_tokens - video_tokens - cached_tokens - written_tokens, 0
    )
    audio_batch_rate: Final = _optional_batch_rate(
        model_info, "input_cost_per_audio_token_batches", usage.prompt_tokens
    )
    return (
        text_tokens * input_rate
        + audio_tokens
        * _batch_or_half(
            _optional_batch_rate(
                model_info,
                "input_cost_per_audio_token_batches",
                usage.prompt_tokens,
                threshold_is_inclusive=threshold_is_inclusive,
            )
            if audio_batch_rate is None and threshold_is_inclusive
            else audio_batch_rate,
            _standard_rate(
                model_info,
                "input_cost_per_audio_token",
                usage.prompt_tokens,
                threshold_is_inclusive=threshold_is_inclusive,
            ),
            default=input_rate,
        )
        + image_tokens * _batch_rate(model_info, "input_cost_per_image_token_batches", input_rate)
        + video_tokens * _batch_rate(model_info, "input_cost_per_video_token_batches", input_rate)
        + cached_text_tokens * (cache_read_rate or 0.0)
        + cached_audio_tokens * (cached_audio_rate or 0.0)
        + cached_image_tokens * (cached_image_rate or 0.0)
        + (
            calculate_cache_writing_cost(
                written_tokens,
                details["cache_creation_token_details"],
                input_rate if cache_creation_rate is None else cache_creation_rate,
                cache_creation_rates_by_ttl,
            )
            if bills_cache_writes
            else 0.0
        )
    )


_ATTRIBUTE_VALUE: Final = TypeAdapter(object)


def _attribute_value(obj: object, name: str) -> object:
    return _ATTRIBUTE_VALUE.validate_python(getattr(obj, name))


def _summable_prompt_token_fields(prompt_tokens_details: BaseModel) -> list[str]:
    field_names: Final = list(type(prompt_tokens_details).model_fields)
    if getattr(prompt_tokens_details, "cache_write_tokens", None) is None:
        return field_names
    return [attr for attr in field_names if attr != "cache_creation_tokens"]


def _combine_cached_tokens_details(
    current: CachedTokensDetails | None, new: CachedTokensDetails
) -> CachedTokensDetails:
    def _sum_optional(current_value: int | None, new_value: int | None) -> int | None:
        if current_value is None and new_value is None:
            return None
        return (current_value or 0) + (new_value or 0)

    return CachedTokensDetails(
        text_tokens=_sum_optional(current.text_tokens if current is not None else None, new.text_tokens),
        audio_tokens=_sum_optional(current.audio_tokens if current is not None else None, new.audio_tokens),
        image_tokens=_sum_optional(current.image_tokens if current is not None else None, new.image_tokens),
    )


def _combine_prompt_tokens_details(
    current: PromptTokensDetailsWrapper | None, new: PromptTokensDetailsWrapper
) -> PromptTokensDetailsWrapper:
    base: Final = current if current is not None else PromptTokensDetailsWrapper()
    base_values: Final = MappingProxyType(
        {attr: getattr(base, attr) for attr in type(base).model_fields if hasattr(base, attr)}
    )
    summed: Final = MappingProxyType(
        {
            attr: (getattr(base, attr, 0) or 0) + (getattr(new, attr) or 0)
            for attr in _summable_prompt_token_fields(new)
            if hasattr(new, attr) and isinstance(getattr(new, attr) or 0, (int, float))
        }
    )
    new_cached_tokens_details: Final = getattr(new, "cached_tokens_details", None)
    cached_tokens_details: Final = (
        _combine_cached_tokens_details(getattr(base, "cached_tokens_details", None), new_cached_tokens_details)
        if isinstance(new_cached_tokens_details, CachedTokensDetails)
        else getattr(base, "cached_tokens_details", None)
    )
    return PromptTokensDetailsWrapper(
        **MappingProxyType({**base_values, **summed, "cached_tokens_details": cached_tokens_details})
    )


class BaseTokenUsageProcessor:
    @staticmethod
    def combine_usage_objects(usage_objects: list[Usage]) -> Usage:
        """
        Combine multiple Usage objects into a single Usage object, checking model keys for nested values.
        """
        from litellm.types.utils import (
            CompletionTokensDetailsWrapper,
            Usage,
        )

        combined: Final = Usage()

        # Sum basic token counts
        for usage in usage_objects:
            # Handle direct attributes by checking what exists in the model
            for attr in dir(usage):
                if not attr.startswith("_") and not callable(_attribute_value(usage, attr)):
                    current_val = getattr(combined, attr, 0)
                    new_val = getattr(usage, attr, 0)
                    if (
                        new_val is not None
                        and isinstance(new_val, (int, float))
                        and isinstance(current_val, (int, float))
                    ):
                        setattr(combined, attr, current_val + new_val)
            if hasattr(usage, "prompt_tokens_details") and usage.prompt_tokens_details:
                combined.prompt_tokens_details = _combine_prompt_tokens_details(
                    getattr(combined, "prompt_tokens_details", None), usage.prompt_tokens_details
                )

            # Handle nested completion_tokens_details
            if hasattr(usage, "completion_tokens_details") and usage.completion_tokens_details:
                if not hasattr(combined, "completion_tokens_details") or not combined.completion_tokens_details:
                    combined.completion_tokens_details = CompletionTokensDetailsWrapper()

                # Check what keys exist in the model's completion_tokens_details
                # Access model_fields on the class, not the instance, to avoid Pydantic 2.11+ deprecation warnings
                for attr in type(usage.completion_tokens_details).model_fields:
                    if not attr.startswith("_") and not callable(
                        _attribute_value(usage.completion_tokens_details, attr)
                    ):
                        current_val = getattr(combined.completion_tokens_details, attr, 0) or 0
                        new_val = getattr(usage.completion_tokens_details, attr, 0) or 0
                        if isinstance(new_val, (int, float)):
                            setattr(
                                combined.completion_tokens_details,
                                attr,
                                current_val + new_val,
                            )

        return combined


class RealtimeAPITokenUsageProcessor(BaseTokenUsageProcessor):
    @staticmethod
    def collect_usage_from_realtime_stream_results(
        results: OpenAIRealtimeStreamList,
    ) -> list[Usage]:
        """
        Collect usage from realtime stream results
        """
        response_done_events: Final[list[OpenAIRealtimeStreamResponseBaseObject]] = cast(
            list[OpenAIRealtimeStreamResponseBaseObject],
            [result for result in results if result["type"] == "response.done"],
        )
        usage_objects: Final[list[Usage]] = []
        for result in response_done_events:
            usage_object = ResponseAPILoggingUtils.transform_response_api_usage_to_chat_usage(
                result["response"].get("usage", {})
            )
            usage_objects.append(usage_object)
        return usage_objects

    @staticmethod
    def collect_and_combine_usage_from_realtime_stream_results(
        results: OpenAIRealtimeStreamList,
    ) -> Usage:
        """
        Collect and combine usage from realtime stream results
        """
        collected_usage_objects = RealtimeAPITokenUsageProcessor.collect_usage_from_realtime_stream_results(results)
        combined_usage_object: Final = RealtimeAPITokenUsageProcessor.combine_usage_objects(collected_usage_objects)
        return combined_usage_object

    @staticmethod
    def create_logging_realtime_object(
        usage: Usage, results: OpenAIRealtimeStreamList
    ) -> LiteLLMRealtimeStreamLoggingObject:
        translated_input_seconds, _ = _translation_session_seconds(results)
        return LiteLLMRealtimeStreamLoggingObject(
            usage=usage.model_copy(update={"seconds": translated_input_seconds})
            if translated_input_seconds > 0
            else usage,
            results=results,
        )


_RESPONSES_WS_BILLABLE_EVENT_TYPES: Final = frozenset({"response.completed", "response.incomplete", "response.failed"})


class _ResponsesWsEventResponse(LiteLLMBaseModel):
    id: str | None = None
    usage: Mapping[str, object] | None = None
    service_tier: str | None = None


class _ResponsesWsEvent(LiteLLMBaseModel):
    type: str = ""
    response: _ResponsesWsEventResponse | None = None


def _billable_responses_ws_events(
    results: Sequence[Mapping[str, object]],
) -> tuple[tuple[Mapping[str, object], _ResponsesWsEventResponse], ...]:
    return tuple(
        (result, event.response)
        for result in results
        if (event := _ResponsesWsEvent.model_validate(result)).type in _RESPONSES_WS_BILLABLE_EVENT_TYPES
        and event.response is not None
        and event.response.usage is not None
    )


class ResponsesWebSocketTokenUsageProcessor(BaseTokenUsageProcessor):
    @staticmethod
    def collect_usage_from_responses_ws_results(
        results: Sequence[Mapping[str, object]],
    ) -> tuple[Usage, ...]:
        return tuple(
            ResponseAPILoggingUtils.transform_response_api_usage_to_chat_usage(response.usage)
            for _, response in _billable_responses_ws_events(results)
            if response.usage is not None
        )

    @staticmethod
    def partition_results_by_service_tier(
        results: Sequence[Mapping[str, object]],
    ) -> Mapping[str | None, tuple[Mapping[str, object], ...]]:
        billable: Final = _billable_responses_ws_events(results)
        tiers: Final = dict.fromkeys(response.service_tier for _, response in billable)
        return MappingProxyType(
            {tier: tuple(result for result, response in billable if response.service_tier == tier) for tier in tiers}
        )

    @staticmethod
    def collect_and_combine_usage_from_responses_ws_results(
        results: Sequence[Mapping[str, object]],
    ) -> Usage:
        collected_usage_objects: Final = ResponsesWebSocketTokenUsageProcessor.collect_usage_from_responses_ws_results(
            results
        )
        return ResponsesWebSocketTokenUsageProcessor.combine_usage_objects(list(collected_usage_objects))

    @staticmethod
    def response_id_from_responses_ws_results(results: Sequence[Mapping[str, object]]) -> str | None:
        response_ids: Final = tuple(
            response.id for _, response in _billable_responses_ws_events(results) if response.id
        )
        return response_ids[-1] if response_ids else None

    @staticmethod
    def create_logging_object(
        results: Sequence[Mapping[str, object]], litellm_model_name: str | None = None
    ) -> LiteLLMRealtimeStreamLoggingObject:
        tier_partition: Final = ResponsesWebSocketTokenUsageProcessor.partition_results_by_service_tier(results)
        logging_object: Final = LiteLLMRealtimeStreamLoggingObject(
            id=ResponsesWebSocketTokenUsageProcessor.response_id_from_responses_ws_results(results),
            usage=ResponsesWebSocketTokenUsageProcessor.collect_and_combine_usage_from_responses_ws_results(results),
            results=cast(OpenAIRealtimeStreamList, list(results)),  # cast-ok: raw WS frames, unvalidated field
            service_tier=next(iter(tier_partition)) if len(tier_partition) == 1 else None,
        )
        if litellm_model_name is not None:
            logging_object.hidden_params = {"litellm_model_name": litellm_model_name}
        return logging_object


_TRANSCRIPTION_COMPLETED_EVENT_TYPE: Final = "conversation.item.input_audio_transcription.completed"
_TRANSLATION_CLOSED_EVENT_TYPE: Final = "session.closed"


class _LiveResponsePayload(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str | None = None
    model: str | None = None
    usage: Mapping[str, object] | None = None


class _LiveResponseEvent(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: str = ""
    response: _LiveResponsePayload | None = None


class _LiveResponseEnvelope(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: str = ""
    event: _LiveResponseEvent | None = None


def _live_response_payload(result: Mapping[str, object]) -> _LiveResponsePayload | None:
    try:
        envelope: Final = _LiveResponseEnvelope.model_validate(result)
    except ValidationError:
        return None
    if (
        envelope.type != "response.event"
        or envelope.event is None
        or envelope.event.type not in OPENAI_LIVE_TERMINAL_RESPONSE_EVENT_TYPES
        or envelope.event.response is None
        or envelope.event.response.usage is None
    ):
        return None
    return envelope.event.response


def _unique_live_response_payloads(results: Sequence[Mapping[str, object]]) -> tuple[_LiveResponsePayload, ...]:
    response_payloads: Final = tuple(
        response for result in results if (response := _live_response_payload(result)) is not None
    )
    first_payload_by_id: Final = {
        response.id: response for response in reversed(response_payloads) if response.id is not None
    }
    return tuple(reversed(first_payload_by_id.values()))


def _live_session_model(result: Mapping[str, object]) -> str | None:
    session: Final = as_str_mapping(result.get("session"))
    if session is None:
        return None
    model: Final = session.get("model")
    return model if isinstance(model, str) else None


def _live_usage_seconds(result: Mapping[str, object]) -> float | None:
    usage: Final = as_str_mapping(result.get("usage"))
    if usage is None:
        return None
    seconds: Final = usage.get("seconds")
    if isinstance(seconds, (int, float)) and not isinstance(seconds, bool) and math.isfinite(seconds):
        return float(seconds)
    return None


def _last_live_usage_seconds(results: Sequence[Mapping[str, object]], event_type: str) -> float | None:
    return next(
        (
            seconds
            for result in reversed(results)
            if result.get("type") == event_type and (seconds := _live_usage_seconds(result)) is not None
        ),
        None,
    )


def _live_session_wall_clock_seconds(litellm_logging_obj: LitellmLoggingObject | None) -> float:
    if litellm_logging_obj is None:
        return 0.0
    model_call_details: Final = litellm_logging_obj.model_call_details
    start_time: Final = model_call_details.get("start_time")
    end_time: Final = model_call_details.get("end_time")
    if isinstance(start_time, datetime) and isinstance(end_time, datetime):
        return max((end_time - start_time).total_seconds(), 0.0)
    return 0.0


def _live_model_rate(
    model_name: str,
    custom_llm_provider: str,
    rate_field: Literal["input_cost_per_second", "input_cost_per_text_message"],
) -> float | None:
    model_info: Final = _lookup_model_info_or_none(model_name, custom_llm_provider)
    if model_info is None:
        return None
    rate: Final = model_info.get(rate_field)
    if isinstance(rate, (int, float)) and not isinstance(rate, bool) and math.isfinite(rate):
        return float(rate)
    return None


def _first_live_model_rate(
    potential_model_names: Sequence[str | None],
    custom_llm_provider: str,
    rate_field: Literal["input_cost_per_second", "input_cost_per_text_message"],
) -> float:
    return next(
        (
            rate
            for model_name in potential_model_names
            if model_name is not None
            and (rate := _live_model_rate(model_name, custom_llm_provider, rate_field)) is not None
        ),
        0.0,
    )


_ADDON_PRICING_MODELS: Final = TypeAdapter(tuple[str, ...])


def _transcription_addon_pricing_models(litellm_logging_obj: LitellmLoggingObject | None) -> tuple[str, ...]:
    if litellm_logging_obj is None:
        return ()
    try:
        return _ADDON_PRICING_MODELS.validate_python(
            litellm_logging_obj.model_call_details.get(REALTIME_TRANSCRIPTION_ADDON_MODELS_KEY, ())
        )
    except ValidationError:
        return ()


def _xai_metered_usage(litellm_logging_obj: LitellmLoggingObject | None) -> RealtimeMeteredUsage | None:
    if litellm_logging_obj is None:
        return None
    usage: Final = litellm_logging_obj.model_call_details.get(REALTIME_METERED_USAGE_KEY)
    return usage if isinstance(usage, RealtimeMeteredUsage) else None


def _live_response_token_costs(
    response: _LiveResponsePayload,
    custom_llm_provider: str,
    data_residency: str | None,
) -> tuple[float, float]:
    if response.id is None or response.model is None or response.usage is None:
        return 0.0, 0.0
    try:
        usage: Final = get_usage_object(response.model_dump())
    except (ValidationError, TypeError, ValueError, KeyError, AttributeError):
        return 0.0, 0.0
    if usage is None:
        return 0.0, 0.0
    costs: Final = _candidate_realtime_token_costs(
        model_name=response.model,
        combined_usage_object=usage,
        custom_llm_provider=custom_llm_provider,
        data_residency=data_residency,
    )
    return (0.0, 0.0) if costs is None else costs


def live_delegated_model_costs(
    results: Sequence[Mapping[str, object]], custom_llm_provider: str, data_residency: str | None = None
) -> tuple[tuple[str, float], ...]:
    """Each model a GPT-Live session delegated a response to, with what that response cost."""
    return tuple(
        (response.model, cost)
        for response in _unique_live_response_payloads(results)
        if response.model is not None
        and (cost := sum(_live_response_token_costs(response, custom_llm_provider, data_residency))) > 0
    )


def _candidate_realtime_token_costs(
    model_name: str,
    combined_usage_object: Usage,
    custom_llm_provider: str,
    data_residency: str | None,
) -> tuple[float, float] | None:
    try:
        return generic_cost_per_token(
            model=model_name,
            usage=combined_usage_object,
            custom_llm_provider=custom_llm_provider,
            data_residency=data_residency,
        )
    except Exception:
        return None


def _cost_map_entry_declares_pricing(model_name: str, custom_llm_provider: str) -> bool:
    """Whether the entry behind ``model_name`` sets any rate of its own, even a zero one.

    The name is resolved the way ``get_model_info`` resolves it before the raw entry is read,
    because a deployment-scoped name arrives here already carrying its provider prefix. Two raw
    lookups cannot strip that prefix, so a zero-rated override read as declaring nothing, and a
    session that should bill nothing fell through to the public rates instead.
    """
    resolved: Final = _cost_map_model_info(model_name, custom_llm_provider)
    entries: Final = (
        litellm.model_cost.get(resolved.get("key")) if resolved is not None else None,
        litellm.model_cost.get(model_name),
        litellm.model_cost.get(f"{custom_llm_provider}/{model_name}"),
    )
    return any(entry is not None and cost_map_entry_prices_anything(entry) for entry in entries)


def _first_priced_realtime_token_costs(
    potential_model_names: Sequence[str | None],
    combined_usage_object: Usage,
    custom_llm_provider: str,
    data_residency: str | None,
) -> tuple[float, float]:
    candidate_costs: Final = (
        (model_name, costs)
        for model_name in potential_model_names
        if model_name is not None
        and (
            costs := _candidate_realtime_token_costs(
                model_name=model_name,
                combined_usage_object=combined_usage_object,
                custom_llm_provider=custom_llm_provider,
                data_residency=data_residency,
            )
        )
        is not None
    )
    return next(
        (
            costs
            for model_name, costs in candidate_costs
            if sum(costs) > 0 or _cost_map_entry_declares_pricing(model_name, custom_llm_provider)
        ),
        (0.0, 0.0),
    )


def handle_realtime_stream_cost_calculation(
    results: OpenAIRealtimeStreamList,
    combined_usage_object: Usage,
    custom_llm_provider: str,
    litellm_model_name: str,
    data_residency: str | None = None,
    litellm_logging_obj: LitellmLoggingObject | None = None,
    custom_pricing_model: str | None = None,
    base_pricing_model: str | None = None,
    deployment_models: Sequence[str | None] = (),
    token_model_info: ModelInfo | None = None,
) -> float:
    """
    Handles the cost calculation for realtime stream responses.

    Pick the 'response.done' events. Calculate total cost across all 'response.done' events.

    Args:
        results: A list of OpenAIRealtimeStreamBaseObject objects
        custom_pricing_model: deployment-scoped pricing key from the deployment's
            custom rates, tried ahead of the session-reported model
        base_pricing_model: the deployment's resolved base_model, tried ahead of the
            session-reported model but after custom rates
        token_model_info: the deployment's own prices, used for the token costs in place of a
            lookup when the deployment names a provider other than the call's
    """
    received_model: Final = next(
        (
            model_name
            for result in results
            if result["type"] in ("session.created", "session.started")
            and (model_name := _live_session_model(result)) is not None
        ),
        None,
    )
    potential_model_names: Final = (
        custom_pricing_model,
        base_pricing_model,
        received_model,
        litellm_model_name,
    )
    input_cost_per_token, output_cost_per_token = (
        generic_cost_per_token(
            model=litellm_model_name,
            usage=combined_usage_object,
            custom_llm_provider=custom_llm_provider,
            data_residency=data_residency,
            model_info=token_model_info,
        )
        if token_model_info is not None
        else _first_priced_realtime_token_costs(
            potential_model_names=potential_model_names,
            combined_usage_object=combined_usage_object,
            custom_llm_provider=custom_llm_provider,
            data_residency=data_residency,
        )
    )
    transcription_cost: Final = (
        handle_realtime_transcription_cost_calculation(
            results=results,
            custom_llm_provider=custom_llm_provider,
            litellm_model_name=litellm_model_name,
            custom_pricing_model=custom_pricing_model,
            addon_pricing_models=_transcription_addon_pricing_models(litellm_logging_obj),
            deployment_model_info=token_model_info,
        )
        if any(r.get("type") == _TRANSCRIPTION_COMPLETED_EVENT_TYPE for r in results)
        else 0.0
    )
    translation_cost: Final = handle_realtime_translation_cost_calculation(
        results=results,
        custom_llm_provider=custom_llm_provider,
        litellm_model_name=litellm_model_name,
        deployment_pricing_models=(custom_pricing_model, base_pricing_model, *deployment_models),
        session_model=received_model,
    )
    live_lifecycle_event_types: Final = frozenset({"session.started", "session.usage.updated", "session.closed"})
    live_session_started: Final = any(result["type"] == "session.started" for result in results)
    live_session_closed: Final = any(result["type"] == "session.closed" for result in results)
    live_event_seen: Final = any(result["type"] in live_lifecycle_event_types for result in results)
    closed_seconds: Final = _last_live_usage_seconds(results, "session.closed")
    reported_seconds: Final = _last_live_usage_seconds(results, "session.usage.updated")
    latest_reported_seconds: Final = 0.0 if reported_seconds is None else reported_seconds
    voice_seconds: Final = (
        closed_seconds
        if closed_seconds is not None
        else max(
            latest_reported_seconds,
            _live_session_wall_clock_seconds(litellm_logging_obj),
        )
        if live_session_started and not live_session_closed
        else latest_reported_seconds
    )
    live_model_names: Final = (
        (custom_pricing_model, base_pricing_model, received_model, litellm_model_name) if live_event_seen else ()
    )
    live_voice_cost: Final = voice_seconds * _first_live_model_rate(
        live_model_names,
        custom_llm_provider,
        "input_cost_per_second",
    )
    xai_metered: Final = (
        _xai_metered_usage(litellm_logging_obj) if custom_llm_provider == LlmProviders.XAI.value else None
    )
    xai_audio_seconds: Final = (
        xai_metered.audio_seconds_sent + xai_metered.audio_seconds_received
        if xai_metered is not None and xai_metered.push_to_talk
        else _live_session_wall_clock_seconds(litellm_logging_obj)
        if custom_llm_provider == LlmProviders.XAI.value
        else 0.0
    )
    audio_duration_cost: Final = xai_audio_seconds * _first_live_model_rate(
        potential_model_names,
        custom_llm_provider,
        "input_cost_per_second",
    )
    text_message_cost: Final = (xai_metered.text_messages if xai_metered is not None else 0) * _first_live_model_rate(
        potential_model_names, custom_llm_provider, "input_cost_per_text_message"
    )
    live_response_costs: Final = tuple(
        _live_response_token_costs(
            response=response,
            custom_llm_provider=custom_llm_provider,
            data_residency=data_residency,
        )
        for response in _unique_live_response_payloads(results)
    )
    live_response_input_cost: Final = sum(costs[0] for costs in live_response_costs)
    live_response_output_cost: Final = sum(costs[1] for costs in live_response_costs)
    input_cost: Final = input_cost_per_token + live_response_input_cost
    output_cost: Final = output_cost_per_token + live_response_output_cost
    total_cost: Final = (
        input_cost
        + output_cost
        + transcription_cost
        + translation_cost
        + live_voice_cost
        + audio_duration_cost
        + text_message_cost
    )
    additional_costs: Final = tuple(
        (cost_name, cost)
        for cost_name, cost in (
            ("transcription_cost", transcription_cost),
            ("translation_cost", translation_cost),
            ("live_voice_cost", live_voice_cost),
            ("audio_duration_cost", audio_duration_cost),
            ("text_message_cost", text_message_cost),
        )
        if cost > 0
    )

    _store_cost_breakdown_in_logging_obj(
        litellm_logging_obj=litellm_logging_obj,
        prompt_tokens_cost_usd_dollar=input_cost,
        completion_tokens_cost_usd_dollar=output_cost,
        cost_for_built_in_tools_cost_usd_dollar=0.0,
        total_cost_usd_dollar=total_cost,
        additional_costs=dict(additional_costs) if additional_costs else None,
        data_residency=data_residency,
    )

    return total_cost


def _translation_session_seconds(results: OpenAIRealtimeStreamList) -> tuple[float, float]:
    usage_events: Final = tuple(
        usage
        for result in results
        if (event := as_str_mapping(result)) is not None
        and event.get("type") == _TRANSLATION_CLOSED_EVENT_TYPE
        and (usage := as_str_mapping(event.get("usage"))) is not None
    )
    input_seconds: Final = sum(
        seconds
        for usage in usage_events
        if (seconds := normalized_audio_duration_seconds(usage.get("input_seconds"))) is not None
    )
    output_seconds: Final = sum(
        output_duration
        for usage in usage_events
        if (output_duration := normalized_audio_duration_seconds(usage.get("output_seconds"))) is not None
    )
    return float(input_seconds), float(output_seconds)


def _translation_per_second_rates(
    models: Sequence[str | None], custom_llm_provider: str
) -> tuple[float | None, float | None]:
    model_infos: Final = tuple(
        _lookup_model_info_or_none(model, custom_llm_provider) for model in models if model is not None
    )
    return (
        _first_declared_transcription_rate(("input_cost_per_second",), model_infos),
        _first_declared_transcription_rate(("output_cost_per_second",), model_infos),
    )


def handle_realtime_translation_cost_calculation(
    results: OpenAIRealtimeStreamList,
    custom_llm_provider: str,
    litellm_model_name: str,
    deployment_pricing_models: Sequence[str | None] = (),
    session_model: str | None = None,
) -> float:
    input_seconds, output_seconds = _translation_session_seconds(results)
    if input_seconds <= 0 and output_seconds <= 0:
        return 0.0
    input_rate, output_rate = _translation_per_second_rates(
        (*deployment_pricing_models, litellm_model_name, session_model), custom_llm_provider
    )
    return input_seconds * (input_rate or 0.0) + output_seconds * (output_rate or 0.0)


def handle_realtime_transcription_cost_calculation(
    results: OpenAIRealtimeStreamList,
    custom_llm_provider: str,
    litellm_model_name: str,
    custom_pricing_model: str | None = None,
    addon_pricing_models: Sequence[str] = (),
    deployment_model_info: ModelInfo | None = None,
) -> float:
    """
    Cost for realtime transcription sessions (e.g. gpt-realtime-whisper).

    Transcription sessions emit no `response.done` events; instead each
    `conversation.item.input_audio_transcription.completed` event carries a
    `usage` object billed by the ASR model. The usage is one of:
      - {"type": "duration", "seconds": <float>}  → priced via input_cost_per_second
      - {"type": "tokens", "input_tokens": ...}    → priced via input/audio token cost
    """
    configured_models: Final = tuple(accumulate(map(_session_transcription_model, results), _newer_model))
    clips: Final = tuple(
        (as_str_mapping(result.get("usage")) or {}, configured)
        for result, configured in zip(results, configured_models, strict=True)
        if result.get("type") == _TRANSCRIPTION_COMPLETED_EVENT_TYPE
    )
    if not clips:
        return 0.0

    fallback_model: Final = _get_transcription_model_name_from_results(results) or litellm_model_name
    clip_models: Final = tuple((usage, configured or fallback_model) for usage, configured in clips)
    model_infos: Final = MappingProxyType(
        {model: _cost_map_model_info(model, custom_llm_provider) for model in frozenset(m for _, m in clip_models)}
    )
    override_info: Final = (
        deployment_model_info
        if deployment_model_info is not None
        else _cost_map_model_info(custom_pricing_model, custom_llm_provider)
        if custom_pricing_model is not None
        else None
    )
    base_cost: Final = sum(
        (_transcription_usage_cost(dict(usage), model_infos[model], override_info) for usage, model in clip_models),
        0.0,
    )
    addon_cost: Final = sum(
        (_clips_cost(clips, _cost_map_model_info(addon, custom_llm_provider)) for addon in addon_pricing_models),
        0.0,
    )
    return base_cost + addon_cost


def _clips_cost(clips: Sequence[tuple[Mapping[str, object], str | None]], model_info: ModelInfo | None) -> float:
    return sum((_transcription_usage_cost(dict(usage), model_info) for usage, _ in clips), 0.0)


_TRANSCRIPTION_SESSION_EVENT_TYPES: Final = frozenset(
    {"transcription_session.created", "transcription_session.updated", "session.created", "session.updated"}
)


def _str_field(mapping: Mapping[str, object] | None, key: str) -> str | None:
    value: Final = None if mapping is None else mapping.get(key)
    return value if isinstance(value, str) and value else None


def _configured_transcription_model(session: Mapping[str, object]) -> str | None:
    audio_input: Final = as_str_mapping((as_str_mapping(session.get("audio")) or {}).get("input"))
    nested: Final = _str_field(as_str_mapping((audio_input or {}).get("transcription")), "model")
    return nested or _str_field(as_str_mapping(session.get("input_audio_transcription")), "model")


def _session_of(result: Mapping[str, object]) -> Mapping[str, object] | None:
    return as_str_mapping(result.get("session")) if result.get("type") in _TRANSCRIPTION_SESSION_EVENT_TYPES else None


def _session_transcription_model(result: Mapping[str, object]) -> str | None:
    session: Final = _session_of(result)
    return None if session is None else _configured_transcription_model(session)


def _newer_model(current: str | None, newer: str | None) -> str | None:
    return newer or current


def _get_transcription_model_name_from_results(
    results: OpenAIRealtimeStreamList,
) -> str | None:
    return next(
        (model for result in results if (model := _str_field(_session_of(result), "model"))),
        None,
    )


def _model_info_rate(info: ModelInfoBase, key: _TranscriptionRateKey) -> float | None:
    match key:
        case "input_cost_per_second":
            return info.get("input_cost_per_second")
        case "output_cost_per_second":
            return info.get("output_cost_per_second")
        case "input_cost_per_audio_token":
            return info.get("input_cost_per_audio_token")
        case "output_cost_per_audio_token":
            return info.get("output_cost_per_audio_token")
        case "input_cost_per_token":
            return info.get("input_cost_per_token")
        case "output_cost_per_token":
            return info.get("output_cost_per_token")
        case _:
            assert_never(key)


def _declared_transcription_rate(info: ModelInfoBase | None, keys: tuple[_TranscriptionRateKey, ...]) -> float | None:
    """First of ``keys`` this entry prices, read off the raw ``litellm.model_cost`` entry
    because ``get_model_info`` synthesizes zero token rates for entries that omit them."""
    if info is None:
        return None
    declared: Final = litellm.model_cost.get(info.get("key"))
    if declared is None:
        return None
    return next(
        (
            float(value)
            for key in keys
            if declared.get(key) is not None and (value := _model_info_rate(info, key)) is not None
        ),
        None,
    )


def _first_declared_transcription_rate(
    keys: tuple[_TranscriptionRateKey, ...], infos: Sequence[ModelInfoBase | None]
) -> float | None:
    rates: Final = (_declared_transcription_rate(info, keys) for info in infos)
    return next((rate for rate in rates if rate is not None), None)


def _transcription_rate(keys: tuple[_TranscriptionRateKey, ...], *infos: ModelInfoBase | None) -> float:
    return _first_declared_transcription_rate(keys, infos) or 0.0


def _transcription_usage_cost(
    usage: Mapping[str, object],
    model_info: ModelInfo | None,
    override_info: ModelInfo | None = None,
) -> float:
    if model_info is None and override_info is None:
        return 0.0

    usage_type: Final = usage.get("type")
    if usage_type == "duration":
        seconds: Final = normalized_audio_duration_seconds(usage.get("seconds")) or 0.0
        return float(seconds) * _transcription_rate(("input_cost_per_second",), override_info, model_info)
    if usage_type == "tokens":
        input_token_details: Final = as_str_mapping(usage.get("input_token_details")) or {}
        audio_tokens: Final = normalized_audio_duration_seconds(input_token_details.get("audio_tokens")) or 0.0
        text_tokens: Final = normalized_audio_duration_seconds(input_token_details.get("text_tokens")) or 0.0
        output_tokens: Final = normalized_audio_duration_seconds(usage.get("output_tokens")) or 0.0
        audio_cost: Final = float(audio_tokens) * _transcription_rate(
            ("input_cost_per_audio_token", "input_cost_per_token"), override_info, model_info
        )
        text_cost: Final = float(text_tokens) * _transcription_rate(
            ("input_cost_per_token",), override_info, model_info
        )
        output_cost: Final = float(output_tokens) * _transcription_rate(
            ("output_cost_per_token",), override_info, model_info
        )
        return audio_cost + text_cost + output_cost
    return 0.0
