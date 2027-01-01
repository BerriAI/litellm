import json
import math
import re
import time
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Final,
    Literal,
    TypeAlias,
    get_args,
    overload,
)
from urllib.parse import urlsplit

import httpx
from openai._models import BaseModel as OpenAIObject
from openai.types.audio.transcription_create_params import (
    FileTypes as FileTypes,
)
from openai.types.batch_usage import BatchUsage, InputTokensDetails, OutputTokensDetails
from openai.types.chat.chat_completion import ChatCompletion as ChatCompletion
from openai.types.completion_choice import CompletionChoice
from openai.types.completion_usage import (
    CompletionTokensDetails,
    CompletionUsage,
    PromptTokensDetails,
)
from openai.types.moderation import Categories as Categories
from openai.types.moderation import (
    CategoryAppliedInputTypes as CategoryAppliedInputTypes,
)
from openai.types.moderation import CategoryScores as CategoryScores
from openai.types.moderation_create_response import Moderation as Moderation
from openai.types.moderation_create_response import (
    ModerationCreateResponse as ModerationCreateResponse,
)
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    FieldSerializationInfo,
    GetCoreSchemaHandler,
    JsonValue,
    PrivateAttr,
    SerializerFunctionWrapHandler,
    SkipValidation,
    TypeAdapter,
    ValidationError,
    field_serializer,
    field_validator,
    model_serializer,
)
from pydantic.main import IncEx
from pydantic_core import core_schema
from typing_extensions import NotRequired, ReadOnly, Required, TypedDict

from litellm._logging import verbose_logger
from litellm._uuid import uuid
from litellm.constants import INTERNAL_KWARG_PREFIX
from litellm.types.llms.base import (
    BaseLiteLLMOpenAIResponseObject,
    CachedTokensDetails,
    LiteLLMBaseModel,
    LiteLLMPydanticObjectBase,
)
from litellm.types.mcp import MCPServerCostInfo
from litellm.types.token_count import (
    TokenCountModelInfo,
    TokenCountSource,
    TokenCountThinkingSwitch,
    TokenCountTokenizer,
)
from litellm.types.workload_identity import (
    ANTHROPIC_WIF_KWARGS_KEYS,
    OPENAI_WIF_KWARGS_KEYS,
    WIF_SECRET_BEARING_KEYS,
)

from ..litellm_core_utils.core_helpers import as_str_mapping, map_finish_reason, process_response_headers
from ..litellm_core_utils.hidden_params import set_extra_attribute
from . import litellm_params as _litellm_params
from .agents import LiteLLMSendMessageResponse
from .guardrails import GuardrailEventHooks
from .litellm_params import (
    AGENTIC_LOOP_KWARG_NAMES,
    BEDROCK_BATCH_KWARG_NAMES,
    KWARG_ARTIFACTS,
    OWNED_KWARG_NAMES,
)
from .llms.anthropic_messages.anthropic_response import AnthropicMessagesResponse
from .llms.base import HiddenParams
from .llms.openai import (
    AllMessageValues,
    Batch,
    ChatCompletionAnnotation,
    ChatCompletionAudioDelta,
    ChatCompletionReasoningItem,
    ChatCompletionRedactedThinkingBlock,
    ChatCompletionThinkingBlock,
    ChatCompletionToolCallChunk,
    ChatCompletionToolParam,
    ChatCompletionUsageBlock,
    FileSearchTool,
    FineTuningJob,
    ImageURLListItem,
    OpenAIChatCompletionChunk,
    OpenAIChatCompletionFinishReason,
    OpenAIFileObject,
    OpenAIRealtimeStreamList,
    ResponsesAPIResponse,
    WebSearchOptions,
    _JsonValue,
)
from .rerank import RerankResponse as RerankResponse


def _nested_selector(
    selector: IncEx | None,
    index: int,
    count: int,
    is_include: bool,
) -> tuple[bool, IncEx | None]:
    if selector is None:
        return True, None
    if isinstance(selector, Mapping):
        value: Final = selector.get(index, selector.get(index - count, selector.get("__all__")))
        keep: Final = value is not None if is_include else value is not True
        per_item_selector: Final = None if value is True or value is None else value
        return keep, per_item_selector
    if isinstance(selector, Collection) and not isinstance(selector, (str, bytes)):
        if all(isinstance(item, int) for item in selector):
            addressed: Final = index in selector or index - count in selector
            return (addressed if is_include else not addressed), None
    return True, selector


if TYPE_CHECKING:
    from litellm.litellm_core_utils.tokenizer import Tokenizer

    from .vector_stores import VectorStoreSearchResponse
else:
    VectorStoreSearchResponse = Any


def generate_id() -> str:
    return "chatcmpl-" + str(uuid.uuid4())


_generate_id = generate_id


class SafeAttributeModel:
    """
    A base model that provides safe attribute access.
    """

    def __delattr__(self, name) -> None:
        # Dropping an unset optional field stored in __dict__ goes straight to
        # object.__delattr__, skipping pydantic's __delattr__ whose per-call
        # class getattr lookup and _check_frozen dominate response construction.
        try:
            if (
                name in type(self).__pydantic_fields__
                and name in self.__dict__
                and not type(self).model_config.get("frozen")
            ):
                object.__delattr__(self, name)
                return
            super().__delattr__(name)
        except AttributeError:
            # noop if attribute does not exist
            pass


class LiteLLMCommonStrings(Enum):
    redacted_by_litellm = "redacted by litellm. 'litellm.turn_off_message_logging=True'"
    llm_provider_not_provided = "Unmapped LLM provider for this endpoint. You passed model={model}, custom_llm_provider={custom_llm_provider}. Check supported provider and route: https://docs.litellm.ai/docs/providers"


def is_decisions_model_mode(mode: str | None) -> bool:
    return mode == "decisions"


@overload
def normalize_legacy_decisions_mode(mode: str) -> str: ...
@overload
def normalize_legacy_decisions_mode(mode: None) -> None: ...
def normalize_legacy_decisions_mode(mode: str | None) -> str | None:
    """Map the legacy "evaluation" spelling to "decisions".

    Only health checks and the decisions media capability gate use this, so a proxy on a pinned
    older cost map or an old deployment config keeps working. Everything else is decisions only.
    """
    return "decisions" if mode == "evaluation" else mode


SupportedCacheControls: Final = ["ttl", "s-maxage", "no-cache", "no-store"]


class CostPerToken(TypedDict, total=False):
    # Required base rates — kept under total=False so we can mark them
    # Required individually while leaving the cache rates NotRequired.
    input_cost_per_token: Required[float]
    output_cost_per_token: Required[float]
    cache_read_input_token_cost: float
    cache_creation_input_token_cost: float


class ProviderField(TypedDict):
    field_name: str
    field_type: Literal["string"]
    field_description: str
    field_value: str


class ProviderSpecificModelInfo(TypedDict, total=False):
    supports_system_messages: bool | None
    supports_response_schema: bool | None
    supports_vision: bool | None
    supports_function_calling: bool | None
    supports_tool_choice: bool | None
    supports_assistant_prefill: bool | None
    supports_prompt_caching: bool | None
    supports_prompt_cache_breakpoint: ReadOnly[bool | None]
    supports_openai_prompt_cache_breakpoint: ReadOnly[bool | None]
    supports_bedrock_converse_cache_point: ReadOnly[bool | None]
    supports_thinking_cache_preservation: ReadOnly[bool | None]
    supports_computer_use: bool | None
    supports_audio_input: bool | None
    supports_video_input: ReadOnly[bool | None]
    supports_box_questions: ReadOnly[bool | None]
    supports_embedding_image_input: bool | None
    supports_embedding_dimensions: ReadOnly[bool | None]
    supports_embedding_mixed_input: ReadOnly[bool | None]
    supports_audio_output: bool | None
    supports_pdf_input: bool | None
    gemini_supports_global_media_resolution: ReadOnly[bool | None]
    gemini_supports_media_resolution: ReadOnly[bool | None]
    supports_part_media_resolution: ReadOnly[bool | None]
    supports_media_in_tool_response: ReadOnly[bool | None]
    supports_speech_metadata: ReadOnly[bool | None]
    supports_native_streaming: bool | None
    supports_native_structured_output: bool | None
    supports_bedrock_native_structured_output: ReadOnly[bool | None]
    supports_bedrock_native_structured_output_by_default: ReadOnly[bool | None]
    bedrock_supports_prompt_cache_ttl: ReadOnly[bool | None]
    supports_parallel_function_calling: bool | None
    supports_web_search: bool | None
    supports_service_tier: ReadOnly[bool | None]
    supports_reasoning: bool | None
    supports_sampling_params: ReadOnly[bool | None]
    supports_adaptive_thinking: bool | None
    supports_legacy_thinking: ReadOnly[bool | None]
    thinking_always_on: ReadOnly[bool | None]
    supports_between_tools_thinking: ReadOnly[bool | None]
    supports_thinking_block_binding: ReadOnly[bool | None]
    thinking_on_by_default: ReadOnly[bool | None]
    supports_tool_search: bool | None
    supports_per_turn_control: ReadOnly[bool | None]
    supports_thinking_token_count: ReadOnly[bool | None]
    supports_per_turn_effort: ReadOnly[bool | None]
    supports_logprobs: ReadOnly[bool | None]
    supports_server_side_fallback: ReadOnly[bool | None]
    supports_mid_conversation_system: bool | None
    supports_url_context: bool | None
    supports_continuation: ReadOnly[bool | None]
    supports_none_reasoning_effort: bool | None
    supports_minimal_reasoning_effort: bool | None
    supports_low_reasoning_effort: bool | None
    supports_xhigh_reasoning_effort: bool | None
    supports_max_reasoning_effort: bool | None
    supports_persistent_reasoning: ReadOnly[bool | None]
    reasoning_effort_levels: ReadOnly[Sequence[str] | None]
    reasoning_modes: ReadOnly[Sequence[str] | None]
    reasoning_contexts: ReadOnly[Sequence[str] | None]
    default_reasoning_effort: ReadOnly[Literal["none", "minimal", "low", "medium", "high", "xhigh"] | None]
    supports_output_config: bool | None
    supports_image_size: bool | None
    supports_anthropic_thinking_payload: ReadOnly[bool | None]
    supports_anthropic_compaction: ReadOnly[bool | None]
    supported_audio_formats: ReadOnly[Sequence[Literal["mp3", "wav"]] | None]
    vertex_ai_audio_api: ReadOnly[Literal["lyria_predict", "lyria_interactions"] | None]
    bedrock_output_config_effort_ceiling: Literal["low", "medium", "high", "max", "xhigh"] | None
    bedrock_converse_supports_strict_tools: bool | None
    supports_regex_lookaround: ReadOnly[bool | None]
    token_count_framing: ReadOnly[int | None]
    token_count_tool_framing: ReadOnly[int | None]
    token_count_responses_framing: ReadOnly[int | None]
    token_count_responses_tool_framing: ReadOnly[int | None]
    token_count_user_turn_framing: ReadOnly[int | None]
    token_count_tool_call_framing: ReadOnly[int | None]
    token_count_host_rendered_tool_framing: ReadOnly[int | None]
    token_count_thinking_framing: ReadOnly[int | None]
    token_count_non_thinking_framing: ReadOnly[int | None]
    token_count_thinking_on_by_default: ReadOnly[bool | None]
    token_count_thinking_switches: ReadOnly[Sequence[TokenCountThinkingSwitch] | None]
    token_count_responses_thinking_switches: ReadOnly[Sequence[TokenCountThinkingSwitch] | None]
    token_count_model: ReadOnly[TokenCountModelInfo | None]
    token_count_tokenizer: ReadOnly[TokenCountTokenizer | None]


class SearchContextCostPerQuery(TypedDict, total=False):
    search_context_size_low: float
    search_context_size_medium: float
    search_context_size_high: float


class SearchFreeRequests(TypedDict):
    count: ReadOnly[int]
    period: ReadOnly[Literal["day", "month"]]
    shared_group: ReadOnly[str]


class AgenticLoopParams(TypedDict, total=False):
    """
    Parameters passed to agentic loop hooks (e.g., WebSearch interception).

    Stored in logging_obj.model_call_details["agentic_loop_params"] to provide
    agentic hooks with the original request context needed for follow-up calls.
    """

    model: str
    """The model as the caller requested it, usually with its provider prefix (e.g., 'bedrock/invoke/...')"""

    custom_llm_provider: str
    """The LLM provider name (e.g., 'bedrock', 'anthropic'), when the recorder resolved one"""


class OffPeakWindow(TypedDict, total=False):
    """One off-peak rule: UTC time-of-day windows, optionally restricted to weekdays.

    hours_utc is a "HH:MM-HH:MM" string in UTC, or a list of them; a window may wrap past
    midnight and an equal-ended window covers the whole day. weekdays is a list of days the
    rule applies on, as ISO-8601 numbers (1 = Monday .. 7 = Sunday) or English day names;
    omitted means every day. The weekday is read on the calendar named by the block's
    weekday_timezone.
    """

    hours_utc: ReadOnly[str | Sequence[str]]
    weekdays: ReadOnly[Sequence[int | str]]


class OffPeakPricing(TypedDict, total=False):
    """Time-windowed off-peak rates for providers that discount by time of day (e.g. DeepSeek).

    hours_utc is a "HH:MM-HH:MM" string in UTC, or a list of them for multiple daily windows,
    applying on every day of the week; a window may wrap past midnight. windows adds
    day-of-week-qualified rules (e.g. weekend-only whole-day off-peak), matched as a union
    with hours_utc. weekday_timezone names the IANA calendar weekdays are read on, defaulting
    to UTC. Any rate left unset falls back to the standard rate.
    """

    hours_utc: ReadOnly[str | Sequence[str]]
    windows: ReadOnly[Sequence[OffPeakWindow]]
    weekday_timezone: ReadOnly[str]
    input_cost_per_token: ReadOnly[float]
    output_cost_per_token: ReadOnly[float]
    output_cost_per_reasoning_token: ReadOnly[float]
    cache_read_input_token_cost: ReadOnly[float]
    explicit_cache_read_input_token_cost: ReadOnly[float]
    cache_creation_input_token_cost: ReadOnly[float]


class ModelInfoBase(ProviderSpecificModelInfo, total=False):
    key: Required[str]  # the key in litellm.model_cost which is returned

    max_tokens: Required[int | None]
    max_input_tokens: Required[int | None]
    max_output_tokens: Required[int | None]
    input_cost_per_token: Required[float | None]
    input_cost_per_token_flex: float | None  # OpenAI flex service tier pricing
    input_cost_per_token_priority: float | None  # OpenAI priority service tier pricing
    input_cost_per_token_balanced: ReadOnly[float | None]
    input_cost_per_token_ultrafast: ReadOnly[float | None]  # OpenAI ultrafast service tier pricing
    cache_creation_input_token_cost: float | None
    cache_creation_input_token_cost_above_200k_tokens: float | None
    cache_creation_input_token_cost_above_100k_tokens: ReadOnly[float | None]
    cache_creation_input_token_cost_above_1hr_above_100k_tokens: ReadOnly[float | None]
    cache_creation_input_token_cost_above_272k_tokens: float | None
    cache_creation_input_token_cost_above_272k_tokens_priority: float | None
    cache_creation_input_token_cost_above_272k_tokens_flex: float | None
    cache_creation_input_token_cost_above_272k_tokens_ultrafast: ReadOnly[float | None]
    cache_creation_input_token_cost_above_1hr: float | None
    cache_creation_input_token_cost_above_12hr: ReadOnly[float | None]
    cache_creation_input_token_cost_above_12hr_flex: ReadOnly[float | None]
    cache_creation_input_token_cost_above_12hr_priority: ReadOnly[float | None]
    cache_creation_input_token_cost_above_12hr_above_272k_tokens: ReadOnly[float | None]
    cache_creation_input_token_cost_above_12hr_above_272k_tokens_flex: ReadOnly[float | None]
    cache_creation_input_token_cost_above_12hr_above_272k_tokens_priority: ReadOnly[float | None]
    cache_creation_input_token_cost_above_12hr_batches: ReadOnly[float | None]
    cache_creation_input_token_cost_above_12hr_ultrafast: ReadOnly[float | None]
    cache_creation_input_token_cost_above_12hr_above_272k_tokens_batches: ReadOnly[float | None]
    cache_creation_input_token_cost_above_12hr_above_272k_tokens_ultrafast: ReadOnly[float | None]
    cache_creation_input_token_cost_flex: float | None  # OpenAI flex service tier pricing
    cache_creation_input_token_cost_priority: float | None  # OpenAI priority service tier pricing
    cache_creation_input_token_cost_ultrafast: ReadOnly[float | None]  # OpenAI ultrafast service tier pricing
    cache_read_input_token_cost: float | None
    cache_read_input_audio_token_cost: ReadOnly[float | None]
    cache_read_input_audio_token_cost_flex: ReadOnly[float | None]
    cache_read_input_audio_token_cost_priority: ReadOnly[float | None]
    cache_read_input_image_token_cost: ReadOnly[float | None]
    cache_read_input_image_token_cost_priority: ReadOnly[float | None]
    explicit_cache_read_input_token_cost: ReadOnly[float | None]
    cache_read_input_token_cost_flex: float | None  # OpenAI flex service tier pricing
    cache_read_input_token_cost_priority: float | None  # OpenAI priority service tier pricing
    cache_read_input_token_cost_balanced: ReadOnly[float | None]
    cache_read_input_token_cost_ultrafast: ReadOnly[float | None]  # OpenAI ultrafast service tier pricing
    cache_read_input_token_cost_above_200k_tokens: float | None
    cache_read_input_token_cost_above_100k_tokens: ReadOnly[float | None]
    cache_read_input_token_cost_above_200k_tokens_priority: float | None
    cache_read_input_token_cost_above_272k_tokens: float | None
    cache_read_input_token_cost_above_272k_tokens_priority: float | None
    cache_read_input_token_cost_above_272k_tokens_flex: float | None
    cache_read_input_token_cost_above_272k_tokens_ultrafast: ReadOnly[float | None]
    cache_read_input_token_cost_above_512k_tokens: float | None
    cache_read_input_token_cost_batches: ReadOnly[float | None]
    cache_read_input_audio_token_cost_batches: ReadOnly[float | None]
    cache_read_input_image_token_cost_batches: ReadOnly[float | None]
    cache_read_input_token_cost_above_200k_tokens_batches: ReadOnly[float | None]
    cache_read_input_token_cost_above_100k_tokens_batches: ReadOnly[float | None]
    cache_read_input_token_cost_above_272k_tokens_batches: ReadOnly[float | None]
    cache_creation_input_token_cost_batches: ReadOnly[float | None]
    cache_creation_input_token_cost_above_200k_tokens_batches: ReadOnly[float | None]
    cache_creation_input_token_cost_above_100k_tokens_batches: ReadOnly[float | None]
    cache_creation_input_token_cost_above_272k_tokens_batches: ReadOnly[float | None]
    # Smallest prefix this model will actually cache, whatever caching mechanism its provider uses.
    # Absent means the provider-agnostic default applies; see MINIMUM_PROMPT_CACHE_TOKEN_COUNT.
    prompt_cache_min_tokens: int | None
    off_peak_pricing: ReadOnly[OffPeakPricing | None]  # time-windowed off-peak rates
    input_cost_per_character: float | None  # only for vertex ai models
    input_cost_per_audio_token: float | None
    input_cost_per_audio_token_flex: ReadOnly[float | None]
    input_cost_per_audio_token_above_200k_tokens: ReadOnly[float | None]
    input_cost_per_audio_token_above_200k_tokens_flex: ReadOnly[float | None]
    input_cost_per_audio_token_above_200k_tokens_priority: ReadOnly[float | None]
    input_cost_per_audio_token_above_200k_tokens_batches: ReadOnly[float | None]
    input_cost_per_audio_token_priority: ReadOnly[float | None]
    input_cost_per_token_above_128k_tokens: float | None  # only for vertex ai models
    input_cost_per_token_above_200k_tokens: float | None  # only for vertex ai gemini-2.5-pro models
    input_cost_per_token_above_100k_tokens: ReadOnly[float | None]
    input_cost_per_token_above_200k_tokens_priority: float | None
    input_cost_per_token_above_272k_tokens: float | None  # GPT-5.4/5.4-pro: prompts >272K priced at 2x input
    input_cost_per_token_above_272k_tokens_priority: float | None
    input_cost_per_token_above_272k_tokens_flex: float | None
    input_cost_per_token_above_272k_tokens_ultrafast: ReadOnly[float | None]
    input_cost_per_token_above_512k_tokens: float | None  # MiniMax-M3: prompts >512K priced at 2x input
    input_cost_per_character_above_128k_tokens: float | None  # only for vertex ai models
    input_cost_per_query: float | None  # per-request pricing: rerank, search, and Bedrock Marengo embeddings
    input_cost_per_image: float | None  # only for vertex ai models
    input_cost_per_image_token: float | None  # for gpt-image-1 and similar models
    input_cost_per_image_token_priority: ReadOnly[float | None]
    input_cost_per_video_token: float | None  # for gemini omni models with video input
    input_cost_per_audio_per_second: float | None  # only for vertex ai models
    input_cost_per_video_per_second: float | None  # only for vertex ai models
    input_cost_per_audio_token_batches: ReadOnly[float | None]
    input_cost_per_image_token_batches: ReadOnly[float | None]
    cost_per_second: ReadOnly[float | None]
    input_cost_per_second: float | None  # for OpenAI Speech models
    input_cost_per_text_message: ReadOnly[float | None]
    input_cost_per_token_batches: float | None
    input_cost_per_video_token_batches: ReadOnly[float | None]
    input_cost_per_token_above_200k_tokens_batches: ReadOnly[float | None]
    input_cost_per_token_above_200k_tokens_flex: ReadOnly[float | None]
    input_cost_per_token_above_100k_tokens_batches: ReadOnly[float | None]
    input_cost_per_token_above_272k_tokens_batches: ReadOnly[float | None]
    output_cost_per_token_batches: float | None
    output_cost_per_token_above_200k_tokens_batches: ReadOnly[float | None]
    output_cost_per_token_above_200k_tokens_flex: ReadOnly[float | None]
    output_cost_per_token_above_100k_tokens_batches: ReadOnly[float | None]
    output_cost_per_token_above_272k_tokens_batches: ReadOnly[float | None]
    output_cost_per_token: Required[float | None]
    output_cost_per_token_flex: float | None  # OpenAI flex service tier pricing
    output_cost_per_token_priority: float | None  # OpenAI priority service tier pricing
    output_cost_per_token_balanced: ReadOnly[float | None]
    output_cost_per_token_ultrafast: ReadOnly[float | None]  # OpenAI ultrafast service tier pricing
    regional_processing_uplift_multiplier_eu: (
        float | None
    )  # OpenAI EU data-residency uplift multiplier applied to all token costs (e.g. 1.10 = +10%)
    regional_processing_uplift_multiplier_us: (
        float | None
    )  # OpenAI US data-residency uplift multiplier applied to all token costs (e.g. 1.10 = +10%)
    fedramp_uplift_multiplier: ReadOnly[
        float | None
    ]  # OpenAI FedRAMP endpoint (gov.api.openai.com) uplift multiplier applied to all token costs (e.g. 1.10 = +10%)
    background_completion_window_discount_multiplier_2h: ReadOnly[
        float | None
    ]  # OpenAI background 2-hour completion window multiplier applied to all token costs (e.g. 0.70 = -30%)
    background_completion_window_discount_multiplier_8h: ReadOnly[
        float | None
    ]  # OpenAI background 8-hour completion window multiplier applied to all token costs (e.g. 0.60 = -40%)
    regional_endpoint_uplift_multiplier: ReadOnly[
        float | None
    ]  # Vertex AI non-global (regional) endpoint uplift multiplier applied to all token costs (e.g. 1.10 = +10%)
    output_cost_per_character: float | None  # only for vertex ai models
    output_cost_per_audio_token: float | None
    output_cost_per_token_above_128k_tokens: float | None  # only for vertex ai models
    output_cost_per_token_above_200k_tokens: float | None  # only for vertex ai gemini-2.5-pro models
    output_cost_per_token_above_100k_tokens: ReadOnly[float | None]
    output_cost_per_token_above_200k_tokens_priority: float | None
    output_cost_per_token_above_272k_tokens: float | None  # GPT-5.4/5.4-pro: prompts >272K priced at 1.5x output
    output_cost_per_token_above_272k_tokens_priority: float | None
    output_cost_per_token_above_272k_tokens_flex: float | None
    output_cost_per_token_above_272k_tokens_ultrafast: ReadOnly[float | None]
    output_cost_per_token_above_512k_tokens: float | None  # MiniMax-M3: prompts >512K priced at 2x output
    output_cost_per_character_above_128k_tokens: float | None  # only for vertex ai models
    output_cost_per_image: float | None
    output_cost_per_pixel: ReadOnly[float | None]
    output_cost_per_image_token: float | None
    output_cost_per_image_token_batches: ReadOnly[float | None]
    output_cost_per_image_token_priority: ReadOnly[float | None]
    output_cost_per_image_token_flex: ReadOnly[float | None]
    output_cost_per_video_token: float | None  # for gemini omni models with video output
    output_vector_size: int | None
    output_cost_per_reasoning_token: float | None
    output_cost_per_reasoning_token_flex: float | None
    output_cost_per_reasoning_token_priority: float | None
    output_cost_per_video: ReadOnly[float | None]
    output_cost_per_video_per_second: float | None  # only for vertex ai models
    output_cost_per_video_clip: ReadOnly[Mapping[str, Mapping[str, float]] | None]
    output_cost_per_audio_per_second: float | None  # only for vertex ai models
    output_cost_per_second: float | None  # for OpenAI Speech models
    output_cost_per_second_1080p: (
        float | None
    )  # video_generation tier: key output_cost_per_second_<resolution> (e.g. 1080p, 720p)
    output_cost_per_second_480p: ReadOnly[float | None]
    output_cost_per_second_720p: ReadOnly[float | None]
    output_cost_per_second_768p: ReadOnly[float | None]
    output_cost_per_second_2k: ReadOnly[float | None]
    output_cost_per_second_4k: ReadOnly[float | None]
    output_cost_per_image_512: ReadOnly[float | None]
    output_cost_per_image_1024: ReadOnly[float | None]
    output_cost_per_image_1536: ReadOnly[float | None]
    output_cost_per_image_1K: ReadOnly[float | None]
    output_cost_per_image_2K: ReadOnly[float | None]
    output_cost_per_billable_unit: ReadOnly[float | None]
    ocr_cost_per_page: float | None  # for OCR models
    ocr_cost_per_page_batches: ReadOnly[float | None]
    ocr_cost_per_credit: float | None  # for OCR models priced by credit
    annotation_cost_per_page: float | None  # for OCR models
    annotation_cost_per_page_batches: ReadOnly[float | None]
    ocr_add_on_cost_per_page: ReadOnly[float | None]
    ocr_query_fields_cost_per_page: ReadOnly[float | None]
    search_context_cost_per_query: SearchContextCostPerQuery | None  # Cost for using web search tool
    search_queries_cost_per_query: ReadOnly[float | SearchContextCostPerQuery | None]
    web_search_billing_unit: (
        Literal["per_query", "per_prompt"] | None
    )  # "per_query" (Gemini 3.x) or "per_prompt" (Gemini 2.x)
    search_free_requests: ReadOnly[SearchFreeRequests | None]
    google_maps_grounding_cost_per_query: ReadOnly[float | None]
    citation_cost_per_token: float | None  # Cost per citation token for Perplexity
    tiered_pricing: list[dict[str, Any]] | None  # Tiered pricing structure for models like Dashscope
    litellm_provider: Required[str]
    mode: Required[
        Literal[
            "completion",
            "embedding",
            "image_generation",
            "chat",
            "audio_transcription",
            "audio_speech",
            "responses",
            "decisions",
            "extraction",
            "ocr",
            "realtime",
        ]
    ]
    supported_endpoints: list[str] | None
    use_openai_responses_path: bool | None
    tpm: int | None
    rpm: int | None
    provider_specific_entry: dict[str, float] | None
    uses_embed_content: bool | None


class CostMapCapabilityInfo(TypedDict, total=False):
    supported_modalities: ReadOnly[Sequence[str] | None]
    supported_output_modalities: ReadOnly[Sequence[str] | None]
    supported_regions: ReadOnly[Sequence[str] | None]
    supports_all_json_schema_keywords: ReadOnly[bool | None]
    supports_bedrock_chat_completions_minimal_reasoning_effort: ReadOnly[bool | None]
    supports_bedrock_converse_reasoning_effort_block: ReadOnly[bool | None]
    supports_bedrock_converse_tool_result_images: ReadOnly[bool | None]
    bedrock_supports_converse_cache_point_after_non_pdf_document: ReadOnly[bool | None]
    bedrock_supports_converse_tool_max_items_above_10000: ReadOnly[bool | None]
    bedrock_supports_converse_ultrafast_service_tier: ReadOnly[bool | None]
    bedrock_supports_converse_unsigned_reasoning_replay: ReadOnly[bool | None]
    supports_bedrock_invoke_messages: ReadOnly[bool | None]
    supports_bedrock_invoke_prompt: ReadOnly[bool | None]
    supports_bedrock_runtime_chat_completions_inline_reasoning: ReadOnly[bool | None]
    supports_bedrock_runtime_chat_completions_response_format: ReadOnly[bool | None]
    supports_bedrock_runtime_chat_completions_tools_with_reasoning: ReadOnly[bool | None]
    supports_bedrock_tool_cache_point: ReadOnly[bool | None]
    supports_continuous_language_detection: ReadOnly[bool | None]
    supports_embedding_dimensions: ReadOnly[bool | None]
    supports_embedding_mixed_input: ReadOnly[bool | None]
    supports_fast_mode: ReadOnly[bool | None]
    supports_forced_tool_use: ReadOnly[bool | None]
    supports_image_input: ReadOnly[bool | None]
    supports_logit_bias: ReadOnly[bool | None]
    supports_logprobs: ReadOnly[bool | None]
    supports_max_completion_tokens: ReadOnly[bool | None]
    supports_multimodal: ReadOnly[bool | None]
    supports_parallel_tool_use_config: ReadOnly[bool | None]
    supports_search_tools_with_functions: ReadOnly[bool | None]
    supports_stream_options: ReadOnly[bool | None]
    supports_speed: ReadOnly[bool | None]
    supports_stop_sequences: ReadOnly[bool | None]
    supports_tool_schema_defs: ReadOnly[bool | None]


class ModelInfo(ModelInfoBase, CostMapCapabilityInfo, total=False):
    """
    Model info for a given model, this is information found in litellm.model_prices_and_context_window.json
    """

    supported_openai_params: Required[list[str] | None]
    batch_pricing_from_base_model: ReadOnly[bool]


class GenericStreamingChunk(TypedDict, total=False):
    text: Required[str]
    tool_use: ChatCompletionToolCallChunk | None
    is_finished: Required[bool]
    finish_reason: Required[str]
    usage: Required[ChatCompletionUsageBlock | None]
    index: int

    # use this dict if you want to return any provider specific fields in the response
    provider_specific_fields: dict[str, Any] | None


from enum import Enum


class CallTypes(str, Enum):
    embedding = "embedding"
    aembedding = "aembedding"
    completion = "completion"
    acompletion = "acompletion"
    atext_completion = "atext_completion"
    text_completion = "text_completion"
    image_generation = "image_generation"
    aimage_generation = "aimage_generation"
    image_edit = "image_edit"
    aimage_edit = "aimage_edit"
    moderation = "moderation"
    amoderation = "amoderation"
    atranscription = "atranscription"
    transcription = "transcription"
    aspeech = "aspeech"
    speech = "speech"
    rerank = "rerank"
    arerank = "arerank"
    search = "search"
    asearch = "asearch"
    decisions = "decisions"
    adecisions = "adecisions"
    systemone = "systemone"
    asystemone = "asystemone"
    extraction = "extraction"
    aextraction = "aextraction"
    arealtime = "_arealtime"
    aresponses_websocket = "_aresponses_websocket"
    acreate_realtime_client_secret = "acreate_realtime_client_secret"
    arealtime_calls = "arealtime_calls"
    acreate_realtime_transcription_session = "acreate_realtime_transcription_session"
    acreate_realtime_translation_client_secret = "acreate_realtime_translation_client_secret"
    arealtime_translation_calls = "arealtime_translation_calls"
    create_batch = "create_batch"
    acreate_batch = "acreate_batch"
    aretrieve_batch = "aretrieve_batch"
    retrieve_batch = "retrieve_batch"
    acancel_batch = "acancel_batch"
    cancel_batch = "cancel_batch"
    alist_batches = "alist_batches"
    pass_through = "pass_through_endpoint"
    anthropic_messages = "anthropic_messages"
    aanthropic_messages = "aanthropic_messages"
    afile_retrieve = "afile_retrieve"
    file_retrieve = "file_retrieve"
    afile_delete = "afile_delete"
    file_delete = "file_delete"
    afile_list = "afile_list"
    file_list = "file_list"
    acreate_file = "acreate_file"
    create_file = "create_file"
    afile_content = "afile_content"
    file_content = "file_content"
    create_fine_tuning_job = "create_fine_tuning_job"
    acreate_fine_tuning_job = "acreate_fine_tuning_job"

    #########################################################
    # Video Generation Call Types
    #########################################################
    create_video = "create_video"
    acreate_video = "acreate_video"
    video_generation = "video_generation"
    avideo_generation = "avideo_generation"
    avideo_retrieve = "avideo_retrieve"
    video_retrieve = "video_retrieve"
    avideo_content = "avideo_content"
    video_content = "video_content"
    video_remix = "video_remix"
    avideo_remix = "avideo_remix"
    video_list = "video_list"
    avideo_list = "avideo_list"
    video_retrieve_job = "video_retrieve_job"
    avideo_retrieve_job = "avideo_retrieve_job"
    video_delete = "video_delete"
    avideo_delete = "avideo_delete"
    video_create_character = "video_create_character"
    avideo_create_character = "avideo_create_character"
    video_get_character = "video_get_character"
    avideo_get_character = "avideo_get_character"
    video_edit = "video_edit"
    avideo_edit = "avideo_edit"
    video_extension = "video_extension"
    avideo_extension = "avideo_extension"
    vector_store_file_create = "vector_store_file_create"
    avector_store_file_create = "avector_store_file_create"
    vector_store_file_list = "vector_store_file_list"
    avector_store_file_list = "avector_store_file_list"
    vector_store_file_retrieve = "vector_store_file_retrieve"
    avector_store_file_retrieve = "avector_store_file_retrieve"
    vector_store_file_content = "vector_store_file_content"
    avector_store_file_content = "avector_store_file_content"
    vector_store_file_update = "vector_store_file_update"
    avector_store_file_update = "avector_store_file_update"
    vector_store_file_delete = "vector_store_file_delete"
    avector_store_file_delete = "avector_store_file_delete"
    vector_store_create = "vector_store_create"
    avector_store_create = "avector_store_create"
    vector_store_search = "vector_store_search"
    avector_store_search = "avector_store_search"

    ingest = "ingest"
    aingest = "aingest"
    query = "query"
    aquery = "aquery"

    #########################################################
    # Google Interactions API Call Types
    #########################################################
    create_interaction = "create_interaction"
    acreate_interaction = "acreate_interaction"
    aget_interaction = "aget_interaction"
    adelete_interaction = "adelete_interaction"
    acancel_interaction = "acancel_interaction"

    #########################################################
    # Container Call Types
    #########################################################
    create_container = "create_container"
    acreate_container = "acreate_container"
    list_containers = "list_containers"
    alist_containers = "alist_containers"
    retrieve_container = "retrieve_container"
    aretrieve_container = "aretrieve_container"
    delete_container = "delete_container"
    adelete_container = "adelete_container"
    list_container_files = "list_container_files"
    alist_container_files = "alist_container_files"
    upload_container_file = "upload_container_file"
    aupload_container_file = "aupload_container_file"
    create_sandbox = "create_sandbox"
    acreate_sandbox = "acreate_sandbox"
    delete_sandbox = "delete_sandbox"
    adelete_sandbox = "adelete_sandbox"
    run_code = "run_code"
    arun_code = "arun_code"
    code_interpreter_tool = "code_interpreter_tool"
    acode_interpreter_tool = "acode_interpreter_tool"

    acancel_fine_tuning_job = "acancel_fine_tuning_job"
    cancel_fine_tuning_job = "cancel_fine_tuning_job"
    alist_fine_tuning_jobs = "alist_fine_tuning_jobs"
    list_fine_tuning_jobs = "list_fine_tuning_jobs"
    aretrieve_fine_tuning_job = "aretrieve_fine_tuning_job"
    retrieve_fine_tuning_job = "retrieve_fine_tuning_job"
    responses = "responses"
    aresponses = "aresponses"
    get_responses = "get_responses"
    aget_responses = "aget_responses"
    delete_responses = "delete_responses"
    adelete_responses = "adelete_responses"
    cancel_responses = "cancel_responses"
    acancel_responses = "acancel_responses"
    compact_responses = "compact_responses"
    acompact_responses = "acompact_responses"
    alist_input_items = "alist_input_items"
    llm_passthrough_route = "llm_passthrough_route"
    allm_passthrough_route = "allm_passthrough_route"

    #########################################################
    # Google GenAI Native Call Types
    #########################################################
    generate_content = "generate_content"
    agenerate_content = "agenerate_content"
    generate_content_stream = "generate_content_stream"
    agenerate_content_stream = "agenerate_content_stream"

    #########################################################
    # OCR Call Types
    #########################################################
    ocr = "ocr"
    aocr = "aocr"

    #########################################################
    # MCP Call Types
    #########################################################
    call_mcp_tool = "call_mcp_tool"
    list_mcp_tools = "list_mcp_tools"

    #########################################################
    # A2A Call Types
    #########################################################
    asend_message = "asend_message"
    send_message = "send_message"

    #########################################################
    # Claude Code Call Types
    #########################################################
    acreate_skill = "acreate_skill"


CallTypesLiteral = Literal[
    "embedding",
    "aembedding",
    "completion",
    "acompletion",
    "atext_completion",
    "text_completion",
    "image_generation",
    "aimage_generation",
    "image_edit",
    "aimage_edit",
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
    "_arealtime",
    "_aresponses_websocket",
    "create_batch",
    "acreate_batch",
    "create_file",
    "acreate_file",
    "pass_through_endpoint",
    "allm_passthrough_route",
    "anthropic_messages",
    "aanthropic_messages",
    "aretrieve_batch",
    "retrieve_batch",
    "alist_batches",
    "generate_content",
    "agenerate_content",
    "generate_content_stream",
    "agenerate_content_stream",
    "ocr",
    "aocr",
    "vector_store_create",
    "avector_store_create",
    "vector_store_search",
    "avector_store_search",
    "vector_store_file_create",
    "avector_store_file_create",
    "vector_store_file_list",
    "avector_store_file_list",
    "vector_store_file_retrieve",
    "avector_store_file_retrieve",
    "vector_store_file_content",
    "avector_store_file_content",
    "vector_store_file_update",
    "avector_store_file_update",
    "vector_store_file_delete",
    "avector_store_file_delete",
    "call_mcp_tool",
    "list_mcp_tools",
    "asend_message",
    "send_message",
    "aresponses",
    "responses",
    "compact_responses",
    "acompact_responses",
    "acreate_skill",
    "acreate_interaction",
    "aget_interaction",
    "adelete_interaction",
    "acancel_interaction",
    "acreate_realtime_client_secret",
    "arealtime_calls",
    "acreate_realtime_transcription_session",
    "acreate_realtime_translation_client_secret",
    "arealtime_translation_calls",
]

MCP_GUARDRAIL_CALL_TYPES: Final[frozenset[str]] = frozenset(
    {CallTypes.call_mcp_tool.value, CallTypes.list_mcp_tools.value}
)

# Mapping of API routes to their corresponding call types
API_ROUTE_TO_CALL_TYPES: Final[Mapping[str, Sequence[CallTypes]]] = {
    "/v1/realtime/translations/client_secrets": (CallTypes.acreate_realtime_translation_client_secret,),
    "/realtime/translations/client_secrets": (CallTypes.acreate_realtime_translation_client_secret,),
    "/v1/realtime/translations/calls": (CallTypes.arealtime_translation_calls,),
    "/realtime/translations/calls": (CallTypes.arealtime_translation_calls,),
    # Chat Completions
    "/chat/completions": [CallTypes.acompletion, CallTypes.completion],
    "/v1/chat/completions": [CallTypes.acompletion, CallTypes.completion],
    "/engines/{model}/chat/completions": [CallTypes.acompletion, CallTypes.completion],
    "/openai/deployments/{model}/chat/completions": [
        CallTypes.acompletion,
        CallTypes.completion,
    ],
    # Text Completions
    "/completions": [CallTypes.atext_completion, CallTypes.text_completion],
    "/v1/completions": [CallTypes.atext_completion, CallTypes.text_completion],
    "/engines/{model}/completions": [
        CallTypes.atext_completion,
        CallTypes.text_completion,
    ],
    "/openai/deployments/{model}/completions": [
        CallTypes.atext_completion,
        CallTypes.text_completion,
    ],
    # Embeddings
    "/embeddings": [CallTypes.aembedding, CallTypes.embedding],
    "/v1/embeddings": [CallTypes.aembedding, CallTypes.embedding],
    "/engines/{model}/embeddings": [CallTypes.aembedding, CallTypes.embedding],
    "/openai/deployments/{model}/embeddings": [
        CallTypes.aembedding,
        CallTypes.embedding,
    ],
    # Image Generation
    "/images/generations": [CallTypes.aimage_generation, CallTypes.image_generation],
    "/v1/images/generations": [CallTypes.aimage_generation, CallTypes.image_generation],
    "/engines/{model}/images/generations": [
        CallTypes.aimage_generation,
        CallTypes.image_generation,
    ],
    "/openai/deployments/{model}/images/generations": [
        CallTypes.aimage_generation,
        CallTypes.image_generation,
    ],
    # Image Edits
    "/images/edits": [CallTypes.aimage_edit, CallTypes.image_edit],
    "/v1/images/edits": [CallTypes.aimage_edit, CallTypes.image_edit],
    # Audio Transcriptions
    "/audio/transcriptions": [CallTypes.atranscription, CallTypes.transcription],
    "/v1/audio/transcriptions": [CallTypes.atranscription, CallTypes.transcription],
    # Audio Speech
    "/audio/speech": [CallTypes.aspeech, CallTypes.speech],
    "/v1/audio/speech": [CallTypes.aspeech, CallTypes.speech],
    # Moderations
    "/moderations": [CallTypes.amoderation, CallTypes.moderation],
    "/v1/moderations": [CallTypes.amoderation, CallTypes.moderation],
    # Rerank
    "/rerank": [CallTypes.arerank, CallTypes.rerank],
    "/v1/rerank": [CallTypes.arerank, CallTypes.rerank],
    "/v2/rerank": [CallTypes.arerank, CallTypes.rerank],
    # Search
    "/search": [CallTypes.asearch, CallTypes.search],
    "/v1/search": [CallTypes.asearch, CallTypes.search],
    "/decisions": [CallTypes.adecisions, CallTypes.decisions],
    "/v1/decisions": [CallTypes.adecisions, CallTypes.decisions],
    "/systemone": [CallTypes.asystemone, CallTypes.systemone],
    "/v1/systemone": [CallTypes.asystemone, CallTypes.systemone],
    "/v1beta/decisions": [CallTypes.asystemone, CallTypes.systemone],
    "/extraction": [CallTypes.aextraction, CallTypes.extraction],
    "/v1/extraction": [CallTypes.aextraction, CallTypes.extraction],
    # Batches
    "/batches": [CallTypes.acreate_batch, CallTypes.create_batch],
    "/v1/batches": [CallTypes.acreate_batch, CallTypes.create_batch],
    "/batches/{batch_id}": [CallTypes.aretrieve_batch, CallTypes.retrieve_batch],
    "/v1/batches/{batch_id}": [CallTypes.aretrieve_batch, CallTypes.retrieve_batch],
    # Files
    "/files": [
        CallTypes.acreate_file,
        CallTypes.create_file,
        CallTypes.afile_list,
        CallTypes.file_list,
    ],
    "/v1/files": [
        CallTypes.acreate_file,
        CallTypes.create_file,
        CallTypes.afile_list,
        CallTypes.file_list,
    ],
    "/files/{file_id}": [
        CallTypes.afile_retrieve,
        CallTypes.file_retrieve,
        CallTypes.afile_delete,
        CallTypes.file_delete,
    ],
    "/v1/files/{file_id}": [
        CallTypes.afile_retrieve,
        CallTypes.file_retrieve,
        CallTypes.afile_delete,
        CallTypes.file_delete,
    ],
    "/files/{file_id}/content": [CallTypes.afile_content, CallTypes.file_content],
    "/v1/files/{file_id}/content": [CallTypes.afile_content, CallTypes.file_content],
    # Fine-tuning Jobs
    "/fine_tuning/jobs": [
        CallTypes.acreate_fine_tuning_job,
        CallTypes.create_fine_tuning_job,
        CallTypes.alist_fine_tuning_jobs,
        CallTypes.list_fine_tuning_jobs,
    ],
    "/v1/fine_tuning/jobs": [
        CallTypes.acreate_fine_tuning_job,
        CallTypes.create_fine_tuning_job,
        CallTypes.alist_fine_tuning_jobs,
        CallTypes.list_fine_tuning_jobs,
    ],
    "/fine_tuning/jobs/{fine_tuning_job_id}": [
        CallTypes.aretrieve_fine_tuning_job,
        CallTypes.retrieve_fine_tuning_job,
    ],
    "/v1/fine_tuning/jobs/{fine_tuning_job_id}": [
        CallTypes.aretrieve_fine_tuning_job,
        CallTypes.retrieve_fine_tuning_job,
    ],
    "/fine_tuning/jobs/{fine_tuning_job_id}/cancel": [
        CallTypes.acancel_fine_tuning_job,
        CallTypes.cancel_fine_tuning_job,
    ],
    "/v1/fine_tuning/jobs/{fine_tuning_job_id}/cancel": [
        CallTypes.acancel_fine_tuning_job,
        CallTypes.cancel_fine_tuning_job,
    ],
    # Video Generation
    "/videos": [
        CallTypes.acreate_video,
        CallTypes.create_video,
        CallTypes.avideo_list,
        CallTypes.video_list,
    ],
    "/v1/videos": [
        CallTypes.acreate_video,
        CallTypes.create_video,
        CallTypes.avideo_list,
        CallTypes.video_list,
    ],
    "/videos/{video_id}": [
        CallTypes.avideo_retrieve,
        CallTypes.video_retrieve,
        CallTypes.avideo_delete,
        CallTypes.video_delete,
    ],
    "/v1/videos/{video_id}": [
        CallTypes.avideo_retrieve,
        CallTypes.video_retrieve,
        CallTypes.avideo_delete,
        CallTypes.video_delete,
    ],
    "/videos/{video_id}/content": [CallTypes.avideo_content, CallTypes.video_content],
    "/v1/videos/{video_id}/content": [
        CallTypes.avideo_content,
        CallTypes.video_content,
    ],
    "/videos/{video_id}/remix": [CallTypes.avideo_remix, CallTypes.video_remix],
    "/v1/videos/{video_id}/remix": [CallTypes.avideo_remix, CallTypes.video_remix],
    "/videos/characters": [
        CallTypes.avideo_create_character,
        CallTypes.video_create_character,
    ],
    "/v1/videos/characters": [
        CallTypes.avideo_create_character,
        CallTypes.video_create_character,
    ],
    "/videos/characters/{character_id}": [
        CallTypes.avideo_get_character,
        CallTypes.video_get_character,
    ],
    "/v1/videos/characters/{character_id}": [
        CallTypes.avideo_get_character,
        CallTypes.video_get_character,
    ],
    "/videos/edits": [CallTypes.avideo_edit, CallTypes.video_edit],
    "/v1/videos/edits": [CallTypes.avideo_edit, CallTypes.video_edit],
    "/videos/extensions": [CallTypes.avideo_extension, CallTypes.video_extension],
    "/v1/videos/extensions": [CallTypes.avideo_extension, CallTypes.video_extension],
    # Vector Stores
    "/vector_stores": [CallTypes.avector_store_create, CallTypes.vector_store_create],
    "/v1/vector_stores": [
        CallTypes.avector_store_create,
        CallTypes.vector_store_create,
    ],
    "/vector_stores/{vector_store_id}/search": [
        CallTypes.avector_store_search,
        CallTypes.vector_store_search,
    ],
    "/v1/vector_stores/{vector_store_id}/search": [
        CallTypes.avector_store_search,
        CallTypes.vector_store_search,
    ],
    "/vector_stores/{vector_store_id}/files": [
        CallTypes.avector_store_file_create,
        CallTypes.vector_store_file_create,
        CallTypes.avector_store_file_list,
        CallTypes.vector_store_file_list,
    ],
    "/v1/vector_stores/{vector_store_id}/files": [
        CallTypes.avector_store_file_create,
        CallTypes.vector_store_file_create,
        CallTypes.avector_store_file_list,
        CallTypes.vector_store_file_list,
    ],
    "/vector_stores/{vector_store_id}/files/{file_id}": [
        CallTypes.avector_store_file_retrieve,
        CallTypes.vector_store_file_retrieve,
        CallTypes.avector_store_file_delete,
        CallTypes.vector_store_file_delete,
    ],
    "/v1/vector_stores/{vector_store_id}/files/{file_id}": [
        CallTypes.avector_store_file_retrieve,
        CallTypes.vector_store_file_retrieve,
        CallTypes.avector_store_file_delete,
        CallTypes.vector_store_file_delete,
    ],
    "/vector_stores/{vector_store_id}/files/{file_id}/content": [
        CallTypes.avector_store_file_content,
        CallTypes.vector_store_file_content,
    ],
    "/v1/vector_stores/{vector_store_id}/files/{file_id}/content": [
        CallTypes.avector_store_file_content,
        CallTypes.vector_store_file_content,
    ],
    "/vector_stores/{vector_store_id}/files/{file_id}/update": [
        CallTypes.avector_store_file_update,
        CallTypes.vector_store_file_update,
    ],
    "/v1/vector_stores/{vector_store_id}/files/{file_id}/update": [
        CallTypes.avector_store_file_update,
        CallTypes.vector_store_file_update,
    ],
    # Containers
    "/containers": [
        CallTypes.acreate_container,
        CallTypes.create_container,
        CallTypes.alist_containers,
        CallTypes.list_containers,
    ],
    "/v1/containers": [
        CallTypes.acreate_container,
        CallTypes.create_container,
        CallTypes.alist_containers,
        CallTypes.list_containers,
    ],
    "/containers/{container_id}": [
        CallTypes.aretrieve_container,
        CallTypes.retrieve_container,
        CallTypes.adelete_container,
        CallTypes.delete_container,
    ],
    "/v1/containers/{container_id}": [
        CallTypes.aretrieve_container,
        CallTypes.retrieve_container,
        CallTypes.adelete_container,
        CallTypes.delete_container,
    ],
    # Responses API
    "/responses": (CallTypes.aresponses, CallTypes.responses),
    "/v1/responses": (CallTypes.aresponses, CallTypes.responses),
    "/openai/v1/responses": (CallTypes.aresponses, CallTypes.responses),
    "/responses/{response_id}": (CallTypes.aresponses, CallTypes.responses),
    "/v1/responses/{response_id}": (CallTypes.aresponses, CallTypes.responses),
    "/openai/v1/responses/{response_id}": (CallTypes.aresponses, CallTypes.responses),
    "/responses/{response_id}/input_items": (CallTypes.alist_input_items,),
    "/v1/responses/{response_id}/input_items": (CallTypes.alist_input_items,),
    "/openai/v1/responses/{response_id}/input_items": (CallTypes.alist_input_items,),
    # Realtime API
    "/realtime": (CallTypes.arealtime,),
    "/v1/realtime": (CallTypes.arealtime,),
    "/openai/v1/realtime": (CallTypes.arealtime,),
    "/realtime/translations": (CallTypes.arealtime,),
    "/v1/realtime/translations": (CallTypes.arealtime,),
    "/live/sessions": (CallTypes.arealtime,),
    "/v1/live/sessions": (CallTypes.arealtime,),
    "/openai/v1/live/sessions": (CallTypes.arealtime,),
    # Provider-specific routes
    "/anthropic/v1/messages": [CallTypes.anthropic_messages],
    # Google GenAI routes
    "/generate_content": [CallTypes.agenerate_content, CallTypes.generate_content],
    "/models/{model}:generateContent": [
        CallTypes.agenerate_content,
        CallTypes.generate_content,
    ],
    "/generate_content_stream": [
        CallTypes.agenerate_content_stream,
        CallTypes.generate_content_stream,
    ],
    "/models/{model}:streamGenerateContent": [
        CallTypes.agenerate_content_stream,
        CallTypes.generate_content_stream,
    ],
    "/v1beta/models/{model}:generateContent": (
        CallTypes.agenerate_content,
        CallTypes.generate_content,
    ),
    "/v1beta/models/{model}:streamGenerateContent": (
        CallTypes.agenerate_content_stream,
        CallTypes.generate_content_stream,
    ),
    "/v1/models/{model}:generateContent": (
        CallTypes.agenerate_content,
        CallTypes.generate_content,
    ),
    "/v1/models/{model}:streamGenerateContent": (
        CallTypes.agenerate_content_stream,
        CallTypes.generate_content_stream,
    ),
    # MCP (Model Context Protocol)
    "/mcp/call_tool": [CallTypes.call_mcp_tool],
    # A2A (Agent-to-Agent)
    "/a2a/{agent_id}": [CallTypes.asend_message, CallTypes.send_message],
    "/a2a/{agent_id}/message/send": [CallTypes.asend_message, CallTypes.send_message],
    "/a2a/{agent_id}/message/stream": [CallTypes.asend_message, CallTypes.send_message],
    "/v1/a2a/{agent_id}/message/send": [CallTypes.asend_message, CallTypes.send_message],
    "/v1/a2a/{agent_id}/message/stream": [CallTypes.asend_message, CallTypes.send_message],
    # Passthrough endpoints
    "/llm_passthrough": [
        CallTypes.allm_passthrough_route,
        CallTypes.llm_passthrough_route,
    ],
    "/v1/llm_passthrough": [
        CallTypes.allm_passthrough_route,
        CallTypes.llm_passthrough_route,
    ],
    "/v1/messages": [CallTypes.anthropic_messages],
    # OCR
    "/ocr": [CallTypes.aocr, CallTypes.ocr],
    "/v1/ocr": [CallTypes.aocr, CallTypes.ocr],
}


class PassthroughCallTypes(Enum):
    passthrough_image_generation = "passthrough-image-generation"


class TopLogprob(OpenAIObject):
    token: str
    """The token."""

    bytes: list[int] | None = None
    """A list of integers representing the UTF-8 bytes representation of the token.

    Useful in instances where characters are represented by multiple tokens and
    their byte representations must be combined to generate the correct text
    representation. Can be `null` if there is no bytes representation for the token.
    """

    logprob: float
    """The log probability of this token, if it is within the top 20 most likely
    tokens.

    Otherwise, the value `-9999.0` is used to signify that the token is very
    unlikely.
    """


class ChatCompletionTokenLogprob(OpenAIObject):
    token: str
    """The token."""

    bytes: list[int] | None = None
    """A list of integers representing the UTF-8 bytes representation of the token.

    Useful in instances where characters are represented by multiple tokens and
    their byte representations must be combined to generate the correct text
    representation. Can be `null` if there is no bytes representation for the token.
    """

    logprob: float
    """The log probability of this token, if it is within the top 20 most likely
    tokens.

    Otherwise, the value `-9999.0` is used to signify that the token is very
    unlikely.
    """

    top_logprobs: list[TopLogprob] = Field(default_factory=list)
    """List of the most likely tokens and their log probability, at this token
    position.

    In rare cases, there may be fewer than the number of requested `top_logprobs`
    returned.
    """

    # Some OpenAI-compatible providers return null for top_logprobs when
    # omitted; normalize to [] to preserve the typed List[TopLogprob] contract.
    @field_validator("top_logprobs", mode="before")
    @classmethod
    def ensure_top_logprobs_is_list(cls, v):
        """Normalize null top_logprobs to empty list.

        Some providers return null instead of [] when logprobs=true but
        top_logprobs is unset. The OpenAI spec requires an array.
        Fixes https://github.com/BerriAI/litellm/issues/21932
        """
        if v is None:
            return []
        return v

    def __contains__(self, key: str) -> bool:
        # Define custom behavior for the 'in' operator
        return hasattr(self, key)

    def get(self, key: str, default: object = None):
        # Custom .get() method to access attributes with a default value if the attribute doesn't exist
        return getattr(self, key, default)

    def __getitem__(self, key: str):
        # Allow dictionary-style access to attributes
        return getattr(self, key)


class ChoiceLogprobs(OpenAIObject):
    model_config = ConfigDict(defer_build=False)

    content: list[ChatCompletionTokenLogprob] | None = None
    """A list of message content tokens with log probability information."""

    refusal: Sequence[ChatCompletionTokenLogprob] | None = None

    def __contains__(self, key: str) -> bool:
        # Define custom behavior for the 'in' operator
        return hasattr(self, key)

    def get(self, key: str, default: object = None):
        # Custom .get() method to access attributes with a default value if the attribute doesn't exist
        return getattr(self, key, default)

    def __getitem__(self, key: str):
        # Allow dictionary-style access to attributes
        return getattr(self, key)


class RebuiltStreamLogprobs(ChoiceLogprobs, frozen=True):
    """Logprobs joined from a stream's chunks, which describe the provider's text and not a rewritten copy of it"""


def _sdk_logprobs_as_dict(logprobs: object) -> object:
    if isinstance(logprobs, ChoiceLogprobs) or not isinstance(logprobs, BaseModel):
        return logprobs
    return logprobs.model_dump(exclude_unset=True)


CHOICE_LOGPROBS_OR_JSON: Final[TypeAdapter[ChoiceLogprobs | JsonValue]] = TypeAdapter(
    Annotated[
        ChoiceLogprobs | JsonValue,
        Field(union_mode="left_to_right"),
        BeforeValidator(_sdk_logprobs_as_dict),
    ]
)


class FunctionCall(OpenAIObject):
    arguments: str
    name: str | None = None


class Function(OpenAIObject):
    arguments: str
    name: str | None  # can be None - openai e.g.: ChoiceDeltaToolCallFunction(arguments='{"', name=None), type=None)

    def __init__(
        self,
        arguments: dict | str | None = None,
        name: str | None = None,
        **params: object,
    ) -> None:
        if arguments is None:
            if params.get("parameters", None) is not None and isinstance(params["parameters"], dict):
                arguments = json.dumps(params["parameters"])
                params.pop("parameters")
            else:
                arguments = ""
        elif isinstance(arguments, dict):
            arguments = json.dumps(arguments)
        else:
            arguments = arguments

        name = name

        # Build a dictionary with the structure your BaseModel expects
        data: Final = {"arguments": arguments, "name": name}

        super().__init__(**data)

    def __contains__(self, key: str) -> bool:
        # Define custom behavior for the 'in' operator
        return hasattr(self, key)

    def get(self, key: str, default: object = None):
        # Custom .get() method to access attributes with a default value if the attribute doesn't exist
        return getattr(self, key, default)

    def __getitem__(self, key: str):
        # Allow dictionary-style access to attributes
        return getattr(self, key)

    def __setitem__(self, key: str, value: object) -> None:
        # Allow dictionary-style assignment of attributes
        setattr(self, key, value)


class ChatCompletionDeltaToolCall(OpenAIObject):
    id: str | None = None
    function: Function
    type: str | None = None
    index: int

    def __contains__(self, key: str) -> bool:
        # Define custom behavior for the 'in' operator
        return hasattr(self, key)

    def get(self, key: str, default: object = None):
        # Custom .get() method to access attributes with a default value if the attribute doesn't exist
        return getattr(self, key, default)

    def __getitem__(self, key: str):
        # Allow dictionary-style access to attributes
        return getattr(self, key)

    def __setitem__(self, key: str, value: object) -> None:
        # Allow dictionary-style assignment of attributes
        setattr(self, key, value)


class _CustomToolCallAccess(OpenAIObject):
    def __contains__(self, key: str) -> bool:
        return hasattr(self, key)

    def get(self, key: str, default: object = None):
        return getattr(self, key, default)

    def __getitem__(self, key: str):
        return getattr(self, key)

    def __setitem__(self, key: str, value: object) -> None:
        setattr(self, key, value)


class ChatCompletionCustomToolCallPayload(_CustomToolCallAccess):
    name: str
    input: str


class ChatCompletionDeltaCustomToolCallPayload(_CustomToolCallAccess):
    name: str | None = None
    input: str | None = None


class ChatCompletionMessageCustomToolCall(_CustomToolCallAccess):
    id: str
    type: Literal["custom"] = "custom"
    custom: ChatCompletionCustomToolCallPayload


class ChatCompletionDeltaCustomToolCall(_CustomToolCallAccess):
    id: str | None = None
    type: str | None = None
    custom: ChatCompletionDeltaCustomToolCallPayload
    index: int


class ChatCompletionMessageToolCall(OpenAIObject):
    def __init__(
        self,
        function: dict | Function,
        id: str | None = None,
        type: str | None = None,
        **params,
    ) -> None:
        super().__init__(**params)
        if isinstance(function, dict):
            self.function = Function(**function)
        else:
            self.function = function

        if id is not None:
            self.id = id
        else:
            self.id = f"{uuid.uuid4()}"

        if type is not None:
            self.type = type
        else:
            self.type = "function"

    def __contains__(self, key: str) -> bool:
        # Define custom behavior for the 'in' operator
        return hasattr(self, key)

    def get(self, key: str, default: object = None):
        # Custom .get() method to access attributes with a default value if the attribute doesn't exist
        return getattr(self, key, default)

    def __getitem__(self, key: str):
        # Allow dictionary-style access to attributes
        return getattr(self, key)

    def __setitem__(self, key: str, value: object) -> None:
        # Allow dictionary-style assignment of attributes
        setattr(self, key, value)


def is_custom_tool_call_dict(tool_call: Mapping[str, Any]) -> bool:
    return tool_call.get("type") == "custom" or tool_call.get("custom") is not None


def is_custom_tool_fields(tool_type: object, function: object, custom: object) -> bool:
    return tool_type != "function" and not function and is_custom_tool_call_dict({"type": tool_type, "custom": custom})


def chat_completion_tool_call_from_dict(
    tool_call: Mapping[str, Any],
) -> "ChatCompletionMessageToolCall | ChatCompletionMessageCustomToolCall":
    if is_custom_tool_call_dict(tool_call):
        return ChatCompletionMessageCustomToolCall(
            **MappingProxyType({k: v for k, v in tool_call.items() if not (k in ("function", "type") and v is None)})
        )
    return ChatCompletionMessageToolCall(**tool_call)


from openai.types.chat.chat_completion_audio import ChatCompletionAudio


class ChatCompletionAudioResponse(ChatCompletionAudio):
    def __init__(
        self,
        data: str,
        expires_at: int,
        transcript: str,
        id: str | None = None,
        **params,
    ) -> None:
        if id is not None:
            id = id
        else:
            id = f"{uuid.uuid4()}"
        super().__init__(data=data, expires_at=expires_at, transcript=transcript, id=id, **params)

    def __contains__(self, key: str) -> bool:
        # Define custom behavior for the 'in' operator
        return hasattr(self, key)

    def get(self, key: str, default: object = None):
        # Custom .get() method to access attributes with a default value if the attribute doesn't exist
        return getattr(self, key, default)

    def __getitem__(self, key: str):
        # Allow dictionary-style access to attributes
        return getattr(self, key)

    def __setitem__(self, key: str, value: object) -> None:
        # Allow dictionary-style assignment of attributes
        setattr(self, key, value)


"""
Reference:
ChatCompletionMessage(content='This is a test', role='assistant', function_call=None, tool_calls=None))
"""


def add_provider_specific_fields(object: BaseModel, provider_specific_fields: dict[str, Any] | None) -> None:
    if not provider_specific_fields:  # set if provider_specific_fields is not empty
        return
    object.provider_specific_fields = provider_specific_fields  # rebind-ok: sets the field on the caller's model


def _merge_reasoning_alias(reasoning_content: str | None, reasoning: object) -> tuple[str | None, bool]:
    if reasoning is None:
        return reasoning_content, True
    if not isinstance(reasoning, str):
        return reasoning_content, False
    if reasoning_content:
        return reasoning_content, True
    return (reasoning if reasoning or reasoning_content is None else reasoning_content), True


class Message(SafeAttributeModel, OpenAIObject):
    content: str | None
    role: Literal["assistant", "user", "system", "tool", "function"]
    refusal: str | None = None
    tool_calls: list[ChatCompletionMessageToolCall | ChatCompletionMessageCustomToolCall] | None
    function_call: FunctionCall | None
    audio: ChatCompletionAudioResponse | None = None
    images: list[ImageURLListItem] | None = None
    reasoning_content: str | None = None
    thinking_blocks: list[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock] | None = None
    reasoning_items: list[ChatCompletionReasoningItem] | None = None
    provider_specific_fields: dict[str, Any] | None = Field(default=None)
    annotations: list[ChatCompletionAnnotation] | None = None

    def __init__(
        self,
        content: str | None = None,
        role: Literal["assistant", "user", "system", "tool", "function"] = "assistant",
        function_call=None,
        tool_calls: list | None = None,
        audio: ChatCompletionAudioResponse | None = None,
        images: list[ImageURLListItem] | None = None,
        provider_specific_fields: dict[str, Any] | None = None,
        reasoning_content: str | None = None,
        thinking_blocks: list[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock] | None = None,
        reasoning_items: list[ChatCompletionReasoningItem] | None = None,
        annotations: list[ChatCompletionAnnotation] | None = None,
        **params,
    ) -> None:
        resolved_reasoning_content, pop_reasoning = (
            _merge_reasoning_alias(reasoning_content, params["reasoning"])
            if "reasoning" in params
            else (reasoning_content, False)
        )
        if pop_reasoning:
            params.pop("reasoning")

        init_values: Final[dict[str, Any]] = {
            "content": content,
            "role": role or "assistant",  # handle null input
            "function_call": (FunctionCall(**function_call) if function_call is not None else None),
            "tool_calls": (
                [
                    (chat_completion_tool_call_from_dict(tool_call) if isinstance(tool_call, dict) else tool_call)
                    for tool_call in tool_calls
                ]
                if tool_calls is not None and len(tool_calls) > 0
                else None
            ),
        }

        if audio is not None:
            init_values["audio"] = audio

        if images is not None:
            init_values["images"] = images

        if thinking_blocks is not None:
            init_values["thinking_blocks"] = thinking_blocks

        if reasoning_items is not None:
            init_values["reasoning_items"] = reasoning_items

        if annotations is not None:
            init_values["annotations"] = annotations

        if resolved_reasoning_content is not None:
            init_values["reasoning_content"] = resolved_reasoning_content

        super().__init__(
            **init_values,
            **params,
        )

        if audio is None:
            # delete audio from self
            # OpenAI compatible APIs like mistral API will raise an error if audio is passed in
            if hasattr(self, "audio"):
                del self.audio

        if images is None and hasattr(self, "images"):
            del self.images

        if annotations is None:
            # ensure default response matches OpenAI spec
            # Some OpenAI compatible APIs raise an error if annotations are passed in
            if hasattr(self, "annotations"):
                del self.annotations

        if "refusal" not in params and hasattr(self, "refusal"):
            del self.refusal

        if resolved_reasoning_content is None:
            # ensure default response matches OpenAI spec
            if hasattr(self, "reasoning_content"):
                del self.reasoning_content

        if thinking_blocks is None:
            # ensure default response matches OpenAI spec
            if hasattr(self, "thinking_blocks"):
                del self.thinking_blocks

        if reasoning_items is None:
            # ensure default response matches OpenAI spec
            if hasattr(self, "reasoning_items"):
                del self.reasoning_items

        add_provider_specific_fields(self, provider_specific_fields)

    def get(self, key: str, default: object = None):
        # Custom .get() method to access attributes with a default value if the attribute doesn't exist
        return getattr(self, key, default)

    def __getitem__(self, key: str):
        # Allow dictionary-style access to attributes
        return getattr(self, key)

    def __setitem__(self, key: str, value: object) -> None:
        # Allow dictionary-style assignment of attributes
        setattr(self, key, value)

    def json(self, **kwargs: object):
        try:
            return self.model_dump()
        except Exception:
            # if using pydantic v1
            return self.dict()


class Delta(SafeAttributeModel, OpenAIObject):
    if TYPE_CHECKING:
        # Stored in __pydantic_extra__ at runtime (extra='allow'), set directly in
        # __init__ rather than via self.<attr> = .... Declared here only so type
        # checkers still see them as attributes for consumers that read delta.content
        # etc.; the runtime branch is skipped so pydantic does not treat them as fields.
        content: str | None
        role: str | None
        function_call: FunctionCall | None
        tool_calls: list[ChatCompletionDeltaToolCall | ChatCompletionDeltaCustomToolCall] | None
        audio: ChatCompletionAudioResponse | ChatCompletionAudioDelta | None
        images: list[ImageURLListItem] | None
        annotations: list[ChatCompletionAnnotation] | None

    reasoning_content: str | None = None
    thinking_blocks: list[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock] | None = None
    reasoning_items: list[ChatCompletionReasoningItem] | None = None
    provider_specific_fields: dict[str, Any] | None = Field(default=None)

    def __init__(
        self,
        content=None,
        role=None,
        function_call=None,
        tool_calls=None,
        audio: ChatCompletionAudioResponse | ChatCompletionAudioDelta | None = None,
        images: list[ImageURLListItem] | None = None,
        reasoning_content: str | None = None,
        thinking_blocks: list[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock] | None = None,
        reasoning_items: list[ChatCompletionReasoningItem] | None = None,
        annotations: list[ChatCompletionAnnotation] | None = None,
        **params,
    ) -> None:
        # Map 'reasoning' to 'reasoning_content' for providers that return
        # delta.reasoning (e.g., Cerebras, Groq gpt-oss, vLLM 0.10+ models).
        # Must be done before super().__init__ to prevent 'reasoning' from
        # leaking as an extra attribute on the parent model.
        resolved_reasoning_content, pop_reasoning = (
            _merge_reasoning_alias(reasoning_content, params["reasoning"])
            if "reasoning" in params
            else (reasoning_content, False)
        )
        if pop_reasoning:
            params.pop("reasoning")

        super().__init__(**params)
        add_provider_specific_fields(self, params.get("provider_specific_fields", {}))

        if function_call is not None and isinstance(function_call, dict):
            function_call = FunctionCall(**function_call)

        if tool_calls is not None and isinstance(tool_calls, (list, tuple)):
            coerced_tool_calls: list[ChatCompletionDeltaToolCall | ChatCompletionDeltaCustomToolCall] = []
            current_index = 0
            for tool_call in tool_calls:
                if isinstance(tool_call, dict):
                    if tool_call.get("index", None) is None:
                        tool_call["index"] = current_index
                        current_index += 1
                    if is_custom_tool_call_dict(tool_call):
                        coerced_tool_calls.append(
                            ChatCompletionDeltaCustomToolCall(
                                **MappingProxyType(
                                    {k: v for k, v in tool_call.items() if not (k == "function" and v is None)}
                                )
                            )
                        )
                    else:
                        if tool_call.get("type", None) is None:
                            tool_call["type"] = "function"
                        coerced_tool_calls.append(ChatCompletionDeltaToolCall(**tool_call))
                elif isinstance(tool_call, (ChatCompletionDeltaToolCall, ChatCompletionDeltaCustomToolCall)):
                    coerced_tool_calls.append(tool_call)
            tool_calls = coerced_tool_calls

        # Build the per-chunk state directly instead of round-tripping every
        # field through pydantic's __setattr__/__delattr__ (the dominant
        # streaming cost). These keys are not declared model fields, so they
        # live in __pydantic_extra__; the slow path set each of content, role,
        # function_call, tool_calls, audio, images and annotations (marking them
        # in __pydantic_fields_set__) and then deleted the ones OpenAI omits.
        extra = self.__pydantic_extra__
        if extra is None:  # pragma: no cover - extra='allow' guarantees a dict
            extra = self.__pydantic_extra__ = {}
        fields_set: Final = self.__pydantic_fields_set__
        fields_set.update(
            (
                "content",
                "role",
                "function_call",
                "tool_calls",
                "audio",
                "images",
                "annotations",
            )
        )
        extra["content"] = content
        extra["role"] = role
        extra["function_call"] = function_call
        extra["tool_calls"] = tool_calls
        extra["audio"] = audio
        if images is not None and len(images) > 0:
            extra["images"] = images
        if annotations is not None:
            extra["annotations"] = annotations

        if resolved_reasoning_content is not None:
            self.reasoning_content = resolved_reasoning_content
        else:
            # ensure default response matches OpenAI spec
            del self.reasoning_content

        if thinking_blocks is not None:
            self.thinking_blocks = thinking_blocks
        else:
            # ensure default response matches OpenAI spec
            del self.thinking_blocks

        if reasoning_items is not None:
            self.reasoning_items = reasoning_items
        else:
            # ensure default response matches OpenAI spec
            if hasattr(self, "reasoning_items"):
                del self.reasoning_items

    def __contains__(self, key: str) -> bool:
        # Define custom behavior for the 'in' operator
        return hasattr(self, key)

    def get(self, key: str, default: object = None):
        # Custom .get() method to access attributes with a default value if the attribute doesn't exist
        return getattr(self, key, default)

    def __getitem__(self, key: str):
        # Allow dictionary-style access to attributes
        return getattr(self, key)

    def __setitem__(self, key: str, value: object) -> None:
        # Allow dictionary-style assignment of attributes
        setattr(self, key, value)


class Choices(SafeAttributeModel, OpenAIObject):
    finish_reason: OpenAIChatCompletionFinishReason
    index: int
    message: Message
    logprobs: ChoiceLogprobs | Any | None = None

    provider_specific_fields: dict[str, Any] | None = Field(default=None)

    def __init__(
        self,
        finish_reason=None,
        index=0,
        message: Message | dict | None = None,
        logprobs: ChoiceLogprobs | dict | Any | None = None,
        enhancements=None,
        provider_specific_fields: dict[str, Any] | None = None,
        **params: object,
    ) -> None:
        if finish_reason is not None:
            mapped: Final = map_finish_reason(finish_reason)
            params["finish_reason"] = mapped
            if finish_reason != mapped:
                provider_specific_fields = dict(provider_specific_fields) if provider_specific_fields else {}
                provider_specific_fields["native_finish_reason"] = finish_reason
        else:
            params["finish_reason"] = "stop"
        if index is not None:
            params["index"] = index
        else:
            params["index"] = 0
        if message is None:
            params["message"] = Message()
        else:
            if isinstance(message, Message):
                params["message"] = message
            elif isinstance(message, dict):
                params["message"] = Message(**message)
            elif isinstance(message, BaseModel):
                # Normalize provider/OpenAI SDK message models into LiteLLM's Message type.
                dump: Final = message.model_dump() if hasattr(message, "model_dump") else message.dict()
                params["message"] = Message(**dump)
        if logprobs is not None:
            if isinstance(logprobs, dict):
                params["logprobs"] = CHOICE_LOGPROBS_OR_JSON.validate_python(logprobs)
            else:
                params["logprobs"] = logprobs
        else:
            params["logprobs"] = None
        super().__init__(**params)

        if enhancements is not None:
            self.enhancements = enhancements

        self.provider_specific_fields = provider_specific_fields

        if self.logprobs is None:
            del self.logprobs
        if self.provider_specific_fields is None:
            del self.provider_specific_fields

    def __contains__(self, key: str) -> bool:
        # Define custom behavior for the 'in' operator
        return hasattr(self, key)

    def get(self, key: str, default: object = None):
        # Custom .get() method to access attributes with a default value if the attribute doesn't exist
        return getattr(self, key, default)

    def __getitem__(self, key: str):
        # Allow dictionary-style access to attributes
        return getattr(self, key)

    def __setitem__(self, key: str, value: object) -> None:
        # Allow dictionary-style assignment of attributes
        setattr(self, key, value)


def text_tokens_without_nested_reasoning(
    completion_tokens: int,
    text_tokens: int,
    reasoning_tokens: int,
    other_modality_tokens: int,
) -> int:
    reported_total: Final = text_tokens + reasoning_tokens + other_modality_tokens
    nested_reasoning_tokens: Final = min(reasoning_tokens, text_tokens, max(reported_total - completion_tokens, 0))
    return text_tokens - nested_reasoning_tokens


class CompletionTokensDetailsWrapper(CompletionTokensDetails):  # wrapper for older openai versions
    model_config = ConfigDict(defer_build=False)

    text_tokens: int | None = None
    """Text tokens generated by the model."""

    image_tokens: int | None = None
    """Image tokens generated by the model."""

    video_tokens: int | None = None
    """Video tokens generated by the model."""


class CacheCreationTokenDetails(LiteLLMBaseModel):
    ephemeral_5m_input_tokens: int | None = None
    ephemeral_30m_input_tokens: int | None = None
    ephemeral_1h_input_tokens: int | None = None
    ephemeral_12h_input_tokens: int | None = None


def _nested_cache_creation_token_details(nested: object) -> CacheCreationTokenDetails | None:
    if not isinstance(nested, Mapping):
        return None
    try:
        return CacheCreationTokenDetails.model_validate(nested)
    except ValidationError:
        return None


class PromptTokensDetailsWrapper(
    SafeAttributeModel, PromptTokensDetails
):  # extends with image generation fields (text_tokens, image_tokens)
    model_config = ConfigDict(defer_build=False)

    text_tokens: int | None = None
    """Text tokens sent to the model."""

    image_tokens: int | None = None
    """Image tokens sent to the model."""

    video_tokens: int | None = None
    """Video tokens sent to the model."""

    web_search_requests: int | None = None
    """Number of web search requests made by the tool call. Used for Anthropic to calculate web search cost."""

    google_maps_grounding_requests: int | None = None
    """Number of Grounding with Google Maps requests made by the tool call. Used for Gemini to calculate Maps cost."""

    tool_use_tokens: int | None = None
    """Prompt tokens consumed by server-side tool use (e.g. Gemini grounding via googleSearch)."""

    initial_prompt_tokens: int | None = None
    """The first hop's prompt tokens on a Gemini long decode, the real context size when prompt_tokens sums every hop."""

    character_count: int | None = None
    """Character count sent to the model. Used for Vertex AI multimodal embeddings."""

    image_count: int | None = None
    """Number of images sent to the model. Used for Vertex AI multimodal embeddings."""

    video_length_seconds: float | None = None
    """Length of videos sent to the model. Used for Vertex AI multimodal embeddings."""

    audio_length_seconds: float | None = None
    """Length of audio sent to the model. Used for multimodal embeddings priced per audio-second."""

    query_count: int | None = None
    """Number of billable requests sent to the model. Used for embeddings priced per request, such as Bedrock Marengo."""

    cache_write_tokens: int | None = None
    """Number of cache write (creation) tokens sent to the model. OpenAI naming (prompt_tokens_details.cache_write_tokens); this is the canonical field."""

    cache_creation_tokens: int | None = None
    """Number of cache creation tokens sent to the model. Anthropic/Bedrock naming; kept in sync with cache_write_tokens (assigning either mirrors to the other)."""

    cache_creation_token_details: CacheCreationTokenDetails | None = None
    """Details of cache creation tokens sent to the model. Used for tracking 5m/1h cache creation tokens for Anthropic prompt caching."""

    cached_tokens_details: CachedTokensDetails | None = None
    """Details of cached (cache-hit) tokens sent to the model. OpenAI realtime naming; carries the per-modality cache-read split."""
    cache_type: str | None = None
    """Provider-reported cache mode. DashScope returns ``ephemeral`` for explicit Qwen Context Cache requests."""

    @field_validator("cache_type", mode="before")
    @classmethod
    def _drop_non_string_cache_type(cls, value: object) -> str | None:
        return value if isinstance(value, str) else None

    def __setattr__(self, name: str, value: object) -> None:
        super().__setattr__(name, value)
        if name == "cache_write_tokens":
            super().__setattr__("cache_creation_tokens", value)
        elif name == "cache_creation_tokens":
            super().__setattr__("cache_write_tokens", value)

    def __init__(self, *args: object, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        extra_fields: Final = self.model_extra
        nested_cache_creation_input_tokens: Final = (
            extra_fields.get("cache_creation_input_tokens") if extra_fields is not None else None
        )
        self.cache_write_tokens = (
            self.cache_write_tokens
            if self.cache_write_tokens is not None
            else (
                self.cache_creation_tokens
                if self.cache_creation_tokens is not None
                else (
                    nested_cache_creation_input_tokens if isinstance(nested_cache_creation_input_tokens, int) else None
                )
            )
        )
        if self.cache_creation_token_details is None and extra_fields is not None:
            self.cache_creation_token_details = _nested_cache_creation_token_details(extra_fields.get("cache_creation"))
        if self.character_count is None:
            del self.character_count
        if self.image_count is None:
            del self.image_count
        if self.video_length_seconds is None:
            del self.video_length_seconds
        if self.audio_length_seconds is None:
            del self.audio_length_seconds
        if self.query_count is None:
            del self.query_count
        if self.web_search_requests is None:
            del self.web_search_requests
        if self.google_maps_grounding_requests is None:
            del self.google_maps_grounding_requests
        if self.tool_use_tokens is None:
            del self.tool_use_tokens
        if self.cache_write_tokens is None:
            del self.cache_write_tokens
        if self.cache_creation_tokens is None:
            del self.cache_creation_tokens
        if self.cache_creation_token_details is None:
            del self.cache_creation_token_details
        if self.cached_tokens_details is None:
            del self.cached_tokens_details
        if self.cache_type is None:
            del self.cache_type


class ServerToolUse(LiteLLMBaseModel):
    web_search_requests: int | None = None
    tool_search_requests: int | None = None
    browser_open_requests: int | None = None

    def __getitem__(self, key: str) -> int | None:
        if key not in self.__class__.model_fields:
            raise KeyError(key)
        return getattr(self, key)


_COST_BREAKDOWN_ADAPTER: Final = TypeAdapter(Mapping[object, object])


def _is_non_finite_float(value: object) -> bool:
    return isinstance(value, float) and not math.isfinite(value)


def _carries_non_finite_number(cost: object) -> bool:
    if not isinstance(cost, Mapping):
        return _is_non_finite_float(cost)
    return any(_is_non_finite_float(member) for member in _COST_BREAKDOWN_ADAPTER.validate_python(cost).values())


def _with_cache_creation_split(
    details: PromptTokensDetailsWrapper | None, split: CacheCreationTokenDetails | None
) -> PromptTokensDetailsWrapper | None:
    if split is None:
        return details
    return (details or PromptTokensDetailsWrapper()).model_copy(update={"cache_creation_token_details": split})


class Usage(SafeAttributeModel, CompletionUsage):
    model_config = ConfigDict(defer_build=False)

    _cache_creation_input_tokens: int = PrivateAttr(
        0
    )  # hidden param for prompt caching. Might change, once openai introduces their equivalent.
    _cache_read_input_tokens: int = PrivateAttr(
        0
    )  # hidden param for prompt caching. Might change, once openai introduces their equivalent.
    _dropped_non_finite_cost: bool = PrivateAttr(False)

    server_tool_use: ServerToolUse | None = None
    cost: float | None = None

    completion_tokens_details: CompletionTokensDetailsWrapper | None = None
    """Breakdown of tokens used in a completion."""

    prompt_tokens_details: PromptTokensDetailsWrapper | None = None
    """Breakdown of tokens used in the prompt."""

    def __init__(
        self,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        total_tokens: int | None = None,
        reasoning_tokens: int | None = None,
        prompt_tokens_details: PromptTokensDetailsWrapper | PromptTokensDetails | dict | None = None,
        completion_tokens_details: CompletionTokensDetailsWrapper | dict | None = None,
        server_tool_use: ServerToolUse | dict | None = None,
        cost: float | None = None,
        **params: object,
    ) -> None:
        # handle reasoning_tokens
        _completion_tokens_details: CompletionTokensDetailsWrapper | None = None

        # First, handle existing completion_tokens_details
        if completion_tokens_details:
            if isinstance(completion_tokens_details, dict):
                _completion_tokens_details = CompletionTokensDetailsWrapper(**completion_tokens_details)
            elif isinstance(completion_tokens_details, CompletionTokensDetails):
                _completion_tokens_details = completion_tokens_details

        # Handle reasoning_tokens and auto-calculate text_tokens if needed
        if reasoning_tokens:
            # Ensure we have a details object to work with
            if _completion_tokens_details is None:
                _completion_tokens_details = CompletionTokensDetailsWrapper()

            # Set reasoning_tokens if not already set by provider
            if _completion_tokens_details.reasoning_tokens is None:
                _completion_tokens_details.reasoning_tokens = reasoning_tokens

            # Auto-calculate text_tokens only if provider didn't set it explicitly
            # Formula: text_tokens = completion_tokens - reasoning_tokens - image_tokens - audio_tokens
            if _completion_tokens_details.text_tokens is None and completion_tokens is not None:
                calculated_text_tokens = completion_tokens - reasoning_tokens

                # Subtract other modality tokens if present
                if _completion_tokens_details.image_tokens:
                    calculated_text_tokens -= _completion_tokens_details.image_tokens
                if _completion_tokens_details.audio_tokens:
                    calculated_text_tokens -= _completion_tokens_details.audio_tokens

                # Prevent negative token counts from inconsistent data
                _completion_tokens_details.text_tokens = max(0, calculated_text_tokens)

        # handle prompt_tokens_details
        _prompt_tokens_details: PromptTokensDetailsWrapper | None = None

        # guarantee prompt_token_details is always a PromptTokensDetailsWrapper
        if prompt_tokens_details:
            if isinstance(prompt_tokens_details, dict):
                _prompt_tokens_details = PromptTokensDetailsWrapper(**prompt_tokens_details)
            elif isinstance(prompt_tokens_details, PromptTokensDetails):
                _prompt_tokens_details = PromptTokensDetailsWrapper(**prompt_tokens_details.model_dump())
            elif isinstance(prompt_tokens_details, PromptTokensDetailsWrapper):
                _prompt_tokens_details = prompt_tokens_details

        ## DEEPSEEK MAPPING ##
        if "prompt_cache_hit_tokens" in params and isinstance(params["prompt_cache_hit_tokens"], int):
            if _prompt_tokens_details is None:
                _prompt_tokens_details = PromptTokensDetailsWrapper(cached_tokens=params["prompt_cache_hit_tokens"])
            else:
                _prompt_tokens_details.cached_tokens = params["prompt_cache_hit_tokens"]

        ## ANTHROPIC MAPPING ##
        if "cache_read_input_tokens" in params and isinstance(params["cache_read_input_tokens"], int):
            if _prompt_tokens_details is None:
                _prompt_tokens_details = PromptTokensDetailsWrapper(cached_tokens=params["cache_read_input_tokens"])
            else:
                _prompt_tokens_details.cached_tokens = params["cache_read_input_tokens"]

        if "cache_creation_input_tokens" in params and isinstance(params["cache_creation_input_tokens"], int):
            if _prompt_tokens_details is None:
                _prompt_tokens_details = PromptTokensDetailsWrapper(
                    cache_write_tokens=params["cache_creation_input_tokens"]
                )
            else:
                _prompt_tokens_details.cache_write_tokens = params["cache_creation_input_tokens"]

        prompt_tokens_details_with_split: Final = _with_cache_creation_split(
            _prompt_tokens_details, _nested_cache_creation_token_details(params.get("cache_creation"))
        )

        super().__init__(
            prompt_tokens=prompt_tokens or 0,
            completion_tokens=completion_tokens or 0,
            total_tokens=total_tokens or 0,
            completion_tokens_details=_completion_tokens_details or None,
            prompt_tokens_details=prompt_tokens_details_with_split or None,
        )

        if isinstance(server_tool_use, dict):
            server_tool_use = ServerToolUse(**server_tool_use)

        if server_tool_use is not None:
            self.server_tool_use = server_tool_use
        else:  # maintain openai compatibility in usage object if possible
            del self.server_tool_use

        dropped_non_finite_cost: Final = cost is not None and _carries_non_finite_number(cost)
        if cost is None:
            del self.cost
        elif dropped_non_finite_cost:
            verbose_logger.warning("Dropping a non-finite provider usage cost")
            del self.cost
        else:
            self.cost = cost

        ## ANTHROPIC MAPPING ##
        if "cache_creation_input_tokens" in params and isinstance(params["cache_creation_input_tokens"], int):
            self._cache_creation_input_tokens = params["cache_creation_input_tokens"]

        if "cache_read_input_tokens" in params and isinstance(params["cache_read_input_tokens"], int):
            self._cache_read_input_tokens = params["cache_read_input_tokens"]

        ## DEEPSEEK MAPPING ##
        if "prompt_cache_hit_tokens" in params and isinstance(params["prompt_cache_hit_tokens"], int):
            self._cache_read_input_tokens = params["prompt_cache_hit_tokens"]

        for k, v in params.items():
            setattr(self, k, v)
        self._dropped_non_finite_cost = dropped_non_finite_cost

    @staticmethod
    def dropped_non_finite_cost(usage: "Usage") -> bool:
        return usage._dropped_non_finite_cost

    def __contains__(self, key: str) -> bool:
        # Define custom behavior for the 'in' operator
        return hasattr(self, key)

    def get(self, key: str, default: object = None):
        # Custom .get() method to access attributes with a default value if the attribute doesn't exist
        return getattr(self, key, default)

    def __getitem__(self, key: str):
        # Allow dictionary-style access to attributes
        return getattr(self, key)

    def __setitem__(self, key: str, value: object) -> None:
        # Allow dictionary-style assignment of attributes
        setattr(self, key, value)


class UnreportedUsage(Usage):
    pass


class StreamingChoices(OpenAIObject):
    if TYPE_CHECKING:
        finish_reason: str | None
        index: int
        delta: Delta
        enhancements: object
        logprobs: ChoiceLogprobs | JsonValue

    def __init__(
        self,
        finish_reason=None,
        index=0,
        delta: Delta | None = None,
        logprobs=None,
        enhancements=None,
        **params: object,
    ) -> None:
        # Fix Perplexity return both delta and message cause OpenWebUI repect text
        # https://github.com/BerriAI/litellm/issues/8455
        params.pop("message", None)
        super().__init__(**params)
        set_extra_attribute(self, "finish_reason", map_finish_reason(finish_reason) if finish_reason else None)
        set_extra_attribute(self, "index", index)
        if delta is not None:
            if isinstance(delta, Delta):
                set_extra_attribute(self, "delta", delta)
            elif isinstance(delta, dict):
                set_extra_attribute(self, "delta", Delta(**delta))
        else:
            set_extra_attribute(self, "delta", Delta())
        if enhancements is not None:
            set_extra_attribute(self, "enhancements", enhancements)

        if isinstance(logprobs, (dict, BaseModel)):
            set_extra_attribute(self, "logprobs", CHOICE_LOGPROBS_OR_JSON.validate_python(logprobs))
        else:
            set_extra_attribute(self, "logprobs", logprobs)

    def __contains__(self, key: str) -> bool:
        # Define custom behavior for the 'in' operator
        return hasattr(self, key)

    def get(self, key: str, default: object = None):
        # Custom .get() method to access attributes with a default value if the attribute doesn't exist
        return getattr(self, key, default)

    def __getitem__(self, key: str):
        # Allow dictionary-style access to attributes
        return getattr(self, key)

    def __setitem__(self, key: str, value: object) -> None:
        # Allow dictionary-style assignment of attributes
        setattr(self, key, value)


class StreamingChatCompletionChunk(OpenAIChatCompletionChunk):
    def __init__(self, **kwargs) -> None:
        new_choices: Final = []
        for choice in kwargs["choices"]:
            new_choice = StreamingChoices(**choice).model_dump()
            new_choices.append(new_choice)
        kwargs["choices"] = new_choices

        super().__init__(**kwargs)


class ModelResponseBase(OpenAIObject):
    id: str
    """A unique identifier for the completion."""

    created: int
    """The Unix timestamp (in seconds) of when the completion was created."""

    model: str | None = None
    """The model used for completion."""

    object: str
    """The object type, which is always "text_completion" """

    system_fingerprint: str | None = None
    """This fingerprint represents the backend configuration that the model runs with.

    Can be used in conjunction with the `seed` request parameter to understand when
    backend changes have been made that might impact determinism.
    """

    _hidden_params: dict = {}

    @property
    def hidden_params(self) -> dict[str, object]:  # mutable-ok: API requires mutation
        private: Final = self.__pydantic_private__
        if private is None or "_hidden_params" not in private:
            return self._hidden_params
        return private["_hidden_params"]

    @hidden_params.setter
    def hidden_params(self, hidden_params: dict[str, object]) -> None:  # mutable-ok: API requires mutation
        self._hidden_params = hidden_params

    _response_headers: dict | None = None

    def set_provider_response_headers(self, headers: httpx.Headers) -> None:
        """Surface a provider's raw response headers to the caller as `llm_provider-*` headers."""
        self._hidden_params["additional_headers"] = process_response_headers(headers)

    def model_dump(self, **kwargs: object):
        """Default to exclude_unset to avoid Pydantic serializer warnings for OpenAIObject-derived types."""
        if "exclude_unset" not in kwargs and "exclude_none" not in kwargs:
            kwargs["exclude_unset"] = True
        return super().model_dump(**kwargs)


class ModelResponseStream(ModelResponseBase):
    choices: list[StreamingChoices]
    provider_specific_fields: dict[str, Any] | None = Field(default=None)

    def __init__(
        self,
        choices: list[StreamingChoices] | StreamingChoices | dict | BaseModel | None = None,
        id: str | None = None,
        created: int | None = None,
        provider_specific_fields: dict[str, Any] | None = None,
        **kwargs,
    ) -> None:
        choice_list: Final = [choices] if isinstance(choices, (dict, BaseModel)) else choices
        if isinstance(choice_list, list):
            new_choices: Final = []
            for choice in choice_list:
                _new_choice = None
                if isinstance(choice, StreamingChoices):
                    _new_choice = choice
                elif isinstance(choice, dict):
                    _new_choice = StreamingChoices(**choice)
                elif isinstance(choice, BaseModel):
                    _new_choice = StreamingChoices(**choice.model_dump())
                new_choices.append(_new_choice)
            kwargs["choices"] = new_choices
        else:
            kwargs["choices"] = [StreamingChoices()]

        if id is None:
            id = generate_id()
        else:
            id = id
        if created is None:
            created = int(time.time())
        else:
            created = created

        usage_to_set = None
        if "usage" in kwargs and kwargs["usage"] is not None:
            if isinstance(kwargs["usage"], dict):
                usage_to_set = Usage(**kwargs["usage"])
                kwargs["usage"] = usage_to_set
            elif isinstance(kwargs["usage"], BaseModel):
                dump: Final = (
                    kwargs["usage"].model_dump() if hasattr(kwargs["usage"], "model_dump") else kwargs["usage"].dict()
                )
                usage_to_set = Usage(**dump)
                kwargs["usage"] = usage_to_set

        kwargs["id"] = id
        kwargs["created"] = created
        kwargs["object"] = "chat.completion.chunk"
        kwargs["provider_specific_fields"] = provider_specific_fields

        super().__init__(**kwargs)

        if usage_to_set is not None:
            self.usage = usage_to_set

    def __contains__(self, key: str) -> bool:
        # Define custom behavior for the 'in' operator
        return hasattr(self, key)

    def get(self, key: str, default: object = None):
        # Custom .get() method to access attributes with a default value if the attribute doesn't exist
        return getattr(self, key, default)

    def __getitem__(self, key: str):
        # Allow dictionary-style access to attributes
        return getattr(self, key)

    def json(self, **kwargs: object):
        try:
            return self.model_dump()
        except Exception:
            # if using pydantic v1
            return self.dict()


def _normalize_model_response_usage(usage: Mapping[str, object] | BaseModel) -> Usage:
    if isinstance(usage, dict):
        return Usage(**usage)
    dump: Final = usage.model_dump() if hasattr(usage, "model_dump") else usage.dict()
    return Usage(**dump)


class _UnsetSystemFingerprint:
    __slots__ = ()


_UNSET_SYSTEM_FINGERPRINT: Final = _UnsetSystemFingerprint()


class ModelResponse(ModelResponseBase):
    choices: list[Choices]
    """The list of completion choices the model generated for the input prompt."""

    def __init__(
        self,
        id=None,
        choices=None,
        created=None,
        model=None,
        object=None,
        system_fingerprint=_UNSET_SYSTEM_FINGERPRINT,
        usage=None,
        stream=None,
        stream_options=None,
        response_ms=None,
        hidden_params=None,
        _response_headers=None,
        **params,
    ) -> None:
        object = "chat.completion"
        if choices is not None and isinstance(choices, list):
            new_choices: Final = []
            for choice in choices:
                if isinstance(choice, Choices):
                    _new_choice = choice
                elif isinstance(choice, dict):
                    _new_choice = Choices(**choice)
                elif isinstance(choice, BaseModel):
                    dump = choice.model_dump() if hasattr(choice, "model_dump") else choice.dict()
                    _new_choice = Choices(**dump)
                else:
                    _new_choice = choice
                new_choices.append(_new_choice)
            choices = new_choices
        else:
            choices = [Choices()]
        if id is None:
            id = generate_id()
        else:
            id = id
        if created is None:
            created = int(time.time())
        else:
            created = created
        model = model
        if usage is not None:
            if isinstance(usage, dict | BaseModel):
                usage = _normalize_model_response_usage(usage)
        elif stream is None or stream is False:
            usage = None  # avoid constructing throwaway Usage; set by convert_to_model_response_object
        if hidden_params:
            self._hidden_params = hidden_params

        if _response_headers:
            self._response_headers = _response_headers

        init_values: Final = {
            "id": id,
            "choices": choices,
            "created": created,
            "model": model,
            "object": object,
        }

        if usage is not None:
            init_values["usage"] = usage
        if system_fingerprint is not _UNSET_SYSTEM_FINGERPRINT:
            init_values["system_fingerprint"] = system_fingerprint

        super().__init__(
            **init_values,
            **params,
        )

    def __contains__(self, key: str) -> bool:
        # Define custom behavior for the 'in' operator
        return hasattr(self, key)

    def get(self, key: str, default: object = None):
        # Custom .get() method to access attributes with a default value if the attribute doesn't exist
        return getattr(self, key, default)

    def __getitem__(self, key: str):
        # Allow dictionary-style access to attributes
        return getattr(self, key)

    def json(self, **kwargs: object):
        try:
            return self.model_dump()
        except Exception:
            # if using pydantic v1
            return self.dict()


class Embedding(OpenAIObject):
    embedding: list | str = []
    index: int
    object: Literal["embedding"]

    def get(self, key: str, default: object = None):
        # Custom .get() method to access attributes with a default value if the attribute doesn't exist
        return getattr(self, key, default)

    def __getitem__(self, key: str):
        # Allow dictionary-style access to attributes
        return getattr(self, key)

    def __setitem__(self, key: str, value: object) -> None:
        # Allow dictionary-style assignment of attributes
        setattr(self, key, value)


_ITEM_USAGE: Final = TypeAdapter(tuple[Usage, ...], config=ConfigDict(strict=True))


class EmbeddingResponse(OpenAIObject):
    model: str | None = None
    """The model used for embedding."""

    data: list
    """The actual embedding value"""

    object: Literal["list"]
    """The object type, which is always "list" """

    usage: Usage | None = None
    """Usage statistics for the embedding request."""

    _hidden_params: dict = {}

    @property
    def hidden_params(self) -> dict[str, object]:  # mutable-ok: API requires mutation
        return self._hidden_params

    @hidden_params.setter
    def hidden_params(self, hidden_params: dict[str, object]) -> None:  # mutable-ok: API requires mutation
        self._hidden_params = hidden_params

    _response_headers: dict | None = None
    _response_ms: float | None = None
    _item_usage: tuple[Usage, ...] = ()

    @property
    def item_usage(self) -> tuple[Usage, ...]:
        return self._item_usage

    def __init__(
        self,
        model: str | None = None,
        usage: Usage | None = None,
        response_ms=None,
        data: list | list[Embedding] | None = None,
        hidden_params=None,
        _response_headers=None,
        item_usage: tuple[Usage, ...] = (),
        **params,
    ) -> None:
        object: Final = "list"
        if response_ms:
            _response_ms = response_ms
        else:
            _response_ms = None
        if data:
            data = data
        else:
            data = []

        if usage:
            usage = usage
        else:
            usage = Usage()

        if _response_headers:
            self._response_headers = _response_headers

        model = model
        super().__init__(model=model, object=object, data=data, usage=usage)

        if hidden_params:
            self._hidden_params = hidden_params
        self._item_usage = EmbeddingResponse._typed_item_usage(item_usage)

    @staticmethod
    def _typed_item_usage(value: object) -> tuple[Usage, ...]:
        try:
            return _ITEM_USAGE.validate_python(value)
        except ValidationError:
            return ()

    def __contains__(self, key: str) -> bool:
        # Define custom behavior for the 'in' operator
        return hasattr(self, key)

    def get(self, key: str, default: object = None):
        # Custom .get() method to access attributes with a default value if the attribute doesn't exist
        return getattr(self, key, default)

    def __getitem__(self, key: str):
        # Allow dictionary-style access to attributes
        return getattr(self, key)

    def __setitem__(self, key: str, value: object) -> None:
        # Allow dictionary-style assignment of attributes
        setattr(self, key, value)

    def json(self, **kwargs: object):
        try:
            return self.model_dump()
        except Exception:
            # if using pydantic v1
            return self.dict()


class Logprobs(OpenAIObject):
    text_offset: list[int] | None
    token_logprobs: list[float | None] | None
    tokens: list[str] | None
    top_logprobs: list[dict[str, float] | None] | None


class TextChoices(OpenAIObject):
    def __init__(self, finish_reason=None, index=0, text=None, logprobs=None, **params) -> None:
        super().__init__(**params)
        if finish_reason:
            self.finish_reason = map_finish_reason(finish_reason)
        else:
            self.finish_reason = None
        self.index = index
        if text is not None:
            self.text = text
        else:
            self.text = None
        if logprobs is None:
            self.logprobs = None
        else:
            if isinstance(logprobs, dict):
                self.logprobs = Logprobs(**logprobs)
            else:
                self.logprobs = logprobs

    def __contains__(self, key: str) -> bool:
        # Define custom behavior for the 'in' operator
        return hasattr(self, key)

    def get(self, key: str, default: object = None):
        # Custom .get() method to access attributes with a default value if the attribute doesn't exist
        return getattr(self, key, default)

    def __getitem__(self, key: str):
        # Allow dictionary-style access to attributes
        return getattr(self, key)

    def __setitem__(self, key: str, value: object) -> None:
        # Allow dictionary-style assignment of attributes
        setattr(self, key, value)

    def json(self, **kwargs: object):
        try:
            return self.model_dump()
        except Exception:
            # if using pydantic v1
            return self.dict()


def _as_streaming_text_choice(choice: object) -> TextChoices | None:
    if isinstance(choice, TextChoices):
        return choice.model_copy()
    if isinstance(choice, CompletionChoice):
        return TextChoices(**choice.model_dump())
    if not isinstance(choice, dict):
        return None
    if "text" not in choice and ("delta" in choice or "message" in choice):
        return None
    try:
        return TextChoices(**choice)
    except ValidationError:
        return TextChoices(**{**choice, "logprobs": None})


def _streaming_text_choices(choices: object) -> Sequence[TextChoices]:
    if not isinstance(choices, list | tuple):
        return [TextChoices()]
    text_choices: Final = [
        text_choice for text_choice in map(_as_streaming_text_choice, choices) if text_choice is not None
    ]
    return text_choices or [TextChoices()]


class TextCompletionResponse(OpenAIObject):
    """
    {
        "id": response["id"],
        "object": "text_completion",
        "created": response["created"],
        "model": response["model"],
        "choices": [
        {
            "text": response["choices"][0]["message"]["content"],
            "index": response["choices"][0]["index"],
            "logprobs": transformed_logprobs,
            "finish_reason": response["choices"][0]["finish_reason"]
        }
        ],
        "usage": response["usage"]
    }
    """

    id: str
    object: str
    created: int
    model: str | None
    choices: list[TextChoices]
    usage: Usage | None
    _response_ms: int | None = None
    _hidden_params: HiddenParams

    @property
    def hidden_params(self) -> HiddenParams:
        return self._hidden_params

    @hidden_params.setter
    def hidden_params(self, hidden_params: HiddenParams) -> None:
        self._hidden_params = hidden_params

    def __init__(
        self,
        id=None,
        choices=None,
        created=None,
        model=None,
        usage=None,
        stream=False,
        response_ms=None,
        object=None,
        **params,
    ) -> None:
        if stream:
            object = "text_completion.chunk"
            choices = _streaming_text_choices(choices)
        else:
            object = "text_completion"
            if choices is not None and isinstance(choices, list):
                new_choices: Final = []
                for choice in choices:
                    _new_choice = None
                    if isinstance(choice, TextChoices):
                        _new_choice = choice
                    elif isinstance(choice, dict):
                        _new_choice = TextChoices(**choice)
                    new_choices.append(_new_choice)
                choices = new_choices
            else:
                choices = [TextChoices()]
        if object is not None:
            object = object
        if id is None:
            id = generate_id()
        else:
            id = id
        if created is None:
            created = int(time.time())
        else:
            created = created

        model = model
        if usage:
            usage = usage
        else:
            usage = Usage()

        super().__init__(
            id=id,
            object=object,
            created=created,
            model=model,
            choices=choices,
            usage=usage,
            **params,
        )

        if response_ms:
            self._response_ms = response_ms
        else:
            self._response_ms = None
        self._hidden_params = HiddenParams()

    def __contains__(self, key: str) -> bool:
        # Define custom behavior for the 'in' operator
        return hasattr(self, key)

    def get(self, key: str, default: object = None):
        # Custom .get() method to access attributes with a default value if the attribute doesn't exist
        return getattr(self, key, default)

    def __getitem__(self, key: str):
        # Allow dictionary-style access to attributes
        return getattr(self, key)

    def __setitem__(self, key: str, value: object) -> None:
        # Allow dictionary-style assignment of attributes
        setattr(self, key, value)


from openai.types.images_response import Image as OpenAIImage


class ImageObject(OpenAIImage):
    """
    Represents the url or the content of an image generated by the OpenAI API.

    Attributes:
    b64_json: The base64-encoded JSON of the generated image, if response_format is b64_json.
    url: The URL of the generated image, if response_format is url (default).
    revised_prompt: The prompt that was used to generate the image, if there was any revision to the prompt.
    provider_specific_fields: Provider-specific fields not part of OpenAI spec.

    https://platform.openai.com/docs/api-reference/images/object
    """

    b64_json: str | None = None
    url: str | None = None
    revised_prompt: str | None = None
    provider_specific_fields: dict[str, Any] | None = None

    def __init__(
        self,
        b64_json=None,
        url=None,
        revised_prompt=None,
        provider_specific_fields=None,
        **kwargs,
    ) -> None:
        super().__init__(b64_json=b64_json, url=url, revised_prompt=revised_prompt)
        if provider_specific_fields:
            self.provider_specific_fields = provider_specific_fields

    def __contains__(self, key: str) -> bool:
        # Define custom behavior for the 'in' operator
        return hasattr(self, key)

    def get(self, key: str, default: object = None):
        # Custom .get() method to access attributes with a default value if the attribute doesn't exist
        return getattr(self, key, default)

    def __getitem__(self, key: str):
        # Allow dictionary-style access to attributes
        return getattr(self, key)

    def __setitem__(self, key: str, value: object) -> None:
        # Allow dictionary-style assignment of attributes
        setattr(self, key, value)

    def json(self, **kwargs: object):
        try:
            return self.model_dump()
        except Exception:
            # if using pydantic v1
            return self.dict()


class ImageSVGUsage(BaseModel):
    model_config = ConfigDict(frozen=True)

    model: str
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)


def _parse_image_svg_usage(value: object) -> ImageSVGUsage | None:
    if value is None:
        return None
    try:
        return ImageSVGUsage.model_validate(value)
    except ValidationError:
        verbose_logger.debug("Ignoring invalid SVG authoring usage in image response")
        return None


class ImageUsageInputTokensDetails(BaseLiteLLMOpenAIResponseObject):
    image_tokens: int = 0
    """The number of image tokens in the input prompt."""

    text_tokens: int = 0
    """The number of text tokens in the input prompt."""

    cached_tokens: int = 0
    cached_tokens_details: CachedTokensDetails | None = None

    @field_validator("image_tokens", "text_tokens", "cached_tokens", mode="before")
    @classmethod
    def normalize_null_token_counts(cls, value: object) -> object:
        return 0 if value is None else value


class ImageUsage(BaseLiteLLMOpenAIResponseObject):
    input_tokens: int
    """The number of tokens (images and text) in the input prompt."""

    input_tokens_details: ImageUsageInputTokensDetails
    """The input tokens detailed information for the image generation."""

    output_tokens: int
    """The number of image tokens in the output image."""

    total_tokens: int
    """The total number of tokens (images and text) used for the image generation."""


from openai.types.images_response import ImagesResponse as OpenAIImageResponse

_IMAGE_FIELDS_OMITTED_WHEN_UNSET: Final = frozenset(("output_format", "size", "quality", "background", "model"))


class ImageResponse(OpenAIImageResponse, BaseLiteLLMOpenAIResponseObject):
    _hidden_params: dict = {}
    svg_usage: ImageSVGUsage | None = None
    model: str | None = None

    @property
    def hidden_params(self) -> dict[str, object]:  # mutable-ok: API requires mutation
        return self._hidden_params

    @hidden_params.setter
    def hidden_params(self, hidden_params: dict[str, object]) -> None:  # mutable-ok: API requires mutation
        self._hidden_params = hidden_params

    usage: ImageUsage | None = None
    """
    Users might use litellm with older python versions, we don't want this to break for them.
    Happens when their OpenAIImageResponse has the old OpenAI usage class.
    """

    model_config = ConfigDict(extra="allow", protected_namespaces=())

    @model_serializer(mode="wrap")
    def _serialize_render_settings(  # noqa: ANN202  # annotating it replaces the model's serialization schema
        self, handler: SerializerFunctionWrapHandler
    ):
        raw: Final[object] = handler(self)
        serialized: Final = as_str_mapping(raw)
        if serialized is None:
            return raw
        return {
            key: value
            for key, value in serialized.items()
            if value is not None or key not in _IMAGE_FIELDS_OMITTED_WHEN_UNSET
        }

    @field_serializer("data")
    def _serialize_image_data(
        self,
        data: Sequence[OpenAIImage] | None,
        info: FieldSerializationInfo,
    ) -> Sequence[Mapping[str, object]] | None:
        if data is None:
            return None
        include: Final = info.include
        exclude: Final = info.exclude

        def _serialize_image(index: int, image: OpenAIImage) -> Mapping[str, object] | None:
            include_keep, include_selector = _nested_selector(include, index, len(data), is_include=True)
            exclude_keep, exclude_selector = _nested_selector(exclude, index, len(data), is_include=False)
            if not include_keep or not exclude_keep:
                return None
            return image.model_dump(
                mode=info.mode,
                include=include_selector,
                exclude=exclude_selector,
                context=info.context,
                exclude_none=info.exclude_none,
                exclude_unset=info.exclude_unset,
                exclude_defaults=info.exclude_defaults,
                round_trip=info.round_trip,
                by_alias=info.by_alias,
            )

        serialized_images: Final = tuple(_serialize_image(index, image) for index, image in enumerate(data))
        return [image for image in serialized_images if image is not None]

    def __init__(
        self,
        created: int | None = None,
        data: list[ImageObject] | None = None,
        response_ms=None,
        usage: ImageUsage | None = None,
        hidden_params: dict | None = None,
        **kwargs: object,
    ) -> None:
        if response_ms:
            _response_ms = response_ms
        else:
            _response_ms = None
        if data:
            data = data
        else:
            data = []

        if created:
            created = created
        else:
            created = int(time.time())

        _data: Final[list[OpenAIImage]] = []
        for d in data:
            if isinstance(d, dict):
                _data.append(ImageObject(**d))
            elif isinstance(d, BaseModel):
                _data.append(ImageObject(**d.model_dump()))

        _usage: Final = usage or ImageUsage(
            input_tokens=0,
            input_tokens_details=ImageUsageInputTokensDetails(
                image_tokens=0,
                text_tokens=0,
            ),
            output_tokens=0,
            total_tokens=0,
        )
        svg_usage: Final = _parse_image_svg_usage(kwargs.get("svg_usage"))
        model: Final = kwargs.get("model")
        super().__init__(
            created=created,
            data=_data,
            usage=_usage,
            svg_usage=svg_usage,
            model=model if isinstance(model, str) else None,
        )

        self.background = kwargs.get("background", None)
        self.quality = kwargs.get("quality", None)
        self.output_format = kwargs.get("output_format", None)
        self.size = kwargs.get("size", None)
        self._hidden_params = hidden_params or {}

    def __contains__(self, key: str) -> bool:
        # Define custom behavior for the 'in' operator
        return hasattr(self, key)

    def get(self, key: str, default: object = None):
        # Custom .get() method to access attributes with a default value if the attribute doesn't exist
        return getattr(self, key, default)

    def __getitem__(self, key: str):
        # Allow dictionary-style access to attributes
        return getattr(self, key)

    def __setitem__(self, key: str, value: object) -> None:
        # Allow dictionary-style assignment of attributes
        setattr(self, key, value)

    def json(self, **kwargs: object):
        try:
            return self.model_dump()
        except Exception:
            # if using pydantic v1
            return self.dict()


class TranscriptionUsageDurationObject(LiteLLMBaseModel):
    type: Literal["duration"]
    seconds: float


class TranscriptionUsageInputTokenDetailsObject(LiteLLMBaseModel):
    audio_tokens: int
    text_tokens: int


class TranscriptionUsageTokensObject(LiteLLMBaseModel):
    type: Literal["tokens"]
    input_tokens: int
    output_tokens: int
    total_tokens: int
    input_token_details: TranscriptionUsageInputTokenDetailsObject | None = None


class TranscriptionDetectedLanguage(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    code: str


_DETECTED_LANGUAGES: Final = TypeAdapter(tuple[TranscriptionDetectedLanguage, ...])


class TranscriptionResponse(OpenAIObject):
    model_config = ConfigDict(hide_input_in_errors=True)

    text: str | None = None
    usage: TranscriptionUsageDurationObject | TranscriptionUsageTokensObject | None = None
    languages: Sequence[TranscriptionDetectedLanguage] | None = None

    _hidden_params: dict = {}
    _response_headers: dict | None = None

    @property
    def hidden_params(self) -> dict[str, object]:  # mutable-ok: API requires mutation
        return self._hidden_params

    @hidden_params.setter
    def hidden_params(self, hidden_params: dict[str, object]) -> None:  # mutable-ok: API requires mutation
        self._hidden_params = hidden_params

    def __init__(
        self,
        text: str | None = None,
        usage: TranscriptionUsageDurationObject | TranscriptionUsageTokensObject | Mapping[str, object] | None = None,
        languages: Sequence[TranscriptionDetectedLanguage | Mapping[str, object]] | None = None,
        **kwargs: object,  # kwargs-ok: OpenAI-compatible responses preserve provider extension fields
    ) -> None:
        super().__init__(
            text=text, usage=usage, languages=TranscriptionResponse.detected_languages(languages), **kwargs
        )
        if self.languages is None:
            del self.languages

    @staticmethod
    def detected_languages(value: object) -> tuple[TranscriptionDetectedLanguage, ...] | None:
        try:
            return _DETECTED_LANGUAGES.validate_python(value, from_attributes=True)
        except ValidationError:
            return None

    def set_audio_transcription_duration(self, duration: float) -> None:
        self._hidden_params["audio_transcription_duration"] = duration

    def set_audio_transcription_billed_seconds(self, seconds: float) -> None:
        self._hidden_params["audio_transcription_billed_seconds"] = seconds

    def report_duration_usage_when_provider_sent_none(self, duration: object) -> None:
        if self.usage is None and isinstance(duration, (int, float)) and duration > 0:
            self.usage = TranscriptionUsageDurationObject(type="duration", seconds=duration)

    def __contains__(self, key: str) -> bool:
        # Define custom behavior for the 'in' operator
        return hasattr(self, key)

    def get(self, key: str, default: object = None):
        # Custom .get() method to access attributes with a default value if the attribute doesn't exist
        return getattr(self, key, default)

    def __getitem__(self, key: str):
        # Allow dictionary-style access to attributes
        return getattr(self, key)

    def __setitem__(self, key: str, value: object) -> None:
        # Allow dictionary-style assignment of attributes
        setattr(self, key, value)

    def json(self, **kwargs: object):
        try:
            return self.model_dump()
        except Exception:
            # if using pydantic v1
            return self.dict()


class GenericImageParsingChunk(TypedDict):
    type: str
    media_type: str
    data: str


class LoggedLiteLLMParams(TypedDict, total=False):
    force_timeout: float | None
    custom_llm_provider: str | None
    api_base: str | None
    litellm_call_id: str | None
    model_alias_map: dict | None
    metadata: dict | None
    litellm_metadata: dict | None
    model_info: dict | None
    proxy_server_request: dict | None
    acompletion: bool | None
    preset_cache_key: str | None
    no_log: bool | None
    cost_per_second: ReadOnly[float | None]
    input_cost_per_second: float | None
    input_cost_per_text_message: ReadOnly[float | None]
    input_cost_per_token: float | None
    output_cost_per_token: float | None
    output_cost_per_second: float | None
    cooldown_time: float | None


class AdapterCompletionStreamWrapper:
    def __init__(self, completion_stream) -> None:
        self.completion_stream = completion_stream

    def __iter__(self):
        return self

    def __aiter__(self):
        return self

    def __next__(self):
        try:
            for chunk in self.completion_stream:
                if chunk == "None" or chunk is None:
                    raise Exception
                return chunk
            raise StopIteration
        except StopIteration:
            raise StopIteration
        except Exception as e:
            verbose_logger.debug("AdapterCompletionStreamWrapper - %s", e)

    async def __anext__(self):
        try:
            async for chunk in self.completion_stream:
                if chunk == "None" or chunk is None:
                    raise Exception
                return chunk
            raise StopIteration
        except StopIteration:
            raise StopAsyncIteration


class StandardLoggingUserAPIKeyMetadata(TypedDict):
    user_api_key_app_id: ReadOnly[NotRequired[str | None]]
    user_api_key_app_group_id: ReadOnly[NotRequired[str | None]]
    user_api_key_app_alias: ReadOnly[NotRequired[str | None]]
    user_api_key_hash: str | None  # hash of the litellm virtual key used
    user_api_key_alias: str | None
    user_api_key_spend: float | None
    user_api_key_max_budget: float | None
    user_api_key_budget_reset_at: str | None
    user_api_key_user_spend: float | None
    user_api_key_user_max_budget: float | None
    user_api_key_team_spend: float | None
    user_api_key_team_max_budget: float | None
    user_api_key_org_id: str | None
    user_api_key_org_alias: str | None
    user_api_key_team_id: str | None
    user_api_key_project_id: str | None
    user_api_key_project_alias: str | None
    user_api_key_user_id: str | None
    user_api_key_user_email: str | None
    user_api_key_team_alias: str | None
    user_api_key_end_user_id: str | None
    user_api_key_customer_member_id: ReadOnly[str | None]
    user_api_key_customer_team_id: ReadOnly[str | None]
    user_api_key_customer_org_id: ReadOnly[str | None]
    user_api_key_customer_org_alias: ReadOnly[NotRequired[str | None]]
    user_api_key_customer_team_alias: ReadOnly[NotRequired[str | None]]
    user_api_key_customer_member_alias: ReadOnly[NotRequired[str | None]]
    user_api_key_customer_budget_scopes: ReadOnly[NotRequired[str | None]]
    user_api_key_customer_hierarchy: NotRequired[ReadOnly[Mapping[str, object] | None]]
    user_api_key_request_route: str | None
    user_api_key_auth_metadata: dict[str, str] | None


class StandardLoggingMCPToolCall(TypedDict, total=False):
    name: str
    """
    Name of the tool to call
    """
    arguments: dict
    """
    Arguments to pass to the tool
    """
    result: dict
    """
    Result of the tool call
    """

    mcp_server_name: str | None
    """
    Name of the MCP server that the tool call was made to
    """

    mcp_server_id: ReadOnly[str | None]
    """
    Id of the MCP server that the tool call was made to. Unlike the name, it survives a rename, except
    for a config.yaml server with no pinned server_id, whose id is derived from its name and url
    """

    mcp_server_logo_url: str | None
    """
    Optional logo URL of the MCP server that the tool call was made to

    (this is to render the logo on the logs page on litellm ui)
    """

    namespaced_tool_name: str | None
    """
    Namespaced tool name of the MCP tool that the tool call was made to

    Includes the server name prefix if it exists - eg. `deepwiki-mcp/get_page_content`
    """

    mcp_server_cost_info: MCPServerCostInfo | None
    """
    Cost per query for the MCP server tool call
    """

    mcp_session_id: str | None
    """
    The MCP `mcp-session-id` of the stateful session this tool call ran in, when
    the client is driving a stateful session. Absent for stateless calls.
    """

    mcp_auth_mode: str | None
    """
    The server's auth_type for this call (e.g. `true_passthrough`, `oauth_delegate`,
    `oauth2`). For the client-forwarded token modes this records that the caller's own
    upstream token was relayed, so an audit can attribute a relayed request to its mode
    without logging any credential.
    """

    mcp_server_resource: str | None
    """
    The origin (scheme + host + port) of the upstream MCP server the tool call was forwarded
    to. Redacted for logging: userinfo, the path, the query string, and the fragment are all
    stripped, because hosted MCP servers routinely embed the credential in the URL path and
    this value is readable by callers via request logs.
    Records which upstream received a relayed request; never a credential.
    """


class StandardLoggingVectorStoreRequest(TypedDict, total=False):
    """
    Logging information for a vector store request/payload
    """

    vector_store_id: str | None
    """
    ID of the vector store
    """

    custom_llm_provider: str | None
    """
    Custom LLM provider the vector store is associated with eg. bedrock, openai, anthropic, etc.
    """

    query: str | None
    """
    Query to the vector store
    """

    vector_store_search_response: VectorStoreSearchResponse | None
    """
    OpenAI format vector store search response
    """

    start_time: float | None
    """
    Start time of the vector store request
    """

    end_time: float | None
    """
    End time of the vector store request
    """


class StandardBuiltInToolsParams(TypedDict, total=False):
    """
    Standard built-in OpenAItools parameters

    This is used to calculate the cost of built-in tools, insert any standard built-in tools parameters here

    OpenAI charges users based on the `web_search_options` parameter
    """

    web_search_options: WebSearchOptions | None
    file_search: FileSearchTool | None


class StandardLoggingPromptManagementMetadata(TypedDict):
    prompt_id: str
    prompt_variables: dict | None
    prompt_integration: str


class StandardLoggingRoutingDecisionTierBoundaries(TypedDict):
    """Snapshot of the complexity scorer's tier boundaries at decision time, so a
    historical spend log row stays explainable after the router config changes."""

    simple_medium: float
    medium_complex: float
    complex_reasoning: float


RoutingDecisionCause = Literal[
    "prompt_cache_cost",
    "heuristic_scorer",
    "heuristic_v2",
    # The scorer found 2+ reasoning markers and forced REASONING regardless of score.
    # A distinct cause rather than a marker inside `signals`, because it is the fact
    # that tells a reader the score did NOT choose the tier; encoding it as free text
    # meant anything that filtered `signals` silently changed what the row claimed.
    "reasoning_override",
    "llm_classifier",
    "capability_classifier",
    "jev_classifier",
    "llm_v2_classifier",
    "llm_v2_fallback",
    # classifier_type 'heuristic_first': the local scorer produced at least one signal and landed at
    # or below heuristic_first_max_tier, so it decided the tier and the LLM classifier was never
    # called. Distinct from "heuristic_scorer", which is a router whose only classifier IS the
    # scorer, and from "classifier_fallback", which is the scorer running because a call failed:
    # only this cause means an LLM classifier was configured, reachable, and deliberately skipped.
    "heuristic_first_short_circuit",
    "hybrid_short_circuit",
    # The operator's classifier plugin (classifier_type 'custom') decided the tier.
    "classifier_plugin",
    # The LLM classifier or classifier plugin failed on a router with an operator-defined
    # tier set, so the request routed to the configured fallback_tier without being classified.
    "classifier_fallback",
    # The capability judge failed or returned an invalid verdict, so its fail-closed policy
    # routed to capable_tier without consulting the unrelated complexity heuristic.
    "capability_classifier_fallback",
    # The LLM classifier or classifier plugin failed and classifier_fallback is
    # 'default_model', so the request went to default_model without being classified.
    # Distinct from "default_fallback",
    # which is a tier having no model configured rather than classification not happening.
    "default_model_fallback",
    "literal_keyword_match",
    "semantic_keyword_match",
    # A plan-mode sentinel (Claude Code / Copilot plan mode) was detected on the request and
    # plan_mode_min_tier decided the tier: either it raised what the pipeline chose (classifier,
    # keyword rule, or session pin), or the floor was already the top configured tier and the
    # classifier was skipped. The matched sentinel rides in matched_keyword.
    "plan_mode",
    # A client housekeeping sentinel (a coding agent's conversation-title prompt) was detected on
    # the newest ask, so the request routed to the cheapest configured tier and the classifier was
    # never called. The matched sentinel rides in matched_keyword. Distinct from the keyword causes,
    # which are operator-authored rules; these sentinels ship with the router.
    "housekeeping",
    # modality_routing replaced the decided placement: the request carries an image and the
    # routed model does not accept image input, so the nearest higher capable tier or
    # default_model served instead. The displaced placement rides in signals.
    "modality_escalation",
    # modality_pin_override replaced a KEPT session-affinity pin for this request only: the turn
    # carries an image the pinned model cannot accept. The stored pin is untouched, so the next
    # text turn replays it. Distinct from "modality_escalation", which never displaces a pin.
    "modality_pin_override",
    # Every deployment behind the decided model group was in cooldown, so a healthy peer in the
    # same tier served instead. The displaced group rides in signals. Reported even on a kept
    # session pin, since the pinned model did not serve the request.
    "health_failover",
    "health_default_fallback",
    "session_affinity_pin",
    "session_affinity_escalation",
    # classification_mode 'user_turn': the request is an agent loop's continuation turn (no new
    # human ask), so the session's held routing decision was replayed and the classifier was never
    # called. Distinct from "session_affinity_pin", which reports the session_affinity flag pinning
    # every turn including new asks; this cause only appears when session_affinity is off.
    "user_turn_continuation",
    "default_fallback",
    "keyword",
    "quality_tier",
    "bandit",
    "semantic_match",
    "semantic_no_match",
    "semantic_error",
]


ClassifierFailureReason = Literal[
    "timeout", "circuit_open", "not_configured", "unsupported_input", "invalid_response", "declined", "classifier_error"
]


InternalCallOrigin = Literal[
    "autorouter_classifier",
    "autorouter_compaction",
    "shadow_eval_router",
    "shadow_eval_judge",
    "llm_as_a_judge_guardrail",
    "background_response_cost_poll",
    "background_response_status_poll",
]
"""Which internal litellm feature originated a billed sub-call, so a spend log row
records that it is not traffic the caller sent."""

AUTOROUTER_CLASSIFIER_CALL_ORIGIN: Final[InternalCallOrigin] = "autorouter_classifier"
SHADOW_EVAL_ROUTER_CALL_ORIGIN: Final[InternalCallOrigin] = "shadow_eval_router"
SHADOW_EVAL_JUDGE_CALL_ORIGIN: Final[InternalCallOrigin] = "shadow_eval_judge"
LLM_AS_A_JUDGE_GUARDRAIL_CALL_ORIGIN: Final[InternalCallOrigin] = "llm_as_a_judge_guardrail"
BACKGROUND_RESPONSE_COST_POLL_CALL_ORIGIN: Final[InternalCallOrigin] = "background_response_cost_poll"
BACKGROUND_RESPONSE_STATUS_POLL_CALL_ORIGIN: Final[InternalCallOrigin] = "background_response_status_poll"


class StandardLoggingHeuristicV2Forecast(TypedDict):
    probabilities: ReadOnly[Mapping[str, float]]
    threshold: ReadOnly[float]
    predicted_tier: ReadOnly[str]
    request_type: ReadOnly[str]


class StandardLoggingRoutingDecision(TypedDict, total=False):
    """Per-request provenance for a pre-routing strategy (auto-router) decision."""

    router_model_name: str
    router_type: ReadOnly[Literal["complexity", "adaptive", "quality", "semantic", "switchyard"]]
    switchyard_algorithm: ReadOnly[str]
    switchyard_evidence: ReadOnly[object]
    switchyard_fallback_reason: ReadOnly[str]
    router_config_id: ReadOnly[str]
    router_config_updated_at: ReadOnly[str]
    router_config_fingerprint: ReadOnly[str]
    routed_model: str
    cause: RoutingDecisionCause
    tier: str
    tier_label: str
    request_type: str
    score: float
    signals: Sequence[str]
    matched_keyword: str
    escalation_keyword: str
    classifier_model: str
    classifier_cost: float
    classifier_failure_reason: ReadOnly[ClassifierFailureReason]
    classifier_error_type: ReadOnly[str]
    classifier_input_budget_tokens: ReadOnly[int]
    classifier_input_tokens: ReadOnly[int]
    classifier_input_count_method: ReadOnly[str]
    classifier_input_truncated: ReadOnly[bool]
    classifier_input_budget_status: ReadOnly[str]
    classifier_probabilities: ReadOnly[Mapping[str, float]]
    classifier_confidence: ReadOnly[float]
    heuristic_v2_forecast: ReadOnly[StandardLoggingHeuristicV2Forecast]
    classifier_crux: str  # writable-ok: added only when a capability verdict is available
    classifier_primary_rule: str  # writable-ok: added only when a capability verdict is available
    classifier_capability_boundary: str  # writable-ok: added only when a capability verdict is available
    classifier_p_solve: float  # writable-ok: added only when a capability verdict is available
    classifier_calibrated_p_solve: ReadOnly[float]
    classifier_calibration_version: ReadOnly[str]
    classifier_efficient_p_solve: ReadOnly[float]
    classifier_capable_p_solve: ReadOnly[float]
    classifier_calibrated_efficient_p_solve: ReadOnly[float]
    classifier_calibrated_capable_p_solve: ReadOnly[float]
    classifier_max_quality_gap: ReadOnly[float]
    classifier_prompt_version: ReadOnly[str]
    classifier_threshold: float  # writable-ok: added only when a capability verdict is available
    escalated: bool
    context_escalated: bool  # writable-ok: Pydantic warns on ReadOnly TypedDict fields
    context_escalation_original_tier: str  # writable-ok: Pydantic warns on ReadOnly TypedDict fields
    tier_boundaries: StandardLoggingRoutingDecisionTierBoundaries
    reasoning_override_min_score: float  # writable-ok: Pydantic warns on ReadOnly TypedDict fields
    conversation_continuing: bool
    savings_baseline_model: str
    savings_baseline_deployment_id: str
    tier_litellm_params: Mapping[str, object]  # writable-ok: Pydantic warns on ReadOnly TypedDict fields


class ClaudeSubscriptionUsage(TypedDict):
    is_overage: ReadOnly[bool]
    status: ReadOnly[str | None]
    overage_status: ReadOnly[str | None]


class StandardLoggingKubernetesPodRouting(TypedDict):
    service_host: ReadOnly[str]
    pod_ip: ReadOnly[str]
    pod_count: ReadOnly[int]
    selection: ReadOnly[Literal["round_robin", "session_affinity", "session_affinity_retry"]]


# Fields whose values quote the caller's prompt. Dropped when an operator turns message
# logging off. Every other field aggregates the prompt without reproducing it and is kept,
# so a redacted row stays explainable. `test_every_routing_decision_field_is_classified`
# fails if a field is added to the record without being placed in one set or the other.
PROMPT_QUOTING_ROUTING_DECISION_FIELDS: frozenset[str] = frozenset(
    {"signals", "matched_keyword", "escalation_keyword", "classifier_crux", "switchyard_evidence"}
)
DERIVED_ROUTING_DECISION_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "switchyard_algorithm",
        "switchyard_fallback_reason",
        "router_model_name",
        "router_type",
        "router_config_id",
        "router_config_updated_at",
        "router_config_fingerprint",
        "routed_model",
        "cause",
        "tier",
        "tier_label",
        "request_type",
        "score",
        "classifier_model",
        "classifier_cost",
        "classifier_failure_reason",
        "classifier_error_type",
        "classifier_input_budget_tokens",
        "classifier_input_tokens",
        "classifier_input_count_method",
        "classifier_input_truncated",
        "classifier_input_budget_status",
        "classifier_probabilities",
        "classifier_confidence",
        "heuristic_v2_forecast",
        "classifier_primary_rule",
        "classifier_capability_boundary",
        "classifier_p_solve",
        "classifier_calibrated_p_solve",
        "classifier_calibration_version",
        "classifier_efficient_p_solve",
        "classifier_capable_p_solve",
        "classifier_calibrated_efficient_p_solve",
        "classifier_calibrated_capable_p_solve",
        "classifier_max_quality_gap",
        "classifier_prompt_version",
        "classifier_threshold",
        "escalated",
        "context_escalated",
        "context_escalation_original_tier",
        "tier_boundaries",
        "reasoning_override_min_score",
        "conversation_continuing",
        "savings_baseline_model",
        "savings_baseline_deployment_id",
        "tier_litellm_params",
    }
)


class StandardLoggingMetadata(StandardLoggingUserAPIKeyMetadata):
    """
    Specific metadata k,v pairs logged to integration for easier cost tracking and prompt management
    """

    spend_logs_metadata: dict | None  # special param to log k,v pairs to spendlogs for a call
    requester_ip_address: str | None
    user_agent: str | None
    requester_metadata: dict | None
    requester_custom_headers: dict[str, str] | None  # Log any custom (`x-`) headers sent by the client to the proxy.
    prompt_management_metadata: StandardLoggingPromptManagementMetadata | None
    mcp_tool_call_metadata: StandardLoggingMCPToolCall | None
    vector_store_request_metadata: list[StandardLoggingVectorStoreRequest] | None
    routing_decision: StandardLoggingRoutingDecision | None
    kubernetes_pod_routing: ReadOnly[StandardLoggingKubernetesPodRouting | None]
    applied_guardrails: list[str] | None
    usage_object: dict | None
    cold_storage_object_key: str | None  # S3/GCS object key for cold storage retrieval
    team_alias: str | None
    team_id: str | None
    used_client_oauth_token: ReadOnly[bool | None]
    claude_subscription_usage: NotRequired[ReadOnly[ClaudeSubscriptionUsage | None]]
    is_silent_experiment: ReadOnly[NotRequired[bool]]


class AzureSpillover(TypedDict):
    """Spillover Azure reports in its response headers for a request it served from pay-as-you-go capacity."""

    from_deployment: ReadOnly[str | None]


class StandardLoggingAdditionalHeaders(TypedDict, total=False):
    x_ratelimit_limit_requests: int
    x_ratelimit_limit_tokens: int
    x_ratelimit_remaining_requests: int
    x_ratelimit_remaining_tokens: int
    x_ratelimit_reset_requests: str
    x_ratelimit_reset_tokens: str


class StandardLoggingHiddenParams(TypedDict):
    model_id: (
        str | None
    )  # id of the model in the router, separates multiple models with the same name but different credentials
    cache_key: str | None
    api_base: str | None
    response_cost: str | float | None
    litellm_overhead_time_ms: float | None
    additional_headers: StandardLoggingAdditionalHeaders | None
    batch_models: list[str] | None
    batch_successful_requests: ReadOnly[int | None]
    batch_failed_requests: ReadOnly[int | None]
    upstream_provider: ReadOnly[NotRequired[str | None]]
    provider_response_id: ReadOnly[NotRequired[str | None]]
    litellm_model_name: str | None  # the model name sent to the provider by litellm
    usage_object: dict | None


class StandardLoggingModelInformation(TypedDict):
    model_map_key: str
    model_map_value: ModelInfo | None


class StandardLoggingModelCostFailureDebugInformation(TypedDict, total=False):
    """
    Debug information, if cost tracking fails.

    Avoid logging sensitive information like response or optional params
    """

    error_str: Required[str]
    traceback_str: Required[str]
    model: str
    cache_hit: bool | None
    custom_llm_provider: str | None
    base_model: str | None
    call_type: str
    custom_pricing: bool | None


ZeroCostReason = Literal["missing_pricing_key", "pricing_not_applied", "cost_calculation_error", "unpriced_bedrock_arn"]


class StandardLoggingZeroCostDiagnostic(TypedDict):
    reason: ReadOnly[ZeroCostReason]
    pricing_model: ReadOnly[str]
    missing_pricing_keys: ReadOnly[tuple[str, ...]]


class StandardLoggingRecoveredProviderError(TypedDict):
    attempt: ReadOnly[int]
    status_code: ReadOnly[int]
    trigger: ReadOnly[str]
    error_type: ReadOnly[str | None]
    error_message: ReadOnly[str]


class CooldownDeploymentInfo(TypedDict):
    model_id: ReadOnly[str]
    api_base: ReadOnly[str | None]


class StandardLoggingPayloadErrorInformation(TypedDict, total=False):
    error_code: str | None
    error_class: str | None
    llm_provider: str | None
    traceback: str | None
    error_message: str | None
    error_provider_request_id: ReadOnly[str | None]
    # error_rate_limit_category:
    #   For 429 / rate-limit errors, the source of the rate limit. One of the
    #   string values defined by `litellm.exceptions.RateLimitErrorCategory`
    #   (vendor_rate_limit, vendor_batch_rate_limit, litellm_rate_limit,
    #   litellm_batch_rate_limit). None for non-rate-limit exceptions.
    #   Surfaced here so custom callbacks / metrics consumers can switch on
    #   the rate-limit source without reaching for the raw exception.
    error_rate_limit_category: str | None
    # error_rate_limit_type:
    #   For 429 / rate-limit errors, the dimension that was exceeded. One of
    #   the string values defined by `litellm.exceptions.RateLimitType`
    #   (requests, tokens, concurrent_requests, budget, max_iterations).
    #   None for non-rate-limit exceptions and for rate-limit exceptions that
    #   did not classify the failure (e.g. legacy vendor 429 with no header
    #   hints). Lets dashboards split rate-limit failures by cause without
    #   parsing free-text error messages.
    error_rate_limit_type: str | None
    error_budget_entity_type: str | None
    error_budget_entity_id: str | None
    error_budget_limit: float | None
    error_budget_spend: float | None
    error_cooldown_deployments: ReadOnly[tuple[CooldownDeploymentInfo, ...] | None]
    normalized_error: ReadOnly[str | None]
    provider_specific_fields: ReadOnly[Mapping[str, object] | None]


class GuardrailMode(TypedDict, total=False):
    tags: dict[str, str | list[str]] | None
    default: str | list[str] | None


GuardrailStatus = Literal[
    "success", "guardrail_flagged", "guardrail_intervened", "guardrail_failed_to_respond", "not_run"
]

# Fields on a guardrail record whose values can quote the caller's prompt: the payload sent to the
# guardrail, the provider response that echoes it back, and the two first-party hooks that inline
# prompt substrings (``block_code_execution`` and ``litellm_content_filter``). Every other field
# reports what the guardrail decided without reproducing the prompt, so redaction replaces these
# four and keeps the rest of the record.
PROMPT_CARRYING_GUARDRAIL_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "guardrail_request",
        "guardrail_response",
        "match_details",
        "classification",
    }
)

# The rest of the record: what the guardrail is, what it decided, how long it took and what it cost.
# None of these reproduce the prompt, so a redacted record keeps them and stays explainable.
# `test_a_redacted_span_carries_every_declared_guardrail_field` fails if a field is added to the record without being
# placed in one set or the other, so a new field is dropped from redacted records rather than
# shipped unexamined.
AUDIT_GUARDRAIL_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "guardrail_name",
        "guardrail_provider",
        "guardrail_mode",
        "guardrail_status",
        "start_time",
        "end_time",
        "duration",
        "latency_added",
        "masked_entity_count",
        "guardrail_id",
        "policy_template",
        "detection_method",
        "confidence_score",
        "patterns_checked",
        "alert_recipients",
        "risk_score",
        "violation_categories",
        "guardrail_action",
        "guardrail_usage",
        "guardrail_cost",
        "guardrail_cost_by_unit",
        "guardrail_cost_in_spend",
    }
)


class StandardLoggingGuardrailInformation(TypedDict, total=False):
    guardrail_name: str | None
    guardrail_provider: str | None
    guardrail_mode: GuardrailEventHooks | list[GuardrailEventHooks] | GuardrailMode | None
    guardrail_request: str | dict | None
    guardrail_response: dict | str | list[dict] | None
    guardrail_status: GuardrailStatus
    start_time: float | None
    end_time: float | None
    duration: float | None
    """
    Duration of the guardrail in seconds
    """

    latency_added: float | None  # writable-ok: stamped once the call this run went beside has ended
    """Seconds a during_call or during_mcp_call run added to the model or MCP tool call it ran beside: the
    wait past that call's end plus the time its own steps held the event loop before that call ended, capped at its
    duration. Absent on runs that did not run beside a call and on runs of Custom Code or of a guardrail class
    litellm does not ship. None on runs that handed their work to other tasks, on runs timed with a since-boot clock,
    and on runs that never yielded and logged no duration. Runs without a number count their whole duration."""

    masked_entity_count: dict[str, int] | None
    """
    Count of masked entities
    {
        "CREDIT_CARD": 2,
        "PHONE": 1
    }
    """

    guardrail_id: str | None
    """Unique identifier for the guardrail configuration, e.g. 'gd-eu-pii-001'"""

    policy_template: str | None
    """Name of the policy template this guardrail belongs to, e.g. 'EU AI Act Article 5'"""

    detection_method: str | None
    """How detection was performed: 'regex', 'keyword', 'llm-judge', 'presidio', etc."""

    confidence_score: float | None
    """For LLM-judge guardrails: confidence score 0.0-1.0"""

    classification: str | dict | None
    """For LLM-judge guardrails: structured classification output"""

    match_details: str | list[dict] | None
    """Detailed match information for each detected pattern"""

    patterns_checked: int | None
    """Total number of patterns evaluated by this guardrail"""

    alert_recipients: list[str] | None
    """Email addresses that were notified"""

    risk_score: float | None
    """Risk score 0-10 indicating how risky the request was (higher = riskier). Computed by the guardrail provider."""

    violation_categories: list[str] | None
    """Names of the policy items that intervened on this request (e.g. Bedrock
    topic-policy topic names, content-policy filter types, PII entity types).
    Populated by the provider hook before redaction so downstream loggers
    (OTEL, Langfuse, ...) can filter by violation category without parsing
    the raw guardrail_response blob. Empty/absent when the guardrail allowed
    the request through."""

    guardrail_action: str | None
    """Provider's raw top-level action string (e.g. Bedrock's ``GUARDRAIL_INTERVENED``
    or ``NONE``). Populated by the provider hook so the OTEL integration can
    surface it as a queryable span attribute without parsing the raw
    guardrail_response blob."""

    guardrail_usage: ReadOnly[Mapping[str, int] | None]
    """Provider-reported billable usage counters for this invocation, keyed by the
    provider's counter name (e.g. Bedrock's ``contentPolicyUnits``). Kept as a
    sibling of guardrail_response so spend-log prompt redaction never drops it."""

    guardrail_cost: ReadOnly[float | None]
    """USD cost of this guardrail invocation, priced from ``guardrail_usage`` by the
    provider hook. Summed into the request's ``response_cost`` so it counts against
    spend and budgets like token cost, unless ``guardrail_cost_in_spend`` is False."""

    guardrail_cost_by_unit: ReadOnly[Mapping[str, float | None] | None]
    """``guardrail_cost`` split per ``guardrail_usage`` counter, so the daily
    per-counter usage rollup can carry cost at its own grain. Absent when the
    hook had no pricing for the invocation; a counter is None when the pricing
    entry has no price for it, which the rollup stores as unknown rather than $0."""

    guardrail_cost_in_spend: ReadOnly[bool | None]
    """Whether ``guardrail_cost`` participates in the request's ``response_cost`` and
    the spend/budget aggregates built from it. Absent, None, or True keeps the default
    (cost counts against spend, the Bedrock behavior); False reports the cost on
    logs, OTEL spans, and the UI while every spend and budget total ignores it."""


class EvalVerdict(TypedDict, total=False):
    criterion_name: str
    score: float  # 0-100
    reasoning: str
    passed: bool
    weight: int  # criterion weight (0-100) as configured in the guardrail


class StandardLoggingEvalInformation(TypedDict, total=False):
    eval_id: str | None
    eval_name: str
    overall_score: float
    passed: bool
    judge_model: str
    iteration: int
    eval_error: str | None
    start_time: str
    end_time: str
    duration: float
    verdicts: list[Any]
    threshold: float | None


class GuardrailTracingDetail(TypedDict, total=False):
    """
    Typed fields for guardrail tracing metadata.

    Passed to add_standard_logging_guardrail_information_to_request_data()
    to enrich the StandardLoggingGuardrailInformation with provider-specific details.
    """

    guardrail_id: str | None
    policy_template: str | None
    detection_method: str | None
    confidence_score: float | None
    classification: dict | None
    match_details: list[dict] | None
    patterns_checked: int | None
    alert_recipients: list[str] | None
    risk_score: float | None
    violation_categories: list[str] | None
    guardrail_action: str | None
    guardrail_usage: ReadOnly[Mapping[str, int] | None]
    guardrail_cost: ReadOnly[float | None]
    guardrail_cost_by_unit: ReadOnly[Mapping[str, float | None] | None]
    guardrail_cost_in_spend: ReadOnly[bool | None]


StandardLoggingPayloadStatus = Literal["success", "failure"]


class CachingDetails(TypedDict):
    """
    Track all caching related metrics, fields for a given request
    """

    cache_hit: bool | None
    """
    Whether the request hit the cache
    """
    cache_duration_ms: float | None
    """
    Duration for reading from cache
    """


class CostBreakdown(TypedDict, total=False):
    """
    Detailed cost breakdown for a request.

    ``service_tier``, ``data_residency``, and ``vertex_location`` record the pricing
    basis the cost was computed on, not what the caller asked for. A consumer that has
    to price a counterfactual against this request (what another model would have
    charged for it) needs the same basis to compare like with like, and re-deriving it
    from the request is not possible after the fact: the tier the biller used comes
    from ``optional_params``, which no log record carries.
    """

    customer_margin_percent: ReadOnly[float]
    customer_margin_amount: ReadOnly[float]
    service_tier: str | None
    data_residency: str | None
    vertex_location: ReadOnly[str | None]
    input_cost: float  # Cost of all input tokens (includes cache_read_cost and cache_creation_cost)
    cache_read_cost: float  # Cost of cache-read tokens (subset of input_cost)
    cache_creation_cost: float  # Cost of cache-write tokens (subset of input_cost)
    output_cost: float  # Cost of output/completion tokens (includes reasoning if applicable)
    reasoning_cost: float  # Cost of reasoning tokens (subset of output_cost)
    total_cost: ReadOnly[float]  # Total cost (input + output + tool usage + guardrail)
    tool_usage_cost: float  # Cost of usage of built-in tools
    guardrail_cost: ReadOnly[float]  # Cost counted in spend; report-only (guardrail_cost_in_spend=False) is excluded
    additional_costs: dict[str, float]  # Free-form additional costs (e.g., {"azure_model_router_flat_cost": 0.00014})
    original_cost: float  # Cost before discount (optional)
    discount_percent: float  # Discount percentage applied (e.g., 0.05 = 5%) (optional)
    discount_amount: float  # Discount amount in USD (optional)
    margin_percent: float  # Margin percentage applied (e.g., 0.10 = 10%) (optional)
    margin_fixed_amount: float  # Fixed margin amount in USD (optional)
    margin_total_amount: float  # Total margin added in USD (optional)


class StandardLoggingPayloadStatusFields(TypedDict, total=False):
    """Status fields for easy filtering and analytics"""

    llm_api_status: StandardLoggingPayloadStatus
    """Status of the LLM API call - 'success' if completed, 'failure' if errored"""
    guardrail_status: GuardrailStatus
    """
    Status of guardrail execution:
    - 'success': Guardrail ran and allowed content through
    - 'guardrail_flagged': Guardrail allowed content through but recorded a non-blocking violation
    - 'guardrail_intervened': Guardrail blocked or modified content
    - 'guardrail_failed_to_respond': Guardrail had technical failure
    - 'not_run': No guardrail was run
    """


class StandardAuditLogPayload(TypedDict):
    """Payload for audit log events dispatched to external callbacks."""

    id: str
    updated_at: str  # ISO-8601
    changed_by: str
    changed_by_api_key: str
    action: str  # "created" | "updated" | "deleted" | "blocked" | "rotated"
    table_name: str
    object_id: str
    before_value: str | None
    updated_values: str | None


class StandardBatchLineItemUsage(TypedDict):
    prompt_tokens: ReadOnly[int]
    completion_tokens: ReadOnly[int]
    total_tokens: ReadOnly[int]


class StandardBatchLineItemMetadata(TypedDict):
    user_api_key_hash: ReadOnly[str | None]
    user_api_key_alias: ReadOnly[str | None]
    user_api_key_team_id: ReadOnly[str | None]
    user_api_key_team_alias: ReadOnly[str | None]
    user_api_key_user_id: ReadOnly[str | None]
    user_api_key_org_id: ReadOnly[str | None]


class StandardBatchLineItem(TypedDict):
    """One line of a finished batch, the request line next to the output or error line the provider wrote for it."""

    batch_id: ReadOnly[str]
    custom_id: ReadOnly[str | None]
    status: ReadOnly[Literal["success", "failure"]]
    request: ReadOnly[Mapping[str, object] | None]
    response: ReadOnly[Mapping[str, object] | None]
    usage: ReadOnly[StandardBatchLineItemUsage | None]
    response_cost: ReadOnly[float]
    model: ReadOnly[str]
    custom_llm_provider: ReadOnly[str | None]
    metadata: ReadOnly[StandardBatchLineItemMetadata]


class StandardBatchLineItemsPayload(TypedDict):
    """One part of a finished batch's lines, dispatched to batch_line_item_callbacks. A batch's lines arrive in parts
    numbered from 0, each holding up to BATCH_LINE_ITEMS_MAX_PART_BYTES of raw request and result lines.
    """

    batch_id: ReadOnly[str]
    finished_at: ReadOnly[int]
    part: ReadOnly[int]
    lines: ReadOnly[tuple[StandardBatchLineItem, ...]]


class ClassifierAudit(TypedDict, total=False):
    classifier_input: ReadOnly[Mapping[str, JsonValue]]
    originating_request_masked: ReadOnly[Mapping[str, JsonValue]]


class StandardLoggingPayload(ClassifierAudit):
    cost_finalized: NotRequired[ReadOnly[bool]]
    id: str
    trace_id: str  # Trace multiple LLM calls belonging to same overall request (e.g. fallbacks/retries)
    session_id: str  # End-user/conversation session id (litellm_session_id), independent of trace_id
    litellm_call_id: str | None  # UUID returned in x-litellm-call-id response header
    litellm_version: ReadOnly[str]
    call_type: str
    stream: bool | None
    response_cost: float
    cost_breakdown: CostBreakdown | None  # Detailed cost breakdown
    autorouter_savings: ReadOnly[float | None]
    autorouter_savings_estimate: ReadOnly[Mapping[str, JsonValue] | None]
    autorouter_baseline_observation: ReadOnly[str | None]
    response_cost_failure_debug_info: StandardLoggingModelCostFailureDebugInformation | None
    zero_cost_diagnostic: NotRequired[ReadOnly[StandardLoggingZeroCostDiagnostic | None]]
    status: StandardLoggingPayloadStatus
    status_fields: StandardLoggingPayloadStatusFields
    custom_llm_provider: str | None
    total_tokens: int
    prompt_tokens: int
    completion_tokens: int
    startTime: float  # Note: making this camelCase was a mistake, everything should be snake case
    endTime: float
    completionStartTime: float
    response_time: float
    model_map_information: StandardLoggingModelInformation
    model: str
    model_id: str | None
    model_group: str | None
    api_base: str
    metadata: StandardLoggingMetadata
    cache_hit: bool | None
    cache_key: str | None
    saved_cache_cost: float
    request_tags: ReadOnly[list[str]]
    request_model_access_groups: NotRequired[ReadOnly[Sequence[str]]]
    end_user: str | None
    requester_ip_address: str | None
    user_agent: str | None
    messages: str | list[object] | dict[str, object] | None  # writable-ok: redaction replaces it in place
    response: str | list[object] | dict[str, object] | None  # writable-ok: redaction replaces it in place
    error_str: str | None
    error_information: StandardLoggingPayloadErrorInformation | None
    recovered_provider_errors: NotRequired[ReadOnly[Sequence[StandardLoggingRecoveredProviderError] | None]]
    model_parameters: dict[str, object]  # writable-ok: redaction replaces it in place
    hidden_params: StandardLoggingHiddenParams
    guardrail_information: list[StandardLoggingGuardrailInformation] | None
    standard_built_in_tools_params: StandardBuiltInToolsParams | None


from collections.abc import AsyncIterator, Iterator


class CustomStreamingDecoder:
    async def aiter_bytes(
        self, iterator: AsyncIterator[bytes]
    ) -> AsyncIterator[GenericStreamingChunk | StreamingChatCompletionChunk | None]:
        raise NotImplementedError

    def iter_bytes(
        self, iterator: Iterator[bytes]
    ) -> Iterator[GenericStreamingChunk | StreamingChatCompletionChunk | None]:
        raise NotImplementedError


class StandardPassThroughResponseObject(TypedDict):
    response: str | dict


OPENAI_RESPONSE_HEADERS: Final = [
    "x-ratelimit-remaining-requests",
    "x-ratelimit-remaining-tokens",
    "x-ratelimit-limit-requests",
    "x-ratelimit-limit-tokens",
    "x-ratelimit-reset-requests",
    "x-ratelimit-reset-tokens",
]


OtelSpanScope = Literal["full", "llm_only"]
OTEL_SPAN_SCOPES: Final[frozenset[str]] = frozenset(get_args(OtelSpanScope))

ArizeOtlpProtocol = Literal["grpc", "http/protobuf"]
ARIZE_OTLP_PROTOCOLS: Final[frozenset[str]] = frozenset(get_args(ArizeOtlpProtocol))


CAPTURE_MESSAGE_CONTENT_VAR: Final = "capture_message_content"
EXCLUDED_SERVICES_VAR: Final = "excluded_services"
BAGGAGE_METADATA_KEYS_VAR: Final = "baggage_metadata_keys"
#: Team and key callback vars that tune that callback's own OTel v2 destination, never sent to the backend.
OTEL_DESTINATION_VARS: Final[tuple[str, ...]] = (
    CAPTURE_MESSAGE_CONTENT_VAR,
    EXCLUDED_SERVICES_VAR,
    BAGGAGE_METADATA_KEYS_VAR,
)


class CaptureMessageContent(str):
    NO_CONTENT = "no_content"
    SPAN_ONLY = "span_only"
    EVENT_ONLY = "event_only"
    SPAN_AND_EVENT = "span_and_event"


# The values a team or key destination may set. OTel v2 writes content only to span attributes,
# so the event modes stay global-only settings
CAPTURE_MESSAGE_CONTENT_VALUES: Final[frozenset[str]] = frozenset(
    {CaptureMessageContent.NO_CONTENT, CaptureMessageContent.SPAN_ONLY}
)


def captures_span_content(mode: str | None) -> bool:
    """Whether a capture mode puts prompt and response content on spans"""
    return mode in (CaptureMessageContent.SPAN_ONLY, CaptureMessageContent.SPAN_AND_EVENT)


class StandardCallbackDynamicParams(TypedDict, total=False):
    # Langfuse dynamic params
    langfuse_public_key: str | None
    langfuse_secret: str | None
    langfuse_secret_key: str | None
    langfuse_host: str | None
    langfuse_environment: ReadOnly[str | None]
    langfuse_span_scope: ReadOnly[OtelSpanScope | None]

    # Langfuse prompt version
    langfuse_prompt_version: int | None

    # GCS dynamic params
    gcs_bucket_name: str | None
    gcs_path_service_account: str | None

    # Langsmith dynamic params
    langsmith_api_key: str | None
    langsmith_project: str | None
    langsmith_base_url: str | None
    langsmith_sampling_rate: float | None
    langsmith_tenant_id: str | None

    # Humanloop dynamic params
    humanloop_api_key: str | None

    # Arize dynamic params
    arize_api_key: str | None
    arize_space_key: str | None
    arize_space_id: str | None
    arize_success_sampling_rate: ReadOnly[float | None]
    arize_error_sampling_rate: ReadOnly[float | None]
    arize_otlp_protocol: ReadOnly[ArizeOtlpProtocol | None]
    arize_project_name: ReadOnly[str | None]

    # PostHog dynamic params
    posthog_api_key: str | None
    posthog_api_url: str | None

    # Weave (W&B) dynamic params
    wandb_api_key: str | None
    weave_project_id: str | None

    # Datadog dynamic params
    dd_api_key: str | None
    dd_site: str | None
    dd_agent_host: str | None
    dd_agent_port: str | None

    # New Relic dynamic params (proxy-stamped team/key callback vars only;
    # request-supplied values are blocked)
    newrelic_api_key: str | None  # writable-ok: initialize_standard_callback_dynamic_params assigns into the dict
    newrelic_region: str | None  # writable-ok: initialize_standard_callback_dynamic_params assigns into the dict

    signoz_ingestion_endpoint: str | None  # writable-ok: initialize_standard_callback_dynamic_params assigns it
    signoz_ingestion_key: str | None  # writable-ok: initialize_standard_callback_dynamic_params assigns it

    mixpanel_project_token: str | None  # writable-ok: initialize_standard_callback_dynamic_params assigns it
    mixpanel_region: str | None  # writable-ok: initialize_standard_callback_dynamic_params assigns it

    # Logging settings
    turn_off_message_logging: bool | None  # when true will not log messages
    litellm_disabled_callbacks: list[str] | None


class MirroredPricingParams(LiteLLMBaseModel):
    """Pricing overrides that ``Deployment.__init__`` mirrors from ``litellm_params``
    onto ``model_info``, so both blobs hold the same rate.

    Declared once and inherited by both sides of that mirror, so the two can't drift.
    """

    input_cost_per_token: float | None = None
    output_cost_per_token: float | None = None
    input_cost_per_character: float | None = None
    output_cost_per_character: float | None = None
    cache_read_input_token_cost: float | None = None
    explicit_cache_read_input_token_cost: float | None = None
    cache_creation_input_token_cost: float | None = None
    cache_creation_input_token_cost_above_1hr: float | None = None
    cache_creation_input_token_cost_above_12hr: float | None = None
    cache_creation_input_token_cost_above_12hr_flex: float | None = None
    cache_creation_input_token_cost_above_12hr_priority: float | None = None
    cache_creation_input_token_cost_above_12hr_above_272k_tokens: float | None = None
    cache_creation_input_token_cost_above_12hr_above_272k_tokens_flex: float | None = None
    cache_creation_input_token_cost_above_12hr_above_272k_tokens_priority: float | None = None
    cache_creation_input_token_cost_above_12hr_batches: float | None = None
    cache_creation_input_token_cost_above_12hr_ultrafast: float | None = None
    cache_creation_input_token_cost_above_12hr_above_272k_tokens_batches: float | None = None
    cache_creation_input_token_cost_above_12hr_above_272k_tokens_ultrafast: float | None = None
    tiered_pricing: list[dict[str, Any]] | None = None


class CustomPricingLiteLLMParams(MirroredPricingParams):
    ## CUSTOM PRICING ##
    cost_per_second: float | None = None
    input_cost_per_second: float | None = None
    input_cost_per_text_message: float | None = None
    output_cost_per_second: float | None = None
    output_cost_per_second_1080p: float | None = None
    output_cost_per_video_clip: Mapping[str, Mapping[str, float]] | None = None
    output_cost_per_second_480p: float | None = None
    output_cost_per_second_720p: float | None = None
    output_cost_per_second_768p: float | None = None
    output_cost_per_second_2k: float | None = None
    output_cost_per_second_4k: float | None = None
    output_cost_per_image_512: float | None = None
    output_cost_per_image_1024: float | None = None
    output_cost_per_image_1536: float | None = None
    output_cost_per_image_1K: float | None = None
    output_cost_per_image_2K: float | None = None
    output_cost_per_billable_unit: float | None = None
    input_cost_per_pixel: float | None = None
    output_cost_per_pixel: float | None = None

    # Include all ModelInfoBase fields as optional
    # This allows any model_info parameter to be set in litellm_params
    input_cost_per_token_flex: float | None = None
    input_cost_per_token_priority: float | None = None
    input_cost_per_token_balanced: float | None = None
    input_cost_per_token_ultrafast: float | None = None
    cache_creation_input_token_cost_above_100k_tokens: float | None = None
    cache_creation_input_token_cost_above_1hr_above_100k_tokens: float | None = None
    cache_creation_input_token_cost_above_200k_tokens: float | None = None
    cache_creation_input_token_cost_above_272k_tokens: float | None = None
    cache_creation_input_token_cost_above_272k_tokens_priority: float | None = None
    cache_creation_input_token_cost_above_272k_tokens_flex: float | None = None
    cache_creation_input_token_cost_above_272k_tokens_ultrafast: float | None = None
    cache_creation_input_token_cost_flex: float | None = None
    cache_creation_input_token_cost_priority: float | None = None
    cache_creation_input_token_cost_ultrafast: float | None = None
    cache_creation_input_audio_token_cost: float | None = None
    cache_read_input_token_cost_flex: float | None = None
    cache_read_input_token_cost_priority: float | None = None
    cache_read_input_token_cost_balanced: float | None = None
    cache_read_input_token_cost_ultrafast: float | None = None
    cache_read_input_token_cost_above_100k_tokens: float | None = None
    cache_read_input_token_cost_above_200k_tokens: float | None = None
    cache_read_input_token_cost_above_200k_tokens_priority: float | None = None
    cache_read_input_token_cost_above_272k_tokens_priority: float | None = None
    cache_read_input_token_cost_above_272k_tokens_flex: float | None = None
    cache_read_input_token_cost_above_272k_tokens_ultrafast: float | None = None
    cache_read_input_token_cost_batches: float | None = None
    cache_read_input_token_cost_above_100k_tokens_batches: float | None = None
    cache_read_input_token_cost_above_200k_tokens_batches: float | None = None
    cache_read_input_token_cost_above_272k_tokens_batches: float | None = None
    cache_read_input_audio_token_cost_batches: float | None = None
    cache_read_input_image_token_cost_batches: float | None = None
    cache_creation_input_token_cost_batches: float | None = None
    cache_creation_input_token_cost_above_100k_tokens_batches: float | None = None
    cache_creation_input_token_cost_above_200k_tokens_batches: float | None = None
    cache_creation_input_token_cost_above_272k_tokens_batches: float | None = None
    cache_read_input_audio_token_cost: float | None = None
    cache_read_input_audio_token_cost_flex: float | None = None
    cache_read_input_audio_token_cost_priority: float | None = None
    cache_read_input_image_token_cost: float | None = None
    cache_read_input_image_token_cost_priority: float | None = None
    input_cost_per_character_above_128k_tokens: float | None = None
    input_cost_per_audio_token: float | None = None
    input_cost_per_audio_token_flex: float | None = None
    input_cost_per_audio_token_above_200k_tokens: float | None = None
    input_cost_per_audio_token_above_200k_tokens_flex: float | None = None
    input_cost_per_audio_token_above_200k_tokens_priority: float | None = None
    input_cost_per_audio_token_above_200k_tokens_batches: float | None = None
    input_cost_per_audio_token_priority: float | None = None
    input_cost_per_token_cache_hit: float | None = None
    input_cost_per_token_above_128k_tokens: float | None = None
    input_cost_per_token_above_100k_tokens: float | None = None
    input_cost_per_token_above_200k_tokens: float | None = None
    input_cost_per_token_above_200k_tokens_priority: float | None = None
    input_cost_per_token_above_272k_tokens_priority: float | None = None
    input_cost_per_token_above_272k_tokens_flex: float | None = None
    input_cost_per_token_above_272k_tokens_ultrafast: float | None = None
    input_cost_per_token_above_200k_tokens_batches: float | None = None
    input_cost_per_token_above_200k_tokens_flex: float | None = None
    input_cost_per_token_above_100k_tokens_batches: float | None = None
    input_cost_per_token_above_272k_tokens_batches: float | None = None
    input_cost_per_query: float | None = None
    input_cost_per_image: float | None = None
    input_cost_per_image_above_128k_tokens: float | None = None
    input_cost_per_audio_per_second: float | None = None
    input_cost_per_audio_per_second_above_128k_tokens: float | None = None
    input_cost_per_video_per_second: float | None = None
    input_cost_per_video_per_second_above_128k_tokens: float | None = None
    input_cost_per_video_per_second_above_15s_interval: float | None = None
    input_cost_per_video_per_second_above_8s_interval: float | None = None
    input_cost_per_audio_token_batches: float | None = None
    input_cost_per_image_token_batches: float | None = None
    input_cost_per_token_batches: float | None = None
    input_cost_per_video_token_batches: float | None = None
    output_cost_per_token_batches: float | None = None
    output_cost_per_token_flex: float | None = None
    output_cost_per_token_priority: float | None = None
    output_cost_per_token_balanced: float | None = None
    output_cost_per_token_ultrafast: float | None = None
    output_cost_per_audio_token: float | None = None
    output_cost_per_token_above_128k_tokens: float | None = None
    output_cost_per_token_above_100k_tokens: float | None = None
    output_cost_per_token_above_200k_tokens: float | None = None
    output_cost_per_token_above_200k_tokens_priority: float | None = None
    output_cost_per_token_above_272k_tokens_priority: float | None = None
    output_cost_per_token_above_272k_tokens_flex: float | None = None
    output_cost_per_token_above_272k_tokens_ultrafast: float | None = None
    output_cost_per_token_above_200k_tokens_batches: float | None = None
    output_cost_per_token_above_200k_tokens_flex: float | None = None
    output_cost_per_token_above_100k_tokens_batches: float | None = None
    output_cost_per_token_above_272k_tokens_batches: float | None = None
    output_cost_per_character_above_128k_tokens: float | None = None
    output_cost_per_image: float | None = None
    output_cost_per_image_token: float | None = None
    output_cost_per_image_token_batches: float | None = None
    output_cost_per_image_token_priority: float | None = None
    output_cost_per_image_token_flex: float | None = None
    output_cost_per_video_token: float | None = None
    output_cost_per_reasoning_token: float | None = None
    output_cost_per_reasoning_token_flex: float | None = None
    output_cost_per_reasoning_token_priority: float | None = None
    output_cost_per_video: float | None = None
    output_cost_per_video_per_second: float | None = None
    output_cost_per_audio_per_second: float | None = None
    search_context_cost_per_query: dict[str, Any] | None = None
    search_queries_cost_per_query: float | SearchContextCostPerQuery | None = None
    google_maps_grounding_cost_per_query: float | None = None
    citation_cost_per_token: float | None = None
    cache_read_input_token_cost_above_272k_tokens: float | None = None
    cache_read_input_token_cost_above_512k_tokens: float | None = None
    input_cost_per_image_token: float | None = None
    input_cost_per_image_token_priority: float | None = None
    input_cost_per_video_token: float | None = None
    input_cost_per_token_above_272k_tokens: float | None = None
    input_cost_per_token_above_512k_tokens: float | None = None
    output_cost_per_token_above_272k_tokens: float | None = None
    output_cost_per_token_above_512k_tokens: float | None = None
    output_vector_size: int | None = None
    ocr_cost_per_page: float | None = None
    ocr_cost_per_page_batches: float | None = None
    ocr_cost_per_credit: float | None = None
    annotation_cost_per_page: float | None = None
    annotation_cost_per_page_batches: float | None = None
    ocr_add_on_cost_per_page: float | None = None
    ocr_query_fields_cost_per_page: float | None = None
    regional_processing_uplift_multiplier_eu: float | None = None
    regional_processing_uplift_multiplier_us: float | None = None
    fedramp_uplift_multiplier: float | None = None
    background_completion_window_discount_multiplier_2h: float | None = None
    background_completion_window_discount_multiplier_8h: float | None = None
    regional_endpoint_uplift_multiplier: float | None = None

    @classmethod
    def strip_custom_pricing_fields(cls, model_info: dict[str, Any]) -> dict[str, Any]:
        """Return a copy of ``model_info`` without per-deployment custom pricing fields.

        Used when registering a deployment's info under the shared
        ``{provider}/{model}`` key in ``litellm.model_cost``, so one deployment's
        pricing overrides don't pollute sibling deployments that share the same
        backend model. Full pricing stays under the deployment's unique model id.
        """
        return {k: v for k, v in model_info.items() if k not in cls.model_fields}

    def custom_pricing_overrides(self) -> Mapping[str, object]:
        return MappingProxyType(
            self.model_dump(include=set(CustomPricingLiteLLMParams.model_fields), exclude_none=True)
        )

    def per_second_pricing(self) -> Mapping[str, float]:
        return MappingProxyType(
            self.model_dump(
                include={"cost_per_second", "input_cost_per_second", "output_cost_per_second"}, exclude_none=True
            )
        )


DEPLOYMENT_SCOPED_PRICING_FIELDS: Final[frozenset[str]] = frozenset({"off_peak_pricing"})

DEPLOYMENT_SCOPED_CAPABILITY_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "supports_regex_lookaround",
        "supports_assistant_prefill",
        "supports_bedrock_native_structured_output",
        "supports_bedrock_native_structured_output_by_default",
        "bedrock_supports_native_structured_output_by_default_v2",
        "supports_per_turn_control",
        "supports_thinking_token_count",
        "supports_per_turn_effort",
        "bedrock_supports_prompt_cache_ttl",
        "supports_logprobs",
        "supports_server_side_fallback",
        "supports_pdf_input",
        "supports_continuation",
        "gemini_supports_media_resolution",
        "gemini_supports_global_media_resolution",
        "reasoning_modes",
        "reasoning_contexts",
        "supports_persistent_reasoning",
    }
)

DEPLOYMENT_SCOPED_TOKEN_LIMIT_FIELDS: Final[frozenset[str]] = frozenset(
    {"max_input_tokens", "max_output_tokens", "max_tokens"}
)

DEPLOYMENT_SCOPED_RATE_LIMIT_FIELDS: Final[frozenset[str]] = frozenset({"tpm", "rpm"})

DEPLOYMENT_SCOPED_TOKEN_COUNT_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "token_count_framing",
        "token_count_tool_framing",
        "token_count_responses_framing",
        "token_count_responses_tool_framing",
        "token_count_user_turn_framing",
        "token_count_tool_call_framing",
        "token_count_host_rendered_tool_framing",
        "token_count_thinking_framing",
        "token_count_non_thinking_framing",
        "token_count_thinking_on_by_default",
        "token_count_thinking_switches",
        "token_count_responses_thinking_switches",
        "token_count_model",
    }
)

SHARED_BACKEND_MODEL_INFO_FIELDS: Final[frozenset[str]] = (
    frozenset(ModelInfoBase.__required_keys__ | ModelInfoBase.__optional_keys__)
    - frozenset(CustomPricingLiteLLMParams.model_fields)
    - DEPLOYMENT_SCOPED_PRICING_FIELDS
    - DEPLOYMENT_SCOPED_CAPABILITY_FIELDS
    - DEPLOYMENT_SCOPED_TOKEN_COUNT_FIELDS
    - DEPLOYMENT_SCOPED_TOKEN_LIMIT_FIELDS
    - DEPLOYMENT_SCOPED_RATE_LIMIT_FIELDS
)

SHARED_ONLY_WHEN_TRUE_CAPABILITY_FIELDS: Final[frozenset[str]] = frozenset(
    {"supports_box_questions", "supports_thinking_block_binding"}
)


def _belongs_on_shared_backend_key(field: str, value: object) -> bool:
    if field in SHARED_ONLY_WHEN_TRUE_CAPABILITY_FIELDS:
        return value is True
    return field in SHARED_BACKEND_MODEL_INFO_FIELDS


def shared_backend_model_info(model_info: dict[str, Any]) -> dict[str, Any]:
    """Return only the fields safe to register under a shared ``{provider}/{model}``
    key in ``litellm.model_cost``: cost-map schema fields (``ModelInfoBase``) minus
    per-deployment pricing overrides, deployment-scoped pricing blocks such as
    ``off_peak_pricing``, and a deployment's token and rate limits, which every sibling on
    the same backend model would otherwise report as its own. Per-deployment metadata (``id``, ``access_via_team_ids``,
    arbitrary custom keys) never belongs on the shared key; it stays under the
    deployment's unique model id.

    A ``SHARED_ONLY_WHEN_TRUE_CAPABILITY_FIELDS`` flag reaches the shared key only as
    ``True``. Its reader checks the deployment's own flag first, so a ``False`` or
    non-boolean value already applies to its deployment, and on the shared key it would
    only take the capability away from same-model deployments that set no flag.
    """
    return {k: v for k, v in model_info.items() if _belongs_on_shared_backend_key(k, v)}


ABOVE_THRESHOLD_COST_KEY_PATTERN: Final = re.compile(r"_above_\d+k?_tokens(?:_batches)?$")

_PRICING_FIELD_EXEMPTIONS: Final[frozenset[str]] = frozenset({"output_vector_size"})

SERVER_DERIVED_PRICING_FIELDS: Final[frozenset[str]] = (
    frozenset(CustomPricingLiteLLMParams.model_fields) - _PRICING_FIELD_EXEMPTIONS
)


def is_server_derived_pricing_key(key: str) -> bool:
    """Whether ``/model/info`` can fill ``key`` into ``model_info`` from the cost map.

    Two sources, because ``get_model_info`` emits two: the declared pricing fields, and
    the tiered ``*_above_<N>_tokens`` rates that ride through on a pattern match and are
    declared nowhere. Both are read here from the same objects the read path uses, so the
    set cannot drift as new rates are added.
    """
    return key in SERVER_DERIVED_PRICING_FIELDS or ABOVE_THRESHOLD_COST_KEY_PATTERN.search(key) is not None


PRICING_OVERRIDES_KEY: Final = "pricing_overrides"
COST_MAP_LOOKUP_KEY: Final = "key"


def without_server_derived_pricing(model_info: Mapping[str, Any]) -> Mapping[str, Any]:
    """Drop the pricing ``/model/info`` derives for display, keeping everything else.

    ``/model/info`` fills a deployment's missing pricing in from the cost map so the
    Admin UI has a rate to show. Clients that echo that response back on save would
    otherwise persist the display value as a real per-deployment override, freezing the
    deployment at that day's price where no cost map refresh can reach it. A deployment's
    own pricing belongs on ``litellm_params``, which is unaffected.
    """
    return MappingProxyType(
        {k: v for k, v in model_info.items() if k != PRICING_OVERRIDES_KEY and not is_server_derived_pricing_key(k)}
    )


def echoed_cost_map_pricing_fields(model_info: Mapping[str, object]) -> tuple[str, ...]:
    """Pricing fields a stored ``model_info`` blob copied from a ``/model/info`` response.

    Only ``litellm.get_model_info`` emits ``key`` (the resolved cost-map entry), so a stored
    blob carrying it alongside pricing fields holds the cost map as it stood on the day the
    row was saved, not a price anyone typed. Rows saved before 1.102 through the Admin UI
    edit form look exactly like this, and a price typed into ``litellm_params`` never does.
    """
    if COST_MAP_LOOKUP_KEY not in model_info:
        return ()
    return tuple(sorted(k for k in model_info if is_server_derived_pricing_key(k)))


def echoed_cost_map_fields(
    model_info: Mapping[str, object], *cost_map_entries: Mapping[str, object]
) -> tuple[str, ...]:
    """Fields a ``/model/info`` echo copied from the cost map unchanged.

    Only ``litellm.get_model_info`` emits ``key``, so a blob carrying it is an echo of that
    response. Anything in it that still equals a resolved cost-map entry is a display value
    nobody typed; a value the operator edited differs from every entry and stays a real override.
    Callers pass both the live entry, which the router rewrites with each deployment's own
    overrides, and the catalog entry as loaded, so a reset to the catalog value reads as an echo either way.
    """
    if COST_MAP_LOOKUP_KEY not in model_info:
        return ()
    return tuple(
        sorted(k for k, v in model_info.items() if any(k in entry and entry[k] == v for entry in cost_map_entries))
    )


def pricing_override_fields(*sources: Mapping[str, object]) -> tuple[str, ...]:
    return tuple(
        sorted(
            frozenset(
                k for source in sources for k, v in source.items() if v is not None and is_server_derived_pricing_key(k)
            )
        )
    )


agentic_loop_internal_litellm_params: Final = list(AGENTIC_LOOP_KWARG_NAMES)

bedrock_batch_litellm_params: Final = BEDROCK_BATCH_KWARG_NAMES

TRUSTED_CALLBACK_VARS_FIELD: Final = _litellm_params.TRUSTED_CALLBACK_VARS_FIELD
ADDRESSED_RESPONSE_ID_FIELD: Final = _litellm_params.ADDRESSED_RESPONSE_ID_FIELD
ADDRESSED_COMPARISON_RESPONSE_ID_FIELD: Final = _litellm_params.ADDRESSED_COMPARISON_RESPONSE_ID_FIELD

anthropic_wif_litellm_params: Final = tuple(sorted(ANTHROPIC_WIF_KWARGS_KEYS))
openai_wif_litellm_params: Final = tuple(sorted(OPENAI_WIF_KWARGS_KEYS))
oauth_token_exchange_litellm_params: Final = (
    "token_exchange_audience",
    "token_exchange_endpoint",
    "token_exchange_profile",
    "token_exchange_scope",
)
provider_oauth_litellm_params: Final = (
    "oauth_client_credentials",
    "oauth_token_url",
    "oauth_client_id",
    "oauth_client_secret",
    "oauth_scope",
)
github_copilot_oauth_litellm_params: Final = (
    "github_copilot_auth_type",
    "github_copilot_host",
    "github_copilot_app_id",
    "github_copilot_app_installation_id",
    "github_copilot_app_private_key_ref",
    "github_copilot_app_private_key",
)
OIDC_SECRET_REFERENCE_PREFIX: Final = "oidc/"
API_KEY_SECRET_REFERENCE_REJECTION: Final = (
    "Rejected Request: api_key holds an oidc/ secret reference, which only a deployment or credential a proxy "
    "admin configures can carry."
)


API_KEY_UPSTREAM_PARAMS: Final = (
    "api_base",
    "base_url",
    "aws_bedrock_runtime_endpoint",
    "s3_endpoint_url",
    "sagemaker_base_url",
    "deployment_url",
)


_DEFAULT_PORTS: Final = MappingProxyType({"http": 80, "ws": 80, "https": 443, "wss": 443})


def _origin(url: str) -> str:
    text: Final = url.strip()
    try:
        parts: Final = urlsplit(text)
        explicit_port: Final = parts.port
    except ValueError:
        return text.rstrip("/").lower()
    host: Final = (parts.hostname or "").rstrip(".")
    if not host:
        return text.rstrip("/").lower()
    scheme: Final = parts.scheme.lower()
    port: Final = explicit_port if explicit_port is not None else _DEFAULT_PORTS.get(scheme)
    return f"{scheme}://{host}" if port is None else f"{scheme}://{host}:{port}"


_URL_IN_MODEL: Final = re.compile(r"https?://\S+", re.IGNORECASE)


def _model_url(model: object) -> str | None:
    found: Final = _URL_IN_MODEL.search(model) if isinstance(model, str) else None
    return None if found is None else found.group(0)


def upstream_origins(params: Mapping[str, object]) -> frozenset[str]:
    values: Final = (*(params.get(key) for key in API_KEY_UPSTREAM_PARAMS), _model_url(params.get("model")))
    return frozenset(_origin(value) for value in values if isinstance(value, str) and value)


class AdminApiKeySecretReference(str):
    """An ``oidc/`` api_key reference read from a source only a proxy admin writes: a proxy-level deployment or a
    stored credential. The call path swaps only this type for the secret it points to, so the same text arriving
    in a request, a prompt template, or a row a non-admin wrote is sent as written, and the secret goes only to the
    origins the admin configured beside the reference."""

    def __new__(cls, reference: str, origins: frozenset[str]) -> "AdminApiKeySecretReference":
        return super().__new__(cls, reference)

    def __init__(self, reference: str, origins: frozenset[str]) -> None:
        super().__init__()
        self.origins: Final = origins

    def __reduce__(self) -> tuple[type["AdminApiKeySecretReference"], tuple[str, frozenset[str]]]:
        return type(self), (str(self), self.origins)

    def may_reach(self, upstream: Mapping[str, object]) -> bool:
        destinations: Final = upstream_origins(upstream)
        return destinations <= self.origins if destinations else not self.origins

    @classmethod
    def __get_pydantic_core_schema__(cls, source: object, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
        return core_schema.is_instance_schema(cls, serialization=core_schema.to_string_ser_schema())


class CredentialApiKeySecretReference(AdminApiKeySecretReference):
    """An admin ``oidc/`` api_key reference stored in a named credential, so its origins are the credential's own."""


def _unmarked_api_key_secret_reference(params: Mapping[str, object]) -> str | None:
    api_key: Final = params.get("api_key")
    if (
        not isinstance(api_key, str)
        or isinstance(api_key, AdminApiKeySecretReference)
        or not api_key.startswith(OIDC_SECRET_REFERENCE_PREFIX)
    ):
        return None
    return api_key


def admin_api_key_secret_reference(params: Mapping[str, object]) -> Mapping[str, object]:
    api_key: Final = _unmarked_api_key_secret_reference(params)
    if api_key is None:
        return params
    return {**params, "api_key": AdminApiKeySecretReference(api_key, upstream_origins(params))}


def credential_api_key_secret_reference(credential_values: Mapping[str, object]) -> Mapping[str, object]:
    api_key: Final = _unmarked_api_key_secret_reference(credential_values)
    if api_key is None:
        return credential_values
    reference: Final = CredentialApiKeySecretReference(api_key, upstream_origins(credential_values))
    return {**credential_values, "api_key": reference}


server_owned_wif_litellm_params: Final = (
    anthropic_wif_litellm_params
    + openai_wif_litellm_params
    + oauth_token_exchange_litellm_params
    + github_copilot_oauth_litellm_params
    + provider_oauth_litellm_params
    + ("anthropic_auth_type", "chatgpt_auth_file")
)
secret_bearing_wif_litellm_params: Final = tuple(
    sorted(
        WIF_SECRET_BEARING_KEYS
        | {"github_copilot_app_private_key_ref", "github_copilot_app_private_key", "oauth_client_secret"}
    )
)

all_litellm_params = [  # rebind-ok: two star imports in litellm/__init__.py re-bind it
    *OWNED_KWARG_NAMES,
    *KWARG_ARTIFACTS,
    *StandardCallbackDynamicParams.__annotations__,
    *CustomPricingLiteLLMParams.model_fields,
]


def is_litellm_owned_kwarg(name: str) -> bool:
    return (
        name in all_litellm_params
        or name.startswith(INTERNAL_KWARG_PREFIX)
        or ABOVE_THRESHOLD_COST_KEY_PATTERN.search(name) is not None
    )


class KeyGenerationConfig(TypedDict, total=False):
    required_params: list[str]  # specify params that must be present in the key generation request


class TeamUIKeyGenerationConfig(KeyGenerationConfig):
    allowed_team_member_roles: list[str]


class PersonalUIKeyGenerationConfig(KeyGenerationConfig):
    allowed_user_roles: list[str]


class StandardKeyGenerationConfig(TypedDict, total=False):
    team_key_generation: TeamUIKeyGenerationConfig
    personal_key_generation: PersonalUIKeyGenerationConfig


class BudgetConfig(LiteLLMBaseModel):
    max_budget: float | None = None
    budget_duration: str | None = None
    tpm_limit: int | None = None
    rpm_limit: int | None = None

    def __init__(self, **data: Any) -> None:
        # Map time_period to budget_duration if present
        if "time_period" in data:
            data["budget_duration"] = data.pop("time_period")

        # Map budget_limit to max_budget if present
        if "budget_limit" in data:
            data["max_budget"] = data.pop("budget_limit")

        super().__init__(**data)


GenericBudgetConfigType = dict[str, BudgetConfig]


class LlmProviders(str, Enum):
    OATHBREAKER = "oathbreaker"
    REFUSELESS = "refuseless"
    OPENAI = "openai"
    CHATGPT = "chatgpt"
    OPENAI_LIKE = "openai_like"  # embedding only
    JINA_AI = "jina_ai"
    XAI = "xai"
    ZAI = "zai"
    BIGMODEL = "bigmodel"
    CUSTOM_OPENAI = "custom_openai"
    TEXT_COMPLETION_OPENAI = "text-completion-openai"
    COHERE = "cohere"
    COHERE_CHAT = "cohere_chat"
    CLARIFAI = "clarifai"
    ANTHROPIC = "anthropic"
    ANTHROPIC_TEXT = "anthropic_text"
    ANTHROPIC_GOOGLE_CLOUD = "anthropic_google_cloud"
    BYTEZ = "bytez"
    REPLICATE = "replicate"
    REDUCTO = "reducto"
    AWS_TEXTRACT = "aws_textract"
    RUNWAYML = "runwayml"
    AWS_POLLY = "aws_polly"
    TRANSCRIBE = "transcribe"
    HUGGINGFACE = "huggingface"
    TOGETHER_AI = "together_ai"
    OPENROUTER = "openrouter"
    DATAROBOT = "datarobot"
    VERTEX_AI = "vertex_ai"
    VERTEX_AI_BETA = "vertex_ai_beta"
    GEMINI = "gemini"
    ABLITERATION = "abliteration"
    AI21 = "ai21"
    BASETEN = "baseten"
    BLACK_FOREST_LABS = "black_forest_labs"
    AZURE = "azure"
    AZURE_TEXT = "azure_text"
    AZURE_AI = "azure_ai"
    SAGEMAKER = "sagemaker"
    SAGEMAKER_CHAT = "sagemaker_chat"
    SAGEMAKER_NOVA = "sagemaker_nova"
    BEDROCK = "bedrock"
    VLLM = "vllm"
    NLP_CLOUD = "nlp_cloud"
    PETALS = "petals"
    OOBABOOGA = "oobabooga"
    OLLAMA = "ollama"
    OLLAMA_CHAT = "ollama_chat"
    DEEPINFRA = "deepinfra"
    CLF_AI_GATEWAY = "clf_ai_gateway"
    PERPLEXITY = "perplexity"
    PERPLEXITY_ORCHESTRATOR = "perplexity_orchestrator"
    TYPESAFE = "typesafe"
    PARALLEL_AI = "parallel_ai"
    NACE = "nace"
    STRANDS_DECIDER = "strands_decider"
    LAYA = "laya"
    BESPOKE = "bespoke"
    EEVO = "eevo"
    BIVIA = "bivia"
    EMPIRIOLABS = "empiriolabs"
    EU_JEV = "eu_jev"
    MISTRAL = "mistral"
    MILVUS = "milvus"
    GROQ = "groq"
    A2A = "a2a"
    GIGACHAT = "gigachat"
    NVIDIA_NIM = "nvidia_nim"
    NVIDIA_RIVA = "nvidia_riva"
    GNANI = "gnani"
    SONIOX = "soniox"
    ZOOM_AI = "zoom_ai"
    CEREBRAS = "cerebras"
    NADIR = "nadir"
    AI21_CHAT = "ai21_chat"
    VOLCENGINE = "volcengine"
    CODESTRAL = "codestral"
    TEXT_COMPLETION_CODESTRAL = "text-completion-codestral"
    DASHSCOPE = "dashscope"
    QWENCLOUD = "qwencloud"
    QWEN_AI_PLATFORM = "qwen_ai_platform"
    MODELSCOPE = "modelscope"
    MOONSHOT = "moonshot"
    PUBLICAI = "publicai"
    V0 = "v0"
    VISPARK = "vispark"
    MORPH = "morph"
    OPENCODE = "opencode"
    OPENCODE_GO = "opencode_go"
    LAMBDA_AI = "lambda_ai"
    INCEPTION = "inception"
    TEXT_COMPLETION_INCEPTION = "text-completion-inception"
    DEEPSEEK = "deepseek"
    SAMBANOVA = "sambanova"
    MARITALK = "maritalk"
    VOYAGE = "voyage"
    CLOUDFLARE = "cloudflare"
    XINFERENCE = "xinference"
    FIREWORKS_AI = "fireworks_ai"
    FRIENDLIAI = "friendliai"
    FEATHERLESS_AI = "featherless_ai"
    WATSONX = "watsonx"
    SCALEDOWN = "scaledown"
    WATSONX_TEXT = "watsonx_text"
    TRITON = "triton"
    PREDIBASE = "predibase"
    DATABRICKS = "databricks"
    DATABRICKS_AGENT = "databricks_agent"
    EMPOWER = "empower"
    GITHUB = "github"
    RAGFLOW = "ragflow"
    COMPACTIFAI = "compactifai"
    DOCKER_MODEL_RUNNER = "docker_model_runner"
    CUSTOM = "custom"
    LITELLM_PROXY = "litellm_proxy"
    HOSTED_VLLM = "hosted_vllm"
    TENCENT = "tencent"
    LLAMAFILE = "llamafile"
    LM_STUDIO = "lm_studio"
    GALADRIEL = "galadriel"
    NEBIUS = "nebius"
    INFINITY = "infinity"
    DEEPGRAM = "deepgram"
    ELEVENLABS = "elevenlabs"
    GRADIUM = "gradium"
    NOVITA = "novita"
    AIOHTTP_OPENAI = "aiohttp_openai"
    LANGFUSE = "langfuse"
    HUMANLOOP = "humanloop"
    TOPAZ = "topaz"
    SAP_GENERATIVE_AI_HUB = "sap"
    ASSEMBLYAI = "assemblyai"
    AZURE_SPEECH = "azure_speech"
    CHARITY_ENGINE = "charity_engine"
    GITHUB_COPILOT = "github_copilot"
    SNOWFLAKE = "snowflake"
    GRADIENT_AI = "gradient_ai"
    LLAMA = "meta_llama"
    NSCALE = "nscale"
    PG_VECTOR = "pg_vector"
    S3_VECTORS = "s3_vectors"
    VALKEY = "valkey"
    MONGODB = "mongodb"
    OPENSEARCH = "opensearch"
    HELICONE = "helicone"
    HYPERBOLIC = "hyperbolic"
    RECRAFT = "recraft"
    FAL_AI = "fal_ai"
    STABILITY = "stability"
    HEROKU = "heroku"
    AIML = "aiml"
    COMETAPI = "cometapi"
    OCI = "oci"
    AUTO_ROUTER = "auto_router"
    VERCEL_AI_GATEWAY = "vercel_ai_gateway"
    EDENAI = "edenai"
    DOTPROMPT = "dotprompt"
    MANUS = "manus"
    WANDB = "wandb"
    OVHCLOUD = "ovhcloud"
    SCALEWAY = "scaleway"
    LEMONADE = "lemonade"
    AMAZON_NOVA = "amazon_nova"
    A2A_AGENT = "a2a_agent"
    LANGGRAPH = "langgraph"
    LANGFLOW = "langflow"
    MICROSOFT_365_COPILOT = "microsoft_365_copilot"
    MINIMAX = "minimax"
    SYNTHETIC = "synthetic"
    APERTIS = "apertis"
    NANOGPT = "nano-gpt"
    POE = "poe"
    CHUTES = "chutes"
    NEOSANTARA = "neosantara"
    AIAND = "aiand"
    PARASAIL = "parasail"
    XIAOMI_MIMO = "xiaomi_mimo"
    TENSORMESH = "tensormesh"
    LIBERTAI = "libertai"
    RESETDATA = "resetdata"
    PINSTRIPES = "pinstripes"
    COGNITION = "cognition"
    CORALBRICKS = "coralbricks"
    CORTECS = "cortecs"
    SCX_AI = "scx-ai"
    PRISM = "prism"
    OPENINFER = "openinfer"
    INFERENCEAPIS = "inferenceapis"
    CYSUO = "cysuo"
    HOSTINGER_ROUTER = "hostinger_router"
    ZEROGPU = "zerogpu"
    DARKBLOOM = "darkbloom"
    META = "meta"
    SAIL = "sail"
    REKA = "reka"
    STREAMLAKE = "streamlake"
    WALLY = "wally"
    HUAWEI_MAAS = "huawei_maas"
    LYCEUM = "lyceum"
    COREWEAVE = "coreweave"
    SARVAM = "sarvam"
    LITELLM_AGENT = "litellm_agent"
    CURSOR = "cursor"
    BEDROCK_MANTLE = "bedrock_mantle"
    GDC = "gdc"
    KYMA = "kyma"


# Create a set of all provider values for quick lookup
LlmProvidersSet: Final = {provider.value for provider in LlmProviders}

# File and Batch API providers that are OpenAI-compatible
OPENAI_COMPATIBLE_BATCH_AND_FILES_PROVIDERS: set[str] = {
    LlmProviders.OPENAI.value,
    LlmProviders.HOSTED_VLLM.value,
    LlmProviders.LITELLM_PROXY.value,
}

FILE_CONTENT_STREAMING_PROVIDERS: Final[frozenset[str]] = frozenset(
    {*OPENAI_COMPATIBLE_BATCH_AND_FILES_PROVIDERS, LlmProviders.VERTEX_AI.value, LlmProviders.GEMINI.value}
)

LITELLM_EXECUTED_BATCH_PROVIDERS: Final[frozenset[str]] = frozenset({LlmProviders.HOSTED_VLLM.value})

ListBatchesSupportedProvider = Literal["openai", "azure", "hosted_vllm", "litellm_proxy", "vertex_ai", "xai"]

LIST_BATCHES_SUPPORTED_PROVIDERS: Final[frozenset[str]] = frozenset(get_args(ListBatchesSupportedProvider))

CANCEL_BATCH_SUPPORTED_PROVIDERS: Final[frozenset[str]] = frozenset(
    {
        *OPENAI_COMPATIBLE_BATCH_AND_FILES_PROVIDERS,
        LlmProviders.AZURE.value,
        LlmProviders.VERTEX_AI.value,
        LlmProviders.BEDROCK.value,
        LlmProviders.XAI.value,
    }
)


class SearchProviders(str, Enum):
    """
    Enum for search provider types.
    Separate from LlmProviders for semantic clarity.
    """

    PERPLEXITY = "perplexity"
    TAVILY = "tavily"
    PARALLEL_AI = "parallel_ai"
    EXA_AI = "exa_ai"
    BRAVE = "brave"
    GOOGLE_PSE = "google_pse"
    DATAFORSEO = "dataforseo"
    FIRECRAWL = "firecrawl"
    FASTCRW = "fastcrw"
    SEARXNG = "searxng"
    LINKUP = "linkup"
    DUCKDUCKGO = "duckduckgo"
    SEARCHAPI = "searchapi"
    SERPER = "serper"
    SELTZ = "seltz"
    YOU_COM = "you_com"
    APISERPENT = "apiserpent"
    TINYFISH = "tinyfish"
    AGENTCORE = "agentcore"
    NIMBLE = "nimble"
    BING_GROUNDING = "bing_grounding"
    WEBIQ = "webiq"
    DEEPSEEK = "deepseek"
    XAI = "xai"
    LITELLM_PROXY = "litellm_proxy"


# Create a set of all search provider values for quick lookup
SearchProvidersSet: Final = {provider.value for provider in SearchProviders}


class SandboxProviders(str, Enum):
    """
    Enum for code execution sandbox provider types.
    Separate from LlmProviders for semantic clarity.
    """

    E2B = "e2b"
    OPENSANDBOX = "opensandbox"


class LiteLLMLoggingBaseClass:
    """
    Base class for logging pre and post call

    Meant to simplify type checking for logging obj.
    """

    def pre_call(self, input, api_key, model=None, additional_args=None) -> None:
        pass

    def post_call(self, original_response, input=None, api_key=None, additional_args=None) -> None:
        pass


TokenCountMessagesFormat: TypeAlias = Literal["openai", "anthropic"]


@dataclass(frozen=True, slots=True)
class FailureLoggedCost:
    cost: float


@dataclass(frozen=True, slots=True)
class CountContextManagement:
    spec: JsonValue
    drop_invalid_edits: bool


class TokenCountResponse(LiteLLMPydanticObjectBase):
    total_tokens: int
    request_model: str
    model_used: str
    tokenizer_type: str
    count_source: TokenCountSource | None = None
    original_response: dict | None = None
    """
    Original Response from upstream API call - if an API call was made for token counting
    """
    error: bool = False
    error_message: str | None = None
    """
    HTTP status code from the token counting API (e.g., 200 for success, 429 for rate limit, 400 for bad request)
    """
    status_code: int | None = None
    rejected_before_provider_call: bool = Field(default=False, exclude=True)


class CustomHuggingfaceTokenizer(TypedDict):
    identifier: str
    revision: str  # usually 'main'
    auth_token: str | None


class LITELLM_IMAGE_VARIATION_PROVIDERS(Enum):
    """
    Try using an enum for endpoints. This should make it easier to track what provider is supported for what endpoint.
    """

    OPENAI = LlmProviders.OPENAI.value
    TOPAZ = LlmProviders.TOPAZ.value


class HttpHandlerRequestFields(TypedDict, total=False):
    data: dict  # request body
    params: dict  # query params
    files: dict  # file uploads
    content: Any  # raw content


class ProviderSpecificHeader(TypedDict):
    custom_llm_provider: str
    extra_headers: dict
    native_anthropic_messages_only: NotRequired[ReadOnly[bool]]


class SelectTokenizerResponse(TypedDict):
    type: Literal["openai_tokenizer", "huggingface_tokenizer"]
    tokenizer: ReadOnly["Tokenizer"]


class LiteLLMFineTuningJob(FineTuningJob):
    _hidden_params: dict = {}

    @property
    def hidden_params(self) -> dict[str, object]:  # mutable-ok: API requires mutation
        return self._hidden_params

    @hidden_params.setter
    def hidden_params(self, hidden_params: dict[str, object]) -> None:  # mutable-ok: API requires mutation
        self._hidden_params = hidden_params

    seed: int | None = None

    def __init__(self, **kwargs) -> None:
        if "error" in kwargs and kwargs["error"] is not None:
            # check if error is all None - if so, set error to None
            if all(value is None for value in kwargs["error"].values()):
                kwargs["error"] = None
        super().__init__(**kwargs)
        self._hidden_params = kwargs.get("_hidden_params", {})


class _BatchInputTokensDetails(BaseModel):
    model_config = ConfigDict(frozen=True)

    cached_tokens: int | None = None


class _BatchOutputTokensDetails(BaseModel):
    model_config = ConfigDict(frozen=True)

    reasoning_tokens: int | None = None


class _BatchTokenCounts(BaseModel):
    model_config = ConfigDict(frozen=True)

    input_tokens: int
    output_tokens: int
    total_tokens: int | None = None
    input_tokens_details: _BatchInputTokensDetails | None = None
    output_tokens_details: _BatchOutputTokensDetails | None = None


def _parse_batch_token_counts(value: object) -> _BatchTokenCounts | None:
    if not isinstance(value, Mapping):
        return None
    try:
        return _BatchTokenCounts.model_validate(value)
    except ValidationError:
        return None


def _prompt_details_with_cached_tokens(
    details: PromptTokensDetailsWrapper | None, cached_tokens: int | None
) -> PromptTokensDetailsWrapper | None:
    if not cached_tokens:
        return details
    return (details or PromptTokensDetailsWrapper()).model_copy(update={"cached_tokens": cached_tokens})


def _completion_details_with_reasoning_tokens(
    details: CompletionTokensDetailsWrapper | None, reasoning_tokens: int | None
) -> CompletionTokensDetailsWrapper | None:
    if not reasoning_tokens:
        return details
    return (details or CompletionTokensDetailsWrapper()).model_copy(update={"reasoning_tokens": reasoning_tokens})


def _usage_with_batch_token_counts(usage: Usage, counts: _BatchTokenCounts) -> Usage:
    return usage.model_copy(
        update={
            "prompt_tokens": counts.input_tokens,
            "completion_tokens": counts.output_tokens,
            "total_tokens": (
                counts.input_tokens + counts.output_tokens if counts.total_tokens is None else counts.total_tokens
            ),
            "prompt_tokens_details": _prompt_details_with_cached_tokens(
                usage.prompt_tokens_details,
                counts.input_tokens_details.cached_tokens if counts.input_tokens_details else None,
            ),
            "completion_tokens_details": _completion_details_with_reasoning_tokens(
                usage.completion_tokens_details,
                counts.output_tokens_details.reasoning_tokens if counts.output_tokens_details else None,
            ),
        }
    )


class _ProviderBatchUsageDetails(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)

    input_tokens_details: Mapping[str, JsonValue] | None = None
    output_tokens_details: Mapping[str, JsonValue] | None = None


def _provider_batch_usage_details(usage: Usage) -> _ProviderBatchUsageDetails:
    try:
        return _ProviderBatchUsageDetails.model_validate(usage)
    except ValidationError:
        return _ProviderBatchUsageDetails()


def _has_unparsed_batch_token_counts(usage: Usage) -> bool:
    provider_fields: Final = usage.model_extra or {}
    sent_batch_counts: Final = "input_tokens" in provider_fields or "output_tokens" in provider_fields
    return sent_batch_counts and _parse_batch_token_counts(provider_fields) is None


def _batch_usage_from_chat_usage(usage: Usage) -> BatchUsage:
    provider_details: Final = _provider_batch_usage_details(usage)
    cached_tokens: Final = usage.prompt_tokens_details.cached_tokens if usage.prompt_tokens_details else None
    reasoning_tokens: Final = (
        usage.completion_tokens_details.reasoning_tokens if usage.completion_tokens_details else None
    )
    return BatchUsage(
        input_tokens=usage.prompt_tokens,
        input_tokens_details=InputTokensDetails.model_validate(
            {**(provider_details.input_tokens_details or {}), "cached_tokens": cached_tokens or 0}
        ),
        output_tokens=usage.completion_tokens,
        output_tokens_details=OutputTokensDetails.model_validate(
            {**(provider_details.output_tokens_details or {}), "reasoning_tokens": reasoning_tokens or 0}
        ),
        total_tokens=usage.total_tokens,
    )


OPENAI_BATCH_STATUS_FOR_VLLM_ROUTER_STATUS: Final = MappingProxyType(
    {"pending": "validating", "running": "in_progress"}
)


def openai_batch_status(status: _JsonValue) -> _JsonValue:
    return OPENAI_BATCH_STATUS_FOR_VLLM_ROUTER_STATUS.get(status, status) if isinstance(status, str) else status


class LiteLLMBatch(Batch):
    _hidden_params: dict = {}

    object: Literal["batch"] = "batch"

    @field_validator("object", mode="before")
    @classmethod
    def _default_missing_object_type(cls, value: _JsonValue) -> _JsonValue:
        return "batch" if value is None else value

    @field_validator("status", mode="before")
    @classmethod
    def _map_vllm_router_status(cls, value: _JsonValue) -> _JsonValue:
        return openai_batch_status(value)

    @property
    def hidden_params(self) -> dict[str, _JsonValue]:  # mutable-ok: API requires mutation
        return self._hidden_params

    @hidden_params.setter
    def hidden_params(self, hidden_params: dict[str, _JsonValue]) -> None:  # mutable-ok: API requires mutation
        self._hidden_params = hidden_params

    usage: Usage | None = None

    @field_validator("usage", mode="before")
    @classmethod
    def _usage_from_batch_token_counts(cls, value: _JsonValue) -> _JsonValue:
        counts: Final = _parse_batch_token_counts(value)
        return value if counts is None else _usage_with_batch_token_counts(Usage.model_validate(value), counts)

    @field_serializer("usage")
    def _serialize_usage_with_batch_fields(
        self, usage: Usage | None, info: FieldSerializationInfo
    ) -> Mapping[str, _JsonValue] | None:
        if not isinstance(usage, Usage):
            return usage
        chat_fields: Final = usage.model_dump(
            mode=info.mode,
            include=info.include,
            exclude=info.exclude,
            exclude_unset=info.exclude_unset,
            exclude_defaults=info.exclude_defaults,
            exclude_none=info.exclude_none,
        )
        if _has_unparsed_batch_token_counts(usage):
            return chat_fields
        return {
            **chat_fields,
            **_batch_usage_from_chat_usage(usage).model_dump(
                mode=info.mode,
                include=info.include,
                exclude=info.exclude,
                exclude_unset=info.exclude_unset,
                exclude_defaults=info.exclude_defaults,
                exclude_none=info.exclude_none,
            ),
        }

    def __contains__(self, key: str) -> bool:
        # Define custom behavior for the 'in' operator
        return hasattr(self, key)

    def get(self, key: str, default: object = None):
        # Custom .get() method to access attributes with a default value if the attribute doesn't exist
        return getattr(self, key, default)

    def __getitem__(self, key: str):
        # Allow dictionary-style access to attributes
        return getattr(self, key)

    def json(self, **kwargs: object):
        try:
            return self.model_dump()
        except Exception:
            # if using pydantic v1
            return self.dict()


_PROVIDER_ONLY_BATCH_USAGE_FIELDS: Final = frozenset(BatchUsage.model_fields) - frozenset(Usage.model_fields)


def batch_chat_usage(batch: LiteLLMBatch) -> Usage | None:
    if batch.usage is None:
        return None
    return Usage.model_validate(batch.usage.model_dump(exclude=set(_PROVIDER_ONLY_BATCH_USAGE_FIELDS)))


class LiteLLMRealtimeStreamLoggingObject(LiteLLMPydanticObjectBase):
    # Events are already well-formed provider dicts. Validating them against the
    # OpenAIRealtimeEvents union makes Pydantic try every member per event, which
    # floods thousands of ValidationErrors for events outside the union (e.g.
    # rate_limits.updated), blocks the event loop, and discards the session usage.
    results: SkipValidation[OpenAIRealtimeStreamList]
    usage: Usage
    service_tier: str | None = None
    id: str | None = None
    _hidden_params: dict = {}

    @property
    def hidden_params(self) -> dict[str, object]:  # mutable-ok: API requires mutation
        return self._hidden_params

    @hidden_params.setter
    def hidden_params(self, hidden_params: dict[str, object]) -> None:  # mutable-ok: API requires mutation
        self._hidden_params = hidden_params

    @field_serializer("results")
    def _serialize_results(self, results: OpenAIRealtimeStreamList) -> list[dict[str, Any]]:
        return [dict(event) for event in results]

    def __contains__(self, key: str) -> bool:
        # Define custom behavior for the 'in' operator
        return hasattr(self, key)

    def get(self, key: str, default: object = None):
        # Custom .get() method to access attributes with a default value if the attribute doesn't exist
        return getattr(self, key, default)

    def __getitem__(self, key: str):
        # Allow dictionary-style access to attributes
        return getattr(self, key)

    def json(self, **kwargs: object):
        try:
            return self.model_dump()
        except Exception:
            # if using pydantic v1
            return self.dict()


class RawRequestTypedDict(TypedDict, total=False):
    raw_request_api_base: str | None
    raw_request_body: dict | None
    raw_request_headers: dict | None
    error: str | None


from litellm.models.credentials import (  # noqa: E402
    CreateCredentialItem as CreateCredentialItem,
)
from litellm.models.credentials import CredentialBase as CredentialBase  # noqa: E402
from litellm.models.credentials import CredentialItem as CredentialItem  # noqa: E402


class ExtractedFileData(TypedDict):
    """
    TypedDict for storing processed file data

    Attributes:
        filename: Name of the file if provided
        content: The file content in bytes
        content_type: MIME type of the file
        headers: Any additional headers for the file
    """

    filename: str | None
    content: bytes
    content_type: str | None
    headers: Mapping[str, str]


class SpecialEnums(Enum):
    LITELM_MANAGED_FILE_ID_PREFIX = "litellm_proxy"
    LITELLM_MANAGED_FILE_COMPLETE_STR = (
        "litellm_proxy:{};unified_id,{};target_model_names,{};llm_output_file_id,{};llm_output_file_model_id,{}"
    )

    LITELLM_MANAGED_RESPONSE_COMPLETE_STR = "litellm:custom_llm_provider:{};model_id:{};response_id:{}"

    LITELLM_MANAGED_BATCH_COMPLETE_STR = "litellm_proxy;model_id:{};llm_batch_id:{}"

    LITELLM_MANAGED_RESPONSE_API_RESPONSE_ID_COMPLETE_STR = (
        "litellm_proxy:responses_api:response_id:{};user_id:{};team_id:{}"
    )

    LITELLM_MANAGED_GENERIC_RESPONSE_COMPLETE_STR = "litellm_proxy;model_id:{};generic_response_id:{}"  # generic implementation of 'managed batches' - used for finetuning and any future work.

    LITELLM_MANAGED_VIDEO_COMPLETE_STR = "litellm:custom_llm_provider:{};model_id:{};video_id:{}"

    LITELLM_PASSTHROUGH_MANAGED_ID_COMPLETE_STR = "litellm_proxy:passthrough;provider:{};unified_id,{};raw_id,{}"


class ServiceTier(Enum):
    """Enum for service tier types used in cost calculations."""

    AUTO = "auto"
    FLEX = "flex"
    BALANCED = "balanced"
    PRIORITY = "priority"
    FAST = "fast"
    ULTRAFAST = "ultrafast"


class DataResidency(Enum):
    """
    OpenAI data-residency / regional-processing regions.

    Inferred from the OpenAI api_base host (eu.api.openai.com -> EU,
    us.api.openai.com -> US). Used to apply the regional-processing
    cost uplift (see ``regional_processing_uplift_multiplier_<region>``
    on ModelInfo). gov.api.openai.com maps to FEDRAMP, which applies
    ``fedramp_uplift_multiplier`` instead.
    """

    US = "us"
    EU = "eu"
    FEDRAMP = "fedramp"


LLMResponseTypes = (
    ModelResponse
    | EmbeddingResponse
    | ImageResponse
    | OpenAIFileObject
    | LiteLLMBatch
    | LiteLLMFineTuningJob
    | AnthropicMessagesResponse
    | ResponsesAPIResponse
    | LiteLLMSendMessageResponse
)


class DynamicPromptManagementParamLiteral(str, Enum):
    """
    If any of these params are passed, the user is trying to use dynamic prompt management
    """

    CACHE_CONTROL_INJECTION_POINTS = "cache_control_injection_points"
    KNOWLEDGE_BASES = "knowledge_bases"
    VECTOR_STORE_IDS = "vector_store_ids"

    @classmethod
    def list_all_params(cls):
        return [param.value for param in cls]


class CallbacksByType(TypedDict):
    success: list[str]
    failure: list[str]
    success_and_failure: list[str]


CostResponseTypes = ModelResponse | TextCompletionResponse | EmbeddingResponse | ImageResponse | TranscriptionResponse


class PriorityReservationDict(TypedDict, total=False):
    """
    Dictionary format for priority reservation values.

    Used in litellm.priority_reservation to specify how much capacity to reserve
    for each priority level. Supports three formats:
    1. Percentage-based: {"type": "percent", "value": 0.9} -> 90% of capacity
    2. RPM-based: {"type": "rpm", "value": 900} -> 900 requests per minute
    3. TPM-based: {"type": "tpm", "value": 900000} -> 900,000 tokens per minute

    Attributes:
        type: The type of value - "percent", "rpm", or "tpm". Defaults to "percent".
        value: The numeric value. For percent (0.0-1.0), for rpm/tpm (absolute value).
    """

    type: Literal["percent", "rpm", "tpm"]
    value: float


ClassShareEntity: TypeAlias = Literal["team", "key", "customer_organization", "customer_member"]


ModelLimitBorrowingEntity: TypeAlias = Literal["team", "key", "customer_organization"]


class ModelLimitBorrowingConfig(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    borrow_idle_capacity: tuple[ModelLimitBorrowingEntity, ...] = Field(
        default=(),
        description="Entity types whose model_tpm_limit and model_rpm_limit on a model this limiter covers stop being ceilings. Each may run past them on capacity other callers are not using while the model is below saturation_threshold, up to its borrow cap when one is set, and is held to them once the model saturates. A customer organization's usage counts across every key its requests use.",
    )
    max_borrow_multiple: float | None = Field(
        default=None,
        ge=1,
        le=1_000_000,
        allow_inf_nan=False,
        description="Most a borrower may use on a model while it borrows idle capacity, as a multiple of its model_tpm_limit or model_rpm_limit. It applies to every listed entity type. A team or key that sets model_limit_max_borrow_multiple in its metadata uses that value instead. None lets a borrower without its own value use everything up to the model limit.",
    )


class PriorityClassShareConfig(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    split_equally_among_active: tuple[ClassShareEntity, ...] = Field(
        default=(),
        description="Entity types that each take an equal slice of their priority class's share of a model, renormalized over the classes active on the model in the current window. Once the model saturates each is held to its own slice instead of the class pool. A request that matches several listed types counts under one of them: its team first, so customer headers cannot move a team's key off the team's slice, then customer_member, then customer_organization, then key.",
    )


class PriorityReservationSettings(LiteLLMBaseModel):
    """
    Settings for priority-based rate limiting reservation.

    Defines what priority to assign to keys without explicit priority metadata.
    The priority_reservation mapping is configured separately via litellm.priority_reservation.
    """

    default_priority: float = Field(
        default=0.25,
        description="Priority level to assign to API keys without explicit priority metadata. Should match a key in litellm.priority_reservation.",
    )

    saturation_threshold: float = Field(
        default=0.50,
        description="Saturation threshold (0.0-1.0) at which strict priority enforcement begins. Below this threshold, generous mode allows priority borrowing. Above this threshold, strict mode enforces normalized priority limits.",
    )
    model_limit_borrowing_config: ModelLimitBorrowingConfig = Field(
        default_factory=ModelLimitBorrowingConfig,
        description="Which callers have their per-model limits treated as guaranteed shares that borrow idle capacity.",
    )
    priority_class_share_config: PriorityClassShareConfig = Field(
        default_factory=PriorityClassShareConfig,
        description="Which callers take their own equal slice of a priority class's share of a model, instead of sharing the class pool.",
    )

    @property
    def model_limit_borrowing_entities(self) -> frozenset[ModelLimitBorrowingEntity]:
        return frozenset(self.model_limit_borrowing_config.borrow_idle_capacity)

    @property
    def class_share_split_entities(self) -> frozenset[ClassShareEntity]:
        return frozenset(self.priority_class_share_config.split_equally_among_active)

    saturation_check_cache_ttl: int = Field(
        default=60,
        description="TTL in seconds for local cache when reading saturation check values from Redis.",
    )

    model_config = ConfigDict(protected_namespaces=())


class GenericGuardrailAPIInputs(TypedDict, total=False):
    texts: list[str]  # extracted text from the LLM response - for basic text guardrails
    images: list[str]  # extracted images from the LLM response - for image guardrails
    tools: list[ChatCompletionToolParam]  # tools sent to the LLM
    tool_calls: list[ChatCompletionToolCallChunk] | list[ChatCompletionMessageToolCall]  # tool calls sent from the LLM
    structured_messages: list[
        AllMessageValues
    ]  # structured messages sent to the LLM - indicates if text is from system or user
    model: str | None  # the model being used for the LLM call
    stream_holdback_chars: list[
        int
    ]  # trailing chars to withhold from streaming emission per text (word-boundary safety)


class ProviderRoutingHints(TypedDict, total=False):
    custom_llm_provider: ReadOnly[str | None]
    api_base: ReadOnly[str | None]


class BaseUrlRoutingHint(TypedDict, total=False):
    base_url: ReadOnly[str | None]
